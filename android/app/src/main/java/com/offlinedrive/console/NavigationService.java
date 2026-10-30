package com.offlinedrive.console;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.os.*;
import org.json.JSONObject;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.AtomicLong;

/** Foreground ownership outlives the Activity. One serialized Python owner. */
public final class NavigationService extends Service {
    private static final ExecutorService OWNER = new ThreadPoolExecutor(1,1,0,TimeUnit.SECONDS,
            new ArrayBlockingQueue<>(1), r -> new Thread(r,"navigation-engine"));
    private static final AtomicLong GENERATION = new AtomicLong();
    private long generation;
    private final AtomicReference<double[]> destination = new AtomicReference<>();
    private static volatile NavigationService current;
    private static volatile String snapshot = "{\"mode\":\"live\",\"runtime\":\"STOPPED\"}";
    private static volatile boolean active;
    private volatile boolean running;
    private LiveSensors sensors;
    private PowerManager.WakeLock wake;
    private double utcOffset;
    public static String latest() { return snapshot; }
    public static boolean active() { return active; }
    public static void destination(double lat,double lon) {
        NavigationService owner=current;
        if (owner!=null && owner.running && Double.isFinite(lat) && Double.isFinite(lon) && Math.abs(lat)<=90 && Math.abs(lon)<=180)
            owner.destination.set(new double[]{lat,lon});
    }
    public static void report(String state,String message) {
        try { snapshot=new JSONObject().put("mode","live").put("runtime",state).put("message",message).toString(); }
        catch (Exception ignored) { }
    }
    private double now() { return utcOffset+SystemClock.elapsedRealtimeNanos()/1e9; }
    @Override public void onCreate() {
        super.onCreate();
        generation=GENERATION.incrementAndGet();
        current=this;
        utcOffset=System.currentTimeMillis()/1000.-SystemClock.elapsedRealtimeNanos()/1e9;
    }
    @Override public int onStartCommand(Intent intent,int flags,int id) {
        if (running) return START_NOT_STICKY;
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)!=PackageManager.PERMISSION_GRANTED) {
            report("PERMISSION_REQUIRED","Precise location is required to start foreground navigation.");
            stopSelf(); return START_NOT_STICKY;
        }
        try {
            NotificationManager nm=(NotificationManager)getSystemService(NOTIFICATION_SERVICE);
            if(Build.VERSION.SDK_INT>=26) nm.createNotificationChannel(new NotificationChannel("navigation","Offline navigation",NotificationManager.IMPORTANCE_LOW));
            PendingIntent open=PendingIntent.getActivity(this,0,new Intent(this,MainActivity.class),PendingIntent.FLAG_IMMUTABLE|PendingIntent.FLAG_UPDATE_CURRENT);
            Notification.Builder builder=Build.VERSION.SDK_INT>=26?new Notification.Builder(this,"navigation"):new Notification.Builder(this);
            Notification n=builder.setSmallIcon(com.offlinedrive.console.R.drawable.ic_launcher_foreground)
                    .setContentTitle("Offline Drive navigation").setContentText("Live sensors active · stop in the app")
                    .setContentIntent(open).setOngoing(true).build();
            if(Build.VERSION.SDK_INT>=29) startForeground(7,n,ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION);
            else startForeground(7,n);
            wake=((PowerManager)getSystemService(POWER_SERVICE)).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"OfflineDrive:navigation");
            wake.acquire();
            running=true; active=true; destination.set(null);
            report("STARTING","Loading local Python runtime, model and road graph");
            sensors=new LiveSensors(this,utcOffset);
            // Sensor registration waits for initialization, so startup cannot
            // fill the queue with obsolete measurements while maps are loading.
            OWNER.execute(this::runEngine);
        } catch (Exception ex) {
            report("ERROR",ex.toString()); stopSelf();
        }
        return START_NOT_STICKY; // a restart requires a visible, explicit start
    }
    private void runEngine() {
        RuntimeEngine engine=null;
        String failure=null;
        try {
            if (!running) return;
            engine=RuntimeEngine.create(getApplicationContext());
            if (!running) return;
            sensors.start();
            double engineTime=now();
            engine.tick(engineTime);
            long lastPublish=0, lastInput=SystemClock.elapsedRealtime();
            long obsolete=0;
            while(running) {
                LiveSensors.Packet p=sensors.queue.poll(100,TimeUnit.MILLISECONDS);
                if (!running) break;
                if(p!=null) {
                    double t=sensors.utc(p.timeNs);
                    if(p.acc!=null) {
                        if(t>engineTime) { engine.imu(t,p.acc,p.gyro,p.json); engineTime=t; }
                        else obsolete++;
                    } else {
                        engineTime=Math.max(engineTime,now());
                        engine.gnss(p.json,engineTime);
                    }
                    lastInput=SystemClock.elapsedRealtime();
                } else if(SystemClock.elapsedRealtime()-lastInput>=500) {
                    engineTime=Math.max(engineTime,now()); engine.tick(engineTime);
                    lastInput=SystemClock.elapsedRealtime();
                }
                if(!running) break;
                double[] target=destination.getAndSet(null);
                if(target!=null) engine.destination(target[0],target[1],engineTime);
                long clock=SystemClock.elapsedRealtime();
                if(clock-lastPublish>=200) {
                    JSONObject state=new JSONObject(engine.snapshot())
                        .put("sensors",sensors.availability).put("gnss_provider",sensors.providerStatus)
                        .put("dropped_sensor_packets",sensors.dropped.get()).put("obsolete_sensor_packets",obsolete);
                    if(running && generation==GENERATION.get()) snapshot=state.toString();
                    lastPublish=clock;
                }
            }
        } catch(Exception | LinkageError ex) {
            failure=ex.getCause()!=null?ex.getCause().toString():ex.toString();
        } finally {
            if(sensors!=null) sensors.stop();
            if(engine!=null) {
                try { engine.finish(now()); } catch(Exception ex) { failure="Shutdown: "+ex; }
                try { engine.close(); } catch(Exception ex) { failure="Runtime close: "+ex; }
            }
            final String error=failure;
            new Handler(getMainLooper()).post(() -> {
                if(generation!=GENERATION.get()) return;
                if(error!=null) report("ERROR",error);
                else if(running) report("STOPPED","Navigation stopped");
                running=false; active=false;
                stopSelf();
            });
        }
    }
    @Override public void onDestroy() {
        running=false;
        if(generation==GENERATION.get()) { active=false; destination.set(null); }
        if(sensors!=null) sensors.stop();
        if(wake!=null && wake.isHeld()) wake.release();
        stopForeground(true);
        // Worker drains no obsolete work; its finally flushes/closes Python.
        super.onDestroy();
    }
    @Override public IBinder onBind(Intent intent) { return null; }
}
