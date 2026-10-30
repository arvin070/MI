package com.offlinedrive.console;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.hardware.*;
import android.location.*;
import android.os.*;
import org.json.JSONObject;
import org.json.JSONArray;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.atomic.AtomicLong;

/** Raw phone-frame SI data. Native callbacks never call Python or the WebView. */
final class LiveSensors implements SensorEventListener, LocationListener {
    static final class Packet {
        final long timeNs;
        final float[] acc, gyro;
        final String json;
        Packet(long t, float[] a, float[] g, String json) {
            timeNs=t; acc=a; gyro=g; this.json=json;
        }
    }
    final ArrayBlockingQueue<Packet> queue = new ArrayBlockingQueue<>(128);
    final AtomicLong dropped = new AtomicLong();
    private final Context context;
    private final SensorManager sensors;
    private final LocationManager locations;
    private final HandlerThread thread = new HandlerThread("navigation-sensors");
    private final double utcOffset;
    private final float[] gyro = new float[3], mag = new float[3];
    private long gyroNs, magNs, lastAccNs, usedGyroNs;
    private int gyroAccuracy, magAccuracy;
    private volatile boolean running;
    volatile String availability = "Waiting for sensors";
    volatile String providerStatus = "UNKNOWN";

    LiveSensors(Context context, double utcOffset) {
        this.context=context; this.utcOffset=utcOffset;
        sensors=(SensorManager)context.getSystemService(Context.SENSOR_SERVICE);
        locations=(LocationManager)context.getSystemService(Context.LOCATION_SERVICE);
    }
    double utc(long nanos) { return utcOffset+nanos/1e9; }
    synchronized void start() {
        running=true; thread.start();
        new Handler(thread.getLooper()).post(() -> {
            if (!running) return;
            boolean acc=register(Sensor.TYPE_ACCELEROMETER), gyr=register(Sensor.TYPE_GYROSCOPE);
            boolean magnetic=register(Sensor.TYPE_MAGNETIC_FIELD);
            availability="accelerometer="+acc+", gyroscope="+gyr+", magnetometer="+magnetic;
            try {
                if (locations != null && locations.getAllProviders().contains(LocationManager.GPS_PROVIDER)
                        && context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)==PackageManager.PERMISSION_GRANTED) {
                    providerStatus=locations.isProviderEnabled(LocationManager.GPS_PROVIDER)?"ENABLED":"DISABLED";
                    locations.requestLocationUpdates(LocationManager.GPS_PROVIDER, 200, 0, this, thread.getLooper());
                } else providerStatus="UNAVAILABLE_OR_PERMISSION_DENIED";
            } catch (SecurityException | IllegalArgumentException ex) { providerStatus=ex.getMessage(); }
        });
    }
    private boolean register(int type) {
        if (sensors==null) return false;
        Sensor sensor=sensors.getDefaultSensor(type);
        return sensor!=null && sensors.registerListener(this, sensor, 20000, 0, new Handler(thread.getLooper()));
    }
    synchronized void stop() {
        running=false;
        Looper looper=thread.getLooper();
        if (looper!=null) {
            new Handler(looper).post(() -> {
                if (sensors!=null) sensors.unregisterListener(this);
                try { if (locations!=null) locations.removeUpdates(this); }
                catch (SecurityException ignored) { }
                queue.clear(); thread.quitSafely();
            });
        }
    }
    private void offer(Packet p) {
        if (!running) return;
        if (!queue.offer(p)) {
            queue.poll(); dropped.incrementAndGet();
            if (!queue.offer(p)) dropped.incrementAndGet();
        }
    }
    @Override public void onSensorChanged(SensorEvent e) {
        if (!running || e.values.length<3) return;
        int type=e.sensor.getType();
        if (type==Sensor.TYPE_GYROSCOPE) {
            System.arraycopy(e.values,0,gyro,0,3); gyroNs=e.timestamp; gyroAccuracy=e.accuracy; return;
        }
        if (type==Sensor.TYPE_MAGNETIC_FIELD) {
            System.arraycopy(e.values,0,mag,0,3); magNs=e.timestamp; magAccuracy=e.accuracy; return;
        }
        if (type!=Sensor.TYPE_ACCELEROMETER || e.timestamp-lastAccNs<100000000L) return;
        // Pair only real, unused readings within one native sample period.
        // No interpolation, zero-fill or reuse of a missing gyro measurement.
        if (gyroNs<=usedGyroNs || gyroNs>e.timestamp || e.timestamp-gyroNs>25000000L) return;
        lastAccNs=e.timestamp; usedGyroNs=gyroNs;
        try {
            JSONObject meta=new JSONObject().put("frame","android_phone_xyz")
                    .put("acc_timestamp_ns",e.timestamp).put("gyro_timestamp_ns",gyroNs)
                    .put("acc_accuracy",e.accuracy).put("gyro_accuracy",gyroAccuracy)
                    .put("mag_trusted",false);
            if (magNs>0 && e.timestamp>=magNs && e.timestamp-magNs<=200000000L)
                meta.put("mag_timestamp_ns",magNs).put("mag_accuracy",magAccuracy)
                    .put("mag_ut",new JSONArray(new double[]{mag[0],mag[1],mag[2]}));
            offer(new Packet(e.timestamp, new float[]{e.values[0],e.values[1],e.values[2]}, gyro.clone(), meta.toString()));
        } catch (org.json.JSONException ex) { dropped.incrementAndGet(); }
    }
    @Override public void onAccuracyChanged(Sensor s,int accuracy) { }
    @Override public void onLocationChanged(Location l) {
        if (!running) return;
        try {
            JSONObject extra=new JSONObject().put("elapsed_realtime_ns",l.getElapsedRealtimeNanos())
                    .put("receiver_utc_ms",l.getTime()).put("provider",l.getProvider())
                    .put("mock",l.isFromMockProvider());
            if (Build.VERSION.SDK_INT>=26) {
                if(l.hasSpeedAccuracy()) extra.put("speed_accuracy_mps",l.getSpeedAccuracyMetersPerSecond());
                if(l.hasBearingAccuracy()) extra.put("bearing_accuracy_deg",l.getBearingAccuracyDegrees());
                if(l.hasVerticalAccuracy()) extra.put("vertical_accuracy_m",l.getVerticalAccuracyMeters());
            }
            JSONObject fix=new JSONObject().put("latitude",l.getLatitude()).put("longitude",l.getLongitude())
                    .put("timestamp",utc(l.getElapsedRealtimeNanos())).put("extra",extra)
                    .put("altitude_m",l.hasAltitude()?l.getAltitude():JSONObject.NULL)
                    .put("speed_mps",l.hasSpeed()?l.getSpeed():JSONObject.NULL)
                    .put("heading_deg",l.hasBearing()?l.getBearing():JSONObject.NULL)
                    .put("accuracy_m",l.hasAccuracy()?l.getAccuracy():JSONObject.NULL);
            offer(new Packet(l.getElapsedRealtimeNanos(),null,null,fix.toString()));
        } catch (org.json.JSONException ex) { dropped.incrementAndGet(); }
    }
    @Override public void onProviderEnabled(String p) { providerStatus="ENABLED"; }
    @Override public void onProviderDisabled(String p) { providerStatus="DISABLED"; }
    @Override public void onStatusChanged(String p,int s,Bundle extras) { }
}
