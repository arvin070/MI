package com.offlinedrive.console;

import android.content.Context;
import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import org.json.JSONObject;
import java.io.*;
import java.nio.FloatBuffer;
import java.security.MessageDigest;
import java.util.Collections;
import java.util.Iterator;

/** Embedded CPython + existing Python core; Android ORT supplies inference only. */
public final class PythonRuntime implements RuntimeEngine {
    private PyObject runtime;
    private OrtSession session;
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();

    public PythonRuntime(Context context) throws Exception {
        try {
            File root = installAssets(context);
            try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
                options.setIntraOpNumThreads(1);
                options.setInterOpNumThreads(1);
                session = environment.createSession(new File(root, "model.onnx").getPath(), options);
            }
            if (!Python.isStarted()) Python.start(new AndroidPlatform(context));
            runtime = Python.getInstance().getModule("system.android_runtime")
                    .callAttr("AndroidRuntime", root.getPath(), context.getFilesDir().getPath(), this);
        } catch (Exception | LinkageError ex) {
            close();
            throw ex;
        }
    }

    /** Called by Python, using the same named input and outputs as onnx_infer. */
    public float[] run(float[] values) throws Exception {
        if (values.length != 450) throw new IllegalArgumentException("Expected G2 [1,15,30]");
        try (OnnxTensor input = OnnxTensor.createTensor(environment, FloatBuffer.wrap(values), new long[]{1,15,30});
             OrtSession.Result result = session.run(Collections.singletonMap("imu_window", input))) {
            float speed = ((OnnxTensor) result.get("speed_mps").get()).getFloatBuffer().get(0);
            float sigma = ((OnnxTensor) result.get("speed_sigma").get()).getFloatBuffer().get(0);
            return new float[]{speed, sigma};
        }
    }

    private static File installAssets(Context context) throws Exception {
        String manifest;
        try (InputStream in = context.getAssets().open("runtime/assets.json")) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192]; int n;
            while ((n = in.read(buffer)) != -1) bytes.write(buffer, 0, n);
            manifest = bytes.toString("UTF-8");
        }
        byte[] manifestHash = MessageDigest.getInstance("SHA-256").digest(manifest.getBytes("UTF-8"));
        StringBuilder version = new StringBuilder();
        for (int i=0; i<8; i++) version.append(String.format(java.util.Locale.ROOT,"%02x",manifestHash[i] & 255));
        File root = new File(context.getFilesDir(), "runtime-"+version);
        JSONObject files = new JSONObject(manifest);
        Iterator<String> names = files.keys();
        byte[] buffer = new byte[65536];
        while (names.hasNext()) {
            if (Thread.currentThread().isInterrupted()) throw new InterruptedException();
            String name = names.next();
            File target = new File(root, name);
            if (!target.getCanonicalPath().startsWith(root.getCanonicalPath()+File.separator))
                throw new IOException("Invalid runtime asset path");
            String expected = files.getString(name);
            if (target.isFile() && expected.equals(digest(target, buffer))) continue;
            File parent = target.getParentFile();
            if (!parent.isDirectory() && !parent.mkdirs()) throw new IOException("Cannot create runtime directory");
            File tmp = new File(parent, target.getName()+".tmp");
            try {
                try (InputStream in = context.getAssets().open("runtime/"+name);
                     FileOutputStream out = new FileOutputStream(tmp)) {
                    int n;
                    while ((n=in.read(buffer)) != -1) {
                        if (Thread.currentThread().isInterrupted()) throw new InterruptedException();
                        out.write(buffer,0,n);
                    }
                    out.getFD().sync();
                }
                if (!expected.equals(digest(tmp, buffer))) throw new IOException("Corrupt runtime asset: "+name);
                if (!tmp.renameTo(target)) throw new IOException("Cannot install "+name);
            } finally { if (tmp.exists()) tmp.delete(); }
        }
        return root;
    }

    private static String digest(File file, byte[] buffer) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(file)) {
            int n; while ((n=in.read(buffer)) != -1) digest.update(buffer,0,n);
        }
        StringBuilder hex = new StringBuilder();
        for (byte b : digest.digest()) hex.append(String.format(java.util.Locale.ROOT, "%02x", b & 255));
        return hex.toString();
    }
    public void imu(double t, float[] a, float[] g, String m) { runtime.callAttr("imu", t,a,g,m); }
    public void gnss(String fix, double now) { runtime.callAttr("gnss",fix,now); }
    public void tick(double now) { runtime.callAttr("tick",now); }
    public void destination(double lat,double lon,double now) { runtime.callAttr("destination",lat,lon,now); }
    public String snapshot() { return runtime.callAttr("snapshot").toString(); }
    public void finish(double now) { if (runtime != null) runtime.callAttr("close",now); }
    public void close() throws Exception {
        if (runtime != null) { runtime.close(); runtime=null; }
        if (session != null) { session.close(); session=null; }
    }
}
