package com.offlinedrive.bench;

import android.app.Activity;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * On-device benchmark of the frozen G2_OFFLINE_V1 graph.
 *
 * This measures the model only. The preprocessing that feeds it is Python and
 * has not been ported, so the complete-pipeline figure cannot be produced here
 * and is not claimed -- the desktop profile carries that number, and the gap is
 * reported rather than filled in.
 */
public class BenchActivity extends Activity {

    private static final String TAG = "G2BENCH";
    private static final int C = 15, W = 30;
    private static final int WARMUP = 200, ITERS = 3000;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        TextView tv = new TextView(this);
        tv.setPadding(32, 64, 32, 32);
        setContentView(tv);
        String out;
        try {
            out = run();
        } catch (Throwable t) {
            out = "FAILED: " + t;
            Log.e(TAG, "benchmark failed", t);
        }
        tv.setText(out);
        for (String line : out.split("\n")) Log.i(TAG, line);
    }

    private String run() throws Exception {
        Runtime rt = Runtime.getRuntime();
        long memBefore = rt.totalMemory() - rt.freeMemory();

        byte[] model = readAsset("G2_OFFLINE_V1_fp32.onnx");

        // cold start: environment + session creation + the very first inference
        long t0 = System.nanoTime();
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        OrtSession sess = env.createSession(model, opts);
        long tSession = System.nanoTime() - t0;

        float[] flat = new float[C * W];
        OnnxTensor in = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(flat), new long[]{1, C, W});
        Map<String, OnnxTensor> feed = Collections.singletonMap("imu_window", in);

        long t1 = System.nanoTime();
        try (OrtSession.Result r = sess.run(feed)) { r.get(0); }
        long tFirst = System.nanoTime() - t1;
        long coldTotal = tSession + tFirst;

        for (int i = 0; i < WARMUP; i++) {
            try (OrtSession.Result r = sess.run(feed)) { r.get(0); }
        }

        long[] lat = new long[ITERS];
        float firstSpeed = Float.NaN;
        boolean stable = true;
        for (int i = 0; i < ITERS; i++) {
            long s = System.nanoTime();
            try (OrtSession.Result r = sess.run(feed)) {
                float v = ((float[]) r.get(0).getValue())[0];
                if (i == 0) firstSpeed = v;
                else if (v != firstSpeed) stable = false;
            }
            lat[i] = System.nanoTime() - s;
        }
        Arrays.sort(lat);
        long memAfter = rt.totalMemory() - rt.freeMemory();

        Map<String, Object> m = new LinkedHashMap<>();
        m.put("device", Build.MODEL + " / " + Build.PRODUCT);
        m.put("abi", Build.SUPPORTED_ABIS[0]);
        m.put("android_sdk", Build.VERSION.SDK_INT);
        m.put("is_emulator", isEmulator());
        m.put("model_bytes", model.length);
        m.put("cold_start_total_ms", ms(coldTotal));
        m.put("session_create_ms", ms(tSession));
        m.put("first_inference_ms", ms(tFirst));
        m.put("warm_median_ms", ms(lat[ITERS / 2]));
        m.put("warm_p95_ms", ms(lat[(int) (ITERS * 0.95)]));
        m.put("warm_p99_ms", ms(lat[(int) (ITERS * 0.99)]));
        m.put("warm_min_ms", ms(lat[0]));
        m.put("warm_max_ms", ms(lat[ITERS - 1]));
        m.put("iterations", ITERS);
        m.put("heap_delta_kb", (memAfter - memBefore) / 1024);
        m.put("repeated_inference_bit_stable", stable);

        sess.close(); in.close();

        StringBuilder sb = new StringBuilder("G2_OFFLINE_V1 on-device benchmark\n\n");
        StringBuilder js = new StringBuilder("{");
        for (Map.Entry<String, Object> e : m.entrySet()) {
            sb.append(String.format("%-28s %s%n", e.getKey(), e.getValue()));
            Object v = e.getValue();
            js.append('"').append(e.getKey()).append("\":")
              .append(v instanceof String ? "\"" + v + "\"" : String.valueOf(v))
              .append(',');
        }
        js.setLength(js.length() - 1); js.append('}');
        Log.i(TAG, "JSON " + js);
        return sb.toString();
    }

    private static boolean isEmulator() {
        String f = Build.FINGERPRINT, m = Build.MODEL, p = Build.PRODUCT;
        return f.startsWith("generic") || f.contains("vbox") || f.contains("emulator")
                || m.contains("Emulator") || m.contains("Android SDK")
                || p.contains("sdk") || Build.HARDWARE.contains("ranchu")
                || Build.HARDWARE.contains("goldfish");
    }

    private static String ms(long nanos) {
        return String.format("%.4f", nanos / 1e6);
    }

    private byte[] readAsset(String name) throws Exception {
        try (InputStream in = getAssets().open(name)) {
            ByteArrayOutputStream bo = new ByteArrayOutputStream();
            byte[] b = new byte[1 << 16];
            int n;
            while ((n = in.read(b)) > 0) bo.write(b, 0, n);
            return bo.toByteArray();
        }
    }
}
