package com.offlinedrive.console;

import android.content.Context;

/** All calls are confined to the navigation worker. No estimator lives in Java. */
public interface RuntimeEngine extends AutoCloseable {
    void imu(double utc, float[] acc, float[] gyro, String metadata) throws Exception;
    void gnss(String fix, double now) throws Exception;
    void tick(double now) throws Exception;
    void destination(double lat, double lon, double now) throws Exception;
    String snapshot() throws Exception;
    void finish(double now) throws Exception;
    void close() throws Exception;

    static RuntimeEngine create(Context context) throws Exception {
        try {
            return (RuntimeEngine) Class.forName("com.offlinedrive.console.PythonRuntime")
                    .getConstructor(Context.class).newInstance(context);
        } catch (ClassNotFoundException ex) {
            throw new IllegalStateException("Live runtime is not packaged. Build this app with android/build-live.sh.", ex);
        }
    }
}
