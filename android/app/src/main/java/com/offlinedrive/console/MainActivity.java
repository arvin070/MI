package com.offlinedrive.console;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.webkit.JavascriptInterface;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

/**
 * Offline Drive console.
 *
 * The web assets are served to the WebView over a synthetic https origin rather
 * than loaded as file:// URLs. That is not decoration: the console fetches its
 * state as JSON, and browsers refuse cross-origin fetches from file://, so a
 * file:// build would show an empty screen. Intercepting requests for one
 * fake host gives the page a real origin without adding androidx.webkit.
 *
 * Nothing leaves the device. The app holds no INTERNET permission, and every
 * request the WebView makes is answered from the APK's own assets; anything
 * else is refused here as well, so the guarantee holds in two places.
 */
public class MainActivity extends Activity {

    /** Synthetic origin. Never resolved by DNS -- every request is intercepted. */
    private static final String HOST = "assets.offlinedrive.local";
    private static final String ORIGIN = "https://" + HOST + "/";

    private static final Map<String, String> MIME = new HashMap<>();
    static {
        MIME.put("html", "text/html");
        MIME.put("js", "text/javascript");
        MIME.put("css", "text/css");
        MIME.put("json", "application/json");
        MIME.put("svg", "image/svg+xml");
        MIME.put("png", "image/png");
        MIME.put("woff2", "font/woff2");
    }

    private WebView web;
    private boolean visible;
    private boolean pendingStart;

    public final class LiveBridge {
        @JavascriptInterface public String snapshot() { return NavigationService.latest(); }
        @JavascriptInterface public void start() { runOnUiThread(() -> startLive()); }
        @JavascriptInterface public void stop() {
            runOnUiThread(() -> {
                pendingStart=false;
                stopService(new Intent(MainActivity.this, NavigationService.class));
                NavigationService.report("STOPPED", "Navigation stopped");
            });
        }
        @JavascriptInterface public void destination(double lat,double lon) {
            NavigationService.destination(lat,lon);
        }
    }

    private void startLive() {
        if (!visible || NavigationService.active()) return;
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)!=PackageManager.PERMISSION_GRANTED) {
            pendingStart=true;
            requestPermissions(new String[]{Manifest.permission.ACCESS_FINE_LOCATION,
                    Manifest.permission.ACCESS_COARSE_LOCATION}, 41);
            return;
        }
        pendingStart=false;
        try {
            Intent intent=new Intent(this,NavigationService.class);
            if(Build.VERSION.SDK_INT>=26) startForegroundService(intent); else startService(intent);
            if(Build.VERSION.SDK_INT>=33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)
                requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS},42);
        } catch(Exception ex) { NavigationService.report("ERROR",ex.toString()); }
    }

    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(code,permissions,results);
        if(code==41 && pendingStart) {
            if(checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)==PackageManager.PERMISSION_GRANTED) startLive();
            else { pendingStart=false; NavigationService.report("PERMISSION_REQUIRED","Precise location permission was not granted."); }
        }
    }
    @Override protected void onResume() {
        super.onResume(); visible=true;
        if(web!=null) web.onResume();
        if(pendingStart && checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)==PackageManager.PERMISSION_GRANTED) startLive();
    }
    @Override protected void onPause() {
        visible=false;
        if(web!=null) web.onPause();
        super.onPause();
    }

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);

        // A navigation console is looked at while driving; letting it sleep
        // mid-route would be the wrong default.
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
            getWindow().setStatusBarColor(Color.parseColor("#0A1014"));
            getWindow().setNavigationBarColor(Color.parseColor("#0A1014"));
        }
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LAYOUT_STABLE);

        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);          // assets come through the interceptor
        s.setAllowContentAccess(false);
        s.setCacheMode(WebSettings.LOAD_NO_CACHE);
        s.setTextZoom(100);                   // the layout sets its own scale
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            s.setSafeBrowsingEnabled(false);  // would require network lookups
        }
        web.setBackgroundColor(Color.parseColor("#0A1014"));
        web.setOverScrollMode(View.OVER_SCROLL_NEVER);
        web.setWebViewClient(new AssetClient());
        web.addJavascriptInterface(new LiveBridge(), "OfflineDrive");
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);

        setContentView(web);
        web.loadUrl(ORIGIN + "index.html");
    }

    /** Answers requests for the synthetic origin from the APK's assets. */
    private final class AssetClient extends WebViewClient {

        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view,
                                                          WebResourceRequest request) {
            if (request.getUrl() == null || !isLocal(request.getUrl())) {
                // Any other host is refused outright. With no INTERNET permission
                // it could not succeed anyway; this makes the intent explicit.
                return new WebResourceResponse("text/plain", "utf-8", 403,
                        "Blocked", noStore(), null);
            }
            String path = request.getUrl().getPath();
            if (path == null || path.equals("/")) path = "/index.html";
            final String asset = path.startsWith("/") ? path.substring(1) : path;
            if (asset.contains("..")) {
                return new WebResourceResponse("text/plain", "utf-8", 400,
                        "Bad path", noStore(), null);
            }
            try {
                InputStream in = getAssets().open(asset);
                return new WebResourceResponse(mimeOf(asset), "utf-8", 200, "OK",
                        noStore(), in);
            } catch (IOException missing) {
                return new WebResourceResponse("text/plain", "utf-8", 404,
                        "Not found", noStore(), null);
            }
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
            // The console is self-contained; it should never navigate away.
            return req.getUrl() == null || !isLocal(req.getUrl());
        }
    }

    private static boolean isLocal(android.net.Uri uri) {
        return "https".equals(uri.getScheme()) && HOST.equals(uri.getHost()) && uri.getPort()==-1;
    }

    private static Map<String, String> noStore() {
        Map<String, String> h = new HashMap<>();
        h.put("Cache-Control", "no-store");
        h.put("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-src 'none'; object-src 'none'");
        return h;
    }

    private static String mimeOf(String name) {
        int dot = name.lastIndexOf('.');
        String ext = dot < 0 ? "" : name.substring(dot + 1).toLowerCase();
        String m = MIME.get(ext);
        return m == null ? "application/octet-stream" : m;
    }

    @Override
    public void onBackPressed() {
        if (web != null && web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override
    protected void onDestroy() {
        if (web != null) { web.removeJavascriptInterface("OfflineDrive"); web.destroy(); web = null; }
        super.onDestroy();
    }
}
