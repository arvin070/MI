import SwiftUI
import WebKit

/// The console, hosted in a WKWebView.
///
/// Assets are served through a custom URL scheme rather than loaded as file://
/// URLs. That is the same decision the Android build makes and for the same
/// reason: the console fetches its state as JSON, and WebKit refuses
/// cross-origin fetches from file://, so a file-backed build shows an empty
/// screen. A scheme handler gives the page a real origin with no third-party
/// dependency.
struct ConsoleView: UIViewRepresentable {

    static let scheme = "offlinedrive"
    static let start = URL(string: "\(scheme)://console/index.html")!

    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.setURLSchemeHandler(AssetSchemeHandler(), forURLScheme: Self.scheme)
        config.allowsInlineMediaPlayback = true
        config.defaultWebpagePreferences.allowsContentJavaScript = true
        // No data detectors: a phone number in a road name must not become a link.
        config.dataDetectorTypes = []

        let web = WKWebView(frame: .zero, configuration: config)
        web.isOpaque = false
        web.backgroundColor = UIColor(red: 0.039, green: 0.063, blue: 0.078, alpha: 1)
        web.scrollView.backgroundColor = web.backgroundColor
        web.scrollView.bounces = false              // a console should not rubber-band
        web.scrollView.contentInsetAdjustmentBehavior = .never
        web.allowsBackForwardNavigationGestures = false
        web.load(URLRequest(url: Self.start))
        return web
    }

    func updateUIView(_ web: WKWebView, context: Context) {}
}

/// Answers `offlinedrive://console/...` from the app bundle's `web` folder.
final class AssetSchemeHandler: NSObject, WKURLSchemeHandler {

    private static let mime: [String: String] = [
        "html": "text/html", "js": "text/javascript", "css": "text/css",
        "json": "application/json", "png": "image/png", "svg": "image/svg+xml",
        "webmanifest": "application/manifest+json", "woff2": "font/woff2"
    ]

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url else {
            task.didFailWithError(URLError(.badURL)); return
        }
        var path = url.path
        if path.isEmpty || path == "/" { path = "/index.html" }
        guard !path.contains("..") else {
            task.didFailWithError(URLError(.badURL)); return
        }

        let rel = String(path.dropFirst())
        guard let file = Bundle.main.url(forResource: "web/\(rel)", withExtension: nil),
              let data = try? Data(contentsOf: file) else {
            task.didFailWithError(URLError(.fileDoesNotExist)); return
        }

        let ext = (rel as NSString).pathExtension.lowercased()
        let response = HTTPURLResponse(
            url: url, statusCode: 200, httpVersion: "HTTP/1.1",
            headerFields: [
                "Content-Type": Self.mime[ext] ?? "application/octet-stream",
                "Content-Length": String(data.count),
                "Cache-Control": "no-store",
                // The page is its own origin; nothing else may be reached.
                "Access-Control-Allow-Origin": url.absoluteString
            ])!

        task.didReceive(response)
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}
}
