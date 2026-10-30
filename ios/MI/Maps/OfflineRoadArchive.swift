import Foundation

struct RoadSegment: Sendable { var a: GeoPoint; var b: GeoPoint }
/// A renderer-ready offline region. Additional regions can provide the same
/// local chunk format without changing the drawing or routing code.
struct OfflineRegionResources: Sendable {
    let identifier: String
    let cellDegrees: Double
    let roadsDirectory: URL
    static var bundled: OfflineRegionResources {
        let root = Bundle.main.resourceURL!.appendingPathComponent("Navigation")
        return .init(identifier: "uk_iovnbd_corridor", cellDegrees: 0.02,
                     roadsDirectory: root.appendingPathComponent("roads"))
    }
}
actor OfflineRoadArchive {
    private let region: OfflineRegionResources
    private var cache: [String: [RoadSegment]] = [:]
    private var order: [String] = []
    init(region: OfflineRegionResources = .bundled) { self.region = region }
    func roads(near center: GeoPoint, span: Double) throws -> [RoadSegment] {
        // Visible 1–9 chunks, bounded cache. Zoomed-out display is intentionally
        // limited; the full local road graph remains available to the router.
        let cell = region.cellDegrees
        let y = Int(floor(center.latitude / cell)), x = Int(floor(center.longitude / cell))
        var output: [RoadSegment] = []
        for dy in -1...1 {
            for dx in -1...1 {
                try Task.checkCancellation()
                let key = "\(y+dy)_\(x+dx)"
                var segments = cache[key]
                if segments == nil {
                    let path = region.roadsDirectory.appendingPathComponent(key + ".bin")
                    if !FileManager.default.fileExists(atPath: path.path) { segments = [] }
                    else {
                        let data = try Data(contentsOf: path, options: .mappedIfSafe)
                        guard data.count % 32 == 0 else { throw CocoaError(.fileReadCorruptFile) }
                        segments = data.withUnsafeBytes { raw -> [RoadSegment] in
                            stride(from: 0, to: raw.count, by: 32).map { i in
                                func value(_ j: Int) -> Double {
                                    Double(bitPattern: UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: i+j*8, as: UInt64.self)))
                                }
                                return .init(a: .init(latitude: value(0), longitude: value(1)),
                                             b: .init(latitude: value(2), longitude: value(3)))
                            }
                        }
                    }
                    cache[key] = segments; order.append(key)
                    if order.count > 12 { cache.removeValue(forKey: order.removeFirst()) }
                }
                output.append(contentsOf: (segments ?? []).prefix(max(0, 12000-output.count)))
            }
        }
        return output
    }
}
