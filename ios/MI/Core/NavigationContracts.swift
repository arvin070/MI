import Foundation

struct GeoPoint: Codable, Equatable, Sendable {
    var latitude: Double
    var longitude: Double
    var valid: Bool { latitude.isFinite && longitude.isFinite && abs(latitude) <= 90 && abs(longitude) <= 180 }
}
struct PositionState: Codable, Sendable {
    var timestamp: Double
    var latitude: Double?
    var longitude: Double?
    var speed: Double?
    var heading: Double?
    var uncertainty: Double?
    var qualityState: String
    var gnssAgeS: Double?
    var mapMatchState: String?
    var coordinate: GeoPoint? {
        guard qualityState != "UNAVAILABLE", let lat = latitude, let lon = longitude else { return nil }
        let p = GeoPoint(latitude: lat, longitude: lon)
        return p.valid ? p : nil
    }
}
struct Maneuver: Codable, Sendable {
    var kind: String
    var instruction: String
    var roadName: String?
}
struct RouteState: Codable, Sendable {
    var polyline: [[Double]]
    var distanceM: Double
    var durationS: Double?
    var regionId: String
    var maneuvers: [Maneuver]
}
struct Guidance: Codable, Sendable {
    var state: String
    var remainingM: Double?
    var travelledM: Double?
    var remainingTimeS: Double?
    var nextManeuver: Maneuver?
    var maneuverDistanceM: Double?
    var message: String?
}
struct EngineHealth: Codable, Sendable {
    var positioning: Bool
    var navigation: Bool
    var recording: Bool
    var reasons: [String: String]
}
struct ControllerStatus: Codable, Sendable { var state: String; var health: EngineHealth }
struct CalibrationState: Codable, Sendable { var valid: Bool; var nCalib: Int }
struct NavigationSnapshot: Codable, Sendable {
    var runtime: String
    var position: PositionState?
    var matched: GeoPoint?
    var matchReason: String?
    var route: RouteState?
    var preview: RouteState?
    var navigation: Guidance?
    var status: ControllerStatus?
    var calibration: CalibrationState?
    var roads: [[[Double]]]?
    var message: String?
    var background: Bool?
    var imuAvailable: Bool?
    var gnssAvailable: Bool?
    var coverage: Bool?
    var mapRegion: String?
    static let stopped = NavigationSnapshot(runtime: "STOPPED")
    var displayCoordinate: GeoPoint? { position?.coordinate == nil ? nil : matched ?? position?.coordinate }
}
struct SensorSample: Codable, Sendable {
    var timestamp: Double
    var acceleration: [Double] // Android-compatible specific force, m/s², phone XYZ
    var gyroscope: [Double] // right-hand phone XYZ, rad/s
    var accTimestamp: Double // original Core Motion seconds since boot
    var gyroTimestamp: Double
    var rawAccelerationG: [Double]
    var magneticUt: [Double]?
    var magneticTimestamp: Double?
    var magneticAccuracy: Int?
    var gravityG: [Double]?
    var userAccelerationG: [Double]?
    var quaternion: [Double]?
    var deviceMotionTimestamp: Double?
    var pressurePa: Double?
    var relativeAltitudeM: Double?
    var altitudeTimestamp: Double?
    var frame = "phone_x_right_y_top_z_out_specific_force"
    var magTrusted = false
}
struct GNSSExtra: Codable, Sendable {
    var receiverUtc: Double
    var speedAccuracyMps: Double?
    var bearingAccuracyDeg: Double?
    var verticalAccuracyM: Double?
    var simulated: Bool?
    var producedByAccessory: Bool?
    var provider = "CoreLocation" // Core Location does not expose GNSS-only provenance.
}
struct GNSSFix: Codable, Sendable {
    var latitude: Double
    var longitude: Double
    var timestamp: Double
    var altitudeM: Double?
    var speedMps: Double?
    var headingDeg: Double?
    var accuracyM: Double?
    var extra: GNSSExtra
}
struct EngineRequest: Codable, Sendable {
    var op: String
    var now: Double
    var sample: SensorSample?
    var fix: GNSSFix?
    var latitude: Double?
    var longitude: Double?
    var tripID: String?
    var limit: Int?
    var afterUs: Int64?
}
struct Place: Codable, Identifiable, Sendable {
    var name: String
    var latitude: Double
    var longitude: Double
    var id: String { "\(name):\(latitude):\(longitude)" }
    var coordinate: GeoPoint { .init(latitude: latitude, longitude: longitude) }
}
struct SessionClock: Sendable {
    private let offset = Date().timeIntervalSince1970 - ProcessInfo.processInfo.systemUptime
    func utc(_ uptime: Double) -> Double { offset + uptime }
    var now: Double { utc(ProcessInfo.processInfo.systemUptime) }
    func timestamp(for date: Date) -> Double { now - Date().timeIntervalSince(date) }
}
