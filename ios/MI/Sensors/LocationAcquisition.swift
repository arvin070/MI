import CoreLocation
import Combine

@MainActor
final class LocationAcquisition: NSObject, ObservableObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var buffer: MeasurementBuffer?
    private var clock = SessionClock()
    @Published var authorization: CLAuthorizationStatus = .notDetermined
    @Published var accuracy: CLAccuracyAuthorization = .reducedAccuracy
    @Published var message = "Location not started"
    var authorized: Bool { authorization == .authorizedWhenInUse || authorization == .authorizedAlways }
    var onAuthorization: (() -> Void)?
    override init() {
        super.init(); manager.delegate = self
        authorization = manager.authorizationStatus; accuracy = manager.accuracyAuthorization
        manager.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        manager.distanceFilter = kCLDistanceFilterNone; manager.activityType = .automotiveNavigation
        manager.pausesLocationUpdatesAutomatically = true
        manager.showsBackgroundLocationIndicator = true
    }
    func requestPermission() { manager.requestWhenInUseAuthorization() }
    func requestBackgroundPermission() { manager.requestAlwaysAuthorization() }
    func start(buffer: MeasurementBuffer, clock: SessionClock, background: Bool) {
        guard authorized else { requestPermission(); return }
        self.buffer = buffer; self.clock = clock
        let mayRunInBackground = background && authorization == .authorizedAlways
        manager.allowsBackgroundLocationUpdates = mayRunInBackground
        manager.startUpdatingLocation()
        message = background && !mayRunInBackground
            ? "Foreground location active; Always permission is required in the background."
            : "Acquiring location"
    }
    func setBackgroundEnabled(_ enabled: Bool) { manager.allowsBackgroundLocationUpdates = enabled }
    func stop() { manager.stopUpdatingLocation(); manager.allowsBackgroundLocationUpdates = false; buffer = nil }
    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        authorization = manager.authorizationStatus; accuracy = manager.accuracyAuthorization
        if !authorized { stop(); message = "Location permission required" }
        onAuthorization?()
    }
    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let buffer else { return }
        for l in locations.sorted(by: { $0.timestamp < $1.timestamp }) {
            guard CLLocationCoordinate2DIsValid(l.coordinate), l.horizontalAccuracy >= 0 else { continue }
            let extra = GNSSExtra(receiverUtc: l.timestamp.timeIntervalSince1970,
                speedAccuracyMps: l.speedAccuracy >= 0 ? l.speedAccuracy : nil,
                bearingAccuracyDeg: l.courseAccuracy >= 0 ? l.courseAccuracy : nil,
                verticalAccuracyM: l.verticalAccuracy >= 0 ? l.verticalAccuracy : nil,
                simulated: l.sourceInformation?.isSimulatedBySoftware,
                producedByAccessory: l.sourceInformation?.isProducedByAccessory)
            let fix = GNSSFix(latitude: l.coordinate.latitude, longitude: l.coordinate.longitude,
                timestamp: clock.timestamp(for: l.timestamp),
                altitudeM: l.verticalAccuracy >= 0 ? l.altitude : nil,
                speedMps: l.speed >= 0 ? l.speed : nil,
                headingDeg: l.course >= 0 ? l.course : nil,
                accuracyM: l.horizontalAccuracy, extra: extra)
            buffer.offer(.init(op: "gnss", now: clock.now, fix: fix))
        }
        message = accuracy == .fullAccuracy ? "Location updates active" : "Reduced location accuracy"
    }
    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) { message = error.localizedDescription }
    func locationManagerDidPauseLocationUpdates(_ manager: CLLocationManager) {
        message = "Location paused by iOS"
        buffer?.offer(.init(op: "tick", now: clock.now))
    }
    func locationManagerDidResumeLocationUpdates(_ manager: CLLocationManager) { message = "Location resumed" }
}
