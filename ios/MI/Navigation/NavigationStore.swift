import SwiftUI
import Combine

@MainActor
final class NavigationStore: ObservableObject {
    @Published var snapshot = NavigationSnapshot.stopped
    @Published var running = false
    @Published var busy = false
    @Published var message = "Start while stationary to calibrate the phone."
    @Published var dropped = 0
    @Published var destination: GeoPoint?
    @Published var headingUp = false
    @Published var follow = true
    @Published var sensorRate = 50.0
    @Published var backgroundEnabled = false
    @Published var sensorAvailability = ""
    let location = LocationAcquisition()
    private let motion = MotionAcquisition()
    private let engine = EngineWorker()
    private var clock = SessionClock()
    private var buffer: MeasurementBuffer?
    private var consumer: Task<Void, Never>?
    private var ticker: Task<Void, Never>?
    private var generation = UUID()
    private var pendingStart = false
    private var isBackground = false
    private var lastDelivery = Date.distantPast
    var livePosition: PositionState? { running ? snapshot.position : nil }
    init() {
        headingUp = UserDefaults.standard.bool(forKey: "headingUp")
        backgroundEnabled = UserDefaults.standard.bool(forKey: "backgroundLocation")
        let requestedRate = UserDefaults.standard.double(forKey: "sensorRate")
        if requestedRate >= 20 { sensorRate = min(100, requestedRate) }
        motion.onError = { [weak self] message in
            Task { @MainActor in self?.message = "Motion sensor: " + message }
        }
        sensorAvailability = motion.availability
        location.onAuthorization = { [weak self] in
            guard let self else { return }
            if self.pendingStart && self.location.authorized { Task { await self.start() } }
            if self.running && !self.location.authorized { self.message = "Location permission unavailable; inertial quality will degrade." }
        }
    }
    func start() async {
        guard !running && !busy else { return }
        guard location.authorized else { pendingStart = true; location.requestPermission(); return }
        pendingStart = false; busy = true; message = "Loading local engine and map…"
        generation = UUID(); let token = generation
        do {
            try await engine.start()
            guard token == generation else { await engine.stop(now: clock.now); busy = false; return }
            clock = SessionClock()
            let b = MeasurementBuffer(); buffer = b
            running = true; busy = false
            consumer = Task { [weak self] in
                for await request in b.stream {
                    guard let self, !Task.isCancelled, token == self.generation else { break }
                    do {
                        if let result = try await self.engine.process(request), token == self.generation {
                            self.accept(result); self.dropped = b.dropped
                        }
                    } catch {
                        self.message = "Engine error: \(error.localizedDescription)"
                        await self.stop(); break
                    }
                }
            }
            if !isBackground || backgroundEnabled { location.start(buffer: b, clock: clock, background: backgroundEnabled) }
            if !isBackground { motion.start(buffer: b, clock: clock, rate: sensorRate); startTicker() }
            message = "Waiting for a trustworthy position and startup calibration."
            b.offer(.init(op: isBackground ? "background" : "tick", now: clock.now))
        } catch { busy = false; message = error.localizedDescription; snapshot = .stopped }
    }
    private func accept(_ value: NavigationSnapshot) {
        snapshot = value; lastDelivery = Date()
        if let m = value.message, !m.isEmpty { message = m }
        else if value.background == true { message = "Background location only. IMU is paused; no continuous dead reckoning is assumed." }
        else { message = value.calibration?.valid == true ? "Local navigation engine active" : "Keep phone stationary for calibration" }
    }
    func stop() async {
        pendingStart = false; generation = UUID(); running = false; busy = true
        ticker?.cancel(); ticker = nil; motion.stop(); location.stop()
        buffer?.finish(); buffer = nil; consumer?.cancel(); consumer = nil
        await engine.stop(now: clock.now)
        snapshot = .stopped; destination = nil; busy = false; message = "Navigation stopped"
    }
    func command(_ name: String, coordinate: GeoPoint? = nil) async {
        guard running && !busy else { return }
        busy = true; let token = generation
        defer { busy = false }
        do {
            let request = EngineRequest(op: name, now: clock.now, latitude: coordinate?.latitude, longitude: coordinate?.longitude)
            if let result = try await engine.process(request), token == generation { accept(result) }
        } catch { message = error.localizedDescription }
    }
    func replayPage(_ op: String, tripID: String? = nil, afterUs: Int64? = nil,
                    limit: Int? = nil) async throws -> String? {
        let wasRunning = running
        if !wasRunning { try await engine.start() }
        defer { if !wasRunning { Task { await engine.stop(now: clock.now) } } }
        return try await engine.raw(.init(op: op, now: clock.now, tripID: tripID,
            limit: limit ?? (op == "history" ? 30 : 1000), afterUs: afterUs))
    }
    func preview(_ point: GeoPoint) async {
        guard point.valid else { message = "Invalid destination"; return }
        destination = point
        await command("preview", coordinate: point)
    }
    func sceneChanged(_ phase: ScenePhase) {
        guard phase != .inactive else { return }
        isBackground = phase == .background
        guard running, let b = buffer else { return }
        if isBackground {
            motion.stop(); ticker?.cancel(); ticker = nil
            if !backgroundEnabled { location.stop() }
            b.offer(.init(op: "background", now: clock.now))
            message = "IMU paused in background. Location updates depend on iOS permission and scheduling."
        } else {
            b.offer(.init(op: "foreground", now: clock.now))
            location.start(buffer: b, clock: clock, background: backgroundEnabled)
            motion.start(buffer: b, clock: clock, rate: sensorRate); startTicker()
        }
    }
    private func startTicker() {
        ticker?.cancel()
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                guard !Task.isCancelled, let self, self.running else { return }
                self.buffer?.offer(.init(op: "tick", now: self.clock.now))
                if Date().timeIntervalSince(self.lastDelivery) > 3 {
                    if let lastPosition = self.snapshot.position {
                        if lastPosition.qualityState != "STALE" {
                            self.snapshot.position?.qualityState = "STALE"
                            self.snapshot.matched = nil
                        }
                        self.message = "Sensor/location updates paused. Showing the last measured position; dead reckoning is suspended."
                    } else {
                        self.snapshot.matched = nil
                        self.message = "Waiting for a measured position; position unavailable."
                    }
                }
            }
        }
    }
}
