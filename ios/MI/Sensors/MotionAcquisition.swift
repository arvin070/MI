import Foundation
import CoreMotion

final class MotionAcquisition: @unchecked Sendable {
    private let motion = CMMotionManager()
    private let altimeter = CMAltimeter()
    private let queue: OperationQueue = {
        let q = OperationQueue(); q.name = "MI.motion"; q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated; return q
    }()
    private var gyro: CMGyroData?
    private var magnetic: CMMagnetometerData?
    private var device: CMDeviceMotion?
    private var altitude: CMAltitudeData?
    private var lastEmission = -Double.infinity
    private var usedGyro = -Double.infinity
    private let lock = NSLock()
    private var generation = 0
    var onError: (@Sendable (String) -> Void)?
    var availability: String {
        "Accelerometer: \(motion.isAccelerometerAvailable) · gyro: \(motion.isGyroAvailable) · device motion: \(motion.isDeviceMotionAvailable) · magnetometer: \(motion.isMagnetometerAvailable) · barometer: \(CMAltimeter.isRelativeAltitudeAvailable())"
    }
    func start(buffer: MeasurementBuffer, clock: SessionClock, rate: Double = 50) {
        stop()
        lock.lock(); generation += 1; let session = generation; lock.unlock()
        let interval = 1 / min(100, max(20, rate))
        motion.accelerometerUpdateInterval = interval; motion.gyroUpdateInterval = interval
        motion.magnetometerUpdateInterval = 0.1; motion.deviceMotionUpdateInterval = 0.1
        let current: () -> Bool = { [weak self] in
            guard let self else { return false }
            self.lock.lock(); defer { self.lock.unlock() }; return self.generation == session
        }
        queue.addOperation { [weak self] in
            self?.gyro = nil; self?.magnetic = nil; self?.device = nil; self?.altitude = nil
            self?.lastEmission = -.infinity; self?.usedGyro = -.infinity
        }
        if motion.isGyroAvailable {
            motion.startGyroUpdates(to: queue) { [weak self] data, error in if current() { self?.gyro = data; if let error { self?.onError?(error.localizedDescription) } } }
        }
        if motion.isMagnetometerAvailable {
            motion.startMagnetometerUpdates(to: queue) { [weak self] data, error in if current() { self?.magnetic = data; if let error { self?.onError?(error.localizedDescription) } } }
        }
        if motion.isDeviceMotionAvailable {
            motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] data, _ in
                if current() { self?.device = data }
            }
        }
        if CMAltimeter.isRelativeAltitudeAvailable() {
            altimeter.startRelativeAltitudeUpdates(to: queue) { [weak self] data, error in if current() { self?.altitude = data; if let error { self?.onError?(error.localizedDescription) } } }
        }
        if motion.isAccelerometerAvailable {
            motion.startAccelerometerUpdates(to: queue) { [weak self] data, error in
                if let error, current() { self?.onError?(error.localizedDescription) }
                guard current(), let self, let a = data, let g = self.gyro,
                      a.timestamp-self.lastEmission >= 0.1,
                      g.timestamp > self.usedGyro,
                      a.timestamp >= g.timestamp, a.timestamp-g.timestamp <= max(0.025, interval*1.25) else { return }
                self.lastEmission = a.timestamp; self.usedGyro = g.timestamp
                let raw = [a.acceleration.x, a.acceleration.y, a.acceleration.z]
                // Core Motion's gravity-directed g reading is opposite Android's
                // specific-force reading at rest. Axes remain x right/y top/z out.
                // Rotation rate remains right-handed radians/s, with no rotation.
                var sample = SensorSample(timestamp: clock.utc(a.timestamp), acceleration: raw.map { -9.80665 * $0 },
                    gyroscope: [g.rotationRate.x, g.rotationRate.y, g.rotationRate.z],
                    accTimestamp: a.timestamp, gyroTimestamp: g.timestamp, rawAccelerationG: raw)
                if let m = self.magnetic, abs(a.timestamp-m.timestamp) <= 0.2 {
                    sample.magneticUt = [m.magneticField.x, m.magneticField.y, m.magneticField.z]
                    sample.magneticTimestamp = m.timestamp
                }
                if let d = self.device, abs(a.timestamp-d.timestamp) <= 0.2 {
                    sample.gravityG = [d.gravity.x, d.gravity.y, d.gravity.z]
                    sample.userAccelerationG = [d.userAcceleration.x, d.userAcceleration.y, d.userAcceleration.z]
                    let q = d.attitude.quaternion
                    sample.quaternion = [q.x, q.y, q.z, q.w]
                    // DeviceMotion's fused field accuracy does not describe the
                    // separately sampled raw magnetometer measurement.
                    sample.deviceMotionTimestamp = d.timestamp
                }
                if let h = self.altitude, abs(a.timestamp-h.timestamp) <= 2 {
                    sample.pressurePa = h.pressure.doubleValue * 1000
                    sample.relativeAltitudeM = h.relativeAltitude.doubleValue
                    sample.altitudeTimestamp = h.timestamp
                }
                buffer.offer(.init(op: "imu", now: clock.now, sample: sample))
            }
        }
    }
    func stop() {
        lock.lock(); generation += 1; lock.unlock()
        motion.stopAccelerometerUpdates(); motion.stopGyroUpdates(); motion.stopMagnetometerUpdates()
        motion.stopDeviceMotionUpdates(); altimeter.stopRelativeAltitudeUpdates()
        queue.cancelAllOperations()
    }
    deinit { stop() }
}
