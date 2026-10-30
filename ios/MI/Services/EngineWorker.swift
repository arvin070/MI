import Foundation

/// Owns blocking C/Python/ORT calls on one queue. Stream consumption awaits each
/// request, so this queue never becomes an unbounded sensor backlog.
final class EngineWorker: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.offlinedrive.engine", qos: .userInitiated)
    private var bridge: MIEngineBridge?
    private let encoder: JSONEncoder = {
        let x = JSONEncoder(); x.keyEncodingStrategy = .convertToSnakeCase; return x
    }()
    private let decoder: JSONDecoder = {
        let x = JSONDecoder(); x.keyDecodingStrategy = .convertFromSnakeCase; return x
    }()
    func start() async throws {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    guard self.bridge == nil else { c.resume(); return }
                    let resources = Bundle.main.resourceURL!.appendingPathComponent("Navigation")
                    let fm = FileManager.default
                    var storage = try fm.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                             appropriateFor: nil, create: true).appendingPathComponent("MI", isDirectory: true)
                    try fm.createDirectory(at: storage, withIntermediateDirectories: true,
                                           attributes: [.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication])
                    var values = URLResourceValues(); values.isExcludedFromBackup = true
                    try storage.setResourceValues(values)
                    let bridge = MIEngineBridge()
                    try bridge.open(resources.path, storage: storage.path)
                    self.bridge = bridge
                    c.resume()
                } catch { c.resume(throwing: error) }
            }
        }
    }
    func process(_ request: EngineRequest) async throws -> NavigationSnapshot? {
        let response = try await raw(request)
        guard let response, !response.isEmpty else { return nil }
        return try decoder.decode(NavigationSnapshot.self, from: Data(response.utf8))
    }
    func raw(_ request: EngineRequest) async throws -> String? {
        try await withCheckedThrowingContinuation { c in
            queue.async {
                do {
                    guard let bridge = self.bridge else { throw CocoaError(.fileNoSuchFile) }
                    let data = try self.encoder.encode(request)
                    let response = try bridge.execute(String(decoding: data, as: UTF8.self))
                    c.resume(returning: response.isEmpty ? nil : response)
                } catch { c.resume(throwing: error) }
            }
        }
    }
    func stop(now: Double) async {
        _ = try? await process(.init(op: "close", now: now))
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            queue.async { self.bridge = nil; c.resume() }
        }
    }
}
