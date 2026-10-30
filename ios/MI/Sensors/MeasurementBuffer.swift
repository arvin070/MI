import Foundation

/// Single consumer and bounded producer storage; no Task created per sensor event.
final class MeasurementBuffer: @unchecked Sendable {
    let stream: AsyncStream<EngineRequest>
    private let continuation: AsyncStream<EngineRequest>.Continuation
    private let lock = NSLock()
    private var droppedCount = 0
    var dropped: Int { lock.lock(); defer { lock.unlock() }; return droppedCount }
    init(capacity: Int = 128) {
        let pair = AsyncStream<EngineRequest>.makeStream(bufferingPolicy: .bufferingNewest(capacity))
        stream = pair.stream; continuation = pair.continuation
    }
    func offer(_ request: EngineRequest) {
        if case .dropped = continuation.yield(request) {
            lock.lock(); droppedCount += 1; lock.unlock()
        }
    }
    func finish() { continuation.finish() }
}
