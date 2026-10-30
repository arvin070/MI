import Foundation
import Combine

struct ReplaySample: Codable, Sendable {
    var tUs: Double
    var lat: Double?
    var lon: Double?
    var speedMps: Double?
    var headingDeg: Double?
    var radius95M: Double?
    var fusionState: String
    var position: PositionState {
        .init(timestamp: tUs/1e6, latitude: lat, longitude: lon, speed: speedMps,
              heading: headingDeg, uncertainty: radius95M, qualityState: fusionState)
    }
}
struct LocalTrip: Decodable, Identifiable, Sendable {
    var tripId: String
    var state: String
    var startedAtUs: Int64
    var sampleCount: Int
    var distanceM: Double
    var id: String { tripId }
}
@MainActor
final class ReplayStore: ObservableObject {
    @Published var samples: [ReplaySample] = []
    @Published var trips: [LocalTrip] = []
    @Published var index = 0
    @Published var playing = false
    @Published var error: String?
    @Published var rate = 1.0
    @Published var selectedTrip: String?
    @Published var source = "Bundled drive"
    private let navigation: NavigationStore
    private var task: Task<Void, Never>?
    private var operation = UUID()
    var current: PositionState? { samples.indices.contains(index) ? samples[index].position : nil }
    init(navigation: NavigationStore) { self.navigation = navigation }

    func load() async {
        operation = UUID(); let token = operation
        do {
            if let raw = try await navigation.replayPage("history"), let data = raw.data(using: .utf8) {
                guard token == operation else { return }
                struct Page: Decodable { var items: [LocalTrip] }
                let decoder = JSONDecoder(); decoder.keyDecodingStrategy = .convertFromSnakeCase
                trips = (try? decoder.decode(Page.self, from: data).items) ?? []
            }
            if token == operation, samples.isEmpty { try await loadBundled() }
        } catch { if token == operation { self.error = error.localizedDescription } }
    }
    func select(_ trip: LocalTrip) async {
        operation = UUID(); let token = operation
        pause(); error = nil; index = 0; samples = []; selectedTrip = trip.tripId
        source = "Local trip · \(trip.state)"
        do {
            var cursor: Int64? = nil
            var readTotal = 0
            // Bound memory to 20,000 entries; each read stays within the
            // recorder's 1,000-sample page contract.
            while readTotal < 20_000 {
                let requestLimit = min(1000, 20_000 - readTotal)
                guard let raw = try await navigation.replayPage("trip_samples", tripID: trip.tripId,
                      afterUs: cursor, limit: requestLimit), token == operation,
                      let data = raw.data(using: .utf8) else { break }
                struct Page: Decodable { var samples: [ReplaySample]; var nextCursor: Int64?; var readCount: Int }
                let decoder = JSONDecoder(); decoder.keyDecodingStrategy = .convertFromSnakeCase
                guard let page = try? decoder.decode(Page.self, from: data), page.readCount > 0 else { break }
                readTotal += page.readCount
                samples.append(contentsOf: page.samples.prefix(20_000 - samples.count))
                guard let next = page.nextCursor, next != cursor else { break }
                cursor = next
                if page.readCount < requestLimit { break }
            }
            if samples.isEmpty { error = "This trip has no readable fused position samples." }
        } catch { if token == operation { self.error = error.localizedDescription } }
    }
    func loadBundled() async throws {
        operation = UUID(); let token = operation
        pause(); selectedTrip = nil; source = "Bundled fixture"; index = 0
        let loaded = try await Task.detached {
            struct Recording: Decodable { var samples: [ReplaySample] }
            let decoder = JSONDecoder(); decoder.keyDecodingStrategy = .convertFromSnakeCase
            let url = Bundle.main.resourceURL!.appendingPathComponent("Navigation/replay/live.json")
            return try decoder.decode(Recording.self, from: Data(contentsOf: url)).samples
        }.value
        guard token == operation else { return }
        samples = loaded
    }
    func play() {
        pause(); guard samples.count > 1 else { return }
        if index == samples.count-1 { index = 0 }
        playing = true
        task = Task { [weak self] in
            while let self, !Task.isCancelled, self.index+1 < self.samples.count {
                let delay = max(0.01, (self.samples[self.index+1].tUs-self.samples[self.index].tUs)/1e6/self.rate)
                try? await Task.sleep(for: .seconds(delay))
                guard !Task.isCancelled else { return }
                self.index += 1
            }
            self?.playing = false
        }
    }
    func pause() { task?.cancel(); task = nil; playing = false }
}
