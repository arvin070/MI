import SwiftUI

struct ReplayView: View {
    @ObservedObject var navigation: NavigationStore
    @StateObject private var replay: ReplayStore
    @State private var follow = true
    @State private var heading = false
    init(navigation: NavigationStore) {
        self.navigation = navigation
        _replay = StateObject(wrappedValue: ReplayStore(navigation: navigation))
    }
    var body: some View {
        NavigationStack {
            VStack(spacing:12) {
                StatusPill(title:"REPLAY · \(replay.source)")
                Menu {
                    Button("Bundled fixture") { Task { try? await replay.loadBundled() } }
                    if !replay.trips.isEmpty { Divider() }
                    ForEach(replay.trips) { trip in
                        Button("\(Date(timeIntervalSince1970: Double(trip.startedAtUs)/1e6).formatted(date:.abbreviated,time:.shortened)) · \(trip.sampleCount) samples") {
                            Task { await replay.select(trip) }
                        }
                    }
                } label: {
                    Label("Choose a recorded drive",systemImage:"chevron.down.circle").font(.subheadline)
                }
                Text(replay.selectedTrip == nil ? "Bundled fixture · separate from live navigation" : "Recorded on this iPhone · playback does not feed the live engine")
                    .font(.caption).foregroundStyle(.secondary)
                OfflineMapView(position:replay.current,matched:nil,route:nil,destination:nil,
                    follow:$follow,headingUp:$heading,active:replay.playing).clipShape(RoundedRectangle(cornerRadius:18))
                Text(replay.current?.speed.map {String(format:"%.1f km/h",$0*3.6)} ?? "—").font(.largeTitle.monospacedDigit())
                if replay.samples.count>1 {
                    Slider(value:Binding(get:{Double(replay.index)},set:{replay.pause();replay.index=Int($0)}),in:0...Double(replay.samples.count-1),step:1)
                }
                HStack {
                    Button(replay.playing ? "Pause" : "Play") { if replay.playing {replay.pause()} else {replay.play()} }.buttonStyle(.borderedProminent)
                    Picker("Speed",selection:$replay.rate) { Text("1×").tag(1.0);Text("2×").tag(2.0);Text("4×").tag(4.0) }.pickerStyle(.segmented)
                }
                if let error = replay.error { Text(error).foregroundStyle(.orange).font(.caption) }
            }.padding().background(MITheme.background).navigationTitle("Replay")
        }.task { await replay.load() }.onDisappear { replay.pause() }
    }
}
