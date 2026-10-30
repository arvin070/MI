import SwiftUI

struct ExploreView: View {
    @ObservedObject var store: NavigationStore
    @State private var query = ""
    @State private var results: [Place] = []
    @State private var searchError: String?
    private let search = PlaceSearch()
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:14) {
                    HStack {
                        Text("Your roads. Offline.").font(.title2.bold())
                        Spacer()
                        StatusPill(title: store.snapshot.coverage == true ? "In map region" : "Offline atlas",good:true)
                    }
                    HStack {
                        Image(systemName:"magnifyingglass")
                        TextField("Local road name or latitude, longitude",text:$query)
                            .textInputAutocapitalization(.never).autocorrectionDisabled()
                    }.padding(14).background(MITheme.surface,in:RoundedRectangle(cornerRadius:14))
                    if let searchError { Text(searchError).font(.caption).foregroundStyle(.orange) }
                    ForEach(results) { place in
                        Button { Task { await store.preview(place.coordinate) }; query = ""; results = [] } label: {
                            HStack { Image(systemName:"mappin.circle.fill");Text(place.name);Spacer();Image(systemName:"arrow.up.right") }
                                .padding(10)
                        }.disabled(!store.running || store.busy)
                    }
                    OfflineMapView(position:store.livePosition,matched:store.snapshot.matched,
                        route:store.snapshot.route,destination:store.destination,follow:$store.follow,headingUp:$store.headingUp,
                        active:store.running).frame(height:400).clipShape(RoundedRectangle(cornerRadius:20))
                    MapControls(store:store)
                    HStack {
                        StatusPill(title:store.snapshot.position?.qualityState ?? "NO POSITION",good:store.livePosition?.coordinate != nil)
                        Spacer()
                        Text("± \(MITheme.distance(store.livePosition?.uncertainty)) · 95%").font(.caption.monospacedDigit())
                    }
                    Text(store.message).font(.callout).foregroundStyle(.secondary)
                    if let reasons = store.snapshot.status?.health.reasons {
                        ForEach(reasons.keys.sorted(),id:\.self) { key in Text("\(key): \(reasons[key] ?? "")").font(.caption).foregroundStyle(.orange) }
                    }
                    Button {
                        Task { if store.running { await store.stop() } else { await store.start() } }
                    } label: {
                        Label(store.running ? "Stop live session" : "Start live session",systemImage:store.running ? "stop.fill" : "location.fill")
                            .frame(maxWidth:.infinity).padding(8)
                    }.buttonStyle(.borderedProminent).disabled(store.busy)
                    Text("Search uses bundled road names. Coordinates are also accepted. No online geocoder is used.")
                        .font(.caption).foregroundStyle(.secondary)
                }.padding()
            }.background(MITheme.background).navigationTitle("Explore")
                .sheet(isPresented: Binding(get:{store.snapshot.preview != nil},set:{if !$0 {Task {await store.command("cancel_preview")}}})) {
                    RoutePreviewView(store:store)
                }
        }
        .task(id:query) {
            do {
                try await Task.sleep(for:.milliseconds(250)); try Task.checkCancellation()
                let found = try await search.search(query); try Task.checkCancellation()
                results = found; searchError = nil
            } catch is CancellationError { }
            catch { searchError = error.localizedDescription }
        }
    }
}
