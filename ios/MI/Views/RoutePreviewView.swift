import SwiftUI

struct RoutePreviewView: View {
    @ObservedObject var store: NavigationStore
    @State private var follow = false
    @State private var heading = false
    var body: some View {
        NavigationStack {
            VStack(spacing:16) {
                if let route = store.snapshot.preview {
                    OfflineMapView(position:store.livePosition,matched:nil,route:route,destination:store.destination,
                        follow:$follow,headingUp:$heading,active:false,fitRoute:true)
                    HStack {
                        Label(MITheme.distance(route.distanceM),systemImage:"point.bottomleft.forward.to.point.topright.scurvepath")
                        Spacer();Label(MITheme.duration(route.durationS),systemImage:"clock")
                    }.font(.title2.bold()).padding(.horizontal)
                    Text("\(route.regionId) · ETA uses local road speeds, without traffic.").font(.caption).foregroundStyle(.secondary)
                    HStack {
                        Button("Cancel") { Task { await store.command("cancel_preview") } }.buttonStyle(.bordered)
                        Button("Start navigation") { Task { await store.command("start_route") } }.buttonStyle(.borderedProminent)
                    }.disabled(store.busy).padding(.bottom)
                } else { Text("No route preview") }
            }.background(MITheme.background).navigationTitle("Route preview").navigationBarTitleDisplayMode(.inline)
        }
    }
}
