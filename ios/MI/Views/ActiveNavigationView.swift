import SwiftUI

struct ActiveNavigationView: View {
    @ObservedObject var store: NavigationStore
    var body: some View {
        NavigationStack {
            VStack(spacing:12) {
                if let nav = store.snapshot.navigation {
                    HStack(spacing:16) {
                        Image(systemName: turnIcon(nav.nextManeuver?.kind)).font(.system(size:36,weight:.bold))
                        VStack(alignment:.leading) {
                            Text(MITheme.distance(nav.maneuverDistanceM)).font(.title.bold())
                            Text(nav.nextManeuver?.instruction ?? nav.message ?? nav.state).font(.headline)
                        }
                        Spacer()
                    }.padding().background(MITheme.surface,in:RoundedRectangle(cornerRadius:18))
                    StatusPill(title:nav.state,good:["ACTIVE","ARRIVED"].contains(nav.state))
                } else { Text("Select a destination in Explore.").foregroundStyle(.secondary) }
                OfflineMapView(position:store.livePosition,matched:store.snapshot.matched,route:store.snapshot.route,
                    destination:store.destination,follow:$store.follow,headingUp:$store.headingUp,active:store.running)
                    .clipShape(RoundedRectangle(cornerRadius:18))
                MapControls(store:store)
                HStack(alignment:.firstTextBaseline) {
                    VStack(alignment:.leading) {
                        Text(store.livePosition?.speed.map { String(format:"%.0f",$0*3.6) } ?? "—").font(.system(size:44,weight:.semibold,design:.rounded))
                        Text("km/h · fused estimate").font(.caption)
                    }
                    Spacer()
                    VStack(alignment:.trailing) {
                        Text(MITheme.distance(store.snapshot.navigation?.remainingM)).font(.title2.bold())
                        Text(MITheme.duration(store.snapshot.navigation?.remainingTimeS)+" remaining").font(.caption)
                    }
                }.monospacedDigit()
                Text(positionQuality).font(.caption).foregroundStyle(.secondary)
                Text(store.snapshot.matchReason ?? "Raw position · no accepted road match").font(.caption).foregroundStyle(.secondary)
                Button("End navigation",role:.destructive) { Task { await store.command("end_route") } }
                    .buttonStyle(.bordered).disabled(store.snapshot.route == nil || store.busy)
            }.padding().background(MITheme.background).navigationTitle("Navigate").navigationBarTitleDisplayMode(.inline)
        }
    }
    private func turnIcon(_ kind: String?) -> String {
        switch kind {
        case "left","slight_left":return "arrow.turn.up.left"
        case "right","slight_right":return "arrow.turn.up.right"
        case "uturn":return "arrow.uturn.down"
        case "arrive":return "flag.checkered"
        default:return "arrow.up"
        }
    }
    private var positionQuality: String {
        let quality = store.livePosition?.qualityState ?? "UNAVAILABLE"
        let gnss = store.snapshot.gnssAvailable == true ? "GNSS available" : "GNSS unavailable"
        let radius = store.livePosition?.uncertainty.map { String(format: "95%% radius · %.0f m", $0) } ?? "uncertainty unavailable"
        return "Position · \(quality) · \(gnss) · \(radius)"
    }
}
