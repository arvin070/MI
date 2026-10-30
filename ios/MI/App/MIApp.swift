import SwiftUI

@main
struct MIApp: App {
    @StateObject private var store = NavigationStore()
    @Environment(\.scenePhase) private var phase
    @State private var selected = 0
    var body: some Scene {
        WindowGroup {
            TabView(selection:$selected) {
                ExploreView(store:store).tabItem { Label("Explore",systemImage:"map") }.tag(0)
                ActiveNavigationView(store:store).tabItem { Label("Navigate",systemImage:"location.north.fill") }.tag(1)
                ReplayView(navigation:store).tabItem { Label("Replay",systemImage:"play.circle") }.tag(2)
                SettingsView(store:store,location:store.location).tabItem { Label("Settings",systemImage:"slider.horizontal.3") }.tag(3)
            }.tint(MITheme.accent).preferredColorScheme(.dark)
                .onChange(of:phase) { _,value in store.sceneChanged(value) }
                .onChange(of:selected) { _,value in if value == 2 { Task { await store.stop() } } }
                .onChange(of:store.snapshot.route?.regionId) { _,region in if region != nil { selected = 1 } }
                .onChange(of:store.running) { _,running in UIApplication.shared.isIdleTimerDisabled = running && phase == .active }
                .onChange(of:phase) { _,value in UIApplication.shared.isIdleTimerDisabled = store.running && value == .active }
        }
    }
}
