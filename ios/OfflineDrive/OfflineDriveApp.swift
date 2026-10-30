import SwiftUI

@main
struct OfflineDriveApp: App {
    var body: some Scene {
        WindowGroup {
            ConsoleView()
                .ignoresSafeArea()          // the web layout owns its own insets
                .preferredColorScheme(.dark)
                .statusBarHidden(false)
                .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
                .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        }
    }
}
