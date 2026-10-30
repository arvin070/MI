import SwiftUI
import CoreLocation
import UIKit

struct SettingsView: View {
    @ObservedObject var store: NavigationStore
    @ObservedObject var location: LocationAcquisition
    @AppStorage("headingUp") private var preferredHeading = false
    @AppStorage("backgroundLocation") private var backgroundLocation = false
    @State private var deleteConfirmation = false
    @State private var storageMessage = ""
    var body: some View {
        NavigationStack {
            Form {
                Section("Offline maps") {
                    Label("UK IoVnBD corridor",systemImage:"map.fill")
                    Text("Bundled road graph and local display chunks. No automatic downloads. Coverage is limited to this region.").font(.caption)
                    LabeledContent("Current coverage",value:store.snapshot.coverage == true ? "Within region" : "Unknown / outside region")
                    Text("Bundled maps are read-only. Additional region installation requires a matching local graph and renderer package.").font(.caption).foregroundStyle(.secondary)
                }
                Section("Navigation preferences") {
                    Toggle("Heading-up map",isOn:$preferredHeading).onChange(of:preferredHeading) { _,value in store.headingUp = value }
                    Picker("Requested sensor rate",selection:$store.sensorRate) {
                        Text("25 Hz").tag(25.0);Text("50 Hz").tag(50.0);Text("100 Hz").tag(100.0)
                    }.disabled(store.running).onChange(of:store.sensorRate) { _,value in UserDefaults.standard.set(value,forKey:"sensorRate") }
                    Text("Core Motion may deliver a lower rate. The engine consumes measured pairs at nominal 10 Hz; gaps remain gaps.").font(.caption)
                }
                Section("Permissions and background") {
                    Text(location.message)
                    LabeledContent("Precision",value:location.accuracy == .fullAccuracy ? "Full" : "Reduced")
                    Button("Request location access") { location.requestPermission() }
                    Toggle("Allow background location",isOn:$backgroundLocation)
                        .onChange(of:backgroundLocation) { _,enabled in
                            store.backgroundEnabled = enabled
                            if enabled { location.requestBackgroundPermission() }
                            else { location.setBackgroundEnabled(false) }
                        }
                    Text(location.authorization == .authorizedAlways
                         ? "IMU acquisition stops in the background. iOS may pause location or suspend the app; uninterrupted dead reckoning is not promised."
                         : "Background navigation requires Always location permission. IMU acquisition stops in the background; iOS may pause location or suspend the app.")
                        .font(.caption)
                    Button("Open system settings") {
                        if let url = URL(string:UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                }
                Section("Sensors") {
                    Text(store.sensorAvailability).font(.caption)
                    LabeledContent("Dropped inputs",value:String(store.dropped))
                    LabeledContent("Calibration",value:store.snapshot.calibration?.valid == true ? "Acquired" : "Unavailable")
                    Text("Raw magnetometer and barometer readings are preserved as metadata. They are not substituted for calibrated heading or position.").font(.caption)
                }
                Section("Privacy") {
                    Text("All navigation processing and trip storage stay on this device. No account, analytics, cloud inference or online routing.")
                    Text("Trip files are excluded from backup and protected after the first device unlock.").font(.caption)
                    Button("Delete local trip history",role:.destructive) { deleteConfirmation = true }.disabled(store.running || store.busy)
                    if !storageMessage.isEmpty { Text(storageMessage).font(.caption) }
                }
            }.scrollContentBackground(.hidden).background(MITheme.background).navigationTitle("Settings")
                .confirmationDialog("Delete local trip history?",isPresented:$deleteConfirmation) {
                    Button("Delete",role:.destructive) { deleteHistory() }
                } message: { Text("This removes recorded trips from this iPhone. Bundled replay and maps remain available.") }
                .onAppear { store.headingUp = preferredHeading; store.backgroundEnabled = backgroundLocation }
        }
    }
    private func deleteHistory() {
        guard !store.running && !store.busy else { return }
        do {
            let root = try FileManager.default.url(for:.applicationSupportDirectory,in:.userDomainMask,appropriateFor:nil,create:false).appendingPathComponent("MI")
            for suffix in ["","-wal","-shm",".writer.lock"] {
                let file = root.appendingPathComponent("live-trips.sqlite"+suffix)
                if FileManager.default.fileExists(atPath:file.path) { try FileManager.default.removeItem(at:file) }
            }
            storageMessage = "Local trip history removed."
        } catch { storageMessage = error.localizedDescription }
    }
}
