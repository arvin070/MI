import SwiftUI

enum MITheme {
    static let background = Color(red: 0.039, green: 0.063, blue: 0.078)
    static let surface = Color(red: 0.07, green: 0.12, blue: 0.15)
    static let accent = Color(red: 0.24, green: 0.84, blue: 0.96)
    static func distance(_ value: Double?) -> String {
        guard let value else { return "—" }
        return value >= 1000 ? String(format: "%.1f km", value/1000) : "\(Int(value)) m"
    }
    static func duration(_ value: Double?) -> String {
        guard let value else { return "—" }; return "\(Int(value/60)) min"
    }
}
struct StatusPill: View {
    var title: String
    var good = false
    var body: some View {
        Label(title, systemImage: good ? "checkmark.circle.fill" : "exclamationmark.circle")
            .font(.caption.weight(.semibold)).foregroundStyle(good ? .green : .orange)
            .padding(.horizontal,10).padding(.vertical,6).background(MITheme.surface,in:Capsule())
    }
}
struct MapControls: View {
    @ObservedObject var store: NavigationStore
    var body: some View {
        HStack {
            Button { store.follow = true } label: { Label("Recenter",systemImage:"location.fill") }
            Spacer()
            Button { store.headingUp.toggle() } label: { Label(store.headingUp ? "Heading up" : "North up",systemImage:"location.north.line") }
        }.buttonStyle(.bordered).tint(MITheme.accent)
    }
}
