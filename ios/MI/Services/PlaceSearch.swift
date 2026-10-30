import Foundation

actor PlaceSearch {
    private var places: [Place]?
    func search(_ text: String) throws -> [Place] {
        if places == nil {
            let url = Bundle.main.resourceURL!.appendingPathComponent("Navigation/places.json")
            places = try JSONDecoder().decode([Place].self, from: Data(contentsOf: url))
        }
        let words = text.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        if words.count == 2 {
            let p = GeoPoint(latitude: words[0], longitude: words[1])
            if p.valid { return [.init(name: "Coordinate destination", latitude: p.latitude, longitude: p.longitude)] }
        }
        guard text.count >= 2 else { return [] }
        return Array((places ?? []).lazy.filter { $0.name.localizedCaseInsensitiveContains(text) }.prefix(30))
    }
}
