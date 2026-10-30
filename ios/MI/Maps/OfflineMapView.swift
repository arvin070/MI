import SwiftUI

struct OfflineMapView: View {
    var position: PositionState?
    var matched: GeoPoint?
    var route: RouteState?
    var destination: GeoPoint?
    @Binding var follow: Bool
    @Binding var headingUp: Bool
    var active = true
    var fitRoute = false
    @State private var center = GeoPoint(latitude: 52.65, longitude: -1.51) // packaged region viewport, not a vehicle position
    @State private var span = 1600.0
    @GestureState private var drag: CGSize = .zero
    @GestureState private var magnification: CGFloat = 1.0
    @State private var roads: [RoadSegment] = []
    @State private var mapError: String?
    @State private var from: GeoPoint?
    @State private var target: GeoPoint?
    @State private var received = Date()
    @State private var previousHeading: Double?
    @State private var targetHeading: Double?
    private static let region = OfflineRegionResources.bundled
    private static let archive = OfflineRoadArchive(region: OfflineRegionResources.bundled)
    private var cellDegrees: Double { Self.region.cellDegrees }
    private var live: GeoPoint? { position?.coordinate == nil ? nil : matched ?? position?.coordinate }
    private var tileKey: String {
        let p = follow ? live ?? center : center
        return "\(Int(floor(p.latitude/cellDegrees)))_\(Int(floor(p.longitude/cellDegrees)))"
    }
    private func delta(_ a: Double, _ b: Double) -> Double {
        var d = (b-a).truncatingRemainder(dividingBy: 360)
        if d > 180 { d -= 360 }; if d < -180 { d += 360 }; return d
    }
    private func interpolated(_ date: Date) -> GeoPoint? {
        guard live != nil, let target else { return nil }
        if !active { return live }
        guard let from else { return target }
        let fraction = min(1, max(0, date.timeIntervalSince(received)/0.2))
        return .init(latitude: from.latitude+(target.latitude-from.latitude)*fraction,
                     longitude: from.longitude+delta(from.longitude,target.longitude)*fraction)
    }
    private func course(_ date: Date) -> Double? {
        if !active { return position?.heading }
        guard let h = targetHeading else { return nil }
        guard let old = previousHeading else { return h }
        return old+delta(old,h)*min(1,max(0,date.timeIntervalSince(received)/0.2))
    }
    var body: some View {
        GeometryReader { geo in
            TimelineView(.animation(minimumInterval: 1/30, paused: !active)) { timeline in
                let marker = interpolated(timeline.date)
                let camera = follow ? marker ?? center : center
                let course = course(timeline.date)
                let rotation = headingUp ? (course ?? 0)*Double.pi/180 : 0
                let scale = Double(min(geo.size.width, geo.size.height))/(span/Double(magnification))
                let latitudeCos = cos(camera.latitude*Double.pi/180)
                let cr = cos(rotation), sr = sin(rotation)
                Canvas(rendersAsynchronously:true) { context, size in
                    func project(_ p: GeoPoint) -> CGPoint {
                        let x = delta(camera.longitude,p.longitude)*Double.pi/180*6371008.8*latitudeCos
                        let y = -(p.latitude-camera.latitude)*Double.pi/180*6371008.8
                        return .init(x: size.width/2+CGFloat((x*cr+y*sr)*scale)+drag.width,
                                     y: size.height/2+CGFloat((-x*sr+y*cr)*scale)+drag.height)
                    }
                    context.fill(Path(CGRect(origin: .zero,size: size)), with: .color(MITheme.background))
                    var roadPath = Path()
                    for road in roads { roadPath.move(to: project(road.a)); roadPath.addLine(to: project(road.b)) }
                    context.stroke(roadPath, with: .color(Color(red: 0.17,green: 0.29,blue: 0.34)), lineWidth: 2)
                    if let route {
                        var path = Path()
                        for (index, c) in route.polyline.enumerated() where c.count == 2 {
                            let p = project(.init(latitude: c[0],longitude: c[1]))
                            if index == 0 { path.move(to: p) } else { path.addLine(to: p) }
                        }
                        context.stroke(path, with: .color(MITheme.accent), style: StrokeStyle(lineWidth: 5,lineCap: .round,lineJoin: .round))
                    }
                    if let raw = position?.coordinate {
                        let p = project(raw), r = CGFloat(min(2000, position?.uncertainty ?? 0)*scale)
                        context.fill(Path(ellipseIn: CGRect(x:p.x-r,y:p.y-r,width:r*2,height:r*2)), with:.color(MITheme.accent.opacity(0.09)))
                        context.stroke(Path(ellipseIn:CGRect(x:p.x-5,y:p.y-5,width:10,height:10)),with:.color(.white.opacity(0.7)),lineWidth:1)
                    }
                    if let dest = destination {
                        let p = project(dest)
                        context.fill(Path(ellipseIn:CGRect(x:p.x-7,y:p.y-7,width:14,height:14)),with:.color(.orange))
                    }
                    if let marker {
                        let p = project(marker)
                        var pen = context; pen.translateBy(x:p.x,y:p.y)
                        var path = Path()
                        if let course {
                            pen.rotate(by:.radians(course*Double.pi/180-rotation))
                            path.move(to:CGPoint(x:0,y:-15));path.addLines([CGPoint(x:10,y:11),CGPoint(x:0,y:6),CGPoint(x:-10,y:11)]);path.closeSubpath()
                        } else { path.addEllipse(in:CGRect(x:-6,y:-6,width:12,height:12)) }
                        pen.fill(path,with:.color(.white));pen.stroke(path,with:.color(MITheme.background),lineWidth:2)
                    }
                }
                .gesture(DragGesture().updating($drag) { value,state,_ in state = value.translation }
                    .onEnded { value in
                        let pixelsPerMeter = Double(min(geo.size.width,geo.size.height))/span
                        let x = -Double(value.translation.width)/pixelsPerMeter, y = -Double(value.translation.height)/pixelsPerMeter
                        let east = x*cos(rotation)-y*sin(rotation), south = x*sin(rotation)+y*cos(rotation)
                        center = .init(latitude:min(85,max(-85,camera.latitude-south/6371008.8*180/Double.pi)),
                            longitude:camera.longitude+east/(6371008.8*latitudeCos)*180/Double.pi)
                        follow = false
                    })
                .simultaneousGesture(MagnificationGesture().updating($magnification) { value,state,_ in state = value }
                    .onEnded { span = min(8000,max(150,span/Double($0))) })
                .overlay(alignment:.bottomLeading) {
                    Text(mapError ?? (roads.isEmpty ? "No local roads in this viewport" : "Offline roads · \(Int(span)) m view"))
                        .font(.caption2).padding(8).background(.ultraThinMaterial,in:Capsule()).padding(10)
                }
            }
        }
        .task(id: tileKey) {
            do { roads = try await Self.archive.roads(near: follow ? live ?? center : center,span:span); mapError = nil }
            catch is CancellationError { }
            catch { mapError = error.localizedDescription; roads = [] }
        }
        .onChange(of: position?.timestamp) { _,_ in
            from = interpolated(Date()); target = live
            previousHeading = course(Date()); targetHeading = position?.heading; received = Date()
            if follow, let p = live { center = p }
        }
        .onChange(of: live) { _,value in
            if value == nil { from = nil; target = nil; targetHeading = nil }
        }
        .onChange(of: route?.regionId) { _,_ in if let first = route?.polyline.first, first.count==2, live == nil { center = .init(latitude:first[0],longitude:first[1]) } }
        .onAppear {
            target = live; targetHeading = position?.heading
            if fitRoute, let points = route?.polyline, !points.isEmpty {
                let lat = points.filter{$0.count == 2}.map{$0[0]}, lon = points.filter{$0.count == 2}.map{$0[1]}
                if let south = lat.min(), let north = lat.max(), let west = lon.min(), let east = lon.max() {
                    center = .init(latitude:(south+north)/2,longitude:(west+east)/2)
                    span = max(500, max((north-south)*111320,(east-west)*111320*cos(center.latitude * .pi/180))*1.4)
                }
            } else if let live { center = live }
        }
        .accessibilityLabel("Offline map. Filled marker is display position; hollow marker is the raw estimate.")
    }
}
