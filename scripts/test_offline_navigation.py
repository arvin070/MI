"""Stage-13 deterministic graph fixtures and complete offline navigation tests."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fusion import PositionFusion, FusionOutput, FusionState
from maps.graph import RoadGraph, RouteNotFound
from maps.location import LocationFix, FixSource
from maps.region import Extent, RegionError, write_region
from maps.road_network import build_network
from navigation import RoutingRegion, OfflineNavigator, NavigationState
from navigation.matching import DirectedMatcher

T = 1700000000.


def coord(e, n):
    return (52+n/111320, -1+e/(111320*np.cos(np.radians(52))))


def fixture(ways=None):
    # Explicit test OSM way geometry: connections only at declared shared vertices.
    ways = ways or [
        (1, 'Main Street', [(0, 0), (100, 0), (200, 0)], {}),
        (2, 'North Road', [(200, 0), (200, 100)], {}),
        (3, 'Upper Street', [(0, 100), (100, 100), (200, 100)], {}),
        (4, 'Side Road', [(100, 0), (100, 100)], {}),
        (5, 'West Road', [(0, 0), (0, 100)], {})]
    elements = []
    for wid, name, pts, tags in ways:
        elements.append(dict(type='way', id=wid, tags=dict(highway='residential', name=name, maxspeed='36', **tags),
                             geometry=[dict(zip(('lat', 'lon'), coord(*p))) for p in pts]))
    net = build_network([{'elements': elements}], verbose=False)
    graph = RoadGraph.from_network(net)
    return RoutingRegion(net, graph, Extent(51.99, 52.01, -1.01, -.99), 'fixture')


def output(e, n, t, state=FusionState.FUSED, radius=8., speed=10., course=90.):
    f = LocationFix(*coord(e, n), T+t, speed_mps=speed, heading_deg=course,
                    accuracy_m=radius/2., source=FixSource.FUSED)
    return FusionOutput(T+t, state, f, np.eye(2)*8, radius, None, None, .1, ())


class NavigationTests(unittest.TestCase):
    def test_route_partial_edges_distance_eta(self):
        r = fixture(); p = r.route(coord(20, 0), coord(180, 0))
        self.assertAlmostEqual(p.distance_m, 160, delta=1.)
        self.assertAlmostEqual(p.duration_s, p.distance_m/10., places=4)
        self.assertEqual(p.legs[0].way_id, 1)
        np.testing.assert_allclose(p.geometry[0], coord(20, 0), atol=1e-7)
        np.testing.assert_allclose(p.geometry[-1], coord(180, 0), atol=1e-7)
        self.assertTrue(all(b>=a for a,b in zip(p.cumulative_m, p.cumulative_m[1:])))

    def test_oneway_no_route_not_straight_line(self):
        r = fixture([(1,'One way',[(0,0),(200,0)], {'oneway':'yes'})])
        self.assertGreater(r.route(coord(20,0),coord(180,0)).distance_m, 150)
        with self.assertRaises(RouteNotFound):
            r.route(coord(180,0),coord(20,0))
        with self.assertRaises(RouteNotFound):
            r.route(coord(0,0),coord(0,200))

    def test_disconnected_near_roads_are_not_bridged(self):
        r = fixture([(1,'First',[(0,0),(200,0)], {}),
                     (2,'Separate',[(0,20),(200,20)], {})])
        with self.assertRaises(RouteNotFound):
            r.route(coord(20,0),coord(180,20))
        m = DirectedMatcher(r)
        self.assertIsNotNone(m.match(output(20,0,0)).position)
        candidate = m.match(output(40,20,2,radius=2.))
        self.assertIsNone(candidate.position)

    def test_uturn_uses_connected_reverse_edge(self):
        r=fixture([(1,'Two way',[(0,0),(200,0)],{})])
        start=r.snap(coord(150,0))
        start=replace(start,edge_id=int(r.forward[start.segment_id]))
        plan=r.plan(start,r.snap(coord(20,0)))
        self.assertGreater(plan.distance_m,220.)
        self.assertIn('uturn',[m.kind for m in plan.maneuvers])

    def test_maneuvers_from_intersections(self):
        r = fixture(); p = r.route(coord(20,0),coord(100,80))
        turns = [m for m in p.maneuvers if m.kind not in ('depart','arrive')]
        self.assertEqual(len(turns),1)
        turn = turns[0]
        self.assertEqual(turn.kind,'left'); self.assertIn('Side Road',turn.instruction)
        self.assertIsNotNone(turn.node_id)
        self.assertEqual(r.graph.indices[turn.incoming_edge], r.sources[turn.outgoing_edge])
        self.assertGreaterEqual(len(p.intersections[0].alternatives),2)
        # A curve with no decision junction is not an invented turn instruction.
        curve = fixture([(1,'Curve',[(0,0),(100,0),(100,100)],{})])
        self.assertEqual([m.kind for m in curve.route(coord(10,0),coord(100,90)).maneuvers], ['depart','arrive'])

    def test_map_matching_keeps_original_position(self):
        r = fixture(); f = output(30,3,1); before = f.fix.to_dict()
        m = DirectedMatcher(r).match(f)
        self.assertIs(m.fused,f); self.assertEqual(f.fix.to_dict(),before)
        self.assertAlmostEqual(m.position.latitude,coord(30,0)[0],places=6)
        self.assertNotEqual(m.position.latitude,f.fix.latitude)

    def test_progress_guidance_arrival_and_transitions(self):
        nav = OfflineNavigator(fixture()); first = output(20,0,0,FusionState.GNSS)
        o = nav.start(coord(180,0),first)
        self.assertEqual(o.state,NavigationState.ACTIVE)
        revision = o.route_revision; route = o.route
        for e, t, state in [(50,3,FusionState.FUSED),(80,6,FusionState.DEAD_RECKONING),
                            (110,9,FusionState.FUSED),(140,12,FusionState.GNSS)]:
            o = nav.update(output(e,0,t,state))
            self.assertEqual(o.route_revision,revision); self.assertIs(o.route,route)
            self.assertEqual(o.state,NavigationState.ACTIVE)
        self.assertAlmostEqual(o.remaining_m,40,delta=1)
        self.assertAlmostEqual(o.travelled_m,120,delta=1)
        o = nav.update(output(178,0,16))
        self.assertEqual(o.state,NavigationState.ARRIVED)

    def test_meaningful_deviation_reroutes_offline(self):
        nav = OfflineNavigator(fixture()); nav.start(coord(180,0),output(20,0,0))
        for e,n,t,heading in [(80,0,6,90),(100,20,9,0),(100,50,12,0),
                              (100,70,14,0),(100,90,16,0)]:
            o = nav.update(output(e,n,t,course=heading))
        self.assertEqual(o.state,NavigationState.REROUTED)
        self.assertEqual(o.route_revision,2)
        self.assertGreater(o.travelled_m,100)
        self.assertGreater(o.route.distance_m,100)
        self.assertIsNotNone(o.next_maneuver)
        # Repeat causes neither a new reroute nor distance inflation.
        travelled = o.travelled_m
        o = nav.update(output(100,90,16,course=0))
        self.assertEqual(o.route_revision,2); self.assertEqual(o.travelled_m,travelled)

    def test_uncertainty_unavailable_stale_and_recovery_preserve_route(self):
        nav = OfflineNavigator(fixture()); o = nav.start(coord(180,0),output(20,0,0))
        route = o.route
        for f in [output(100,70,3,radius=100), output(100,70,4,FusionState.DEGRADED),
                  replace(output(100,70,5),fix=None,state=FusionState.UNAVAILABLE)]:
            o = nav.update(f); self.assertIs(o.route,route); self.assertIsNone(o.next_maneuver)
        o = nav.update(output(30,0,1),now=T+20)
        self.assertEqual(o.state,NavigationState.POSITION_UNAVAILABLE)
        o = nav.update(output(40,0,6))
        self.assertEqual(o.state,NavigationState.ACTIVE); self.assertEqual(o.route_revision,1)

    def test_no_false_arrival_from_projection(self):
        nav = OfflineNavigator(fixture()); nav.start(coord(180,0),output(20,0,0))
        o = nav.update(output(180,100,16))
        self.assertNotEqual(o.state,NavigationState.ARRIVED)
        self.assertGreater(o.remaining_m,100)
        # Destination 40 m off the road is not falsely declared reached at snap.
        r = fixture([(1,'Straight',[(0,0),(200,0)],{})])
        nav = OfflineNavigator(r); nav.start(coord(180,40),output(20,0,0))
        o = nav.update(output(180,0,16))
        self.assertEqual(o.state,NavigationState.ROUTE_END)

    def test_outside_no_route_and_corrupt_payload(self):
        nav = OfflineNavigator(fixture())
        self.assertEqual(nav.start((0.,0.),output(20,0,0)).state,NavigationState.NO_ROUTE)
        self.assertEqual(OfflineNavigator.load('/tmp/stage13-does-not-exist').start(coord(0,0),output(0,0,0)).state,
                         NavigationState.MAP_UNAVAILABLE)
        r=fixture()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); r.net.save(d/'roads.npz'); r.graph.save(d/'graph.npz')
            write_region(d/'region','fixture','1',r.extent,{'roads.npz':d/'roads.npz','graph.npz':d/'graph.npz'},routable=True)
            loaded=RoutingRegion.load(d/'region'); self.assertEqual(loaded.graph.n_edges,r.graph.n_edges)
            (d/'region'/'graph.npz').write_bytes(b'corrupt')
            self.assertIsNone(OfflineNavigator.load(d/'region').region)
            write_region(d/'roads_only','fixture','1',r.extent,{'roads.npz':d/'roads.npz'})
            self.assertGreater(RoutingRegion.load(d/'roads_only').graph.n_edges,0)

    def test_real_stage12_output_and_extension_fields(self):
        f=PositionFusion()
        raw=LocationFix(*coord(20,0),T,accuracy_m=2,speed_mps=5,heading_deg=90,source=FixSource.GNSS)
        fused=f.push_gnss(raw)
        nav=OfflineNavigator(fixture()); nav.start(coord(180,0),fused)
        raw2=replace(raw,timestamp=T+1,longitude=coord(25,0)[1])
        fused=f.push_gnss(raw2)
        prediction={'future_prediction':'opaque'}
        o=nav.update(fused,raw_gnss=raw2,prediction=prediction)
        self.assertIs(o.fused,fused); self.assertIs(o.raw_gnss,raw2); self.assertIs(o.prediction,prediction)
        self.assertEqual(o.state,NavigationState.ACTIVE)

    def test_astar_matches_dijkstra(self):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        r=fixture(); g=r.graph
        matrix=csr_matrix((g.weight,g.indices,g.indptr),shape=(g.n_nodes,g.n_nodes))
        for s in range(g.n_nodes):
            expected=dijkstra(matrix,directed=True,indices=s)
            for target in range(g.n_nodes):
                p=r.route((g.node_lat[s],g.node_lon[s]),(g.node_lat[target],g.node_lon[target]))
                self.assertAlmostEqual(p.distance_m,expected[target],delta=.03)
        with self.assertRaises(RouteNotFound):
            r.route(coord(20,0),coord(180,100),max_explore=0)

    def test_reroute_failure_retains_route_and_cooldown(self):
        r=fixture(); nav=OfflineNavigator(r)
        initial=nav.start(coord(180,0),output(20,0,0)).route
        for e,n,t,h in [(80,0,6,90),(100,20,9,0),(100,50,12,0),(100,70,14,0)]:
            nav.update(output(e,n,t,course=h))
        with patch.object(r,'plan',side_effect=RouteNotFound('disconnected destination')) as attempt:
            o=nav.update(output(100,90,16,course=0))
            self.assertEqual(o.state,NavigationState.NO_ROUTE)
            self.assertIs(o.route,initial); self.assertIsNone(o.next_maneuver)
            o=nav.update(output(100,95,17,course=0))
            self.assertEqual(attempt.call_count,1)
            self.assertEqual(o.route_revision,1)

    def test_short_deviation_does_not_reroute(self):
        nav=OfflineNavigator(fixture()); nav.start(coord(180,0),output(20,0,0))
        nav.update(output(80,0,6))
        o=nav.update(output(100,40,10,course=0))
        self.assertEqual(o.route_revision,1)
        self.assertIsNone(o.next_maneuver)
        self.assertEqual(o.state,NavigationState.OFF_ROUTE)

    def test_same_endpoint_and_arrival_latches(self):
        nav=OfflineNavigator(fixture())
        o=nav.start(coord(20,0),output(20,0,0))
        self.assertEqual(o.state,NavigationState.ARRIVED)
        self.assertAlmostEqual(o.remaining_m,0)
        o=nav.update(output(100,90,20,course=0))
        self.assertEqual(o.state,NavigationState.ARRIVED)
        self.assertEqual(o.route_revision,1)

    def test_gap_reacquisition_does_not_invent_travel(self):
        nav=OfflineNavigator(fixture()); nav.start(coord(180,0),output(20,0,0))
        o=nav.update(output(140,0,60,speed=0,course=None))
        self.assertEqual(o.state,NavigationState.ACTIVE)
        self.assertEqual(o.route_revision,1)
        self.assertEqual(o.travelled_m,0)
        self.assertAlmostEqual(o.remaining_m,40,delta=1.)

    def test_unverified_shape_csr_and_heading_direction(self):
        r=fixture(); r.graph.indices[0]=r.graph.n_nodes
        with self.assertRaises(RegionError):
            RoutingRegion(r.net,r.graph,r.extent)
        r=fixture([(1,'One way',[(0,0),(200,0)],{'oneway':'yes'})])
        m=DirectedMatcher(r)
        self.assertIsNone(m.match(output(30,0,0,course=270)).position)

    def test_frozen_and_previous_stages(self):
        for name,sha in json.loads(Path('results/stage13/baseline_hashes.json').read_text()).items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(),sha,name)
        manifest=next(Path('results').glob('stage10*/G2_OFFLINE_V1.sha256'))
        for line in manifest.read_text().splitlines():
            sha,name=line.split(maxsplit=1); p=Path(name)
            if not p.exists(): p=manifest.parent/name
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),sha,name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
