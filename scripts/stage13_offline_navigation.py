"""Stage-13 offline verification and real downloaded-map benchmarks.

Run: .venv/bin/python -m scripts.stage13_offline_navigation
Worker processes isolate RSS high-water measurements per geographic workload.
"""
import argparse
from dataclasses import asdict
import io
import hashlib
import platform
import json
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time
import unittest

import numpy as np

from fusion import FusionOutput, FusionState
from maps.graph import RouteNotFound
from maps.location import LocationFix, FixSource, bearing_deg
from navigation import RoutingRegion, OfflineNavigator, NavigationState
from scripts.test_offline_navigation import NavigationTests

REGION = 'datasets/mapstore/regions/uk_iovnbd_corridor'
CASES = {'worcester_local': ((52.19,-2.22),(52.22,-2.20)),
         'nottingham_urban': ((52.94,-1.17),(52.98,-1.20)),
         'leeds_interurban': ((53.77,-1.52),(53.50,-1.30))}


def offline():
    def blocked(*args, **kwargs):
        raise RuntimeError('network forbidden during Stage-13 validation')
    socket.socket = blocked; socket.create_connection = blocked


def test_fix(lat, lon, t, heading=None, state=FusionState.FUSED):
    f=LocationFix(lat,lon,t,accuracy_m=2.,speed_mps=10.,heading_deg=heading,source=FixSource.FUSED)
    return FusionOutput(t,state,f,np.eye(2)*4,5.,None,None,0.,('simulated replay on downloaded graph',))


def benchmark(name):
    offline()
    rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t=time.perf_counter(); region=RoutingRegion.load(REGION); load_s=time.perf_counter()-t
    rss_load=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    g=region.graph
    nodes=[g.nearest_node(*p,radius_m=5000) for p in CASES[name]]
    if any(n < 0 for n in nodes):
        raise RuntimeError('benchmark anchor has no downloaded roads')
    origin, destination=[(float(g.node_lat[n]),float(g.node_lon[n])) for n in nodes]
    timings=[]
    for _ in range(3):
        t=time.perf_counter(); plan=region.route(origin,destination,max_explore=g.n_nodes)
        timings.append((time.perf_counter()-t)*1000)
    # Re-route from the midpoint of an actual alternative edge at a route junction.
    alternative=None
    route_edges={leg.edge_id for leg in plan.legs}
    for junction in plan.intersections[len(plan.intersections)//4:]:
        for edge in junction.alternatives:
            if edge in route_edges: continue
            seg=int(g.edge_seg[edge]); lat,lon=region.point(seg,.5)
            from navigation.routing import RoadPosition
            pos=RoadPosition(seg,.5,lat,lon,0.,edge)
            try:
                replanned=region.plan(pos,plan.destination,destination,max_explore=g.n_nodes)
                if replanned.distance_m > 20:
                    alternative=pos; break
            except RouteNotFound:
                continue
        if alternative is not None: break
    if alternative is None: raise RuntimeError('no connected alternate branch for rerouting benchmark')
    reroute=[]
    for _ in range(3):
        t=time.perf_counter(); replanned=region.plan(alternative,plan.destination,destination,max_explore=g.n_nodes)
        reroute.append((time.perf_counter()-t)*1000)
    # Validate every instruction's evidence and every road-leg connection.
    for a,b in zip(plan.legs[:-1],plan.legs[1:]):
        assert a.end_node == region.sources[b.edge_id]
    for turn in plan.maneuvers:
        if turn.node_id is not None and turn.outgoing_edge is not None:
            assert region.sources[turn.outgoing_edge] == turn.node_id
            assert g.indices[turn.incoming_edge] == turn.node_id
    # Full progress/guidance replay on the local case. Synthetic sensor positions
    # follow actual graph geometry; no claim that these are recorded trips.
    replay=None
    if name == 'worcester_local':
        nav=OfflineNavigator(region)
        first=plan.legs[0]; t0=1700000000.
        out=nav.start(destination,test_fix(*plan.geometry[0],t0,bearing_deg(*first.start,*first.end)))
        states={out.state.value:1}; samples=0; latency=[]
        for i,leg in enumerate(plan.legs):
            length=leg.distance_m
            # At least midpoint per edge; spacing <=20m gives realistic timestamps.
            for frac in np.linspace(0,1,max(2,int(length/20)+2))[1:]:
                along=plan.cumulative_m[i]+frac*length
                if along < .05: continue
                lat=leg.start[0]+frac*(leg.end[0]-leg.start[0])
                lon=leg.start[1]+frac*(leg.end[1]-leg.start[1])
                heading=bearing_deg(*leg.start,*leg.end)
                state=[FusionState.GNSS,FusionState.FUSED,FusionState.DEAD_RECKONING,FusionState.FUSED][samples%4]
                tic=time.perf_counter()
                out=nav.update(test_fix(lat,lon,t0+along/10,heading,state))
                latency.append((time.perf_counter()-tic)*1000)
                states[out.state.value]=states.get(out.state.value,0)+1
                samples+=1
        replay=dict(samples=samples,states=states,revision=out.route_revision,
                    arrived=out.state==NavigationState.ARRIVED,
                    remaining_m=out.remaining_m,travelled_m=out.travelled_m,
                    update_median_ms=float(np.median(latency)),update_p95_ms=float(np.percentile(latency,95)))
        assert replay['arrived'] and replay['revision']==1, replay
    arrays=[g.node_lat,g.node_lon,g.indptr,g.indices,g.weight,g.edge_seg,
            region.sources,region.forward,region.reverse]+list(region.net.a.values())+list(vars(region.net.index).values())
    array_bytes=sum(a.nbytes for a in arrays if isinstance(a,np.ndarray))
    return dict(case=name,region=REGION,selected_origin=origin,selected_destination=destination,
                endpoint_selection='nearest existing graph node within 5km of named locality; no component resnap',
                nodes=g.n_nodes,edges=g.n_edges,load_s=load_s,
                rss_before_mib=rss0/1024,rss_after_load_peak_mib=rss_load/1024,
                process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                graph_road_and_spatial_index_array_mib=array_bytes/2**20,
                route_distance_km=plan.distance_m/1000,estimated_time_s=plan.duration_s,
                route_segments=len(plan.legs),maneuvers=len(plan.maneuvers),intersections=len(plan.intersections),
                explored=plan.explored,route_ms=timings,route_median_ms=float(np.median(timings)),
                route_p95_ms=float(np.percentile(timings,95)),reroute_ms=reroute,
                reroute_median_ms=float(np.median(reroute)),reroute_p95_ms=float(np.percentile(reroute,95)),
                reroute_distance_km=replanned.distance_m/1000,replay=replay,
                sample_maneuvers=[asdict(m) for m in plan.maneuvers[:8]])


def write_report(out,result):
    lines=['# Stage 13 — offline routing and guidance verification','',
           f"Status: {result['status']}. {result['tests_run']} deterministic tests; passed: {result['tests_ok']}. "
           'Network socket creation is disabled during tests and benchmark workers.','',
           'The installed OMR v1 UK corridor contains 971,436 nodes and 1,856,905 directed edges. '
           'These are three geographic workloads within that one downloaded region, not three separately installed regions. '
           'Each worker loads and validates the full region before three route/reroute timing repetitions.','',
           '| Workload | Route km | Route median / p95 ms | Reroute median / p95 ms | Load s | Process peak MiB |',
           '|---|---:|---:|---:|---:|---:|']
    for b in result['benchmarks']:
        lines.append(f"| {b['case']} | {b['route_distance_km']:.2f} | {b['route_median_ms']:.2f} / {b['route_p95_ms']:.2f} | "
                     f"{b['reroute_median_ms']:.2f} / {b['reroute_p95_ms']:.2f} | {b['load_s']:.3f} | {b['process_peak_mib']:.1f} |")
    if result['benchmarks']:
        b=result['benchmarks'][0]
        lines += ['',f"Explicit graph/road/spatial-index NumPy arrays occupy {b['graph_road_and_spatial_index_array_mib']:.1f} MiB. "
                  'Process peak is Linux RSS high-water in an isolated worker, including interpreter, imports, decompression, indices and search. '
                  'It is not incremental per-route allocation. Repetition counts are small; p95 is descriptive, not a stable production tail estimate.']
    replay=next((b['replay'] for b in result['benchmarks'] if b['replay'] is not None),None)
    if replay is not None:
        lines += ['',f"Downloaded-map end-to-end replay: {replay['samples']} updates, states {replay['states']}, "
                  f"route revisions {replay['revision']}, arrived {replay['arrived']}. "
                  f"Navigation-update median/p95 {replay['update_median_ms']:.3f}/{replay['update_p95_ms']:.3f} ms. "
                  'Replay inputs are explicitly simulated fused-position fixtures on actual road geometry, not recorded field accuracy evidence. '
                  'GNSS/FUSED/DR transitions do not restart the route. Separate integration tests consume real PositionFusion output.']
    else:
        lines += ['', 'Downloaded-map replay did not complete; consult benchmark failures in metrics.json.']
    lines += ['', 'Routing is directed A* with a checked haversine lower bound and virtual partial-edge endpoints. '
              'ETA sums segment distance / retained map speed or road-class default. Guidance comes from connected incoming/outgoing '
              'road edges at actual graph decisions, with road names, edge/node IDs and turn angles preserved for audit. '
              'Shape-only bends do not manufacture junction instructions. No off-road connector or disconnected-component resnap is inserted.', '',
              'Matching uses candidate projection, position uncertainty, course and bounded directed road-path transition distance. '
              'There is no Euclidean fallback for unreachable transitions. Original Stage-12 fused output and optional raw GNSS are preserved.', '',
              'Progress includes along-route and remaining distance, matched travelled distance, remaining ETA and next maneuver. '
              'Rerouting requires at least three observations spanning three seconds beyond an uncertainty-aware deviation threshold '
              '(or sustained wrong-direction travel), with a ten-second retry cooldown. Failed rerouting retains the old route and suppresses guidance.', '',
              'Failure handling covers invalid/stale/unavailable or uncertain fused position; off-map endpoints; absent roads; disconnected/one-way paths; '
              'search-budget exhaustion; corrupt/missing map payloads; ambiguous matching; arrival near a different road; and off-road destination offsets. '
              'No position produces no invented location or guidance. Long gaps reacquire matching without inventing travelled distance.', '',
              'Limitations: topology is the existing Stage-11 coordinate-derived graph; original OSM node IDs, turn restrictions, access profiles, '
              'lane instructions and roundabout exit semantics are absent from its compiled format. Those capabilities are not claimed. '
              'Routes use one installed region; no cross-region stitching. ETA excludes traffic and junction delays. '
              'The complete software route/guidance/progress/reroute path is tested, but field safety, legal driving routes, and navigation accuracy are not certified.', '',
              'Files and integration details: docs/STAGE13_OFFLINE_NAVIGATION.md. Raw results and sample actual-map maneuvers: metrics.json. '
              'Frozen-release plus Stage-11/12 source and map-payload hashes are verified by the test suite. '
              'stage12_regression.log records the separate Stage-12 regression run. No previous-stage source was edited.', '',
              'STAGE 13 '+('PASS — OFFLINE ROUTING AND GUIDANCE VERIFIED' if result['status']=='PASS' else 'FAIL — OFFLINE ROUTING NOT VERIFIED')]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--worker',choices=list(CASES)); args=ap.parse_args()
    if args.worker:
        print(json.dumps(benchmark(args.worker),allow_nan=False)); return 0
    offline()
    out=Path('results/stage13'); out.mkdir(exist_ok=True)
    log=io.StringIO()
    tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NavigationTests))
    (out/'tests.txt').write_text(log.getvalue()); print(log.getvalue(),flush=True)
    bench=[]; failures=[]
    for case in CASES:
        p=subprocess.run([sys.executable,'-m','scripts.stage13_offline_navigation','--worker',case],capture_output=True,text=True)
        if p.returncode:
            failures.append({'case':case,'error':p.stderr}); print(p.stderr,flush=True)
        else:
            b=json.loads(p.stdout); bench.append(b)
            print(case, b['route_distance_km'], b['route_median_ms'], b['reroute_median_ms'],flush=True)
    result=dict(tests_run=tests.testsRun,tests_ok=tests.wasSuccessful(),network_disabled=True,
                benchmarks=bench,failures=failures,status='PASS' if tests.wasSuccessful() and not failures else 'FAIL')
    result['environment']={'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
                           'memory_units':'Linux ru_maxrss KiB converted to MiB; includes interpreter/imports/load/search peaks',
                           'timing':'three warm-filesystem repetitions per workload; percentile from three samples only'}
    result['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            list(Path('navigation').glob('*.py'))+[Path(__file__),Path('scripts/test_offline_navigation.py')]}
    write_report(out,result)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('STAGE 13 '+('PASS — OFFLINE ROUTING AND GUIDANCE VERIFIED' if result['status']=='PASS' else 'FAIL — OFFLINE ROUTING NOT VERIFIED'))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
