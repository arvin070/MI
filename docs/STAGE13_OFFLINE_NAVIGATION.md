# Stage 13 — offline routing, guidance, progress and rerouting

Implementation is confined to Stage 13. `G2_OFFLINE_V1`, Stage-11 source and
installed map payloads, and Stage-12 source are unchanged and hash-checked.
[Verification and benchmarks](../results/stage13/REPORT.md) distinguish software
verification from field navigation accuracy or legal-driving certification.

## Integration

```python
from fusion.pipeline import OfflinePositionPipeline
from navigation import OfflineNavigator

# Use the already configured Stage-12 pipeline; it remains unchanged.
positions = OfflinePositionPipeline(inference, existing_calibration,
                                    common_frame_verified=True)
navigation = OfflineNavigator.load(
    "datasets/mapstore/regions/uk_iovnbd_corridor")
fused = positions.push_gnss(receiver_fix)
status = navigation.start((destination_lat, destination_lon), fused,
                          now=receiver_fix.timestamp)

# For each new Stage-12 output (GNSS or IMU driven):
status = navigation.update(fused, now=current_utc_seconds,
                           raw_gnss=positions.fusion.accepted_gnss,
                           prediction=optional_future_prediction)
```

The final example assumes `fused` has been replaced by the next Stage-12 output,
not replayed with the same timestamp. Use `now` from the application clock in live
operation; the default uses event time to support offline deterministic replay.
No networking, download, remote geocoder, online route service, or Google Maps
routing is called. Destinations are coordinate inputs, not online geocoding queries.

`NavigationOutput` contains the original `FusionOutput`, a separate
`NavigationMatch`, immutable route plan, revision, along-route distance, remaining
distance/time, matched travelled distance, next maneuver and its distance, state
and diagnostic message. Optional raw GNSS and future prediction objects pass
through unchanged. These are extension points for future recording and G2 work,
not newly implemented recording or prediction stages. No Stage-12 estimate or
raw GNSS object is moved to a road or overwritten.

## Map format and routing

`RoutingRegion.load()` validates Stage-11 OMR v1 manifests and payload hashes.
`roads.npz` supplies original segment geometry, way IDs/names, road class,
one-way direction, speed/default speed and grid index. `graph.npz` supplies
node coordinates and directed compressed-sparse-row adjacency, distance weights
and source segment IDs. If the region declares only roads, a graph is built
locally using the existing `RoadGraph.from_network`; it is not downloaded or
written over the installed region.

Loading checks CSR shapes and ranges, finite positive distances/speeds, segment
references, edge endpoint agreement with source geometry, matching segment
weights and the lower bound used by A*. Invalid maps fail before a navigation
session becomes usable. Cached in-memory graphs are not re-hashed each update;
a changed installed package should be loaded into a new session.

Routing minimises **distance** on directed edges, not travel time. A* uses a
0.99-scaled haversine lower bound checked against graph edges; the small margin
accommodates stored float32 lengths. Origins and destinations project to the
nearest existing segment within 60 m. Virtual endpoints split only that segment's
existing directed edges. This supports starting/ending halfway along a road and
respects one-way direction without snapping to a remote junction. Origin/goal
snap offsets remain explicit. Off-road offsets are not drawn or counted as road
connectors. Nearby disconnected roads are not joined or resnapped to the largest
component. A missing path, endpoint or search-budget failure is a stated failure.

The default search budget is 250,000 expanded nodes; callers can pass a different
budget to the routing API. Benchmark routing uses up to the full graph size and
reports actual expansions. Tests compare A* distances with independent SciPy
Dijkstra distances on every node pair of a deterministic fixture.

`RoutePlan` includes road polyline, cumulative and total distance, each directed
road segment and way identity, per-leg and total estimated duration,
intersections with outgoing edge IDs, and maneuvers. ETA is the sum of segment
distance divided by the Stage-11 map speed or class default. It includes neither
traffic nor intersection delay; default-derived speed is not claimed as a
verified posted limit.

## Guidance

Instructions reference actual consecutive road edges and their common graph node.
At a decision junction, retained incoming/outgoing bearings distinguish continue,
keep left/right, turn left/right, or U-turn. Names come from retained map way names;
missing names produce “the mapped road,” never invented names. The maneuver stores
its node, incoming/outgoing edge, turn angle and route distance for auditing.
A shape-only curve with no route decision does not produce a fake junction turn.
A connected reversal of the same two-way segment can produce a U-turn instruction.
Departure and road-route-end instructions identify the actual routed geometry.

`next_maneuver` and `maneuver_distance_m` are the guidance API. They are suppressed
when the position, match or route is unsuitable. Voice, UI announcement timing,
lanes, roundabout exit counts and road-restriction interpretation are not added.
There is no instruction based on a direct origin-to-destination line.

## Matching, progress and rerouting

`DirectedMatcher` uses a causal bounded candidate search:

1. Project onto up to four nearby source segments, enumerating allowed directions.
2. Score distance using the fused fix's uncertainty and available course of travel.
   Body heading is not mistaken for course.
3. Compare measured movement with a directed road-path distance from the previous
   match. A bounded graph search (4,000 expansions, up to 2 km) supplies that
   distance; an unreachable transition stays impossible.
4. Reject materially ambiguous parallel-road alternatives. Small backward jitter
   on the same directed edge may hold position, but is not allowed reverse travel.

This is a causal candidate scorer, not a global Viterbi or lane-level matcher.
The route only resolves a small direction tie at initial acquisition. It never
forces subsequent matches onto the planned route. A gap above 15 s causes explicit
reacquisition; no transition distance is invented across the gap.

Progress uses directed edge membership and fraction along the route's actual
edge slices. Repeated edges are disambiguated by proximity to prior progress and
bounded progression; a nearby later loop cannot skip the intervening route.
Small backwards jitter does not increase remaining distance. Unambiguous progress
may be reacquired after a long gap while travelled distance excludes that missing
interval. Travelled distance is an estimate from accepted matched transitions,
not a raw GNSS odometer, surveyed distance or a complete trip record. It can be
biased by matching noise. It survives reroutes; along-route distance is reset for
the newly adopted route.

Meaningful deviation requires distance from the actual route geometry greater
than `max(25 m, radius95 + 10 m)`, or sustained opposite-direction matching above
2 m/s. At least three accepted observations spanning three seconds are required.
Rerouting runs entirely against the same local graph, starts from the matched
**directed** edge and uses the original requested destination. A ten-second
cooldown prevents retry storms. Failed rerouting retains the old route object,
reports failure and suppresses its turn guidance; it does not publish a direct
line or pretend the route succeeded.

A GNSS/FUSED/DEAD_RECKONING source-state change alone never starts a new route.
The same route revision persists while usable positions advance progress.
`DEGRADED`, `UNAVAILABLE`, radius95 above 45 m, missing uncertainty, stale/future
or invalid fixes suspend guidance and deviation accumulation. The route remains
available for display, with progress frozen at its last accepted value. Uncertain
DR therefore cannot cause confident turns or reroute churn.

## Failure and lifecycle behavior

| Condition | Behavior |
|---|---|
| No route requested | `IDLE`; no turn instruction. |
| Missing/corrupt map | `MAP_UNAVAILABLE`; loader reports the concrete failure. |
| Endpoint outside the region or >60 m from a road | `NO_ROUTE`; no map download or off-road connector. |
| Disconnected/one-way-unreachable path or search limit | `NO_ROUTE` with reason; no Euclidean fallback. |
| Unavailable/invalid/stale position | `POSITION_UNAVAILABLE`; route retained. |
| Excessive fused uncertainty or degraded fusion | `POSITION_UNCERTAIN`; guidance and reroute evidence suspended. |
| Ambiguous/unreachable match | `MATCH_UNAVAILABLE`; fused position still available separately. |
| Persistent route departure | `OFF_ROUTE`, then `REROUTED` on successful local calculation. |
| Failed reroute | `NO_ROUTE`; old route retained and instructions suppressed; retry cooldown applies. |
| Near routed endpoint but destination still off-road | `ROUTE_END`; no invented last-mile instruction. |
| Within 15 route metres and 20 geographic metres, radius95 ≤20 m | `ARRIVED`; latched until a new route is started. |

Repeated/backward timestamps do not advance progress or distance. A failed new
route request does not erase a previously calculated route; its output explicitly
reports failure. No guidance continues from that failed request output.

## Tests and benchmark methodology

Run from repository root:

```bash
.venv/bin/python -m scripts.stage13_offline_navigation
.venv/bin/python -m scripts.test_position_fusion
```

The verifier disables network sockets before deterministic tests and in each
benchmark worker. Fixtures have explicit road geometry/directions and declared
connections; they are test maps, not modifications to downloaded roads. Tests
cover partial edges, shortest paths vs Dijkstra, one-way and disconnected roads,
actual-junction maneuvers, shape-only curves, U-turns, original-position
preservation, route progress and arrival, GNSS→FUSED→DR→FUSED→GNSS continuity,
meaningful/short deviation, successful and failed rerouting, cooldown, uncertain
and unavailable positions, duplicate timestamps, gap recovery, off-road goals,
corrupt maps, local graph build, and real `PositionFusion` integration.

Benchmarks use Worcester local, Nottingham urban and Leeds-area interurban
workloads within the **single installed UK corridor region**. Each separate
worker deep-validates and loads the entire graph. Query endpoints are selected
from existing graph nodes near the named locality; exact coordinates are saved.
Some originally considered locality coordinates lay outside corridor road
coverage and were correctly rejected; the final workloads use covered endpoints.
No missing roads were downloaded or fabricated.

Each worker reports three route and reroute calculations, median/p95, graph
expansions, route size, load duration, graph/road/index array bytes, baseline RSS,
post-load RSS high-water and final process high-water. RSS includes Python/imports,
map decompression and temporary search storage; it is not incremental per-route
memory. p95 from three samples is descriptive. Tests run on this host, not a phone;
no mobile latency or memory guarantee follows.

The local downloaded-map route is also replayed end to end with simulated fused
fixes on its actual road geometry, cycling fusion source states. This verifies
matching/progress/guidance to arrival with no route restart. Reroute benchmarks
start on an actual alternative outgoing branch. No replay is claimed as measured
field positioning accuracy. Separate tests feed actual Stage-12 engine output
into navigation. Full metrics, example real-map instructions and source hashes
are in `results/stage13/metrics.json`.

## Data and functional limits

The Stage-11 compiled graph reconstructs vertex identity from rounded endpoint
coordinates. Original OSM node IDs and layer-aware connection provenance are not
retained. Stage 13 adds no new connection between roads, but cannot certify that
all inherited coincident-coordinate junctions represent legal physical turns.
The compiled format also omits turn-restriction relations, access/vehicle
profiles, closures, lane data and roundabout tags. Routes respect the **retained
graph's** one-way topology, not every real-world driving restriction. These
limitations are carried on every `RoutePlan`, not only in this document.

Accordingly the complete graph-based software navigation pipeline is verified,
but unrestricted production turn-by-turn driving, legal-routing correctness,
lane guidance, numbered roundabout exits and field safety/accuracy are not
claimed. Richer local source topology and restriction data would be needed to
validate those capabilities. No Stage-14 work is included.

Additional limits: one downloaded region per route, no cross-region stitching,
nearest-segment endpoint selection rather than address/entrance semantics,
distance-optimal rather than fastest routing, conservative uncertainty thresholds,
bounded causal matching that can reject valid complex-junction transitions, and
no distance reconstruction across missing-position intervals.

## Files added

- `navigation/routing.py`: validated region loading/local build, A*, partial-edge
  endpoints, route segments, intersections and graph-derived maneuvers.
- `navigation/matching.py`: uncertainty/course-aware causal directed matching.
- `navigation/session.py`: Stage-12 integration, progress, guidance, arrival,
  persistent deviation, rerouting and failure lifecycle.
- `navigation/__init__.py`: public package exports.
- `scripts/test_offline_navigation.py`: deterministic behavioral and integration tests.
- `scripts/stage13_offline_navigation.py`: offline verifier, isolated-process
  downloaded-map benchmarks and report generator.
- `docs/STAGE13_OFFLINE_NAVIGATION.md`: contracts, algorithms, failure behavior and limitations.
- `results/stage13/`: baseline hashes, tests, metrics, measured report and Stage-12 regression log.

No pre-existing source file, model artifact or installed map payload was edited.
