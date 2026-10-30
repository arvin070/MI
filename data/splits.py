"""Split protocols.

Never random at row level: windows overlap, so a random split leaks a window's
own neighbourhood into the test set and inflates every metric.  Splitting is
always done at **trip** level, and trips are grouped so that whole recording
campaigns move together.

An important limitation of IO-VNBD: **driver and vehicle are perfectly
confounded** — each driver recorded with exactly one car (A/car_S, B/car_M,
D/car_Y, E/car_V).  A held-out-driver result is therefore simultaneously a
held-out-vehicle result and cannot be attributed to either factor alone.  There
is also only one handset in the whole corpus, so no held-out-device protocol
exists; device generalisation is measured by simulation instead.
"""

from __future__ import annotations

import numpy as np

__all__ = ["SPLIT_PROTOCOLS", "make_split", "describe_protocols"]

#: name -> (test groups, val groups, description).  Everything not listed trains.
SPLIT_PROTOCOLS: dict[str, tuple[list[str], list[str], str]] = {
    "primary": ([], [], "trip-level random assignment stratified by group, "
                        "70/15/15 — measures in-domain performance"),
    "unseen_driver_A": (["S"], ["Vf"],
                        "hold out driver A (car_S) entirely; also a held-out-vehicle test"),
    "unseen_driver_B": (["M"], ["Vf"],
                        "hold out driver B (car_M) entirely; also a held-out-vehicle test"),
    "unseen_vehicle_V": (["Vf", "Vta", "Vtb", "Vw"], ["M"],
                         "hold out car_V (driver E, all four campaigns)"),
    "unseen_route_Vw": (["Vw"], ["Vtb"],
                        "hold out one campaign of driver E — same driver and vehicle, "
                        "different routes and sessions"),
}


def describe_protocols() -> str:
    return "\n".join(f"  {k:18s} test={v[0] or 'stratified'} val={v[1] or 'stratified'}\n"
                     f"  {'':18s} {v[2]}" for k, v in SPLIT_PROTOCOLS.items())


def make_split(segments: list[dict], protocol: str = "primary",
               seed: int = 1234, val_frac: float = 0.15,
               test_frac: float = 0.15) -> dict[str, list[int]]:
    """Assign segment indices to train/val/test under one protocol.

    Assignment happens at trip level, so all segments of a trip share a split and
    no window from a trip can appear on both sides of the boundary.

    Within a group, trips are balanced by **duration** rather than by count.
    IO-VNBD trip lengths span three orders of magnitude — a few minutes to over
    three hours — so counting trips would put 39% of all windows in a test set
    that was nominally 15%, and the resulting metrics would be dominated by
    whichever single long trip happened to land there.
    """
    if protocol not in SPLIT_PROTOCOLS:
        raise KeyError(f"unknown protocol {protocol!r}; have {sorted(SPLIT_PROTOCOLS)}")
    test_groups, val_groups, _ = SPLIT_PROTOCOLS[protocol]

    trips: dict[str, list[int]] = {}
    trip_group: dict[str, str] = {}
    for i, s in enumerate(segments):
        trips.setdefault(s["trip_id"], []).append(i)
        trip_group[s["trip_id"]] = s["group"]

    out = {"train": [], "val": [], "test": []}
    if test_groups or val_groups:
        for trip, idx in trips.items():
            g = trip_group[trip]
            key = "test" if g in test_groups else "val" if g in val_groups else "train"
            out[key] += idx
        return {k: sorted(v) for k, v in out.items()}

    # duration-balanced, trip-level assignment within each group
    rng = np.random.default_rng(seed)
    dur: dict[str, float] = {}
    for i, s in enumerate(segments):
        dur[s["trip_id"]] = dur.get(s["trip_id"], 0.0) + float(
            s.get("n_rows", s.get("duration_s", 1.0)))

    by_group: dict[str, list[str]] = {}
    for trip, g in trip_group.items():
        by_group.setdefault(g, []).append(trip)

    for g, names in by_group.items():
        names = sorted(names)
        rng.shuffle(names)
        total = sum(dur[t] for t in names)
        want = {"test": test_frac * total, "val": val_frac * total,
                "train": (1.0 - test_frac - val_frac) * total}
        got = {"train": 0.0, "val": 0.0, "test": 0.0}
        # longest trips first: placing the big ones badly is what unbalances a split
        for trip in sorted(names, key=lambda t: -dur[t]):
            # assign to whichever split is furthest below its quota in absolute
            # duration; using a *fractional* deficit would tie at the start and
            # hand the single longest trip of the group to the smallest split
            key = max(("train", "val", "test"), key=lambda k: want[k] - got[k])
            if len(names) < 3:
                key = "train"
            got[key] += dur[trip]
            out[key] += trips[trip]
    return {k: sorted(v) for k, v in out.items()}
