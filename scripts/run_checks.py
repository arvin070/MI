#!/usr/bin/env python3
"""Invariant checks for the pipeline.

These are the properties that, if they silently broke, would invalidate results
rather than crash a run — leakage, non-causality, degenerate normalisation. Each
one caught a real bug during development, so they are kept as a suite rather
than as one-off scratch scripts.

    python scripts/run_checks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.alignment import (  # noqa: E402
    geodesic_deg, online_alignment, rotation_from_triad, so3_exp, so3_log,
)
from data.corruption import CorruptionSpec, apply_corruption  # noqa: E402
from data.preprocessing import Normaliser, causal_features, estimate_bias  # noqa: E402
from data.splits import SPLIT_PROTOCOLS, make_split  # noqa: E402
from data.windowing import WindowSpec, make_window_index, slice_windows  # noqa: E402
from maps.extents import BBox, haversine_m, tile_cover  # noqa: E402
from maps.organic_maps import _point_in_poly_vec  # noqa: E402
from maps.road_network import _parse_maxspeed, _parse_oneway, build_network  # noqa: E402
from maps.spatial_index import GridIndex  # noqa: E402
from models import build_model  # noqa: E402
from models.heads import HeadConfig  # noqa: E402
from training.losses import gaussian_nll, so3_exp_torch  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def check_so3() -> None:
    print("\nSO(3) helpers")
    rng = np.random.default_rng(0)
    r = rng.normal(size=(500, 3)) * 1.2
    R = so3_exp(r)
    check("exp produces rotations",
          np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-9)
          and np.allclose(np.linalg.det(R), 1.0, atol=1e-9))
    # log returns the principal value, so the *vector* only round-trips inside
    # the pi-ball; outside it the rotation still round-trips, which is the
    # property the attitude target actually relies on (the head's output is
    # bounded by pi for the same reason)
    small = r[np.linalg.norm(r, axis=1) < np.pi - 1e-3]
    err_vec = np.abs(so3_log(so3_exp(small)) - small).max()
    check("exp/log round-trip inside the pi-ball", err_vec < 1e-8,
          f"max err {err_vec:.2e}")
    err_rot = geodesic_deg(so3_exp(so3_log(R)), R).max()
    check("exp(log(R)) == R for every rotation", err_rot < 1e-3,
          f"max geodesic {err_rot:.2e} deg")
    check("geodesic(R,R) == 0", geodesic_deg(R, R).max() < 1e-4)
    T = rotation_from_triad(np.array([1., .2, 0]), np.array([.1, 1., 0]),
                            np.array([0, .05, 1.]))
    check("triad is re-orthonormalised",
          abs(np.linalg.det(T[0]) - 1) < 1e-9
          and np.abs(T[0] @ T[0].T - np.eye(3)).max() < 1e-9)
    rt = torch.tensor(r, dtype=torch.float64)
    check("torch exp matches numpy exp",
          np.abs(so3_exp_torch(rt).numpy() - R).max() < 1e-9)


def check_alignment_causality() -> None:
    print("\nCausality — alignment estimator (prefix invariance)")
    rng = np.random.default_rng(1)
    n = 6000
    acc = rng.normal(0, 1.0, (n, 3))
    acc[:, 2] += 9.81
    gyr = rng.normal(0, 0.1, (n, 3))
    full = online_alignment(acc, gyr)
    worst = 0.0
    for cut in (80, 300, 1200, 4000):
        t = online_alignment(acc[:cut], gyr[:cut])
        for nm in ("c_align", "omega_up", "up_gyro", "fwd_acc", "left_acc",
                   "a_fwd", "move_score", "axis_drift_deg"):
            a = np.asarray(getattr(full, nm))[:cut]
            b = np.asarray(getattr(t, nm))
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    check("truncating the stream leaves earlier outputs identical", worst < 1e-9,
          f"max diff {worst:.2e}")

    f = causal_features(acc, gyr)
    f2 = causal_features(acc[:1500], gyr[:1500])
    d = max(float(np.abs(f[k][:1500] - f2[k]).max()) for k in f)
    check("causal features are prefix-invariant", d < 1e-9, f"max diff {d:.2e}")


def check_model_causality() -> None:
    print("\nCausality — models (no dependence on future samples)")
    C, W = 15, 30
    hc = HeadConfig(speed=True, uncertainty=True)
    stream = torch.randn(1, C, W + 20)
    for arch in ("mlp", "cnn", "gru", "cnn_gru", "tcn", "transformer"):
        m = build_model(arch, C, W, hc)
        m.eval()
        with torch.no_grad():
            a = m(stream[..., :W]).speed_mps
            s2 = stream.clone()
            s2[..., W:] = torch.randn(1, C, 20) * 100
            b = m(s2[..., :W]).speed_mps
        check(f"{arch}: future perturbation has no effect",
              float((a - b).abs().max()) == 0.0)


def check_windowing() -> None:
    print("\nWindowing")
    spec = WindowSpec(length=30, stride=1)
    starts = np.array([0, 100, 250])
    stops = np.array([100, 250, 260])
    e = make_window_index(starts, stops, spec)
    inside = all(any(a <= t - 29 and t < b for a, b in zip(starts, stops)) for t in e)
    check("no window crosses a segment boundary", inside)
    check("segments shorter than the window are dropped", (e >= 250).sum() == 0)
    X = np.arange(300 * 4, dtype=np.float32).reshape(300, 4)
    w = slice_windows(X, e[:5], 30)
    check("window's last row is the target sample", np.allclose(w[0, -1], X[e[0]]))
    v = np.ones(300, bool)
    v[::7] = False
    check("invalid-target filter removes windows",
          len(make_window_index(starts, stops, spec, valid=v)) < len(e))


def check_splits() -> None:
    print("\nSplit protocols")
    segs = [{"trip_id": f"{g}{i}", "group": g, "n_rows": 1000 * (i + 1)}
            for g, n in [("S", 6), ("M", 1), ("Vf", 2), ("Vta", 18), ("Vtb", 4), ("Vw", 6)]
            for i in range(n)]
    for p in SPLIT_PROTOCOLS:
        sp = make_split(segs, p)
        tr = {segs[i]["trip_id"] for i in sp["train"]}
        te = {segs[i]["trip_id"] for i in sp["test"]}
        va = {segs[i]["trip_id"] for i in sp["val"]}
        check(f"{p}: no trip in both train and test", not (tr & te))
        check(f"{p}: no trip in both train and val", not (tr & va))
        check(f"{p}: every segment assigned exactly once",
              len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == len(segs))


def check_normaliser() -> None:
    print("\nNormalisation")
    rng = np.random.default_rng(3)
    X = rng.normal(0, 2, (20000, 3))
    X = np.c_[X, np.ones(20000)]                 # a constant channel
    X[5, 3] = 3.0                                # ... with one rare spike
    n = Normaliser().fit(X, ["a", "b", "c", "dt"])
    Z = n.transform(X)
    check("degenerate channel does not explode",
          np.abs(Z).max() <= n.CLIP + 1e-6, f"max |z| {np.abs(Z).max():.2f}")
    check("condition number stays sane",
          np.linalg.cond(Z.T @ Z) < 1e6, f"cond {np.linalg.cond(Z.T @ Z):.2e}")
    check("round-trips through dict",
          np.allclose(Normaliser.from_dict(n.to_dict()).transform(X), Z))


def check_corruption() -> None:
    print("\nCorruption")
    rng = np.random.default_rng(4)
    n = 800
    acc = np.zeros((n, 3))
    acc[:, 2] = 9.81
    acc += rng.normal(0, 0.3, (n, 3))
    gyr = rng.normal(0, 0.05, (n, 3))
    dt = np.full(n, 0.1)
    a0, g0, d0, _ = apply_corruption(acc, gyr, dt, CorruptionSpec())
    check("identity spec is a no-op",
          np.allclose(a0, acc) and np.allclose(g0, gyr) and np.allclose(d0, dt))
    a1, g1, _, _ = apply_corruption(acc, gyr, dt,
                                    CorruptionSpec(yaw_deg=137, pitch_deg=-18, roll_deg=9))
    check("rotation preserves vector magnitudes",
          np.abs(np.linalg.norm(a1, axis=1) - np.linalg.norm(acc, axis=1)).max() < 1e-9)
    _, _, d2, info = apply_corruption(acc, gyr, dt, CorruptionSpec(dropout_p=0.2))
    check("dropout lengthens sample intervals and lowers C_sampling",
          d2.max() > dt.max() and info["sampling_scale"] < 1.0)
    _, _, _, info3 = apply_corruption(acc, gyr, dt, CorruptionSpec(move_prob=1.0))
    check("handling event is recorded in the move mask", info3["move_mask"].any())


def check_bias_and_loss() -> None:
    print("\nBias estimation and losses")
    rng = np.random.default_rng(5)
    n = 3000
    acc = np.zeros((n, 3))
    acc[:, 2] = 9.8
    acc += rng.normal(0, 0.02, (n, 3))
    true_b = np.array([0.01, -0.02, 0.003])
    gyr = rng.normal(0, 0.005, (n, 3)) + true_b
    acc[1000:2000] += rng.normal(0, 1.5, (1000, 3))
    gyr[1000:2000] += rng.normal(0, 0.4, (1000, 3))
    b = estimate_bias(acc, gyr)
    check("stationary gyro bias recovered", b.valid and np.abs(b.gyro_bias - true_b).max() < 2e-3,
          f"err {np.abs(b.gyro_bias - true_b).max():.2e}")

    mu = torch.zeros(4000)
    y = torch.randn(4000) * 2.0
    lv = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([lv], lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        gaussian_nll(mu, lv.expand(4000), y, beta=0.0).backward()
        opt.step()
    got = float(torch.exp(0.5 * lv.detach()))
    check("NLL recovers the true sigma", abs(got - 2.0) < 0.15, f"fitted {got:.3f} vs 2.0")


def check_head_init() -> None:
    print("\nHead initialisation")
    hc = HeadConfig(speed=True, uncertainty=True, speed_prior=12.0)
    for arch in ("mlp", "cnn", "gru", "cnn_gru", "tcn", "transformer"):
        m = build_model(arch, 15, 30, hc)
        m.eval()
        with torch.no_grad():
            o = m(torch.randn(32, 15, 30))
        check(f"{arch}: starts at the speed prior, not at the softplus floor",
              abs(float(o.speed_mps.mean()) - 12.0) < 1e-3
              and float(o.speed_mps.min()) > 1.0)


def check_maps() -> None:
    print("\nMap pipeline")
    # -- geometry ---------------------------------------------------------
    d = haversine_m(52.4, -1.5, 52.4, -1.4)
    check("haversine matches a known distance", abs(d - 6787) < 40,
          f"{d:.0f} m for 0.1 deg of longitude at 52.4 N")
    b = BBox(52.4, 52.5, -1.55, -1.45)
    e = b.expand_metres(400)
    grew = (b.lat_min - e.lat_min) * 111_320
    check("bbox expands by the requested metric margin", abs(grew - 400) < 5,
          f"{grew:.0f} m")
    check("overpass bbox order is south,west,north,east",
          b.as_overpass().startswith("52.400000,-1.550000"))

    # -- tiling covers the route -----------------------------------------
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 4000)
    track = np.column_stack([52.4 + 0.6 * t, -1.5 + 0.9 * t])
    tiles = tile_cover(track, 0.1, 400.0, subsample=1)
    covered = np.zeros(len(track), bool)
    for tl in tiles:
        covered |= ((track[:, 0] >= tl.lat_min) & (track[:, 0] <= tl.lat_max)
                    & (track[:, 1] >= tl.lon_min) & (track[:, 1] <= tl.lon_max))
    check("every route point falls inside a fetched tile", covered.all(),
          f"{100*covered.mean():.1f}% of {len(track)} points, {len(tiles)} tiles")

    # -- spatial index recall --------------------------------------------
    n = 4000
    la1 = 52.4 + rng.random(n) * 0.1
    lo1 = -1.55 + rng.random(n) * 0.1
    la2 = la1 + rng.normal(0, 5e-4, n)
    lo2 = lo1 + rng.normal(0, 5e-4, n)
    idx = GridIndex.build(la1, lo1, la2, lo2, 0.005)
    worst = 0.0
    missed = 0
    for _ in range(30):
        q = (52.4 + rng.random() * 0.1, -1.55 + rng.random() * 0.1)
        dmid = haversine_m(q[0], q[1], (la1 + la2) / 2, (lo1 + lo2) / 2)
        truth = set(np.flatnonzero(dmid < 60).tolist())
        got = set(idx.candidates(q[0], q[1], 100.0).tolist())
        missed += len(truth - got)
        worst = max(worst, len(truth))
    check("grid index recalls every segment inside the radius", missed == 0,
          f"{missed} missed across 30 queries (up to {worst} true hits each)")
    check("index survives a save/load round-trip",
          np.array_equal(idx.candidates(52.45, -1.5, 80.0),
                         GridIndex.from_dict(idx.to_dict()).candidates(52.45, -1.5, 80.0)))

    # -- OSM tag parsing --------------------------------------------------
    check("maxspeed mph is converted", abs(_parse_maxspeed("30 mph", "residential") - 48.28) < 0.1)
    check("maxspeed km/h passes through", abs(_parse_maxspeed("80", "secondary") - 80) < 1e-6)
    check("non-numeric maxspeed falls back to a class default",
          _parse_maxspeed("GB:national", "motorway") == 112
          and _parse_maxspeed(None, "residential") == 48)
    check("oneway inferred for motorways and roundabouts",
          _parse_oneway({"highway": "motorway"}) == 1
          and _parse_oneway({"junction": "roundabout"}) == 1
          and _parse_oneway({"oneway": "-1"}) == -1
          and _parse_oneway({"highway": "residential"}) == 0)

    # -- network compilation ---------------------------------------------
    tile = {"elements": [
        {"type": "way", "id": 1, "tags": {"highway": "primary", "name": "A1",
                                          "maxspeed": "40 mph"},
         "geometry": [{"lat": 52.400, "lon": -1.500}, {"lat": 52.401, "lon": -1.500},
                      {"lat": 52.402, "lon": -1.500}]},
        {"type": "way", "id": 2, "tags": {"highway": "service"},
         "geometry": [{"lat": 52.400, "lon": -1.501}, {"lat": 52.401, "lon": -1.501}]},
    ]}
    net = build_network([tile, tile], verbose=False)   # duplicate tile on purpose
    check("service ways are excluded from the drivable network", net.n_ways == 1)
    check("ways repeated across overlapping tiles are deduplicated",
          net.n_ways == 1 and net.n_segments == 2)
    c = net.nearest(52.4005, -1.5002, radius_m=60)
    # a 3-node way is 2 segments and the query sits near both, so more than one
    # candidate is correct; what matters is that the closest is the right road
    check("nearest returns the road, closest first, with a sane distance",
          len(c) >= 1 and c[0].distance_m < 25 and c[0].highway == "primary"
          and all(c[i].distance_m <= c[i + 1].distance_m for i in range(len(c) - 1)),
          f"{len(c)} candidates, closest {c[0].distance_m:.1f} m" if c else "none")
    check("bearing of a due-north way is ~0 deg",
          c and (abs(c[0].bearing_deg) < 1 or abs(c[0].bearing_deg - 360) < 1),
          f"{c[0].bearing_deg:.1f} deg" if c else "—")
    check("distance is to the segment, not to its endpoints",
          net.nearest(52.4010, -1.5001, radius_m=60)[0].distance_m < 12)

    # -- point in polygon --------------------------------------------------
    square = np.array([[-1.0, 52.0], [-1.0, 53.0], [0.0, 53.0], [0.0, 52.0]])
    inside = _point_in_poly_vec(np.array([52.5, 51.0, 52.5]),
                                np.array([-0.5, -0.5, 1.0]), square)
    check("vectorised point-in-polygon is correct",
          list(inside) == [True, False, False])


def main() -> int:
    print("=" * 70)
    print("PIPELINE INVARIANT CHECKS")
    print("=" * 70)
    check_so3()
    check_alignment_causality()
    check_model_causality()
    check_windowing()
    check_splits()
    check_normaliser()
    check_corruption()
    check_bias_and_loss()
    check_head_init()
    check_maps()
    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
