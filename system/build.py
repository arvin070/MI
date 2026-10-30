"""Construct the offline system from the frozen, already-downloaded artifacts.

Everything this loads is on disk before it runs: the G2 ONNX graph and its
normaliser from the Stage-4 export, the gate configuration from Stage 8, and a
map region from the Stage-11 store. No component here opens a socket, and the
region is never fetched -- an absent region is reported, not downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deploy.gate import GateConfig, ReliabilityGate
from deploy.pipeline import InferencePipeline, StreamConfig, onnx_infer
from deploy.preprocess import FeatureSpec
from fusion.adapter import MapPositionAdapter, SensorAdapter
from fusion.pipeline import OfflinePositionPipeline
from system.controller import InferenceTap, OfflineSystem

ROOT = Path(__file__).resolve().parents[1]
G2_DIR = ROOT / "checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50"
G2_SHA = "00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5"
MAP_STORE = ROOT / "datasets/mapstore"
DEFAULT_REGION = "uk_iovnbd_corridor"


def frozen_paths() -> dict:
    onnx = sorted(ROOT.glob("results/stage4_export_*/G2_gyro_p50_fp32.onnx"))
    gate = sorted(ROOT.glob("results/stage8_gate_*/gate_config.json"))
    if not onnx or not gate:
        raise FileNotFoundError("frozen G2 export or gate configuration is missing")
    return {"onnx": onnx[-1], "gate": gate[-1],
            "normaliser": G2_DIR / "normaliser.json",
            "checkpoint": G2_DIR / "best.pt"}


def build_inference(threads: int = 1) -> InferenceTap:
    """The frozen G2 graph behind the validated preprocessing and gate."""
    import onnxruntime as ort
    p = frozen_paths()
    norm = json.loads(p["normaliser"].read_text())
    center = np.asarray(norm["center"], float)
    scale = np.asarray(norm["scale"], float)
    gate = ReliabilityGate(GateConfig.load(p["gate"]), norm["names"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(p["onnx"]), so,
                                providers=["CPUExecutionProvider"])
    return InferenceTap(InferencePipeline(onnx_infer(sess), center, scale, gate,
                                          FeatureSpec(), StreamConfig()))


def load_region(region_id: str = DEFAULT_REGION, store=MAP_STORE):
    """Return ``(region, error)``. A missing or invalid region is not fatal."""
    from maps.region import RegionError
    from navigation.routing import RoutingRegion
    d = Path(store) / "regions" / region_id
    if not d.is_dir():
        return None, f"map region {region_id!r} is not installed in {store}"
    try:
        return RoutingRegion.load(d), ""
    except (RegionError, OSError, ValueError) as e:
        return None, f"map region {region_id!r} failed to load: {e}"


def build_system(db_path, calibration, *, region_id: str = DEFAULT_REGION,
                 store=MAP_STORE, region=None, inference=None, clock=None,
                 batch_size: int = 50, flush_interval_s: float = 2.0,
                 common_frame_verified: bool = True, **recorder_kw) -> OfflineSystem:
    """Wire the whole offline stack. Degrades rather than raising on a bad map."""
    from navigation.session import OfflineNavigator
    from trips.store import TripRecorder

    tap = inference if inference is not None else build_inference()
    position = OfflinePositionPipeline(tap, calibration, MapPositionAdapter(),
                                       common_frame_verified=common_frame_verified)
    err = ""
    if region is None:
        region, err = load_region(region_id, store)
    navigator = OfflineNavigator(region, map_error=err) if region is not None else None
    kw = dict(recorder_kw)
    if clock is not None:
        kw["clock"] = clock
    recorder = TripRecorder(db_path, **kw)
    return OfflineSystem(position, navigator, recorder,
                         tap=tap if isinstance(tap, InferenceTap) else None,
                         batch_size=batch_size, flush_interval_s=flush_interval_s,
                         map_error=err)


def verify_frozen() -> dict:
    """Confirm the release artifacts this system depends on are unchanged."""
    import hashlib
    out = {"checked": 0, "mismatched": []}
    manifests = sorted(ROOT.glob("results/stage10_release_*/G2_OFFLINE_V1.sha256"))
    if not manifests:
        out["mismatched"].append("no G2_OFFLINE_V1 manifest found")
        return out
    m = manifests[-1]
    for line in m.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        p = ROOT / name
        if not p.exists():
            p = m.parent / name
        if not p.exists():
            out["mismatched"].append(f"{name}: missing")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        out["checked"] += 1
        if got != sha:
            out["mismatched"].append(name)
    out["ok"] = not out["mismatched"]
    out["checkpoint_sha256"] = hashlib.sha256(
        (G2_DIR / "best.pt").read_bytes()).hexdigest()
    out["checkpoint_frozen"] = out["checkpoint_sha256"] == G2_SHA
    return out
