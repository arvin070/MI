"""Frozen model and preprocessing manifest.

Everything a deployment needs in order to reproduce the research pipeline
exactly, plus the hashes that prove the artefacts have not moved. The manifest
is the contract: if a field here changes, the exported model is a different
model and Stage 4 has to be re-run.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class FrozenManifest:
    model_id: str
    stage: str
    created_utc: str
    artifacts: dict
    architecture: dict
    input_contract: dict
    output_contract: dict
    preprocessing: dict
    normaliser: dict
    provenance: dict
    environment: dict
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def write(self, path) -> str:
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=False)
        Path(path).write_text(payload + "\n")
        return sha256_bytes(payload.encode())


def build_manifest(run_dir, onnx_path=None, stage="stage4") -> FrozenManifest:
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text())
    norm = json.loads((run / "normaliser.json").read_text())
    from deploy.preprocess import FEATURE_ORDER, FeatureSpec

    spec = FeatureSpec(dt=float(cfg.get("window", {}).get("dt", 0.1)))
    names = cfg["channel_names"]
    if names != FEATURE_ORDER:
        raise ValueError(f"channel order drift: config {names} != deploy {FEATURE_ORDER}")
    if norm["names"] != FEATURE_ORDER:
        raise ValueError("normaliser channel order does not match the deploy contract")

    art = {"checkpoint": {"path": str(run / "best.pt"), "sha256": sha256_file(run / "best.pt")},
           "config": {"path": str(run / "config.json"), "sha256": sha256_file(run / "config.json")},
           "normaliser": {"path": str(run / "normaliser.json"),
                          "sha256": sha256_file(run / "normaliser.json")}}
    if onnx_path and Path(onnx_path).exists():
        art["onnx_fp32"] = {"path": str(onnx_path), "sha256": sha256_file(onnx_path),
                            "bytes": Path(onnx_path).stat().st_size}

    W = int(cfg["window"]["length"])
    C = int(cfg["n_channels"])
    return FrozenManifest(
        model_id=cfg["tag"], stage=stage,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        artifacts=art,
        architecture=dict(arch=cfg["arch"], **cfg["model"],
                          heads={k: v for k, v in cfg["heads"].items() if v is True},
                          causal="left-padded convolutions, unidirectional GRU, "
                                 "read-out at the final timestep only"),
        input_contract=dict(
            name="imu_window", shape=[1, C, W], dtype="float32", layout="channel-first",
            channel_order=FEATURE_ORDER,
            units=dict(ax="m/s^2", ay="m/s^2", az="m/s^2", gx="rad/s", gy="rad/s",
                       gz="rad/s", acc_mag="m/s^2", gyr_mag="rad/s", acc_vib="m/s^2",
                       gyr_vib="rad/s", acc_mag_slow="m/s^2", gyr_mag_slow="rad/s",
                       acc_jerk="m/s^3", vib_rate="m/s^2 per sample", dt_norm="dimensionless"),
            frame="raw phone body frame; no rotation is applied anywhere in the pipeline",
            sample_rate_hz=round(1.0 / spec.dt, 6),
            window_samples=W, window_seconds=round(W * spec.dt, 6),
            stride_samples_eval=int(cfg["window"]["eval_stride"]),
            normalisation="(x - center) / scale, then clipped to +-clip sigmas",
            gnss="never an input"),
        output_contract=dict(
            order=["speed_mps", "speed_sigma", "attitude_correction",
                   "motion_probabilities", "phone_reliability", "alignment_confidence"],
            active=["speed_mps", "speed_sigma"],
            placeholders=["attitude_correction", "motion_probabilities",
                          "phone_reliability", "alignment_confidence"],
            speed_mps=dict(dtype="float32", shape=[1], units="m/s",
                           transform="min(softplus(z), speed_max)", lower_bound=0.0,
                           speed_max=cfg["heads"].get("speed_max", 90.0)),
            speed_sigma=dict(dtype="float32", shape=[1], units="m/s",
                             transform="exp(0.5 * log_var)",
                             log_var="mid + half*tanh(z/half) with "
                                     f"lo={cfg['heads'].get('log_var_min', -8.0)}, "
                                     f"hi={cfg['heads'].get('log_var_max', 6.0)}",
                             lower_bound_exclusive=0.0),
            target_transform="none; the network predicts speed directly in m/s and "
                             "no inverse transform is applied at inference"),
        preprocessing=dict(
            dt_s=spec.dt, window=W, clip_sigmas=spec.clip,
            derived=dict(
                acc_mag="||a||", gyr_mag="||w||",
                acc_vib=f"EW std of ||a||, tau={spec.vib_tau_s}s, span={spec.span(spec.vib_tau_s)}, adjust=False, bias-corrected",
                gyr_vib=f"EW std of ||w||, tau={spec.vib_tau_s}s",
                acc_mag_slow=f"EW mean of ||a||, tau={spec.slow_tau_s}s, span={spec.span(spec.slow_tau_s)}",
                gyr_mag_slow=f"EW mean of ||w||, tau={spec.slow_tau_s}s",
                acc_jerk=f"(||a||_t - ||a||_(t-k)) / (k*dt), k={spec.jerk_lag}, zero-padded for the first k samples",
                vib_rate=f"acc_vib_t - acc_vib_(t-k), k={spec.jerk_lag}, zero-padded",
                dt_norm="dt / nominal_dt"),
            causality="every statistic depends on samples <= t; verified by prefix invariance",
            bias_correction="gyroscope start-up bias is estimated offline per segment in the "
                            "research pipeline and is NOT part of the exported graph"),
        normaliser=dict(center=norm["center"], scale=norm["scale"],
                        clip=norm.get("clip", 20.0), names=norm["names"],
                        fitted_on="training split only"),
        provenance=dict(
            lineage=["V2_cnngru_vib_moderate", "X3_combo_p50", "G2_gyro_p50"],
            initial_checkpoint=cfg.get("initial_checkpoint"),
            initial_checkpoint_sha256=cfg.get("initial_checkpoint_sha256"),
            continuation=cfg.get("continuation"), seed=cfg.get("seed"),
            split_protocol=cfg.get("protocol"),
            split_seed=cfg.get("split_seed", cfg.get("seed")),
            dataset=cfg.get("dataset"),
            augmentation_policy=cfg.get("augment"),
            retained_by="Stage 3 multi-seed stability study"),
        environment=dict(python=sys.version.split()[0], platform=platform.platform(),
                         torch=_ver("torch"), onnx=_ver("onnx"),
                         onnxruntime=_ver("onnxruntime"), numpy=_ver("numpy")),
        notes=["Stage 4 froze this model. No retraining, tuning, quantisation or "
               "pruning was performed.",
               "The exported graph contains the network only. Feature construction "
               "and normalisation are the client's responsibility and are specified "
               "in `preprocessing` and `normaliser`.",
               "Disabled heads emit fixed-size zero placeholders so the output "
               "signature never changes between builds."])


def _ver(mod: str) -> str:
    try:
        return __import__(mod).__version__
    except Exception:
        return "absent"
