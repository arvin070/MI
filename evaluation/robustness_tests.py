"""Controlled robustness experiments.

Corruption is applied at **segment level to the raw six axes**, and every
derived channel is then recomputed from the corrupted stream — the same
treatment ``scripts/prepare_data.py`` gives the clean data.  Corrupting only the
window, or leaving derived channels untouched, would hand the model a clean view
of the signal it is supposed to be struggling with and make robustness look
better than it is.

The conditions map onto the brief's five feasible stress tests.  The sixth,
cross-domain transfer to Indian road data, is **not run**: no such dataset is
present, and the loader is written so it can be added without touching this
file.  Device generalisation is simulated, because IO-VNBD contains exactly one
handset; every device result is labelled accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from data.alignment import AlignConfig, online_alignment
from data.corruption import DEVICE_PROFILES, CorruptionSpec, apply_corruption
from data.preprocessing import FEATURE_GROUPS, PreprocConfig, causal_features
from data.windowing import WindowSpec, make_window_index

__all__ = ["StressView", "STRESS_CONDITIONS", "run_condition", "run_all",
           "movement_detection_metrics", "EQUIVALENT_CONDITIONS", "equivalence_note"]

#: Conditions that are the *same* corruption under different names.
#:
#: ``vibration`` and ``acc_noise`` are both zero-mean Gaussian noise added to the
#: accelerometer, so at equal standard deviation they are bit-identical, not two
#: independent physical failure modes -- verified by replaying both specs from
#: the same seed. The names survive because earlier stages recorded results under
#: them, but they must not be counted as separate evidence, and a family mean
#: that includes both double-counts one corruption.
#:
#: The gyroscope half of ``noise_*`` has no vibration counterpart, so
#: ``noise_mid``/``noise_high`` as a whole are *not* redundant -- only their
#: accelerometer component duplicates ``vibration_*`` at matching magnitude.
EQUIVALENT_CONDITIONS = {
    "vibration_mild": "acc_only_high",     # both are accelerometer sigma 0.5
}


def equivalence_note() -> str:
    return ("`vibration` and `acc_noise` are the same primitive: zero-mean Gaussian "
            "noise on the accelerometer. At equal sigma they produce bit-identical "
            "samples, so `vibration_mild` and `acc_only_high` are one condition "
            "reported twice, not two independent failure modes. Only the gyroscope "
            "component of the `noise_*` conditions is physically distinct from "
            "vibration.")


class StressView:
    """A test view whose raw stream has been degraded by a fixed specification."""

    def __init__(self, prep, seg_indices: list[int], spec: WindowSpec,
                 groups: list[str], normaliser, corruption: CorruptionSpec,
                 dt: float = 0.1):
        self.prep = prep
        self.spec = spec
        self.groups = list(groups)
        self.ch_idx = prep.channel_index(self.groups)
        self.ch_names = [prep.channel_names[i] for i in self.ch_idx]
        self.normaliser = normaliser
        self.pre_cfg = PreprocConfig(dt=dt)
        # Re-derive alignment with the *same* configuration the dataset was built
        # with, read from its metadata rather than from defaults: if
        # configs/data.yaml is changed, a stress test that quietly used different
        # smoothing constants would compare two different estimators.
        stored = (prep.meta.get("configs", {}) or {}).get("align", {})
        known = set(AlignConfig().__dict__)
        self.align_cfg = AlignConfig(**{k: v for k, v in stored.items() if k in known})
        self.align_cfg.dt = dt
        names = prep.channel_names
        abs_raw = [names.index(c) for c in ["ax", "ay", "az", "gx", "gy", "gz"]]
        abs_dt = names.index("dt_norm")

        segs = [prep.segments[i] for i in seg_indices]
        self.seg_starts = np.array([s["start_row"] for s in segs], np.int64)
        self.seg_stops = np.array([s["stop_row"] for s in segs], np.int64)

        # rebuild the channel block per segment, from the corrupted raw stream
        blocks, offsets, cur = [], [], 0
        self.move_mask = []
        for a, b in zip(self.seg_starts, self.seg_stops):
            block = np.asarray(prep.X[a:b], np.float64)
            acc = block[:, abs_raw[:3]]
            gyr = block[:, abs_raw[3:]]
            dts = block[:, abs_dt] * dt
            sp = CorruptionSpec(**{**corruption.__dict__,
                                   "seed": int(corruption.seed) + int(a) % 10_000})
            acc_c, gyr_c, dt_c, info = apply_corruption(acc, gyr, dts, sp)
            feats = causal_features(acc_c, gyr_c, self.pre_cfg)
            out = np.array(block[:, self.ch_idx], np.float32)
            # If the model consumes alignment channels, they must be re-derived
            # from the corrupted stream over the whole segment.  Leaving the
            # clean values in place would hand the model an undisturbed view of
            # the vehicle frame and understate every non-rotation degradation.
            # (Under a pure remount the re-derived values are unchanged anyway,
            # because the estimator is equivariant -- which is the point.)
            if any(c in self.ch_names for c in FEATURE_GROUPS["aligned"]):
                tr = online_alignment(acc_c, gyr_c, self.align_cfg)
                for nm, val in (("a_fwd", tr.a_fwd), ("a_left", tr.a_left),
                                ("a_up", tr.a_up), ("omega_up", tr.omega_up),
                                ("c_align_geo", tr.c_align)):
                    if nm in self.ch_names:
                        out[:, self.ch_names.index(nm)] = val
            for i, nm in enumerate(["ax", "ay", "az"]):
                if nm in self.ch_names:
                    out[:, self.ch_names.index(nm)] = acc_c[:, i]
            for i, nm in enumerate(["gx", "gy", "gz"]):
                if nm in self.ch_names:
                    out[:, self.ch_names.index(nm)] = gyr_c[:, i]
            for nm in FEATURE_GROUPS["derived"]:
                if nm in self.ch_names:
                    out[:, self.ch_names.index(nm)] = feats[nm]
            if "dt_norm" in self.ch_names:
                out[:, self.ch_names.index("dt_norm")] = dt_c / dt
            blocks.append(out)
            offsets.append((cur, cur + len(out), int(a)))
            self.move_mask.append(info["move_mask"])
            cur += len(out)
        self.X = np.concatenate(blocks, 0) if blocks else np.zeros((0, len(self.ch_idx)), np.float32)
        self.move_mask = np.concatenate(self.move_mask) if self.move_mask else np.zeros(0, bool)
        self.local_starts = np.array([o[0] for o in offsets], np.int64)
        self.local_stops = np.array([o[1] for o in offsets], np.int64)
        self.global_of_local = np.concatenate(
            [np.arange(o[2], o[2] + (o[1] - o[0])) for o in offsets]) if offsets \
            else np.zeros(0, np.int64)
        valid_global = prep.targets.get("v_valid")
        valid_local = valid_global[self.global_of_local] if valid_global is not None else None
        self.ends = make_window_index(self.local_starts, self.local_stops, spec,
                                      valid=valid_local)

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, i: int) -> dict:
        t = int(self.ends[i])
        W = self.spec.length
        x = self.X[t - W + 1: t + 1]
        if self.normaliser is not None:
            x = self.normaliser.transform(x)
        g = int(self.global_of_local[t])
        item = {"x": torch.from_numpy(np.ascontiguousarray(x.T, np.float32)),
                "idx": torch.tensor(g, dtype=torch.long),
                "moved": torch.tensor(float(self.move_mask[t]))}
        for k in ["v", "motion", "att", "c_phone"]:
            if k in self.prep.targets:
                arr = np.asarray(self.prep.targets[k][g])
                item[k] = (torch.tensor(int(arr), dtype=torch.long)
                           if arr.dtype.kind in "iu"
                           else torch.tensor(np.asarray(arr, np.float32)))
        return item


def _dev(name: str, **kw) -> CorruptionSpec:
    p = DEVICE_PROFILES[name]
    return CorruptionSpec(acc_noise=p["acc_nd"], gyr_noise=p["gyr_nd"],
                          acc_bias=p["acc_bias"], gyr_bias=p["gyr_bias"],
                          scale_err=p["scale"], misalign_deg=p["misalign_deg"],
                          quant=p["quant"], device=name, **kw)


#: name -> (specification, family).  Families group the summary tables.
STRESS_CONDITIONS: dict[str, tuple[CorruptionSpec, str]] = {
    "clean":               (CorruptionSpec(), "reference"),
    # 1. orientation
    "yaw+30":              (CorruptionSpec(yaw_deg=+30), "orientation"),
    "yaw-30":              (CorruptionSpec(yaw_deg=-30), "orientation"),
    "yaw+90_landscape":    (CorruptionSpec(yaw_deg=+90), "orientation"),
    "yaw+180":             (CorruptionSpec(yaw_deg=+180), "orientation"),
    "pitch+20":            (CorruptionSpec(pitch_deg=+20), "orientation"),
    "pitch-20":            (CorruptionSpec(pitch_deg=-20), "orientation"),
    "roll+20":             (CorruptionSpec(roll_deg=+20), "orientation"),
    "roll-20":             (CorruptionSpec(roll_deg=-20), "orientation"),
    "portrait_to_flat":    (CorruptionSpec(pitch_deg=+90), "orientation"),
    "random_pose":         (CorruptionSpec(yaw_deg=137, pitch_deg=-18, roll_deg=24), "orientation"),
    # 2. handset movement
    "handling_small":      (CorruptionSpec(move_prob=1.0, move_max_deg=30,
                                           move_duration_s=1.0), "movement"),
    "handling_large":      (CorruptionSpec(move_prob=1.0, move_max_deg=90,
                                           move_duration_s=2.0), "movement"),
    "pickup_and_remount":  (CorruptionSpec(move_prob=1.0, move_max_deg=120,
                                           move_duration_s=3.0), "movement"),
    # 3. sensor noise and faults
    "noise_low":           (CorruptionSpec(acc_noise=0.05, gyr_noise=0.005), "noise"),
    "noise_mid":           (CorruptionSpec(acc_noise=0.20, gyr_noise=0.020), "noise"),
    "noise_high":          (CorruptionSpec(acc_noise=0.50, gyr_noise=0.050), "noise"),
    "bias_drift":          (CorruptionSpec(acc_bias=0.30, gyr_bias=0.02,
                                           bias_walk=0.02), "noise"),
    "spikes":              (CorruptionSpec(spike_rate=0.5, spike_mag=20.0), "noise"),
    "saturation":          (CorruptionSpec(clip_level=11.0), "noise"),
    "dropout_5pct":        (CorruptionSpec(dropout_p=0.05), "sampling"),
    "dropout_20pct":       (CorruptionSpec(dropout_p=0.20), "sampling"),
    "burst_dropout_2s":    (CorruptionSpec(burst_drop_s=2.0), "sampling"),
    "timestamp_jitter":    (CorruptionSpec(jitter=0.30), "sampling"),
    # 4. road vibration
    # NOTE: vibration sigma 0.5 == acc_noise sigma 0.5 exactly; see
    # EQUIVALENT_CONDITIONS. Kept under this name for continuity with earlier
    # stages, but it is not independent evidence from `acc_only_high`.
    "vibration_mild":      (CorruptionSpec(vibration=0.5), "vibration"),
    "vibration_rough":     (CorruptionSpec(vibration=2.0), "vibration"),
    "vibration_severe":    (CorruptionSpec(vibration=5.0), "vibration"),
    # 5. simulated devices
    "device_good":         (_dev("good"), "device"),
    "device_typical":      (_dev("typical"), "device"),
    "device_poor":         (_dev("poor"), "device"),
    "device_very_poor":    (_dev("very_poor"), "device"),
}


@torch.no_grad()
def _predict(model, view, batch_size: int = 512, device: str = "cpu",
             max_batches: int = 0) -> dict[str, np.ndarray]:
    from torch.utils.data import DataLoader

    model.eval()
    dl = DataLoader(view, batch_size=batch_size, shuffle=False, num_workers=0)
    keys = ["v", "motion", "att", "c_phone", "moved"]
    acc: dict[str, list] = {k: [] for k in
                            ["mu", "sigma", "rel", "align", "att_pred", "motion_pred"] + keys}
    for i, b in enumerate(dl):
        if max_batches and i >= max_batches:
            break
        out = model(b["x"].to(device))
        acc["mu"].append(out.speed_mps.cpu().numpy())
        acc["sigma"].append(out.speed_sigma.cpu().numpy() if out.speed_sigma is not None
                            else np.full(len(b["x"]), np.nan))
        acc["rel"].append(out.phone_reliability.cpu().numpy()
                          if out.phone_reliability is not None else np.full(len(b["x"]), np.nan))
        acc["align"].append(out.alignment_confidence.cpu().numpy()
                            if out.alignment_confidence is not None else np.full(len(b["x"]), np.nan))
        acc["att_pred"].append(out.attitude_correction.cpu().numpy()
                               if out.attitude_correction is not None
                               else np.full((len(b["x"]), 3), np.nan))
        acc["motion_pred"].append(out.motion_logits.argmax(-1).cpu().numpy()
                                  if out.motion_logits is not None
                                  else np.full(len(b["x"]), -1))
        for k in keys:
            if k in b:
                acc[k].append(b[k].numpy())
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in acc.items()}


def run_condition(model, prep, seg_indices, spec: WindowSpec, groups, normaliser,
                  corruption: CorruptionSpec, device: str = "cpu",
                  max_batches: int = 0) -> dict[str, np.ndarray]:
    view = StressView(prep, seg_indices, spec, groups, normaliser, corruption,
                      dt=float(prep.meta.get("dt", 0.1)))
    return _predict(model, view, device=device, max_batches=max_batches)


def movement_detection_metrics(pred_motion: np.ndarray, moved: np.ndarray,
                               move_class: int = 7) -> dict:
    """Detection quality for injected handling events.

    Only the injected mask counts as positive: the heuristic ``phone_movement``
    label on clean data is itself unverified (IO-VNBD's handset barely moves),
    so scoring against it would measure agreement with a guess.
    """
    p = np.asarray(pred_motion) == move_class
    y = np.asarray(moved) > 0.5
    tp = int((p & y).sum())
    fp = int((p & ~y).sum())
    fn = int((~p & y).sum())
    tn = int((~p & ~y).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"n_positive": int(y.sum()), "n": int(len(y)),
            "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def run_all(model, prep, seg_indices, spec: WindowSpec, groups, normaliser,
            conditions: dict | None = None, device: str = "cpu",
            max_batches: int = 0, verbose: bool = True) -> dict[str, dict]:
    """Evaluate every stress condition and return raw predictions per condition."""
    conditions = conditions or STRESS_CONDITIONS
    out: dict[str, dict] = {}
    for name, (corr, family) in conditions.items():
        res = run_condition(model, prep, seg_indices, spec, groups, normaliser,
                            corr, device=device, max_batches=max_batches)
        res["family"] = family
        out[name] = res
        if verbose:
            e = np.abs(res["mu"] - res["v"])
            print(f"    {name:22s} ({family:11s}) n={len(e):6d} "
                  f"RMSE={np.sqrt((e**2).mean()):6.3f} "
                  f"C_phone={np.nanmean(res['rel']):.3f}", flush=True)
    return out
