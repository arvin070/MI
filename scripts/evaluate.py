#!/usr/bin/env python3
"""Evaluate a trained checkpoint: metrics, stress tests, plots.

    python scripts/evaluate.py --run checkpoints/A7_full
    python scripts/evaluate.py --run checkpoints/A7_full --stress --plots

Writes ``results/<tag>/`` with a metrics JSON, markdown tables and, with
``--plots``, the calibration / reliability / confusion figures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset import PreparedDataset, WindowView  # noqa: E402
from data.preprocessing import Normaliser  # noqa: E402
from data.splits import make_split  # noqa: E402
from data.windowing import WindowSpec  # noqa: E402
from evaluation.attitude_metrics import attitude_metrics, improvement_over_identity  # noqa: E402
from evaluation.motion_metrics import (  # noqa: E402
    confusion_pairs, format_confusion, motion_metrics,
)
from evaluation.reliability_metrics import (  # noqa: E402
    covariance_consistency, reliability_vs_error,
)
from evaluation.robustness_tests import (  # noqa: E402
    STRESS_CONDITIONS, movement_detection_metrics, run_all,
)
from evaluation.speed_metrics import (  # noqa: E402
    by_group, by_speed_bin, speed_metrics, trivial_baselines,
)
from evaluation.uncertainty_metrics import (  # noqa: E402
    calibration_curve, constant_sigma_reference, reliability_bins,
    uncertainty_metrics,
)
from models import build_model, count_params  # noqa: E402
from models.heads import HeadConfig  # noqa: E402
from models.reliability import ReliabilityMapping  # noqa: E402


def resolve_groups(channels: list[str]) -> list[str]:
    """Accept either feature-group names or an explicit channel list.

    A config may name groups (``["imu6", "derived"]``) or spell out individual
    channels; older checkpoints in this repository stored the expanded list.
    Both are mapped back to the group form that :class:`WindowView` consumes, so
    a checkpoint stays loadable regardless of which was written.
    """
    from data.preprocessing import FEATURE_GROUPS

    if all(c in FEATURE_GROUPS for c in channels):
        return list(channels)
    want = set(channels)
    groups = [g for g, cols in FEATURE_GROUPS.items() if want.issuperset(cols)]
    covered = {c for g in groups for c in FEATURE_GROUPS[g]}
    missing = want - covered
    if missing:
        raise ValueError(f"channels {sorted(missing)} belong to no feature group")
    # preserve the canonical group order so the channel order matches training
    order = list(FEATURE_GROUPS)
    return sorted(groups, key=order.index)


def channel_count(cfg: dict) -> int:
    """Number of input channels a checkpoint was trained with.

    Configs written at different points in this project's history record the
    input either as feature-group names or as the expanded channel list, and the
    older ones do not store the count at all.  Resolving all three keeps every
    checkpoint loadable.
    """
    from data.preprocessing import FEATURE_GROUPS

    n = cfg.get("n_channels")
    if n:
        return int(n)
    names = cfg.get("channel_names")
    if names:
        return len(names)
    return sum(len(FEATURE_GROUPS[g]) for g in resolve_groups(list(cfg["channels"])))


def load_run(run_dir: str | Path, which: str = "best"):
    """Rebuild a model and its input pipeline from a checkpoint directory."""
    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or json.load(open(run_dir / "config.json"))
    prep = PreparedDataset.load(cfg["dataset"])
    norm = Normaliser.from_dict(json.load(open(run_dir / "normaliser.json")))
    spec = WindowSpec(length=int(cfg["window"]["length"]),
                      stride=int(cfg["window"].get("eval_stride", 1)),
                      dt=float(prep.meta.get("dt", 0.1)))
    head_cfg = HeadConfig(**cfg.get("heads", {}))
    model = build_model(cfg["arch"], channel_count(cfg), spec.length, head_cfg,
                        **cfg.get("model", {}))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, prep, norm, spec, head_cfg


@torch.no_grad()
def predict(model, view, batch_size: int = 512) -> dict[str, np.ndarray]:
    from torch.utils.data import DataLoader

    dl = DataLoader(view, batch_size=batch_size, shuffle=False, num_workers=4)
    cols: dict[str, list] = {}

    def add(k, v):
        cols.setdefault(k, []).append(v)

    for b in dl:
        out = model(b["x"])
        n = len(b["x"])
        add("mu", out.speed_mps.numpy())
        add("sigma", out.speed_sigma.numpy() if out.speed_sigma is not None
            else np.full(n, np.nan))
        add("rel", out.phone_reliability.numpy() if out.phone_reliability is not None
            else np.full(n, np.nan))
        add("align", out.alignment_confidence.numpy()
            if out.alignment_confidence is not None else np.full(n, np.nan))
        add("att_pred", out.attitude_correction.numpy()
            if out.attitude_correction is not None else np.full((n, 3), np.nan))
        add("motion_pred", out.motion_logits.argmax(-1).numpy()
            if out.motion_logits is not None else np.full(n, -1))
        for k in ["v", "motion", "att", "c_phone", "idx"]:
            if k in b:
                add(k, b[k].numpy())
    return {k: np.concatenate(v) for k, v in cols.items()}


def _recovery_stats(r: dict, spec) -> dict:
    """How long confidence takes to come back after an injected handling event.

    Windows within a segment are consecutive, so the run of ``moved`` flags marks
    the disturbance and the samples after it show the recovery.  A run that never
    returns to 90% of its pre-event level within the remaining data is reported
    as unrecovered rather than being silently dropped, since "confidence never
    came back" is the operationally important outcome.
    """
    moved = np.asarray(r["moved"]) > 0.5
    rel = np.asarray(r["rel"], float)
    if not moved.any() or not np.isfinite(rel).any():
        return {"n_events": 0}
    dt = spec.stride * spec.dt          # seconds between consecutive windows
    d = np.diff(np.concatenate([[0], moved.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    times, drops, unrecovered = [], [], 0
    for a, b in zip(starts, stops):
        pre = rel[max(0, a - 40): a]
        post = rel[b:]
        if pre.size < 5 or post.size < 5 or not np.isfinite(pre).any():
            continue
        base = float(np.nanmean(pre))
        during = rel[a:b]
        if np.isfinite(during).any():
            drops.append(base - float(np.nanmean(during)))
        idx = np.flatnonzero(post >= 0.9 * base)
        if idx.size:
            times.append(float(idx[0] * dt))
        else:
            unrecovered += 1
    return {"n_events": int(len(starts)),
            "median_recovery_s": float(np.median(times)) if times else float("nan"),
            "p90_recovery_s": float(np.percentile(times, 90)) if times else float("nan"),
            "mean_confidence_drop": float(np.mean(drops)) if drops else float("nan"),
            "n_unrecovered": int(unrecovered),
            "window_step_s": float(dt)}


def core_metrics(P: dict, prep, cfg, split_rows_train: np.ndarray) -> dict:
    names = prep.meta["motion_classes"]
    res: dict = {}
    res["speed"] = speed_metrics(P["mu"], P["v"])
    res["speed_by_bin"] = by_speed_bin(P["mu"], P["v"])
    if "motion" in P:
        res["speed_by_motion_true"] = by_group(P["mu"], P["v"], P["motion"], names)
    res["trivial_baselines"] = trivial_baselines(prep.targets["v"][split_rows_train], P["v"])

    if np.isfinite(P["sigma"]).any():
        res["uncertainty"] = uncertainty_metrics(P["mu"], P["sigma"], P["v"])
        res["uncertainty_constant_ref"] = constant_sigma_reference(P["mu"], P["v"])
        res["calibration_curve"] = calibration_curve(P["mu"], P["sigma"], P["v"])
        res["sigma_vs_error_bins"] = reliability_bins(P["sigma"], np.abs(P["mu"] - P["v"]))
    if P["motion_pred"][0] >= 0 and "motion" in P:
        mm = motion_metrics(P["motion"], P["motion_pred"], names)
        res["motion"] = mm
        res["motion_critical_pairs"] = confusion_pairs(
            np.array(mm["confusion_matrix"]), names)
    if np.isfinite(P["att_pred"]).any() and "att" in P:
        res["attitude"] = improvement_over_identity(P["att_pred"], P["att"])
    if np.isfinite(P["rel"]).any():
        ae = np.abs(P["mu"] - P["v"])
        res["reliability"] = reliability_vs_error(P["rel"], ae)
        mapping = ReliabilityMapping().fit(P["rel"], ae)
        if np.isfinite(P["sigma"]).any():
            res["reliability_covariance"] = covariance_consistency(
                P["rel"], P["sigma"], ae, mapping)
        res["reliability_mapping"] = {"lambda": mapping.lam, "power": mapping.power}
    return res


def make_plots(P: dict, res: dict, out_dir: Path, tag: str, names: list[str]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    # 1. predicted vs true speed
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    k = np.random.default_rng(0).choice(len(P["v"]), min(20000, len(P["v"])), replace=False)
    ax[0].hexbin(P["v"][k] * 3.6, P["mu"][k] * 3.6, gridsize=60, mincnt=1, cmap="viridis")
    lim = [0, max(P["v"].max(), P["mu"].max()) * 3.6 * 1.02]
    ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set(xlabel="true speed (km/h)", ylabel="predicted (km/h)",
              title=f"{tag}: speed", xlim=lim, ylim=lim)
    e = P["mu"] - P["v"]
    ax[1].hist(e, bins=120, color="steelblue")
    ax[1].set(xlabel="error (m/s)", ylabel="count",
              title=f"MAE {res['speed']['mae']:.2f}  RMSE {res['speed']['rmse']:.2f}")
    fig.tight_layout()
    p = out_dir / f"{tag}_speed.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    made.append(str(p))

    # 2. calibration + sigma-vs-error
    if "calibration_curve" in res:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        cc = res["calibration_curve"]
        ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        ax[0].plot(cc["nominal"], cc["empirical"], "o-", label="model")
        u = res["uncertainty"]
        ax[0].set(xlabel="nominal coverage", ylabel="empirical coverage",
                  title=f"calibration (ECE {u['ece_coverage']:.3f}, "
                        f"E[z2] {u['z2_mean']:.2f})")
        ax[0].legend()
        b = res["sigma_vs_error_bins"]["bins"]
        if b:
            ms = [r["mean_sigma"] for r in b]
            rm = [r["rmse"] for r in b]
            ax[1].plot(ms, rm, "o-", label="observed")
            hi = max(max(ms), max(rm))
            ax[1].plot([0, hi], [0, hi], "k--", lw=1, label="ideal")
            ax[1].set(xlabel="predicted sigma (m/s)", ylabel="realised RMSE (m/s)",
                      title=f"sharpness / discrimination "
                            f"(rho {res['sigma_vs_error_bins']['spearman']:.2f})")
            ax[1].legend()
        fig.tight_layout()
        p = out_dir / f"{tag}_calibration.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        made.append(str(p))

    # 3. reliability vs error
    if "reliability" in res:
        rows = [r for r in res["reliability"]["bins"] if "rmse" in r]
        if rows:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            ax.bar([r["bin"] for r in rows], [r["rmse"] for r in rows], color="darkorange")
            for i, r in enumerate(rows):
                ax.text(i, r["rmse"], f"n={r['n']}", ha="center", va="bottom", fontsize=8)
            ax.set(xlabel="predicted C_phone", ylabel="speed RMSE (m/s)",
                   title=f"{tag}: reliability vs error "
                         f"(rho {res['reliability']['spearman_c_vs_err']:.2f})")
            fig.tight_layout()
            p = out_dir / f"{tag}_reliability.png"
            fig.savefig(p, dpi=120)
            plt.close(fig)
            made.append(str(p))

    # 4. confusion matrix
    if "motion" in res:
        cm = np.array(res["motion"]["confusion_matrix"], float)
        s = cm.sum(1, keepdims=True)
        cmn = np.divide(cm, s, out=np.zeros_like(cm), where=s > 0)
        fig, ax = plt.subplots(figsize=(7.2, 6))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                if cmn[i, j] > 0.005:
                    ax.text(j, i, f"{cmn[i,j]*100:.0f}", ha="center", va="center",
                            fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
        ax.set(xlabel="predicted", ylabel="true",
               title=f"{tag}: motion (acc {res['motion']['accuracy']:.3f}, "
                     f"macro-F1 {res['motion']['macro_f1']:.3f})")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        p = out_dir / f"{tag}_confusion.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        made.append(str(p))
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="best")
    ap.add_argument("--split", default="test")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--stress-max-batches", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(12)
    model, cfg, prep, norm, spec, head_cfg = load_run(args.run, args.which)
    tag = cfg.get("tag", Path(args.run).name)
    out_dir = Path(args.out or f"results/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # `split_seed` falls back to `seed`, so checkpoints written before the two
    # were separated resolve to exactly the split they trained on.
    split = make_split(prep.segments, cfg.get("protocol", "primary"),
                       seed=int(cfg.get("split_seed", cfg.get("seed", 1234))))
    groups = resolve_groups(list(cfg["channels"]))
    view = WindowView(prep, split[args.split], spec, groups,
                      normaliser=norm, context=int(cfg.get("context", 120)))
    train_rows = np.concatenate([
        np.arange(prep.segments[i]["start_row"], prep.segments[i]["stop_row"])
        for i in split["train"]])

    print(f"[eval] {tag}: {len(view):,} {args.split} windows, "
          f"{count_params(model):,} params, protocol={cfg.get('protocol','primary')}")
    P = predict(model, view)
    res = core_metrics(P, prep, cfg, train_rows)
    res["meta"] = {"tag": tag, "arch": cfg["arch"], "protocol": cfg.get("protocol"),
                   "channels": groups, "window": spec.length,
                   "window_s": spec.seconds, "n_params": count_params(model),
                   "split": args.split, "n_windows": len(view),
                   "heads": head_cfg.active()}
    s = res["speed"]
    print(f"       speed  MAE {s['mae']:.3f}  RMSE {s['rmse']:.3f}  "
          f"p95 {s['p95_ae']:.3f}  R2 {s['r2']:.3f}")
    if "uncertainty" in res:
        u = res["uncertainty"]
        print(f"       uncert NLL {u['nll']:.3f} (const-sigma ref "
              f"{res['uncertainty_constant_ref']['nll']:.3f})  E[z2] {u['z2_mean']:.2f}  "
              f"ECE {u['ece_coverage']:.3f}  rho {u['spearman_sigma_vs_abs_err']:.3f}")
    if "motion" in res:
        print(f"       motion acc {res['motion']['accuracy']:.3f}  "
              f"macro-F1 {res['motion']['macro_f1']:.3f}")
    if "attitude" in res:
        a = res["attitude"]
        print(f"       attitude geodesic {a['model']['geodesic_mae']:.1f} deg vs "
              f"identity {a['identity_baseline']['geodesic_mae']:.1f} deg "
              f"({a.get('improvement_geodesic_mae_pct', 0):+.1f}%)")
    if "reliability" in res:
        r = res["reliability"]
        print(f"       reliability rho {r['spearman_c_vs_err']:.3f}  "
              f"monotone={r['monotone_decreasing']}  "
              f"low/high RMSE ratio {r['rmse_ratio_low_to_high']:.2f}")

    if args.stress:
        print("[eval] stress conditions:")
        raw = run_all(model, prep, split[args.split], spec, groups,
                      norm, max_batches=args.stress_max_batches)
        stress: dict[str, dict] = {}
        base = raw["clean"]
        for name, r in raw.items():
            ae = np.abs(r["mu"] - r["v"])
            entry = {"family": r["family"], "n": int(len(ae)),
                     "speed": speed_metrics(r["mu"], r["v"]),
                     "c_phone_mean": float(np.nanmean(r["rel"])),
                     "sigma_mean": float(np.nanmean(r["sigma"]))}
            if np.isfinite(r["sigma"]).any():
                entry["uncertainty"] = uncertainty_metrics(r["mu"], r["sigma"], r["v"])
            if r["family"] == "movement" and r["moved"].any():
                entry["movement_detection"] = movement_detection_metrics(
                    r["motion_pred"], r["moved"])
                entry["c_phone_during_event"] = float(np.nanmean(r["rel"][r["moved"] > 0.5]))
                entry["c_phone_outside_event"] = float(np.nanmean(r["rel"][r["moved"] <= 0.5]))
                entry["recovery"] = _recovery_stats(r, spec)
            entry["degradation_vs_clean"] = {
                "rmse_ratio": float(entry["speed"]["rmse"]
                                    / max(speed_metrics(base["mu"], base["v"])["rmse"], 1e-9)),
                "c_phone_delta": float(entry["c_phone_mean"] - np.nanmean(base["rel"])),
            }
            stress[name] = entry
        res["stress"] = stress

    if args.plots:
        res["plots"] = make_plots(P, res, out_dir, tag, prep.meta["motion_classes"])
        print(f"[eval] plots: {len(res['plots'])}")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    np.savez_compressed(out_dir / "predictions.npz",
                        **{k: v for k, v in P.items()})
    print(f"[eval] wrote {out_dir}/metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
