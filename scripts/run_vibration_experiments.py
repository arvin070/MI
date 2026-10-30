#!/usr/bin/env python3
"""Run vibration robustness experiment matrix: mild, moderate, strong, mixed.

Trains controlled vibration-augmented variants of the baseline CNN-GRU model,
evaluates them with full stress tests, compares against baseline A4_cnngru_unc,
and outputs comparative performance tables and JSON results.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")

COMMON = [
    "arch=cnn_gru",
    "heads.speed=true",
    "heads.uncertainty=true",
    "heads.attitude=false",
    "heads.motion=false",
    "heads.reliability=false",
    "loss.uncertainty=true",
    "loss.lambda_speed=1.0",
    "loss.nll_beta=0.5",
    "loss.nll_warmup_steps=800",
    "channels=[imu6,derived,timing]",
    "window.length=30",
    "window.stride=8",
    "window.eval_stride=8",
    "train.epochs=20",
    "train.patience=25",
    "train.batch_size=256",
    "train.lr=3.0e-3",
    "train.weight_decay=1.0e-4",
    "train.grad_clip=1.0",
    "train.num_workers=2",
    "torch_threads=3",
    "seed=1234",
    "protocol=primary",
    "augment.enabled=true",
    "augment.p_clean=0.5",
    "augment.p_rotate=0.35",
    "augment.p_noise=0.35",
    "augment.p_dropout=0.15",
    "augment.p_spike=0.10",
    "augment.p_move=0.12",
    "augment.p_device=0.25",
]

VIBRATION_VARIANTS = {
    "V1_cnngru_vib_mild": [
        *COMMON,
        "augment.p_vibration=0.35",
        "augment.vibration_min=0.1",
        "augment.vibration_max=1.0",
    ],
    "V2_cnngru_vib_moderate": [
        *COMMON,
        "augment.p_vibration=0.35",
        "augment.vibration_min=0.5",
        "augment.vibration_max=2.5",
    ],
    "V3_cnngru_vib_strong": [
        *COMMON,
        "augment.p_vibration=0.40",
        "augment.vibration_min=1.5",
        "augment.vibration_max=5.0",
    ],
    "V4_cnngru_vib_mixed": [
        *COMMON,
        "augment.p_vibration=0.40",
        "augment.vibration_min=0.1",
        "augment.vibration_max=5.0",
    ],
}


def train_one(tag: str, overrides: list[str], config: str, out_root: str) -> dict:
    out = Path(out_root) / tag
    log = out.with_suffix(".log")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "train.py"), "--config", config,
           "--tag", tag, "--out", str(out), "--set", *overrides]
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    dt = time.time() - t0
    res = {"tag": tag, "returncode": p.returncode, "seconds": dt,
           "log": str(log), "dir": str(out)}
    rp = out / "result.json"
    if rp.exists():
        res.update(json.load(open(rp)))
    print(f"  [{'ok ' if p.returncode == 0 else 'FAIL'}] {tag:24s} "
          f"{dt/60:5.1f} min  best_score={res.get('best_score', float('nan')):.4f}",
          flush=True)
    return res


def eval_one(tag: str, ckpt_dir: str, out_dir: str) -> dict:
    cmd = [PY, str(ROOT / "scripts" / "evaluate.py"),
           "--run", str(Path(ckpt_dir) / tag),
           "--out", str(Path(out_dir) / tag),
           "--stress"]
    log = Path(out_dir) / f"_eval_{tag}.log"
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    dt = time.time() - t0
    res = {"tag": tag, "returncode": p.returncode, "seconds": dt, "log": str(log)}
    print(f"  [eval {'ok ' if p.returncode == 0 else 'FAIL'}] {tag:24s} {dt:5.1f}s", flush=True)
    return res


def collate_metrics(runs: list[str], results_dir: str = "results") -> dict:
    out = {}
    rdir = Path(results_dir)
    for tag in runs:
        mp = rdir / tag / "metrics.json"
        if not mp.exists():
            print(f"Warning: {mp} does not exist!")
            continue
        data = json.load(open(mp))
        sp = data["speed"]
        unc = data.get("uncertainty", {})
        stress = data.get("stress", {})

        vib_mild = stress.get("vibration_mild", {}).get("speed", {}).get("rmse", float("nan"))
        vib_rough = stress.get("vibration_rough", {}).get("speed", {}).get("rmse", float("nan"))
        vib_sev = stress.get("vibration_severe", {}).get("speed", {}).get("rmse", float("nan"))

        clean_rmse = sp["rmse"]
        deg_mild = vib_mild / max(clean_rmse, 1e-6)
        deg_rough = vib_rough / max(clean_rmse, 1e-6)
        deg_sev = vib_sev / max(clean_rmse, 1e-6)
        mean_vib_rmse = float(np.mean([vib_mild, vib_rough, vib_sev]))
        mean_vib_deg = float(np.mean([deg_mild, deg_rough, deg_sev]))

        out[tag] = {
            "clean_rmse": clean_rmse,
            "clean_mae": sp["mae"],
            "clean_p95": sp["p95_ae"],
            "clean_r2": sp["r2"],
            "unc_nll": unc.get("nll", float("nan")),
            "unc_z2": unc.get("z2_mean", float("nan")),
            "unc_ece": unc.get("ece_coverage", float("nan")),
            "unc_rho": unc.get("spearman_sigma_vs_abs_err", float("nan")),
            "vib_mild_rmse": vib_mild,
            "vib_rough_rmse": vib_rough,
            "vib_severe_rmse": vib_sev,
            "vib_mean_rmse": mean_vib_rmse,
            "deg_mild_ratio": deg_mild,
            "deg_rough_ratio": deg_rough,
            "deg_severe_ratio": deg_sev,
            "deg_mean_ratio": mean_vib_deg,
            "stress_summary": {
                name: {
                    "rmse": s.get("speed", {}).get("rmse"),
                    "ratio": s.get("degradation_vs_clean", {}).get("rmse_ratio")
                }
                for name, s in stress.items()
            }
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/multitask.yaml")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--results", default="results")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    matrix = VIBRATION_VARIANTS
    if args.only:
        matrix = {k: v for k, v in matrix.items() if k in args.only}

    print(f"[vibration_experiments] matrix={len(matrix)} runs, jobs={args.jobs}")
    for k in matrix:
        print(f"    {k}")

    if not args.eval_only:
        t0 = time.time()
        print("\n=== Stage 1: Training Variants ===")
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(train_one, tag, ov, args.config, args.out)
                    for tag, ov in matrix.items()]
            train_results = [f.result() for f in futs]
        print(f"Training completed in {(time.time()-t0)/60:.1f} min")

    print("\n=== Stage 2: Stress Evaluation ===")
    all_runs = ["A4_cnngru_unc"] + list(matrix.keys())
    for tag in all_runs:
        eval_one(tag, args.out, args.results)

    print("\n=== Stage 3: Summary and Comparison ===")
    collated = collate_metrics(all_runs, args.results)
    
    # Print comparison table
    print("\n" + "=" * 115)
    print(f"{'Run':<25} | {'Clean RMSE':<10} | {'Clean MAE':<10} | {'E[z^2]':<8} | {'Mild (0.5)':<10} | {'Rough (2.0)':<11} | {'Severe (5.0)':<12} | {'Mean Degr':<9}")
    print("=" * 115)
    for tag, m in collated.items():
        print(f"{tag:<25} | {m['clean_rmse']:<10.3f} | {m['clean_mae']:<10.3f} | {m['unc_z2']:<8.2f} | {m['vib_mild_rmse']:<10.3f} | {m['vib_rough_rmse']:<11.3f} | {m['vib_severe_rmse']:<12.3f} | {m['deg_mean_ratio']:<9.2f}x")
    print("=" * 115)

    summary_file = Path(args.results) / "vibration_experiments.json"
    with open(summary_file, "w") as f:
        json.dump(collated, f, indent=2, default=float)
    print(f"\nWrote results to {summary_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
