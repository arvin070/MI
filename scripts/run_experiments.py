#!/usr/bin/env python3
"""Run the full experiment matrix: baselines, ablations and window sweep.

Every run shares the same split, seed, window, optimiser and epoch budget, so
the only thing that differs between two rows of a comparison table is the factor
being tested.  Runs execute as separate processes with a fixed thread count each
so that wall-clock time does not depend on how many happen to be running.

    python scripts/run_experiments.py --matrix baselines --jobs 4
    python scripts/run_experiments.py --matrix all --jobs 4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")

# shared budget: identical for every run in every matrix
# `patience` is deliberately larger than `epochs`, disabling early stopping, so
# every run in every table gets exactly the same number of gradient steps.  With
# patience below the epoch budget the runs stopped at different points and the
# ablation was no longer a controlled experiment: a head could look expensive
# purely because its run was cut short.  Checkpoint selection still happens on
# validation data, but now over an identical range for every model.
COMMON = [
    "window.stride=8", "window.eval_stride=8",
    "train.epochs=20", "train.patience=25", "train.num_workers=3",
    "torch_threads=3", "seed=1234",
]

SPEED_ONLY = ["heads.speed=true", "heads.uncertainty=false", "heads.attitude=false",
              "heads.motion=false", "heads.reliability=false", "loss.uncertainty=false"]

# ---------------------------------------------------------------------------
# B0-B5: architecture comparison, single-task speed, no uncertainty (PHASE 3-4)
# ---------------------------------------------------------------------------
BASELINES = {
    "B0_mlp":         ["arch=mlp", *SPEED_ONLY],
    "B1_cnn":         ["arch=cnn", *SPEED_ONLY],
    "B2_gru":         ["arch=gru", *SPEED_ONLY],
    "B3_cnn_gru":     ["arch=cnn_gru", *SPEED_ONLY],
    "B4_tcn":         ["arch=tcn", *SPEED_ONLY],
    "B5_transformer": ["arch=transformer", *SPEED_ONLY],
}

# ---------------------------------------------------------------------------
# A1-A7: component ablation (PHASE 12).  A1 and A2 are deliberately identical to
# B1 and B3 -- the ablation ladder starts from the architecture comparison
# rather than re-running the same configuration under a new name.
# ---------------------------------------------------------------------------
ABLATIONS = {
    "A3_cnngru_motion": ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=false",
                         "heads.motion=true", "heads.attitude=false",
                         "heads.reliability=false", "loss.uncertainty=false"],
    "A4_cnngru_unc":    ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=true",
                         "heads.motion=false", "heads.attitude=false",
                         "heads.reliability=false", "loss.uncertainty=true"],
    "A5_cnngru_unc_align": ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=true",
                            "heads.motion=false", "heads.attitude=true",
                            "heads.reliability=false", "loss.uncertainty=true",
                            "channels=[imu6,derived,aligned,timing]"],
    "A6_cnngru_unc_rel": ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=true",
                          "heads.motion=false", "heads.attitude=false",
                          "heads.reliability=true", "loss.uncertainty=true",
                          "augment.enabled=true"],
    "A7_full":          ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=true",
                         "heads.motion=true", "heads.attitude=true",
                         "heads.reliability=true", "loss.uncertainty=true",
                         "augment.enabled=true",
                         "channels=[imu6,derived,aligned,timing]"],
}

# ---------------------------------------------------------------------------
# window-length sweep, on the uncertainty-enabled CNN-GRU
# ---------------------------------------------------------------------------
WINDOWS = {
    f"W{sec}s": ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=true",
                 "heads.motion=false", "heads.attitude=false",
                 "heads.reliability=false", "loss.uncertainty=true",
                 f"window.length={n}"]
    for sec, n in [("1", 10), ("2", 20), ("3", 30), ("5", 50)]
}

# ---------------------------------------------------------------------------
# held-out-driver / vehicle / route protocols, using the full model
# ---------------------------------------------------------------------------
PROTOCOLS = {
    f"P_{p}": ["arch=cnn_gru", "heads.speed=true", "heads.uncertainty=true",
               "heads.motion=true", "heads.attitude=true", "heads.reliability=true",
               "loss.uncertainty=true", "augment.enabled=true",
               "channels=[imu6,derived,aligned,timing]", f"protocol={p}"]
    for p in ["unseen_driver_A", "unseen_driver_B", "unseen_vehicle_V", "unseen_route_Vw"]
}

MATRICES = {"baselines": BASELINES, "ablations": ABLATIONS,
            "windows": WINDOWS, "protocols": PROTOCOLS}
MATRICES["all"] = {**BASELINES, **ABLATIONS, **WINDOWS, **PROTOCOLS}


def run_one(tag: str, overrides: list[str], config: str, out_root: str) -> dict:
    out = Path(out_root) / tag
    log = out.with_suffix(".log")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "train.py"), "--config", config,
           "--tag", tag, "--out", str(out), "--set", *COMMON, *overrides]
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    dt = time.time() - t0
    res = {"tag": tag, "returncode": p.returncode, "seconds": dt,
           "log": str(log), "dir": str(out)}
    rp = out / "result.json"
    if rp.exists():
        res.update(json.load(open(rp)))
    print(f"  [{'ok ' if p.returncode == 0 else 'FAIL'}] {tag:22s} "
          f"{dt/60:5.1f} min  best_score={res.get('best_score', float('nan')):.4f}",
          flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="all", choices=sorted(MATRICES))
    ap.add_argument("--config", default="configs/multitask.yaml")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    matrix = MATRICES[args.matrix]
    if args.only:
        matrix = {k: v for k, v in matrix.items() if k in args.only}
    print(f"[experiments] matrix={args.matrix} runs={len(matrix)} jobs={args.jobs}")
    for k in matrix:
        print(f"    {k}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_one, tag, ov, args.config, args.out)
                for tag, ov in matrix.items()]
        results = [f.result() for f in futs]
    Path("results").mkdir(exist_ok=True)
    with open(f"results/experiments_{args.matrix}.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    ok = sum(r["returncode"] == 0 for r in results)
    print(f"[experiments] {ok}/{len(results)} succeeded in {(time.time()-t0)/60:.1f} min")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
