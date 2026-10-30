#!/usr/bin/env python3
"""Evaluate every trained checkpoint, then export and benchmark the best one.

    python scripts/run_evaluations.py --jobs 3

Runs `scripts/evaluate.py` for each directory under `checkpoints/`, adds stress
tests and plots for the full multi-task model, exports it to ONNX with a latency
benchmark, and finally regenerates `docs/RESULTS.md`.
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


def sh(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode


def evaluate(run: Path, stress: bool, plots: bool) -> dict:
    cmd = [PY, str(ROOT / "scripts" / "evaluate.py"), "--run", str(run)]
    if stress:
        cmd.append("--stress")
    if plots:
        cmd.append("--plots")
    t0 = time.time()
    rc = sh(cmd, ROOT / "results" / f"_eval_{run.name}.log")
    dt = time.time() - t0
    print(f"  [{'ok ' if rc == 0 else 'FAIL'}] eval {run.name:24s} {dt/60:5.1f} min"
          + ("  (+stress +plots)" if stress else ""), flush=True)
    return {"run": run.name, "rc": rc, "seconds": dt, "stress": stress}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--stress-runs", nargs="*", default=["A7_full"])
    ap.add_argument("--export-runs", nargs="*", default=["A7_full", "B3_cnn_gru"])
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args()

    runs = sorted(p for p in Path(args.checkpoints).iterdir()
                  if p.is_dir() and (p / "best.pt").exists())
    if not runs:
        print("[eval] no checkpoints found", file=sys.stderr)
        return 1
    print(f"[eval] {len(runs)} checkpoints; stress+plots on {args.stress_runs}")

    heavy = [r for r in runs if r.name in args.stress_runs]
    light = [r for r in runs if r.name not in args.stress_runs]
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(evaluate, r, False, False) for r in light]
        results += [f.result() for f in futs]
    for r in heavy:                       # stress runs get the whole machine
        results.append(evaluate(r, True, True))

    for name in args.export_runs:
        run = Path(args.checkpoints) / name
        if not (run / "best.pt").exists():
            continue
        rc = sh([PY, str(ROOT / "scripts" / "export_onnx.py"), "--run", str(run),
                 "--benchmark"], ROOT / "results" / f"_export_{name}.log")
        print(f"  [{'ok ' if rc == 0 else 'FAIL'}] export {name}", flush=True)
        results.append({"run": name, "rc": rc, "export": True})

    with open("results/evaluations.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    if not args.skip_report:
        rc = sh([PY, str(ROOT / "scripts" / "make_report.py")],
                ROOT / "results" / "_report.log")
        print(f"  [{'ok ' if rc == 0 else 'FAIL'}] make_report", flush=True)
    ok = sum(r["rc"] == 0 for r in results)
    print(f"[eval] {ok}/{len(results)} steps succeeded")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
