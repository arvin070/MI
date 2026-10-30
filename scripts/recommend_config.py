#!/usr/bin/env python3
"""Derive the recommended deployment configuration from the measured results.

    python scripts/recommend_config.py

Reads every evaluated run and picks a configuration on stated, checkable rules
rather than on preference.  Writes ``configs/recommended.yaml`` with the
justification inline, so the choice can be audited against the numbers that
produced it and re-derived whenever the results change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def g(d: dict, *path, default=float("nan")):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load(results_dir: Path, ckpt_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(results_dir.glob("*/metrics.json")):
        m = json.load(open(p))
        rp = ckpt_dir / p.parent.name / "config.json"
        if rp.exists():
            m["run_config"] = json.load(open(rp))
        out[p.parent.name] = m
    return out


#: outputs the system is specified to produce.  A configuration that cannot
#: emit these is not a candidate however accurate its speed is, because the
#: navigation filter it feeds needs the covariance and the reliability signal.
REQUIRED_OUTPUTS = ["speed", "uncertainty", "motion", "reliability"]


def choose(runs: dict[str, dict], tolerance: float = 0.03,
           required: list[str] | None = None) -> dict:
    """Pick the configuration to deploy, and record why.

    Lowest RMSE is the wrong criterion on its own.  The deliverable is specified
    to emit a speed, a calibrated sigma, a motion state and a phone-reliability
    score; a model that is more accurate but emits only a speed does not meet
    the specification, and choosing it would quietly redefine the task.

    So the rule is: **first** restrict to configurations that produce the
    required outputs, then take the most accurate of those, breaking ties on
    calibration.  The accuracy given up relative to the unconstrained best is
    reported rather than hidden — that number is the real cost of the extra
    outputs, and it is the one a reader needs to judge the trade.
    """
    required = list(required if required is not None else REQUIRED_OUTPUTS)
    prim = {k: v for k, v in runs.items()
            if g(v, "meta", "protocol", default="primary") == "primary"}
    if not prim:
        raise SystemExit("no primary-protocol runs evaluated yet")

    rmse = {k: g(v, "speed", "rmse") for k, v in prim.items()}
    best_rmse = min(x for x in rmse.values() if np.isfinite(x))
    best_tag = min(prim, key=lambda k: rmse[k])

    def heads_of(tag: str) -> set:
        return set(g(prim[tag], "meta", "heads", default=[]) or [])

    eligible = {k: v for k, v in prim.items()
                if np.isfinite(rmse[k]) and set(required).issubset(heads_of(k))}
    if not eligible:
        raise SystemExit(
            f"no evaluated run emits the required outputs {required}; "
            f"available head sets: "
            f"{sorted({tuple(sorted(heads_of(k))) for k in prim})}")

    elig_best = min(rmse[k] for k in eligible)
    within = {k: v for k, v in eligible.items()
              if rmse[k] <= elig_best * (1 + tolerance)}

    def score(tag: str) -> tuple:
        u = within[tag].get("uncertainty") or {}
        cal = abs(np.log(u["z2_mean"])) if u.get("z2_mean", 0) > 0 else 9.0
        return (cal, rmse[tag])

    pick = sorted(within, key=score)[0]

    # window length: shortest within tolerance of the best window result
    wins = {k: v for k, v in prim.items() if k.startswith("W")}
    win_choice = None
    if wins:
        wb = min(rmse[k] for k in wins)
        ok = [k for k in wins if rmse[k] <= wb * (1 + tolerance)]
        win_choice = min(ok, key=lambda k: g(prim[k], "meta", "window_s", default=1e9))

    return {
        "pick": pick,
        "pick_heads": sorted(heads_of(pick)),
        "required_outputs": required,
        "lowest_rmse_run": best_tag,
        "lowest_rmse": best_rmse,
        "lowest_rmse_heads": sorted(heads_of(best_tag)),
        "pick_rmse": rmse[pick],
        "cost_of_required_outputs_pct": float(
            100 * (rmse[pick] - best_rmse) / max(best_rmse, 1e-9)),
        "n_eligible": len(eligible),
        "tolerance": tolerance,
        "candidates": {k: {"rmse": rmse[k],
                           "heads": g(prim[k], "meta", "heads", default=[]),
                           "z2": g(prim[k], "uncertainty", "z2_mean")}
                       for k in sorted(within, key=lambda k: rmse[k])},
        "window_choice": win_choice,
        "window_s": g(prim[win_choice], "meta", "window_s") if win_choice else None,
        "all_rmse": {k: rmse[k] for k in sorted(prim, key=lambda k: rmse[k])},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--out", default="configs/recommended.yaml")
    ap.add_argument("--tolerance", type=float, default=0.03)
    args = ap.parse_args()

    runs = load(Path(args.results), Path(args.checkpoints))
    if not runs:
        print("[recommend] no evaluated runs found", file=sys.stderr)
        return 1
    d = choose(runs, args.tolerance)
    base = runs[d["pick"]].get("run_config")
    if base is None:
        print(f"[recommend] {d['pick']} has no stored config", file=sys.stderr)
        return 1

    cfg = {k: v for k, v in base.items()
           if k not in ("tag", "n_params", "split_info", "channel_names", "n_channels")}
    cfg["tag"] = "recommended"
    if d["window_choice"] and d["window_s"]:
        cfg.setdefault("window", {})["length"] = int(round(d["window_s"] / 0.1))

    header = [
        "# Recommended deployment configuration.",
        "#",
        "# GENERATED by scripts/recommend_config.py from results/*/metrics.json.",
        "# Do not hand-edit: rerun the script after any change to the results so",
        "# the choice and the numbers behind it cannot drift apart.",
        "#",
        f"# Chosen run: {d['pick']}  (test speed RMSE {d['pick_rmse']:.3f} m/s)",
        f"# Outputs: {', '.join(d['pick_heads'])}",
        "#",
        "# Selection rule: restrict to configurations that emit the required",
        f"# outputs {d['required_outputs']}, then take the most accurate,",
        "# breaking ties on calibration. Lowest RMSE alone is the wrong criterion:",
        "# a model that is more accurate but reports no uncertainty and no phone",
        "# reliability does not meet the specification, and choosing it would",
        "# quietly redefine the task.",
        "#",
        f"# Cost of the required outputs: the unconstrained best is",
        f"# {d['lowest_rmse_run']} at {d['lowest_rmse']:.3f} m/s "
        f"(outputs: {', '.join(d['lowest_rmse_heads'])}),",
        f"# so the full output set costs {d['cost_of_required_outputs_pct']:+.1f}% "
        "of speed RMSE.",
        f"# {d['n_eligible']} of the evaluated runs emit the required outputs.",
        "#",
        "# Candidates inside the tolerance band:",
    ]
    for k, v in d["candidates"].items():
        z = v["z2"]
        header.append(f"#   {k:24s} RMSE {v['rmse']:.3f}  heads={v['heads']}"
                      + (f"  E[z^2]={z:.2f}" if np.isfinite(z) else ""))
    if d["window_choice"]:
        header += ["#",
                   f"# Window: {d['window_s']:.0f} s ({d['window_choice']}) — the shortest window",
                   f"# within {100*d['tolerance']:.0f}% of the best, since a shorter window means lower",
                   "# latency and less buffered state on the device for the same accuracy."]
    header += ["#", "# Full ranking (test speed RMSE, m/s):"]
    for k, v in d["all_rmse"].items():
        header.append(f"#   {k:24s} {v:.3f}")
    header.append("")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(header) + yaml.safe_dump(cfg, sort_keys=False))
    print(f"[recommend] {d['pick']} -> {args.out}")
    print(f"            RMSE {d['pick_rmse']:.3f}, outputs {d['pick_heads']}")
    print(f"            unconstrained best {d['lowest_rmse_run']} at {d['lowest_rmse']:.3f} "
          f"({d['lowest_rmse_heads']}) -> required outputs cost "
          f"{d['cost_of_required_outputs_pct']:+.1f}%")
    with open("results/recommendation.json", "w") as f:
        json.dump(d, f, indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
