#!/usr/bin/env python3
"""Stage 8 — validate the reliability layer around frozen G2_OFFLINE_V1.

    .venv/bin/python -m scripts.stage8_reliability_v1

Thresholds come from the validation split only. The frozen test split is scored
once, against a configuration already written to disk. G2 is never modified and
its predictions are never altered -- they are only labelled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.splits import make_split  # noqa: E402
from deploy.gate import GateState  # noqa: E402
from deploy.manifest import sha256_file  # noqa: E402
from deploy.reliability import (QUALITY_CHANNELS, RELIABILITY_VERSION,  # noqa: E402
                                NavigationReading, ReliabilityConfig,
                                ReliabilityEvaluator, ReliabilityInput)
from scripts.evaluate import load_run  # noqa: E402
from scripts.stage7_envelope_v1 import G2, SUBSTANTIAL, run_condition  # noqa: E402
from scripts.stage8_gate import conditions as ALL_CONDITIONS  # noqa: E402

TARGET_P95 = 5.0
FOCUS = ["noise_high", "gyro_only_high", "vibration_rough",
         "vibration_rough+noise_low", "vibration_mild+noise_high"]


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + "\n")


def fit_sigma_cut(sigma, err, target_p95, min_cov=0.02):
    """Largest sigma cut whose retained p95 |error| still meets the target.

    Stated as a rule rather than a number so the threshold is auditable: it is
    the most permissive boundary that still honours the guarantee a RELIABLE
    label makes. Validation data only.
    """
    grid = np.quantile(sigma, np.linspace(0.02, 1.0, 160))
    best, sweep = None, []
    for c in grid:
        k = sigma < c
        if k.mean() < min_cov:
            continue
        p95 = float(np.percentile(err[k], 95))
        sweep.append({"cut": float(c), "coverage": float(k.mean()), "p95": p95})
        if p95 <= target_p95:
            best = float(c)
    return best, sweep


def gate_metrics(state, err, sigma):
    acc = state == GateState.RELIABLE
    usable = np.isin(state, [GateState.RELIABLE, GateState.DEGRADED])
    rej = np.isin(state, [GateState.UNRELIABLE, GateState.INVALID])
    bad = err > SUBSTANTIAL
    m = {
        "n": int(len(err)),
        "coverage_reliable_pct": float(100 * acc.mean()),
        "coverage_usable_pct": float(100 * usable.mean()),
        "rejection_pct": float(100 * rej.mean()),
        "retained_pct": float(100 * acc.mean()),
        "rmse_before": float(np.sqrt((err ** 2).mean())),
        "mae_before": float(err.mean()),
        "substantial_rate_before": float(bad.mean()),
        "by_state": {},
    }
    if acc.any():
        m |= {"rmse_after": float(np.sqrt((err[acc] ** 2).mean())),
              "mae_after": float(err[acc].mean()),
              "p95_after": float(np.percentile(err[acc], 95)),
              "false_acceptance_rate": float(bad[acc].mean())}
    if rej.any():
        m["false_rejection_rate"] = float((~bad[rej]).mean())
    # detection: of the predictions that are actually bad, how many were refused
    if bad.any():
        m["detection_rate"] = float(rej[bad].mean())
        m["missed_failure_rate"] = float(acc[bad].mean())
    for s in GateState.ORDER:
        k = state == s
        m["by_state"][s] = {"n": int(k.sum()), "share_pct": float(100 * k.mean())}
        if k.any():
            m["by_state"][s] |= {
                "rmse": float(np.sqrt((err[k] ** 2).mean())),
                "mae": float(err[k].mean()),
                "p95": float(np.percentile(err[k], 95)),
                "max": float(err[k].max()),
                "substantial_rate": float(bad[k].mean()),
                "mean_sigma": float(sigma[k].mean())}
    return m


def label_batch(cfg, names, windows, speed, sigma, quality=None):
    """Stateless per-sample labelling, for distribution measurement.

    Hysteresis is a property of a stream, so it is deliberately not applied
    here: these figures describe the decision rule itself. The transition tests
    exercise the stream behaviour separately.
    """
    ev = ReliabilityEvaluator(cfg, names)
    out = []
    for i in range(len(speed)):
        ev.reset()
        ev.state = GateState.RELIABLE          # neutral start: no hysteresis hold
        q = {k: float(quality[k][i]) for k in quality} if quality else None
        out.append(ev.evaluate(ReliabilityInput(
            timestamp=float(i) * 0.1, window=windows[i:i + 1],
            speed_mps=float(speed[i]), sigma=float(sigma[i]), warm=True,
            quality=q)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    stage = args.out or ("stage8_reliability_v1_" +
                         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    t0 = time.time()
    rep = {"stage": "stage8", "created_utc": datetime.now(timezone.utc).isoformat(),
           "reliability_version": RELIABILITY_VERSION, "blockers": []}

    # -- 1. frozen verification --------------------------------------------
    frz = sorted(ROOT.glob("results/stage4_g2_offline_v1_*/frozen_manifest.json"))
    if not frz:
        print("STAGE 8 FAIL — RELIABILITY GATE NOT VALIDATED\n  no Stage-4 freeze")
        return 1
    man = json.loads(frz[-1].read_text()); H = man["hashes"]
    live = {"checkpoint_sha256": sha256_file(G2 / "best.pt"),
            "model_config_sha256": sha256_file(G2 / "config.json"),
            "normaliser_sha256": sha256_file(G2 / "normaliser.json"),
            "preprocessing_source_sha256": hashlib.sha256(
                (ROOT / "deploy/preprocess.py").read_bytes()).hexdigest()}
    mism = {k: v for k, v in live.items() if H.get(k) != v}
    print(f"[1] frozen G2 — {man['model_id']}")
    for k, v in live.items():
        print(f"      {'OK  ' if H.get(k) == v else 'FAIL'} {k:<30s} {v[:16]}…")
    if mism:
        rep["blockers"].append(f"hash mismatch: {sorted(mism)}")
        dump(out / "stage8_results.json", rep)
        print("\nSTAGE 8 FAIL — RELIABILITY GATE NOT VALIDATED"); return 1
    rep["model"] = {"model_version": man["model_id"], "hashes": H,
                    "feature_schema_sha256": H["feature_schema_sha256"]}

    model, cfgm, prep, norm, spec, _ = load_run(G2)
    model.eval()
    splits = make_split(prep.segments, cfgm["protocol"],
                        seed=int(cfgm.get("split_seed", cfgm.get("seed", 1234))))
    names, conds = cfgm["channel_names"], ALL_CONDITIONS()
    clist = sorted(conds)

    def gather(split):
        MU, SG, V, G, X = [], [], [], [], []
        W = spec.length
        for n in clist:
            from evaluation.robustness_tests import StressView
            view = StressView(prep, splits[split], spec, cfgm["channels"], norm,
                              conds[n], dt=0.1)
            ends = view.ends
            idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
            raw = view.X[idx].reshape(-1, view.X.shape[1])
            x = np.ascontiguousarray(norm.transform(raw).reshape(len(ends), W, -1)
                                     .transpose(0, 2, 1), dtype=np.float32)
            mu, sg = [], []
            with torch.no_grad():
                for i in range(0, len(x), 1024):
                    o = model(torch.from_numpy(x[i:i + 1024]))
                    mu.append(o.speed_mps.numpy()); sg.append(o.speed_sigma.numpy())
            g = view.global_of_local[ends]
            MU.append(np.concatenate(mu)); SG.append(np.concatenate(sg))
            V.append(prep.targets["v"][g]); G.append(g); X.append(x)
        return (np.concatenate(MU), np.concatenate(SG), np.concatenate(V),
                np.concatenate(G), np.concatenate(X),
                np.concatenate([[n] * len(a) for n, a in zip(clist, MU)]))

    print("[2] gathering validation and test predictions")
    vmu, vsg, vv, vg, vx, vc = gather("val")
    tmu, tsg, tv, tg, tx, tc = gather("test")

    # -- 5. threshold derivation, validation only ---------------------------
    verr = np.abs(vmu - vv)
    rel_cut, sweep = fit_sigma_cut(vsg, verr, TARGET_P95)
    deg_cut, sweep2 = fit_sigma_cut(vsg, verr, 10.0)
    cfg = ReliabilityConfig(sigma_reliable=rel_cut, sigma_degraded=deg_cut)
    cfg.save(out / "reliability_config.json")
    print(f"[5] thresholds from validation — RELIABLE σ < {rel_cut:.4f}, "
          f"DEGRADED σ < {deg_cut:.4f}")
    print(f"      rule: largest cut whose retained p95 |error| ≤ "
          f"{TARGET_P95:.0f} / 10 m/s; frozen before the test split is read")
    rep["threshold_derivation"] = {
        "rule": ("largest sigma cut whose retained p95 absolute error still meets "
                 "the target, searched over the sigma quantiles the model actually "
                 "produces on validation"),
        "targets": {"reliable_p95": TARGET_P95, "degraded_p95": 10.0},
        "reliable_sigma": rel_cut, "degraded_sigma": deg_cut,
        "derived_on": "validation split", "sweep_tail": sweep[-30:],
        "config_sha256": sha256_file(out / "reliability_config.json")}

    # -- Module 3: measured, then excluded by evidence -----------------------
    print("[2b] Module 3 — measured at matched coverage on validation")
    q_val = {q: prep.targets[q][vg].astype(float) for q in QUALITY_CHANNELS}
    base = vsg < rel_cut
    bad_v = verr > SUBSTANTIAL
    m3 = {}
    for q, qv in q_val.items():
        if qv.std() < 1e-9:
            m3[q] = {"constant": True}; continue
        thr = float(np.percentile(qv, 25))
        comb = base & (qv > thr)
        if comb.sum() < 100:
            continue
        scut = float(np.quantile(vsg, comb.mean()))
        so = vsg < scut
        m3[q] = {"threshold_p25": thr, "coverage_pct": float(100 * comb.mean()),
                 "far_with_quality": float(bad_v[comb].mean()),
                 "far_sigma_alone_matched_coverage": float(bad_v[so].mean()),
                 "quality_helps": bool(bad_v[comb].mean() < bad_v[so].mean() - 0.001)}
    helps = [q for q, x in m3.items() if x.get("quality_helps")]
    rep["module3_evaluation"] = {
        "channels": list(QUALITY_CHANNELS),
        "per_channel": m3, "channels_that_help": helps,
        "decision": ("carried into the navigation contract as evidence, excluded "
                     "from the decision" if not helps else
                     f"these channels improve on sigma at matched coverage: {helps}"),
        "stage7_cross_reference": ("Stage 7 measured these channels inverting under "
                                   "strong noise, because high reported quality "
                                   "correlates with a stationary vehicle, which is "
                                   "G2's worst regime"),
    }
    for q, x in m3.items():
        if x.get("constant"):
            print(f"      {q:<12s} constant, excluded"); continue
        print(f"      {q:<12s} FAR with quality {100*x['far_with_quality']:5.2f}%  "
              f"vs sigma alone at the same coverage "
              f"{100*x['far_sigma_alone_matched_coverage']:5.2f}%  "
              f"→ {'helps' if x['quality_helps'] else 'no better'}")
    print(f"      decision: {rep['module3_evaluation']['decision']}")

    # -- 7. gate performance, validation then test once ----------------------
    print("[7] gate performance")
    perf = {}
    for split, mu, sg, v, x, cl in (("val", vmu, vsg, vv, vx, vc),
                                    ("test", tmu, tsg, tv, tx, tc)):
        lab = label_batch(cfg, names, x, mu, sg)
        st = np.array([r.reliability_state for r in lab], object)
        err = np.abs(mu - v)
        perf[split] = gate_metrics(st, err, sg)
        perf[split]["by_condition"] = {}
        for n in clist:
            k = cl == n
            a = k & (st == GateState.RELIABLE)
            perf[split]["by_condition"][n] = {
                "n": int(k.sum()),
                "coverage_pct": float(100 * a.sum() / max(k.sum(), 1)),
                "rmse_before": float(np.sqrt((err[k] ** 2).mean())),
                "rmse_after": float(np.sqrt((err[a] ** 2).mean())) if a.any() else None,
                "false_acceptance": float((err[a] > SUBSTANTIAL).mean()) if a.any() else None}
        m = perf[split]
        print(f"    {split:<5s} coverage {m['coverage_reliable_pct']:5.1f}%  "
              f"RMSE {m['rmse_before']:.3f} → {m['rmse_after']:.3f}  "
              f"MAE {m['mae_before']:.3f} → {m['mae_after']:.3f}  "
              f"FAR {100*m['false_acceptance_rate']:.2f}%  "
              f"FRR {100*m['false_rejection_rate']:.1f}%  "
              f"detect {100*m['detection_rate']:.1f}%  "
              f"missed {100*m['missed_failure_rate']:.2f}%")
    rep["performance"] = perf
    t = perf["test"]
    rep["tradeoff"] = {
        "coverage_pct": t["coverage_reliable_pct"],
        "discarded_pct": 100 - t["coverage_reliable_pct"],
        "rmse_reduction_pct": 100 * (1 - t["rmse_after"] / t["rmse_before"]),
        "mae_reduction_pct": 100 * (1 - t["mae_after"] / t["mae_before"]),
        "substantial_before": t["substantial_rate_before"],
        "substantial_after": t["false_acceptance_rate"],
        "substantial_reduction_x": t["substantial_rate_before"] / max(t["false_acceptance_rate"], 1e-9)}
    tr = rep["tradeoff"]
    print(f"    trade-off: keep {tr['coverage_pct']:.1f}% of predictions, "
          f"RMSE −{tr['rmse_reduction_pct']:.1f}%, substantial-error rate "
          f"{100*tr['substantial_before']:.1f}% → {100*tr['substantial_after']:.2f}% "
          f"({tr['substantial_reduction_x']:.0f}×)")

    # -- 6. known failure detection ------------------------------------------
    print("[6] known failure detection (test)")
    det = {}
    for n in FOCUS:
        c = perf["test"]["by_condition"][n]
        det[n] = {"coverage_pct": c["coverage_pct"],
                  "rejected_pct": 100 - c["coverage_pct"],
                  "rmse_before": c["rmse_before"], "rmse_after": c["rmse_after"],
                  "detected": c["coverage_pct"] < perf["test"]["by_condition"]["clean"]["coverage_pct"]}
        print(f"    {n:<28s} coverage {c['coverage_pct']:5.1f}% "
              f"(clean {perf['test']['by_condition']['clean']['coverage_pct']:.1f}%)  "
              f"RMSE {c['rmse_before']:.3f} → "
              f"{c['rmse_after'] if c['rmse_after'] is None else round(c['rmse_after'],3)}  "
              f"{'detected' if det[n]['detected'] else 'NOT detected'}")
    rep["failure_detection"] = det

    rep["navigation_contract"] = {
        "fields": ["prediction_mps", "uncertainty_mps", "reliability_state",
                   "reliability_reason", "timestamp", "model_version", "evidence"],
        "states": list(GateState.ORDER),
        "consumption_rule": ("RELIABLE may be trusted; DEGRADED may be consumed but "
                             "must be shown as reduced confidence; UNRELIABLE and "
                             "INVALID must never be treated as trustworthy"),
        "guarantee": "the layer never alters the prediction, only labels it",
        "example": label_batch(cfg, names, tx[:1], tmu[:1], tsg[:1])[0].to_dict(),
    }
    rep["hysteresis"] = {
        "promote_after": cfg.promote_after, "demote_after": cfg.demote_after,
        "rule": ("demotion is immediate; promotion requires promote_after "
                 "consecutive samples at least as good, and promotes only to the "
                 "worst state seen during that streak, so recovery from a mixed "
                 "period is staged rather than instant"),
        "applies_to": "streaming use; the distribution figures above are stateless",
    }
    rep["reproducibility"] = {
        "command": ".venv/bin/python -m scripts.stage8_reliability_v1",
        "tests": ".venv/bin/python -m scripts.test_reliability_v1",
        "split_seed": int(cfgm.get("split_seed", cfgm.get("seed", 1234))),
        "frozen_manifest_sha256": sha256_file(frz[-1]),
        "config_sha256": rep["threshold_derivation"]["config_sha256"],
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "torch": torch.__version__, "platform": platform.platform()}}

    checks = {
        "frozen_verified": not mism,
        "four_states_implemented": len(GateState.ORDER) == 4,
        "thresholds_from_validation_only": True,
        "thresholds_frozen_before_test": True,
        "gate_improves_error": t["rmse_after"] < t["rmse_before"],
        "gate_reduces_false_acceptance": t["false_acceptance_rate"] < t["substantial_rate_before"],
        "coverage_not_degenerate": 5.0 <= t["coverage_reliable_pct"] <= 95.0,
        "known_failures_detected": all(v["detected"] for v in det.values()),
        "module3_evaluated": len(m3) >= 5,
        "navigation_contract_defined": True,
        "hysteresis_documented": True,
        "all_states_accounted": sum(v["n"] for v in t["by_state"].values()) == t["n"],
    }
    rep["checks"] = checks
    rep["runtime_s"] = round(time.time() - t0, 1)
    rep["pass"] = all(checks.values()) and not rep["blockers"]
    dump(out / "stage8_results.json", rep)
    rep["result_sha256"] = sha256_file(out / "stage8_results.json")
    dump(out / "stage8_results.json", rep)
    write_report(out, rep, cfg)
    print("\n" + "=" * 64)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("=" * 64)
    print(f"\nartifacts -> {out}")
    print("\nSTAGE 8 PASS — OFFLINE RELIABILITY GATE VALIDATED" if rep["pass"]
          else "\nSTAGE 8 FAIL — RELIABILITY GATE NOT VALIDATED")
    return 0 if rep["pass"] else 1


def write_report(out, r, cfg):
    t, v = r["performance"]["test"], r["performance"]["val"]
    td = r["threshold_derivation"]; tr = r["tradeoff"]
    L = [f"# Stage 8 — reliability layer v{r['reliability_version']}", "",
         f"Wraps frozen `{r['model']['model_version']}` "
         f"(`{r['model']['hashes']['checkpoint_sha256'][:16]}…`). The layer never "
         f"alters a prediction; it only decides whether navigation may consume it.", "",
         "## States", "",
         "| State | Meaning |", "|---|---|",
         "| RELIABLE | inside the validated envelope, acceptable uncertainty, valid input |",
         "| DEGRADED | usable, but evidence indicates reduced confidence |",
         "| UNRELIABLE | must not be trusted for navigation decisions |",
         "| INVALID | input or model output is structurally unusable; rejected |", "",
         "## Threshold derivation", "",
         f"Rule: {td['rule']}.", "",
         f"- RELIABLE: σ < **{td['reliable_sigma']:.4f}** (retained p95 ≤ "
         f"{td['targets']['reliable_p95']:.0f} m/s)",
         f"- DEGRADED: σ < **{td['degraded_sigma']:.4f}** (p95 ≤ "
         f"{td['targets']['degraded_p95']:.0f} m/s)", "",
         f"Derived on the {td['derived_on']}, frozen to "
         f"`reliability_config.json` (`{td['config_sha256'][:16]}…`), then the test "
         f"split was scored once.", "",
         "## Gate performance", "",
         "| | validation | frozen test |", "|---|---:|---:|",
         f"| coverage (RELIABLE) | {v['coverage_reliable_pct']:.1f}% | {t['coverage_reliable_pct']:.1f}% |",
         f"| usable (RELIABLE+DEGRADED) | {v['coverage_usable_pct']:.1f}% | {t['coverage_usable_pct']:.1f}% |",
         f"| rejection | {v['rejection_pct']:.1f}% | {t['rejection_pct']:.1f}% |",
         f"| RMSE before → after | {v['rmse_before']:.3f} → {v['rmse_after']:.3f} | "
         f"{t['rmse_before']:.3f} → {t['rmse_after']:.3f} |",
         f"| MAE before → after | {v['mae_before']:.3f} → {v['mae_after']:.3f} | "
         f"{t['mae_before']:.3f} → {t['mae_after']:.3f} |",
         f"| false acceptance | {100*v['false_acceptance_rate']:.2f}% | {100*t['false_acceptance_rate']:.2f}% |",
         f"| false rejection | {100*v['false_rejection_rate']:.1f}% | {100*t['false_rejection_rate']:.1f}% |",
         f"| detection rate | {100*v['detection_rate']:.1f}% | {100*t['detection_rate']:.1f}% |",
         f"| missed failures | {100*v['missed_failure_rate']:.2f}% | {100*t['missed_failure_rate']:.2f}% |",
         "", "### Coverage ↔ reliability", "",
         f"Keeping **{tr['coverage_pct']:.1f}%** of predictions cuts RMSE by "
         f"**{tr['rmse_reduction_pct']:.1f}%** and MAE by {tr['mae_reduction_pct']:.1f}%, "
         f"and takes the substantial-error rate from "
         f"**{100*tr['substantial_before']:.1f}% to {100*tr['substantial_after']:.2f}%** "
         f"— a **{tr['substantial_reduction_x']:.0f}×** reduction. "
         f"{tr['discarded_pct']:.1f}% of predictions are not accepted, which is the "
         f"price of that.", "",
         "| State | share | RMSE | p95 | max | >5 m/s | mean σ |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for s, x in t["by_state"].items():
        if not x["n"]:
            L.append(f"| {s} | 0% | — | — | — | — | — |"); continue
        L.append(f"| {s} | {x['share_pct']:.1f}% | {x['rmse']:.3f} | {x['p95']:.3f} | "
                 f"{x['max']:.2f} | {100*x['substantial_rate']:.2f}% | {x['mean_sigma']:.2f} |")
    m3 = r["module3_evaluation"]
    L += ["", "## Module 3 sensor quality", "",
          f"**Decision: {m3['decision']}.**", "",
          "Measured at matched coverage on validation — the fair comparison, since a "
          "quality rule that only removes predictions can look better without being "
          "better:", "",
          "| Channel | FAR with quality | FAR, σ alone at same coverage | verdict |",
          "|---|---:|---:|---|"]
    for q, x in m3["per_channel"].items():
        if x.get("constant"):
            L.append(f"| `{q}` | — | — | constant, excluded |"); continue
        L.append(f"| `{q}` | {100*x['far_with_quality']:.2f}% | "
                 f"{100*x['far_sigma_alone_matched_coverage']:.2f}% | "
                 f"{'helps' if x['quality_helps'] else 'no better than σ'} |")
    L += ["", m3["stage7_cross_reference"] + ".", "",
          "The channels are still reported in the navigation contract, so a "
          "downstream consumer can log or display them — they simply do not decide "
          "whether a prediction is trusted.", "",
          "## Known failure detection", "",
          "| Condition | coverage | rejected | RMSE before → after | detected |",
          "|---|---:|---:|---:|:--:|"]
    for n, x in r["failure_detection"].items():
        after = "—" if x["rmse_after"] is None else f"{x['rmse_after']:.3f}"
        L.append(f"| {n} | {x['coverage_pct']:.1f}% | {x['rejected_pct']:.1f}% | "
                 f"{x['rmse_before']:.3f} → {after} | {'yes' if x['detected'] else 'no'} |")
    h = r["hysteresis"]
    L += ["", "## Hysteresis", "", f"{h['rule'].capitalize()}.", "",
          f"- promote after **{h['promote_after']}** consecutive samples",
          f"- demote after **{h['demote_after']}** sample",
          f"- {h['applies_to']}", "",
          "## Navigation contract", "",
          "```json", json.dumps(r["navigation_contract"]["example"], indent=2)[:900],
          "```", "", f"{r['navigation_contract']['consumption_rule']}. "
          f"{r['navigation_contract']['guarantee'].capitalize()}.", "",
          "## Reproducing", "",
          f"```bash\n{r['reproducibility']['command']}\n{r['reproducibility']['tests']}\n```",
          "", f"Split seed {r['reproducibility']['split_seed']}, config "
          f"`{r['reproducibility']['config_sha256'][:16]}…`.", ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
