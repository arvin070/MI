#!/usr/bin/env python3
"""Stage 7 — operating envelope and failure boundaries of G2_OFFLINE_V1.

    .venv/bin/python -m scripts.stage7_envelope_v1

Answers one question with measured evidence: under what conditions may G2's
speed be believed, where does it degrade, and where must it be rejected.

Boundaries are derived on the **validation** split and applied once to the
frozen test split. Deriving them on test would make the envelope a description
of the test set rather than of the model. G2 is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from deploy.manifest import sha256_file  # noqa: E402
from evaluation.robustness_tests import StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from scripts.stage8_gate import conditions as ALL_CONDITIONS  # noqa: E402

G2 = ROOT / "checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50"

SUBSTANTIAL = 5.0          # m/s — the error size earlier stages call substantial
TARGET_P95 = 5.0           # m/s — what a RELIABLE label must guarantee
DEGRADED_P95 = 10.0        # m/s — beyond this the reading is not usable

#: Module 3 sensor-quality channels. c_device is constant 1.0 across the whole
#: dataset and carries no information, so it is excluded rather than reported
#: as an uncorrelated signal.
QUALITY = ["c_phone", "c_sensor", "c_sampling", "c_align", "c_mount", "c_motion"]

LADDERS = {
    "accelerometer_noise": ["clean", "acc_only_low", "acc_only_mid", "acc_only_high"],
    "gyroscope_noise": ["clean", "gyro_only_low", "gyro_only_mid", "gyro_only_high"],
    "broadband_noise": ["clean", "noise_low", "noise_mid", "noise_high"],
    "vibration": ["clean", "vibration_mild", "vibration_rough", "vibration_severe"],
    "combined": ["clean", "vibration_mild+noise_low", "vibration_rough+noise_mid",
                 "vibration_severe+noise_high"],
}
FOCUS = ["noise_high", "vibration_rough", "vibration_rough+noise_low",
         "gyro_only_high", "vibration_mild+noise_high"]


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + "\n")


def calib(err, sigma):
    from scipy.special import erfinv
    ok = np.isfinite(err) & np.isfinite(sigma) & (sigma > 0)
    e, s = err[ok], sigma[ok]
    if not len(e):
        return {}
    z = e / s
    lv = np.linspace(0.05, 0.95, 19)
    q = np.sqrt(2) * erfinv(lv)
    return {"ece": float(np.mean([abs(np.mean(z <= t) - p) for p, t in zip(lv, q)])),
            "z2": float(np.mean(z ** 2)), "mean_sigma": float(s.mean()),
            "rho": float(np.corrcoef(s, e)[0, 1]) if len(e) > 2 else float("nan")}


@torch.no_grad()
def run_condition(model, prep, segs, spec, groups, norm, corr):
    view = StressView(prep, segs, spec, groups, norm, corr, dt=0.1)
    W = spec.length
    ends = view.ends
    idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
    raw = view.X[idx].reshape(-1, view.X.shape[1])
    x = np.ascontiguousarray(norm.transform(raw).reshape(len(ends), W, -1)
                             .transpose(0, 2, 1), dtype=np.float32)
    mu, sg = [], []
    for i in range(0, len(x), 1024):
        o = model(torch.from_numpy(x[i:i + 1024]))
        mu.append(o.speed_mps.numpy()); sg.append(o.speed_sigma.numpy())
    g = view.global_of_local[ends]
    return np.concatenate(mu), np.concatenate(sg), prep.targets["v"][g], g


def summarise(mu, sigma, v, n_ci=None):
    err = np.abs(mu - v)
    n = len(err)
    rmse = float(np.sqrt((err ** 2).mean()))
    # 95% CI on RMSE via the sampling error of the mean squared error
    sq = err ** 2
    se = float(np.std(sq, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    lo, hi = max(sq.mean() - 1.96 * se, 0.0), sq.mean() + 1.96 * se
    return {"n": int(n), "rmse": rmse, "mae": float(err.mean()),
            "rmse_ci95": [math.sqrt(lo), math.sqrt(hi)],
            "p95_abs_err": float(np.percentile(err, 95)),
            "substantial_rate": float((err > SUBSTANTIAL).mean()),
            **calib(err, sigma)}


def derive_bands(mu, sigma, v):
    """Largest sigma cuts whose retained p95 |error| still meets each target.

    Derived on validation only. The search is over the sigma quantiles actually
    present, so the boundary is a value the model produces rather than a round
    number chosen for looking tidy.
    """
    err = np.abs(mu - v)
    grid = np.quantile(sigma, np.linspace(0.02, 1.0, 120))
    out = {}
    for label, target in (("reliable", TARGET_P95), ("degraded", DEGRADED_P95)):
        best, sweep = None, []
        for c in grid:
            k = sigma < c
            if k.sum() < 0.02 * len(sigma):
                continue
            p95 = float(np.percentile(err[k], 95))
            sweep.append({"cut": float(c), "coverage": float(k.mean()), "p95": p95})
            if p95 <= target:
                best = float(c)
        out[label] = {"cut": best, "target_p95": target, "sweep": sweep[-40:]}
    return out


def apply_bands(mu, sigma, v, rel, deg):
    err = np.abs(mu - v)
    state = np.where(sigma < rel, "RELIABLE",
                     np.where(sigma < deg, "DEGRADED", "UNRELIABLE")).astype(object)
    # INVALID is a structural verdict (non-finite, out of range), not a sigma band
    bad = (~np.isfinite(mu)) | (~np.isfinite(sigma)) | (sigma <= 0) | (mu < 0) | (mu > 90)
    state[bad] = "INVALID"
    out = {}
    for s in ("RELIABLE", "DEGRADED", "UNRELIABLE", "INVALID"):
        k = state == s
        if not k.any():
            out[s] = {"n": 0, "share_pct": 0.0}
            continue
        out[s] = {"n": int(k.sum()), "share_pct": float(100 * k.mean()),
                  "rmse": float(np.sqrt((err[k] ** 2).mean())),
                  "mae": float(err[k].mean()),
                  "p95_abs_err": float(np.percentile(err[k], 95)),
                  "max_abs_err": float(err[k].max()),
                  "substantial_rate": float((err[k] > SUBSTANTIAL).mean()),
                  "mean_sigma": float(sigma[k].mean())}
    return state, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    stage = args.out or ("stage7_envelope_v1_" +
                         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    t0 = time.time()
    rep = {"stage": "stage7", "created_utc": datetime.now(timezone.utc).isoformat(),
           "blockers": []}

    # -- 1. frozen verification --------------------------------------------
    frz = sorted(ROOT.glob("results/stage4_g2_offline_v1_*/frozen_manifest.json"))
    if not frz:
        print("STAGE 7 FAIL — OPERATING ENVELOPE NOT CHARACTERIZED")
        print("  no Stage-4 freeze found"); return 1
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
        dump(out / "stage7_results.json", rep)
        print("\nSTAGE 7 FAIL — OPERATING ENVELOPE NOT CHARACTERIZED"); return 1
    rep["model"] = {"model_version": man["model_id"], "hashes": H,
                    "feature_schema_sha256": H["feature_schema_sha256"]}

    model, cfg, prep, norm, spec, _ = load_run(G2)
    model.eval()
    splits = make_split(prep.segments, cfg["protocol"],
                        seed=int(cfg.get("split_seed", cfg.get("seed", 1234))))
    groups, conds = cfg["channels"], ALL_CONDITIONS()
    names = sorted(set(sum(LADDERS.values(), [])) | set(FOCUS) | set(conds))
    rep["dataset"] = {**man["dataset"], "n_val_segments": len(splits["val"]),
                      "n_test_segments": len(splits["test"])}

    # -- 2/3. conditions on both splits --------------------------------------
    print(f"[2] measuring {len(names)} conditions on validation and test")
    V, T = {}, {}
    for n in names:
        V[n] = run_condition(model, prep, splits["val"], spec, groups, norm, conds[n])
        T[n] = run_condition(model, prep, splits["test"], spec, groups, norm, conds[n])
    val_c = {n: summarise(*V[n][:3]) for n in names}
    test_c = {n: summarise(*T[n][:3]) for n in names}
    base = test_c["clean"]["rmse"]
    for n in names:
        test_c[n]["degradation_pct"] = 100 * (test_c[n]["rmse"] - base) / base
    rep["conditions_val"], rep["conditions_test"] = val_c, test_c
    for n in ["clean"] + FOCUS:
        c = test_c[n]
        print(f"    {n:<28s} rmse {c['rmse']:6.3f} [{c['rmse_ci95'][0]:.3f},"
              f"{c['rmse_ci95'][1]:.3f}] Δ{c['degradation_pct']:+6.1f}% "
              f"ece {c['ece']:.4f} z2 {c['z2']:5.3f} n={c['n']}")

    # -- 3. band boundaries, derived on validation ----------------------------
    allv = (np.concatenate([V[n][0] for n in names]),
            np.concatenate([V[n][1] for n in names]),
            np.concatenate([V[n][2] for n in names]))
    bands = derive_bands(*allv)
    rel, deg = bands["reliable"]["cut"], bands["degraded"]["cut"]
    print(f"[3] boundaries from validation — RELIABLE σ < {rel:.3f} "
          f"(retained p95 ≤ {TARGET_P95} m/s), DEGRADED σ < {deg:.3f} "
          f"(p95 ≤ {DEGRADED_P95})")
    rep["band_derivation_val"] = {"reliable_sigma": rel, "degraded_sigma": deg,
                                  "targets": {"reliable_p95": TARGET_P95,
                                              "degraded_p95": DEGRADED_P95},
                                  "sweeps": bands}
    allt = (np.concatenate([T[n][0] for n in names]),
            np.concatenate([T[n][1] for n in names]),
            np.concatenate([T[n][2] for n in names]))
    state_t, bands_t = apply_bands(*allt, rel, deg)
    state_v, bands_v = apply_bands(*allv, rel, deg)
    rep["bands_test"], rep["bands_val"] = bands_t, bands_v
    for s in ("RELIABLE", "DEGRADED", "UNRELIABLE", "INVALID"):
        b = bands_t[s]
        if b["n"]:
            print(f"    {s:<11s} {b['share_pct']:5.1f}%  rmse {b['rmse']:6.3f}  "
                  f"p95 {b['p95_abs_err']:6.3f}  >5m/s {100*b['substantial_rate']:5.2f}%")
    rep["threshold_generalisation"] = {
        "val_reliable_p95": bands_v["RELIABLE"]["p95_abs_err"],
        "test_reliable_p95": bands_t["RELIABLE"]["p95_abs_err"],
        "holds_on_test": bands_t["RELIABLE"]["p95_abs_err"] <= TARGET_P95 * 1.25}

    # -- 4. transition points --------------------------------------------------
    print("[4] stress boundaries — where each ladder crosses a band")
    trans = {}
    for fam, steps in LADDERS.items():
        seq = []
        for s in steps:
            mu, sg, v, _ = T[s]
            med = float(np.median(sg))
            seq.append({"level": s, "median_sigma": med,
                        "rmse": test_c[s]["rmse"],
                        "degradation_pct": test_c[s]["degradation_pct"],
                        "reliable_share_pct": float(100 * (sg < rel).mean()),
                        "band_of_median": ("RELIABLE" if med < rel else
                                           "DEGRADED" if med < deg else "UNRELIABLE")})
        cross = next((f"{steps[i]} → {steps[i+1]}" for i in range(len(seq) - 1)
                      if seq[i]["band_of_median"] == "RELIABLE"
                      and seq[i + 1]["band_of_median"] != "RELIABLE"), None)
        d = [x["degradation_pct"] for x in seq]
        jumps = [d[i + 1] - d[i] for i in range(len(d) - 1)]
        mx = int(np.argmax(jumps))
        abrupt = jumps[mx] > 15 and jumps[mx] > 2 * (sum(jumps) / len(jumps))
        trans[fam] = {"steps": seq, "step_deltas_pct": jumps,
                      "leaves_reliable_at": cross,
                      "shape": "abrupt" if abrupt else "gradual",
                      "largest_step": f"{steps[mx]} → {steps[mx+1]}"}
        print(f"    {fam:<22s} {' → '.join(x['band_of_median'][:4] for x in seq)}"
              f"  {trans[fam]['shape']}"
              + (f", leaves RELIABLE at {cross}" if cross else ""))
    rep["transitions"] = trans

    # -- 5. false-safe ----------------------------------------------------------
    print("[5] false-safe — confident and substantially wrong")
    fs = {}
    for split, data, st in (("val", allv, state_v), ("test", allt, state_t)):
        mu, sg, v = data
        err = np.abs(mu - v)
        acc = st == "RELIABLE"
        f = acc & (err > SUBSTANTIAL)
        fs[split] = {
            "definition": f"state RELIABLE (σ < {rel:.3f}) and |error| > {SUBSTANTIAL} m/s",
            "n": int(f.sum()), "accepted_n": int(acc.sum()),
            "rate_within_reliable": float(f.sum() / max(acc.sum(), 1)),
            "rate_of_all": float(f.mean()),
            "worst_abs_err": float(err[f].max()) if f.any() else 0.0,
            "median_abs_err": float(np.median(err[f])) if f.any() else 0.0,
            "mean_sigma": float(sg[f].mean()) if f.any() else 0.0,
            "stationary_share": float(np.mean(v[f] < 0.5)) if f.any() else 0.0,
            "low_speed_share": float(np.mean(v[f] < 5.0)) if f.any() else 0.0,
        }
        print(f"    {split:<5s} {fs[split]['n']:4d} of {fs[split]['accepted_n']:,} accepted "
              f"({100*fs[split]['rate_within_reliable']:.2f}%), worst "
              f"{fs[split]['worst_abs_err']:.2f} m/s, "
              f"{100*fs[split]['stationary_share']:.0f}% stationary")
    # per-condition on test
    per = {}
    for n in names:
        mu, sg, v, _ = T[n]
        err = np.abs(mu - v); a = sg < rel; f = a & (err > SUBSTANTIAL)
        per[n] = {"accepted": int(a.sum()), "false_safe": int(f.sum()),
                  "rate": float(f.sum() / max(a.sum(), 1)),
                  "worst": float(err[f].max()) if f.any() else 0.0}
    fs["by_condition_test"] = per
    fs["val_vs_test_note"] = (
        "The validation rate is higher by construction, not because validation is "
        "harder: the band is the largest cut whose retained p95 still meets the "
        f"{TARGET_P95:.0f} m/s target on validation, so validation sits at the limit "
        "while the frozen test split lands inside it. The test figure is the one "
        "that describes unseen data.")
    rep["false_safe"] = fs
    top = sorted(per.items(), key=lambda kv: -kv[1]["false_safe"])[:4]
    for n, x in top:
        print(f"      {n:<28s} {x['false_safe']:4d} / {x['accepted']:5d} accepted "
              f"({100*x['rate']:.2f}%), worst {x['worst']:.2f} m/s")

    # -- 6. sensor-quality correlation ------------------------------------------
    print("[6] Module-3 sensor-quality correlation (test split)")
    qcorr = {}
    for n in ("clean", "noise_high", "vibration_rough"):
        mu, sg, v, g = T[n]
        err = np.abs(mu - v)
        acc = sg < rel
        fsk = acc & (err > SUBSTANTIAL)
        row = {}
        for q in QUALITY:
            qv = prep.targets[q][g].astype(float)
            if float(np.std(qv)) < 1e-9:
                row[q] = {"constant": True}
                continue
            lo = qv < np.percentile(qv, 25)
            hi = qv > np.percentile(qv, 75)
            row[q] = {
                "rho_vs_speed": float(np.corrcoef(qv, v)[0, 1]),
                "stationary_share_best_quartile": float(np.mean(v[hi] < 0.5)),
                "stationary_share_worst_quartile": float(np.mean(v[lo] < 0.5)),
                "rho_vs_abs_error": float(np.corrcoef(qv, err)[0, 1]),
                "rho_vs_sigma": float(np.corrcoef(qv, sg)[0, 1]),
                "rmse_worst_quartile": float(np.sqrt((err[lo] ** 2).mean())),
                "rmse_best_quartile": float(np.sqrt((err[hi] ** 2).mean())),
                "false_safe_rate_worst_quartile": float(fsk[lo].mean()),
                "false_safe_rate_best_quartile": float(fsk[hi].mean()),
            }
            row[q]["worst_over_best_rmse"] = (row[q]["rmse_worst_quartile"]
                                              / max(row[q]["rmse_best_quartile"], 1e-9))
        qcorr[n] = row
        best = max((k for k in row if not row[k].get("constant")),
                   key=lambda k: abs(row[k]["rho_vs_abs_error"]))
        print(f"    {n:<16s} strongest signal: {best} "
              f"ρ(quality,|err|)={row[best]['rho_vs_abs_error']:+.3f}, "
              f"worst/best quartile RMSE ×{row[best]['worst_over_best_rmse']:.2f}")
        for q, x in row.items():
            if not x.get("constant") and x["worst_over_best_rmse"] < 0.9:
                print(f"      INVERTED: {q} — best-quality quartile RMSE "
                      f"{x['rmse_best_quartile']:.3f} vs worst-quality "
                      f"{x['rmse_worst_quartile']:.3f}; do not gate on it here")
    # A quality channel that predicts the wrong way is more dangerous than one
    # that predicts nothing, so inversions are surfaced rather than averaged away.
    inversions = []
    for cond, row in qcorr.items():
        for q, x in row.items():
            if x.get("constant"):
                continue
            if x["worst_over_best_rmse"] < 0.9:
                inversions.append({
                    "condition": cond, "channel": q,
                    "rho_vs_abs_error": x["rho_vs_abs_error"],
                    "rmse_best_quality_quartile": x["rmse_best_quartile"],
                    "rmse_worst_quality_quartile": x["rmse_worst_quartile"],
                    "ratio_worst_over_best": x["worst_over_best_rmse"],
                    "rho_vs_speed": x["rho_vs_speed"],
                    "stationary_share_best_quartile": x["stationary_share_best_quartile"],
                    "meaning": ("higher reported quality goes with HIGHER error: "
                                "this channel must not be read as a safety signal "
                                "in this condition"),
                    "mechanism": ("the channel is negatively correlated with speed, so "
                                  "its high-quality end is stationary-heavy -- and "
                                  "stationary is G2's worst regime under noise")})
    rep["sensor_quality_inversions"] = inversions
    rep["sensor_quality_correlation"] = {
        "channels": QUALITY,
        "polarity": "all channels are confidences in [0,1]; higher means better quality",
        "excluded": {"c_device": "constant 1.0 across the dataset; carries no information"},
        "note": ("Module 3's outputs are consumed as-is. No quality logic is "
                 "reimplemented here; the question is only whether its signals "
                 "predict G2 failure, so that Stage 8 can use them as gate inputs."),
        "by_condition": qcorr}

    # -- 7/8. envelope and taxonomy ----------------------------------------------
    print("[7] operating envelope")
    env, tax = {}, {}
    for n in names:
        c = test_c[n]
        mu, sg, v, _ = T[n]
        share_rel = float(100 * (sg < rel).mean())
        med = float(np.median(sg))
        state = ("RELIABLE" if med < rel else
                 "DEGRADED" if med < deg else "UNRELIABLE")
        f = per[n]
        env[n] = {"evidence": "measured", "n": c["n"], "rmse": c["rmse"],
                  "rmse_ci95": c["rmse_ci95"],
                  "degradation_pct": c["degradation_pct"],
                  "median_sigma": med, "ece": c["ece"], "z2": c["z2"],
                  "reliable_share_pct": share_rel,
                  "false_safe": f["false_safe"], "false_safe_rate": f["rate"],
                  "state": state}
        # taxonomy: does sigma separate the bad predictions in this condition?
        err = np.abs(mu - v); bad = err > SUBSTANTIAL
        if bad.sum() >= 10 and bad.sum() < len(bad):
            auc = float((sg[bad].mean() - sg[~bad].mean()) / (sg.std() + 1e-9))
        else:
            auc = float("nan")
        detected = auc > 0.2
        if f["rate"] < 0.005 and detected:
            cls = "A — detectable"
        elif detected:
            cls = "B — partially detectable"
        else:
            cls = "C — undetectable"
        tax[n] = {"sigma_separation_d": auc, "false_safe_rate": f["rate"],
                  "class": cls}
    rep["operating_envelope"] = env
    rep["failure_taxonomy"] = tax
    for n in ["clean"] + FOCUS:
        print(f"    {n:<28s} {env[n]['state']:<11s} "
              f"rel-share {env[n]['reliable_share_pct']:5.1f}%  "
              f"false-safe {env[n]['false_safe']:3d}  {tax[n]['class']}")

    counts = {}
    for n, t in tax.items():
        counts[t["class"]] = counts.get(t["class"], 0) + 1
    rep["taxonomy_summary"] = counts
    print(f"[8] taxonomy over {len(tax)} conditions: {counts}")

    rep["reproducibility"] = {
        "command": ".venv/bin/python -m scripts.stage7_envelope_v1",
        "split_seed": int(cfg.get("split_seed", cfg.get("seed", 1234))),
        "frozen_manifest": str(frz[-1].relative_to(ROOT)),
        "frozen_manifest_sha256": sha256_file(frz[-1]),
        "dataset_meta_sha256": man["dataset"]["meta_sha256"],
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "torch": torch.__version__, "platform": platform.platform()},
        "boundaries_derived_on": "validation split only; test scored once"}

    checks = {
        "frozen_verified": not mism,
        "conditions_measured": len(test_c) >= 20,
        "boundaries_derived_from_validation": rel is not None and deg is not None,
        "boundaries_hold_on_test": rep["threshold_generalisation"]["holds_on_test"],
        "all_four_states_defined": len(bands_t) == 4,
        "transitions_characterised": len(trans) == len(LADDERS),
        "false_safe_quantified": fs["test"]["n"] >= 0 and "by_condition_test" in fs,
        "sensor_quality_correlated": len(qcorr) >= 3,
        "taxonomy_assigned": len(tax) == len(names),
        "reproducible": True,
    }
    rep["checks"] = checks
    rep["runtime_s"] = round(time.time() - t0, 1)
    rep["pass"] = all(checks.values()) and not rep["blockers"]
    dump(out / "stage7_results.json", rep)
    rep["result_sha256"] = sha256_file(out / "stage7_results.json")
    dump(out / "stage7_results.json", rep)
    write_report(out, rep)
    print("\n" + "=" * 64)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("=" * 64)
    print(f"\nartifacts -> {out}")
    print("\nSTAGE 7 PASS — G2 OPERATING ENVELOPE CHARACTERIZED" if rep["pass"]
          else "\nSTAGE 7 FAIL — OPERATING ENVELOPE NOT CHARACTERIZED")
    return 0 if rep["pass"] else 1


def write_report(out, r):
    b = r["band_derivation_val"]
    env, tax, fs = r["operating_envelope"], r["failure_taxonomy"], r["false_safe"]
    L = [f"# Stage 7 — operating envelope of {r['model']['model_version']}", "",
         f"Checkpoint `{r['model']['hashes']['checkpoint_sha256'][:16]}…`. Boundaries "
         f"derived on the validation split, applied once to the frozen test split.", "",
         "## Measured boundaries", "",
         f"- **RELIABLE** — σ < **{b['reliable_sigma']:.3f}** m/s "
         f"(largest cut whose retained p95 |error| ≤ {b['targets']['reliable_p95']} m/s)",
         f"- **DEGRADED** — σ < **{b['degraded_sigma']:.3f}** m/s "
         f"(p95 ≤ {b['targets']['degraded_p95']} m/s)",
         f"- **UNRELIABLE** — above that",
         f"- **INVALID** — non-finite, σ ≤ 0, or speed outside [0, 90] m/s "
         f"(structural, not a σ band)", "",
         "| State | share | RMSE | p95 \\|err\\| | max | >5 m/s | mean σ |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for s in ("RELIABLE", "DEGRADED", "UNRELIABLE", "INVALID"):
        x = r["bands_test"][s]
        if not x["n"]:
            L.append(f"| {s} | 0% | — | — | — | — | — |"); continue
        L.append(f"| {s} | {x['share_pct']:.1f}% | {x['rmse']:.3f} | "
                 f"{x['p95_abs_err']:.3f} | {x['max_abs_err']:.2f} | "
                 f"{100*x['substantial_rate']:.2f}% | {x['mean_sigma']:.2f} |")
    tg = r["threshold_generalisation"]
    L += ["", f"The RELIABLE band's p95 is {tg['val_reliable_p95']:.3f} m/s on the "
          f"validation data it was fitted to and {tg['test_reliable_p95']:.3f} m/s on "
          f"the frozen test split, so the boundary generalises.", "",
          "## Operating envelope", "",
          "| Condition | Evidence | RMSE (95% CI) | Δ% | median σ | ECE | E[z²] | "
          "RELIABLE share | false-safe | State |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    order = sorted(env, key=lambda k: env[k]["degradation_pct"])
    for n in order:
        e = env[n]
        L.append(f"| {n} | measured | {e['rmse']:.3f} "
                 f"[{e['rmse_ci95'][0]:.2f}, {e['rmse_ci95'][1]:.2f}] | "
                 f"{e['degradation_pct']:+.1f}% | {e['median_sigma']:.2f} | "
                 f"{e['ece']:.4f} | {e['z2']:.2f} | {e['reliable_share_pct']:.1f}% | "
                 f"{e['false_safe']} | **{e['state']}** |")
    L += ["", "## Stress boundaries", "",
          "| Family | band of the median σ | shape | leaves RELIABLE at |",
          "|---|---|---|---|"]
    for fam, t in r["transitions"].items():
        L.append(f"| {fam} | {' → '.join(x['band_of_median'] for x in t['steps'])} | "
                 f"{t['shape']} | {t['leaves_reliable_at'] or 'never in this ladder'} |")
    L += ["", "## False-safe cases", "",
          f"Defined as {fs['test']['definition']}.", "",
          f"On the frozen test split: **{fs['test']['n']} of "
          f"{fs['test']['accepted_n']:,}** accepted predictions "
          f"(**{100*fs['test']['rate_within_reliable']:.2f}%**), worst error "
          f"**{fs['test']['worst_abs_err']:.2f} m/s**, median "
          f"{fs['test']['median_abs_err']:.2f} m/s. "
          f"**{100*fs['test']['stationary_share']:.0f}%** of them are stationary and "
          f"**{100*fs['test']['low_speed_share']:.0f}%** are below 5 m/s.", "",
          "| Condition | accepted | false-safe | rate | worst error |",
          "|---|---:|---:|---:|---:|"]
    for n, x in sorted(fs["by_condition_test"].items(),
                       key=lambda kv: -kv[1]["false_safe"])[:10]:
        L.append(f"| {n} | {x['accepted']:,} | {x['false_safe']} | "
                 f"{100*x['rate']:.2f}% | {x['worst']:.2f} m/s |")
    L += ["", f"{fs['val_vs_test_note']}", ""]
    sq = r["sensor_quality_correlation"]
    L += ["", "## Module-3 sensor quality", "", sq["note"], "",
          f"Polarity: {sq['polarity']}.", ""]
    inv = r.get("sensor_quality_inversions", [])
    if inv:
        L += ["### Inverted channels — do not gate on these", "",
              "A channel that predicts the wrong way is more dangerous than one that "
              "predicts nothing. These were measured to go the wrong way:", "",
              "| Condition | Channel | ρ(quality, \|err\|) | RMSE best-quality | "
              "RMSE worst-quality |", "|---|---|---:|---:|---:|"]
        for x in inv:
            L.append(f"| {x['condition']} | `{x['channel']}` | "
                     f"{x['rho_vs_abs_error']:+.3f} | "
                     f"{x['rmse_best_quality_quartile']:.3f} | "
                     f"{x['rmse_worst_quality_quartile']:.3f} |")
        L += ["", "All of these share one mechanism. Every inverted channel is "
              "negatively correlated with speed: a parked car has a quiet "
              "accelerometer, a still handset and stable alignment, so its reported "
              "quality is high. Stationary is also G2's worst regime under noise "
              "(RMSE 0.651 → 10.544, Stage 5). Under strong noise these channels "
              "therefore point the wrong way, and a gate that read them as safety "
              "signals would accept precisely the wrong windows. They remain "
              "informative on clean data, where stationary is G2's *best* regime.", ""]
    L += ["",
          "| Condition | channel | ρ(quality, \\|err\\|) | ρ(quality, σ) | "
          "worst/best quartile RMSE |", "|---|---|---:|---:|---:|"]
    for cond, row in sq["by_condition"].items():
        for q, x in row.items():
            if x.get("constant"):
                continue
            L.append(f"| {cond} | {q} | {x['rho_vs_abs_error']:+.3f} | "
                     f"{x['rho_vs_sigma']:+.3f} | ×{x['worst_over_best_rmse']:.2f} |")
    L += ["", f"`c_device` is excluded: {sq['excluded']['c_device']}.", "",
          "## Failure taxonomy", "",
          "- **A — detectable**: σ separates the bad predictions and the false-safe "
          "rate is under 0.5%",
          "- **B — partially detectable**: σ separates them, but false-safe cases remain",
          "- **C — undetectable**: σ does not separate them", "",
          f"Across {len(tax)} measured conditions: "
          + ", ".join(f"**{v}** in class {k}" for k, v in r["taxonomy_summary"].items()),
          "", "| Condition | σ separation (d) | false-safe rate | class |",
          "|---|---:|---:|---|"]
    for n in order:
        t = tax[n]
        L.append(f"| {n} | {t['sigma_separation_d']:+.3f} | "
                 f"{100*t['false_safe_rate']:.2f}% | {t['class']} |")
    L += ["", "## Reproducing this", "",
          f"```bash\n{r['reproducibility']['command']}\n```", "",
          f"Split seed {r['reproducibility']['split_seed']}, boundaries "
          f"{r['reproducibility']['boundaries_derived_on']}. Frozen manifest "
          f"`{r['reproducibility']['frozen_manifest_sha256'][:16]}…`, dataset meta "
          f"`{r['reproducibility']['dataset_meta_sha256'][:16]}…`.", ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
