#!/usr/bin/env python3
"""Aggregate every evaluated run into the final markdown reports.

    python scripts/make_report.py

Reads ``results/<tag>/metrics.json`` for each run plus the export reports, and
writes ``docs/RESULTS.md``.  Nothing is recomputed here; this is presentation
only, so the tables cannot silently disagree with the JSON they came from.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.motion_metrics import format_confusion  # noqa: E402


def load_all(results_dir: Path, ckpt_dir: Path = Path("checkpoints")) -> dict[str, dict]:
    """Read every evaluated run, attaching its training record for provenance."""
    out: dict[str, dict] = {}
    for p in sorted(results_dir.glob("*/metrics.json")):
        try:
            m = json.load(open(p))
        except Exception as exc:
            print(f"  ! skipping {p}: {exc}")
            continue
        rp = ckpt_dir / p.parent.name / "result.json"
        if rp.exists():
            try:
                m["training"] = json.load(open(rp))
            except Exception:
                pass
        out[p.parent.name] = m
    return out


def _g(d: dict, *path, default=float("nan")):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def fmt(x, n=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "—" if not np.isfinite(v) else f"{v:.{n}f}"


def speed_row(tag: str, m: dict) -> list:
    s = m.get("speed", {})
    u = m.get("uncertainty", {})
    return [tag, _g(m, "meta", "arch", default="?"),
            f"{int(_g(m, 'meta', 'n_params', default=0)):,}",
            fmt(_g(m, "meta", "window_s", default=float("nan")), 1),
            fmt(s.get("mae")), fmt(s.get("rmse")), fmt(s.get("median_ae")),
            fmt(s.get("p95_ae")), fmt(s.get("rel_mae")), fmt(s.get("r2")),
            fmt(u.get("nll")) if u else "—",
            fmt(u.get("z2_mean"), 2) if u else "—",
            fmt(u.get("ece_coverage")) if u else "—"]


SPEED_HEADER = ["run", "arch", "params", "win s", "MAE", "RMSE", "medAE", "p95AE",
                "relMAE", "R2", "NLL", "E[z²]", "ECE"]


def derive_findings(results: dict[str, dict], prim: dict[str, dict]) -> list[str]:
    """Statements computed directly from the metrics, so they cannot drift.

    Writing conclusions by hand invites them to survive a rerun that no longer
    supports them; deriving each claim from the same JSON the tables read means a
    changed number changes the sentence.
    """
    out: list[str] = []

    def rmse(k):
        return _g(prim.get(k, {}), "speed", "rmse")

    base = {k: v for k, v in prim.items() if k.startswith("B")}
    if len(base) >= 2:
        rank = sorted(base, key=lambda k: rmse(k))
        best, second = rank[0], rank[1]
        gain = 100 * (rmse(second) - rmse(best)) / max(rmse(second), 1e-9)
        out.append(
            f"**Architecture.** `{best}` has the lowest speed RMSE "
            f"({rmse(best):.3f} m/s), {gain:.1f}% better than the next best "
            f"`{second}` ({rmse(second):.3f}). Full order: "
            + " < ".join(f"{k} {rmse(k):.2f}" for k in rank) + ".")
        any_run = next(iter(prim.values()))
        tb = any_run.get("trivial_baselines", {})
        if tb:
            oc = tb.get("oracle_constant", {}).get("rmse", float("nan"))
            out.append(
                f"**Against the floor.** The best model reaches "
                f"{rmse(best):.3f} m/s against {oc:.3f} for the best possible "
                f"constant predictor — a {100*(oc-rmse(best))/max(oc,1e-9):.0f}% "
                f"reduction. A model failing to beat {oc:.2f} has learned nothing "
                f"trip-specific.")

    # ablation deltas relative to the shared CNN-GRU speed-only reference
    ref = "B3_cnn_gru"
    if ref in prim:
        for tag, label in (("A3_cnngru_motion", "adding the motion head"),
                           ("A4_cnngru_unc", "adding heteroscedastic uncertainty"),
                           ("A5_cnngru_unc_align", "adding alignment channels + attitude head"),
                           ("A6_cnngru_unc_rel", "adding the reliability head"),
                           ("A7_full", "the full multi-task model")):
            if tag in prim and np.isfinite(rmse(tag)) and np.isfinite(rmse(ref)):
                d = 100 * (rmse(tag) - rmse(ref)) / max(rmse(ref), 1e-9)
                verb = "costs" if d > 0 else "improves"
                out.append(
                    f"**Ablation.** {label.capitalize()} {verb} speed RMSE by "
                    f"{abs(d):.1f}% relative to `{ref}` "
                    f"({rmse(ref):.3f} → {rmse(tag):.3f} m/s).")

    # window length
    win = {k: v for k, v in prim.items() if k.startswith("W")}
    if len(win) >= 2:
        rank = sorted(win, key=lambda k: rmse(k))
        out.append(
            f"**Window length.** {_g(prim[rank[0]],'meta','window_s',default=0):.0f} s "
            f"is best ({rmse(rank[0]):.3f} m/s); across "
            f"{min(_g(prim[k],'meta','window_s',default=0) for k in win):.0f}–"
            f"{max(_g(prim[k],'meta','window_s',default=0) for k in win):.0f} s the "
            f"spread is only "
            f"{100*(rmse(rank[-1])-rmse(rank[0]))/max(rmse(rank[0]),1e-9):.1f}%, so "
            f"the shortest acceptable window can be chosen on latency grounds.")

    # uncertainty quality
    for tag, m in prim.items():
        u, ref_u = m.get("uncertainty"), m.get("uncertainty_constant_ref")
        if u and ref_u and np.isfinite(u.get("nll", np.nan)):
            better = u["nll"] < ref_u["nll"]
            out.append(
                f"**Uncertainty (`{tag}`).** NLL {u['nll']:.3f} vs "
                f"{ref_u['nll']:.3f} for an uninformative constant σ — the "
                f"heteroscedastic head {'does' if better else 'does NOT'} earn its "
                f"place. E[z²] = {u['z2_mean']:.2f} (1.0 is calibrated), "
                f"ρ(σ, |error|) = {u['spearman_sigma_vs_abs_err']:+.3f}.")
            break

    # reliability behaviour
    for tag, m in prim.items():
        r = m.get("reliability")
        if r and np.isfinite(r.get("spearman_c_vs_err", np.nan)):
            out.append(
                f"**Reliability (`{tag}`).** ρ(C_phone, |error|) = "
                f"{r['spearman_c_vs_err']:+.3f} and speed RMSE is "
                f"{r['rmse_ratio_low_to_high']:.2f}× higher in the least-reliable "
                f"bin than the most reliable "
                f"({'monotone' if r['monotone_decreasing'] else 'not monotone'} "
                f"across bins). Negative ρ is the correct sign.")
            break

    # attitude head vs identity
    for tag, m in prim.items():
        a = m.get("attitude")
        if a and "improvement_geodesic_mae_pct" in a:
            out.append(
                f"**Attitude (`{tag}`).** The correction head reduces geodesic "
                f"error from {a['identity_baseline']['geodesic_mae']:.1f}° "
                f"(trusting the causal estimator) to "
                f"{a['model']['geodesic_mae']:.1f}°, "
                f"{a['improvement_geodesic_mae_pct']:+.1f}%.")
            break

    # generalisation gap
    prot = {k: v for k, v in results.items()
            if _g(v, "meta", "protocol", default="primary") != "primary"}
    if prot and prim:
        best_prim = min(prim, key=lambda k: rmse(k))
        for k in sorted(prot):
            g = _g(prot[k], "speed", "rmse")
            if np.isfinite(g):
                out.append(
                    f"**Generalisation.** `{_g(prot[k],'meta','protocol')}`: "
                    f"{g:.3f} m/s, {100*(g-rmse(best_prim))/max(rmse(best_prim),1e-9):+.0f}% "
                    f"versus the in-domain best ({rmse(best_prim):.3f}).")

    # stress worst case
    for tag, m in results.items():
        st = m.get("stress")
        if not st:
            continue
        worst = max((n for n in st if n != "clean"),
                    key=lambda n: _g(st[n], "degradation_vs_clean", "rmse_ratio", default=0))
        r = _g(st[worst], "degradation_vs_clean", "rmse_ratio")
        out.append(
            f"**Robustness (`{tag}`).** Worst condition is `{worst}` at "
            f"{r:.2f}× the clean RMSE; {sum(1 for n in st if n != 'clean' and _g(st[n],'degradation_vs_clean','rmse_ratio',default=0) < 1.1)}"
            f"/{len(st)-1} conditions stay within 10% of clean.")
        break
    return out


def build(results: dict[str, dict], exports: dict[str, dict], out_path: Path) -> None:
    L: list[str] = []
    A = L.append
    A("# Results\n")
    A("All numbers are produced by `scripts/evaluate.py` from the checkpoint's own "
      "held-out split and read verbatim out of `results/<run>/metrics.json`. "
      "Speed is in m/s unless a table says otherwise.\n")
    budgets = {k: _g(v, "training", "n_epochs_run", default=None) for k, v in results.items()}
    seen = sorted({b for b in budgets.values() if b})
    if seen:
        A(f"**Training budget.** Every run trains for exactly "
          f"{'/'.join(str(b) for b in seen)} epochs on the same windows with the same "
          f"seed and optimiser; early stopping is disabled so that no comparison is "
          f"confounded by one model having been stopped sooner than another.\n")

    prim = {k: v for k, v in results.items()
            if _g(v, "meta", "protocol", default="primary") == "primary"}

    findings = derive_findings(results, prim)
    if findings:
        A("## Summary of findings\n")
        A("Each statement below is computed from the tables that follow, not "
          "written by hand.\n")
        for f in findings:
            A(f"- {f}")
        A("")

    # ---- reference floors -------------------------------------------------
    any_run = next(iter(prim.values()), None)
    if any_run and "trivial_baselines" in any_run:
        A("## 0. Reference floors\n")
        A("An RMSE means nothing without knowing what costs nothing. These are "
          "evaluated on the same primary test split as every model below.\n")
        rows = []
        for name, s in any_run["trivial_baselines"].items():
            rows.append([name.replace("_", " "), fmt(s["mae"]), fmt(s["rmse"]),
                         fmt(s["p95_ae"])])
        A(table(rows, ["baseline", "MAE", "RMSE", "p95 AE"]))
        A("\n`oracle constant` uses the test set's own mean, so it is not "
          "achievable in practice — it is the best any constant predictor could "
          "possibly do and marks the point below which a model has learned "
          "nothing about *this* trip.\n")

    # ---- B0-B5 ------------------------------------------------------------
    base = {k: v for k, v in prim.items() if k.startswith("B")}
    if base:
        A("## 1. Architecture comparison (B0–B5)\n")
        A("Single-task speed head, no uncertainty, identical channels, window, "
          "split, seed, optimiser and epoch budget. The only difference between "
          "rows is the encoder.\n")
        A("Augmentation is **on for every run in every table** (orientation, "
          "sensor-noise, dropout, spike and simulated-device corruption of the raw "
          "six axes). Orientation and noise robustness are part of the task, and "
          "holding the policy fixed keeps each comparison to the single factor "
          "being varied.\n")
        rows = [speed_row(k, base[k]) for k in sorted(base)]
        A(table(rows, SPEED_HEADER))
        A("")

    # ---- ablations --------------------------------------------------------
    abl = {k: v for k, v in prim.items() if k.startswith("A")}
    if abl:
        A("## 2. Component ablation (A1–A7)\n")
        A("`A1` and `A2` are the same configurations as `B1_cnn` and `B3_cnn_gru`; "
          "the ladder continues from the architecture comparison rather than "
          "retraining identical models under new names.\n")
        rows = []
        alias = {"A1_cnn_only": "B1_cnn", "A2_cnn_gru": "B3_cnn_gru"}
        for name, src in alias.items():
            if src in prim:
                r = speed_row(name, prim[src])
                r[0] = f"{name} (= {src})"
                rows.append(r)
        rows += [speed_row(k, abl[k]) for k in sorted(abl)]
        A(table(rows, SPEED_HEADER))
        A("")

    # ---- window sweep -----------------------------------------------------
    win = {k: v for k, v in prim.items() if k.startswith("W")}
    if win:
        A("## 3. Window length\n")
        A("Same architecture, heads and budget throughout; only the causal window "
          "changes. The 3 s row is the identical configuration to `A4_cnngru_unc` "
          "in the ablation above, trained as a separate process from the same seed "
          "— their agreement is a determinism check on the whole pipeline.\n")
        rows = [speed_row(k, win[k]) for k in
                sorted(win, key=lambda k: _g(win[k], "meta", "window_s", default=0))]
        A(table(rows, SPEED_HEADER))
        A("")

    # ---- generalisation protocols ----------------------------------------
    prot = {k: v for k, v in results.items()
            if _g(v, "meta", "protocol", default="primary") != "primary"}
    if prot:
        A("## 4. Generalisation protocols\n")
        A("Driver and vehicle are perfectly confounded in IO-VNBD — each driver "
          "recorded with exactly one car — so a held-out-driver result is "
          "simultaneously a held-out-vehicle result and cannot be attributed to "
          "either factor alone. There is only one handset in the corpus, so no "
          "held-out-device protocol exists; device generalisation is simulated "
          "(§6).\n")
        rows = []
        for k in sorted(prot):
            r = speed_row(k, prot[k])
            r[1] = _g(prot[k], "meta", "protocol", default="?")
            rows.append(r)
        A(table(rows, ["run", "protocol", "params", "win s", "MAE", "RMSE", "medAE",
                       "p95AE", "relMAE", "R2", "NLL", "E[z²]", "ECE"]))
        A("")

    # ---- selection provenance ---------------------------------------------
    trained = {k: v for k, v in results.items() if "training" in v}
    if trained:
        A("## 4b. Checkpoint selection\n")
        A("Selection minimises validation speed RMSE **penalised by miscalibration** "
          "(`rmse x (1 + 0.25 |log E[z^2]|)`), which is what the brief asks for. That "
          "criterion can prefer a slightly less accurate but better-calibrated epoch, "
          "so the RMSE-optimal epoch is reported alongside it: the gap between the two "
          "columns is the accuracy deliberately traded for calibration, not a training "
          "failure.\n")
        rows = []
        for k in sorted(trained):
            t = trained[k]["training"]
            sel, best = t.get("selected_val_rmse"), t.get("best_val_rmse")
            gap = (100 * (sel - best) / best) if (sel and best) else float("nan")
            rows.append([k, t.get("n_epochs_run", "—"), t.get("best_epoch", "—"),
                         fmt(sel), t.get("best_val_rmse_epoch", "—"), fmt(best),
                         fmt(gap, 1) + "%"])
        A(table(rows, ["run", "epochs", "selected epoch", "val RMSE @ selected",
                       "RMSE-optimal epoch", "best val RMSE", "gap"]))
        A("")

    # ---- best model detail ------------------------------------------------
    best_tag = None
    for cand in ("A7_full", "multitask"):
        if cand in results:
            best_tag = cand
            break
    if best_tag is None and prim:
        best_tag = min(prim, key=lambda k: _g(prim[k], "speed", "rmse", default=1e9))
    if best_tag:
        m = results[best_tag]
        A(f"## 5. Detailed results — `{best_tag}`\n")
        A(f"Architecture `{_g(m,'meta','arch',default='?')}`, "
          f"{int(_g(m,'meta','n_params',default=0)):,} parameters, "
          f"{_g(m,'meta','window_s',default=0):.1f} s window, heads "
          f"{_g(m,'meta','heads',default=[])}, "
          f"{int(_g(m,'meta','n_windows',default=0)):,} test windows.\n")

        A("### 5.1 Speed error by speed band\n")
        rows = []
        for b, s in m.get("speed_by_bin", {}).items():
            if s.get("n", 0) > 0:
                rows.append([f"{b} km/h", f"{s['n']:,}", fmt(s["mae"]), fmt(s["rmse"]),
                             fmt(s["median_ae"]), fmt(s["p95_ae"]), fmt(s.get("rel_mae"))])
        if rows:
            A(table(rows, ["band", "n", "MAE", "RMSE", "medAE", "p95AE", "rel MAE"]))
            A("")

        A("### 5.2 Speed error by true motion state\n")
        rows = []
        for c, s in m.get("speed_by_motion_true", {}).items():
            if s.get("n", 0) > 0:
                rows.append([c, f"{s['n']:,}", fmt(s["mae"]), fmt(s["rmse"]),
                             fmt(s["p95_ae"])])
        if rows:
            A(table(rows, ["motion state", "n", "MAE", "RMSE", "p95AE"]))
            A("")

        if "uncertainty" in m:
            A("### 5.3 Uncertainty calibration\n")
            u, ref = m["uncertainty"], m.get("uncertainty_constant_ref", {})
            A(table([["heteroscedastic head", fmt(u["nll"]), fmt(u["z2_mean"], 2),
                      fmt(u["ece_coverage"]), fmt(u["sharpness_mean_sigma"]),
                      fmt(u["spearman_sigma_vs_abs_err"])],
                     ["constant sigma = RMSE", fmt(ref.get("nll")),
                      fmt(ref.get("z2_mean"), 2), fmt(ref.get("ece_coverage")),
                      fmt(ref.get("sharpness_mean_sigma")), "0.000"]],
                    ["model", "NLL", "E[z²]", "ECE", "mean σ", "ρ(σ,|e|)"]))
            A("\nThe constant-sigma row is calibrated on average by construction and "
              "carries no information about *which* predictions are bad. Beating its "
              "NLL is the minimum bar for a heteroscedastic head; the rank "
              "correlation ρ(σ,|e|) is what makes the output useful to a filter.\n")
            cc = m.get("calibration_curve")
            if cc:
                A("Nominal vs empirical coverage:\n")
                A(table([[f"{100*n:.0f}%", f"{100*e:.1f}%", f"{100*(e-n):+.1f}"]
                         for n, e in zip(cc["nominal"], cc["empirical"])],
                        ["nominal", "empirical", "gap (pp)"]))
                A("")
            sb = _g(m, "sigma_vs_error_bins", "bins", default=[])
            if sb:
                A("Predicted σ against realised error (decile bins):\n")
                A(table([[fmt(r["mean_sigma"]), f"{r['n']:,}", fmt(r["rmse"]),
                          fmt(r["mae"])] for r in sb],
                        ["mean σ", "n", "realised RMSE", "realised MAE"]))
                A("")

        if "motion" in m:
            A("### 5.4 Motion classification\n")
            mm = m["motion"]
            A(f"Accuracy **{mm['accuracy']:.3f}**, macro-F1 **{mm['macro_f1']:.3f}**, "
              f"balanced accuracy **{mm['balanced_accuracy']:.3f}**, weighted F1 "
              f"**{mm['weighted_f1']:.3f}**.\n")
            A(table([[c, fmt(v["precision"]), fmt(v["recall"]), fmt(v["f1"]),
                      f"{v['support']:,}"] for c, v in mm["per_class"].items()],
                    ["class", "precision", "recall", "F1", "support"]))
            A("\nConfusion matrix, row-normalised (%), rows = truth:\n")
            A(format_confusion(mm["confusion_matrix"], mm["class_names"]))
            A("")
            cp = m.get("motion_critical_pairs", {})
            if cp:
                A("Operationally costly confusions:\n")
                rows = []
                for pair, d in cp.items():
                    ks = [k for k in d if k.startswith(("stationary", "turning",
                                                        "pothole", "braking"))
                          or "_as_" in k]
                    vals = {k: d[k] for k in ks if "_as_" in k}
                    for k, v in vals.items():
                        rows.append([pair.replace("_", " "), k.replace("_", " "),
                                     f"{100*v:.2f}%"])
                A(table(rows, ["pair", "direction", "rate"]))
                A("")

        if "attitude" in m:
            A("### 5.5 Attitude correction\n")
            a = m["attitude"]
            mod, base_ = a["model"], a["identity_baseline"]
            A(table([["predicted correction", fmt(mod["roll_mae"], 2),
                      fmt(mod["pitch_mae"], 2), fmt(mod["yaw_mae"], 2),
                      fmt(mod["geodesic_mae"], 2), fmt(mod["geodesic_median"], 2)],
                     ["identity (trust the causal estimator)", fmt(base_["roll_mae"], 2),
                      fmt(base_["pitch_mae"], 2), fmt(base_["yaw_mae"], 2),
                      fmt(base_["geodesic_mae"], 2), fmt(base_["geodesic_median"], 2)]],
                    ["model", "roll MAE°", "pitch MAE°", "yaw MAE°",
                     "geodesic MAE°", "geodesic median°"]))
            imp = {k: v for k, v in a.items() if k.startswith("improvement")}
            if imp:
                A("\nImprovement over the identity baseline: " +
                  ", ".join(f"{k.replace('improvement_','').replace('_pct','')} "
                            f"**{v:+.1f}%**" for k, v in imp.items()) + "\n")

        if "reliability" in m:
            A("### 5.6 Smartphone reliability\n")
            r = m["reliability"]
            A(table([[b["bin"], f"{b['n']:,}", fmt(b.get("mean_c"), 2),
                      fmt(b.get("rmse")), fmt(b.get("mae")), fmt(b.get("p95_ae"))]
                     for b in r["bins"]],
                    ["C_phone bin", "n", "mean C", "speed RMSE", "MAE", "p95 AE"]))
            A(f"\nRank correlation between C_phone and absolute speed error: "
              f"**{r['spearman_c_vs_err']:+.3f}** (negative is correct — higher "
              f"confidence, lower error). Monotone across bins: "
              f"**{r['monotone_decreasing']}**. RMSE ratio between the least- and "
              f"most-reliable bins: **{fmt(r['rmse_ratio_low_to_high'], 2)}×**.\n")
            rc = m.get("reliability_covariance")
            if rc and "nis_raw" in rc:
                A(f"Filter consistency: mean normalised innovation squared is "
                  f"**{rc['nis_raw']:.2f}** using the model's σ alone and "
                  f"**{rc['nis_inflated']:.2f}** after reliability inflation with "
                  f"λ = {rc['lambda']:.2f}, p = {rc['power']:.0f} (1.0 is "
                  f"consistent; above 1 means the filter would still be "
                  f"over-confident).\n")

    # ---- stress -----------------------------------------------------------
    stress_run = next((k for k in (best_tag, *results) if k and "stress" in results.get(k, {})), None)
    if stress_run:
        st = results[stress_run]["stress"]
        A(f"## 6. Robustness / stress tests — `{stress_run}`\n")
        A("Corruption is applied to the raw six axes at segment level and every "
          "derived channel is recomputed from the corrupted stream, so no clean "
          "view of the signal survives anywhere in the input.\n")
        clean = st.get("clean", {})
        base_rmse = _g(clean, "speed", "rmse", default=float("nan"))
        by_fam: dict[str, list] = {}
        for name, e in st.items():
            by_fam.setdefault(e["family"], []).append((name, e))
        for fam in ["orientation", "movement", "noise", "sampling", "vibration", "device"]:
            if fam not in by_fam:
                continue
            A(f"### 6.{['orientation','movement','noise','sampling','vibration','device'].index(fam)+1} "
              f"{fam.capitalize()}\n")
            rows = [["clean (reference)", fmt(base_rmse), "1.00",
                     fmt(_g(clean, "c_phone_mean"), 3), fmt(_g(clean, "sigma_mean"), 3)]]
            for name, e in sorted(by_fam[fam]):
                rows.append([name, fmt(_g(e, "speed", "rmse")),
                             fmt(_g(e, "degradation_vs_clean", "rmse_ratio"), 2),
                             fmt(e.get("c_phone_mean"), 3),
                             fmt(e.get("sigma_mean"), 3)])
            A(table(rows, ["condition", "speed RMSE", "RMSE / clean",
                           "mean C_phone", "mean σ"]))
            A("")
            if fam == "movement":
                mrows = []
                for name, e in sorted(by_fam[fam]):
                    d = e.get("movement_detection")
                    if d:
                        mrows.append([name, f"{d['n_positive']:,}", fmt(d["precision"]),
                                      fmt(d["recall"]), fmt(d["f1"]),
                                      fmt(d["false_positive_rate"]),
                                      fmt(e.get("c_phone_during_event"), 3),
                                      fmt(e.get("c_phone_outside_event"), 3)])
                if mrows:
                    A("Handling-event detection (positives are the injected events "
                      "only — the heuristic `phone_movement` label on clean data is "
                      "itself unverified, so scoring against it would measure "
                      "agreement with a guess):\n")
                    A(table(mrows, ["condition", "n windows", "precision", "recall",
                                    "F1", "FPR", "C during", "C outside"]))
                    A("")
                rrows = []
                for name, e in sorted(by_fam[fam]):
                    rec = e.get("recovery")
                    if rec and rec.get("n_events"):
                        rrows.append([name, rec["n_events"],
                                      fmt(rec.get("mean_confidence_drop")),
                                      fmt(rec.get("median_recovery_s"), 1),
                                      fmt(rec.get("p90_recovery_s"), 1),
                                      rec.get("n_unrecovered", 0)])
                if rrows:
                    A("Confidence recovery after a disturbance:\n")
                    A(table(rrows, ["condition", "events", "mean C drop",
                                    "median recovery s", "p90 recovery s",
                                    "never recovered"]))
                    A("")
            if fam == "device":
                A("These are **simulated** devices. IO-VNBD contains a single "
                  "handset, so this is a controlled sensitivity study over "
                  "published MEMS error characteristics, not a measurement of "
                  "transfer to real unseen hardware.\n")

    # ---- deployment -------------------------------------------------------
    if exports:
        A("## 7. Deployment cost\n")
        rows = []
        for tag, r in sorted(exports.items()):
            lat = r.get("latency_onnx_fp32_1thread", {})
            lat4 = r.get("latency_onnx_fp32_4thread", {})
            rows.append([tag, f"{int(r.get('n_params',0)):,}",
                         fmt(r.get("fp32_size_mb")), fmt(r.get("fp16_size_mb")),
                         fmt(r.get("int8_size_mb", r.get("torch_int8_size_mb"))),
                         fmt(lat.get("median_ms")), fmt(lat.get("p95_ms")),
                         fmt(lat4.get("median_ms")),
                         fmt(r.get("peak_rss_mb"), 1),
                         "yes" if r.get("parity_ok") else "NO"])
        A(table(rows, ["run", "params", "FP32 MB", "FP16 MB", "INT8 MB",
                       "median ms (1t)", "p95 ms (1t)", "median ms (4t)",
                       "peak RSS MB", "ONNX parity"]))
        A("\nLatency is ONNX Runtime on CPU, batch size 1 — the closest available "
          "proxy for a phone. At 10 Hz the sample budget is 100 ms per update.\n")
        for tag, r in sorted(exports.items()):
            lat = r.get("latency_onnx_fp32_1thread", {})
            if lat.get("median_ms"):
                A(f"- `{tag}`: **{100*lat['median_ms']/100.0:.2f}%** of the 10 Hz "
                  f"sample budget on a single CPU thread; input ring buffer "
                  f"{fmt(r.get('input_buffer_kb'), 1)} kB.")
            d = r.get("fp16_max_abs_diff")
            if d:
                A(f"  - FP16 halves the file ({fmt(r.get('fp32_size_mb'))} → "
                  f"{fmt(r.get('fp16_size_mb'))} MB) with a maximum speed difference of "
                  f"{d.get('speed_mps', float('nan')):.2e} m/s.")
            if "onnx_int8_error" in r:
                A("  - **ONNX INT8 is unavailable on this toolchain.** The exported "
                  "`Gemm` for a `Linear` with one output feature carries a transposed "
                  "weight-shape annotation and the dynamic quantiser inherits it. Both "
                  "exporters, opsets 13/14/17, `quant_pre_process` and restricted "
                  "`op_types_to_quantize` fail identically. The INT8 question is instead "
                  "answered with PyTorch dynamic quantisation below.")
            if "torch_int8_size_mb" in r:
                tl = r.get("latency_torch_int8_bs1", {})
                A(f"  - PyTorch dynamic INT8 (Linear + GRU): "
                  f"{fmt(r.get('torch_fp32_state_mb'))} → "
                  f"{fmt(r.get('torch_int8_size_mb'))} MB of weights, speed RMSE "
                  f"change {fmt(r.get('torch_int8_speed_rmse_delta'), 4)} m/s, but "
                  f"median latency {fmt(tl.get('median_ms'))} ms — "
                  f"{fmt(tl.get('median_ms', 0) / max(lat.get('median_ms', 1e-9), 1e-9), 1)}× "
                  f"**slower** than ONNX FP32. Quantisation is not worth taking at this "
                  f"model size; the FP32 graph already uses a fraction of the budget.")
        A("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(L))
    print(f"[report] wrote {out_path} ({len(L)} blocks, "
          f"{len(results)} runs, {len(exports)} exports)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/RESULTS.md")
    args = ap.parse_args()
    rd = Path(args.results)
    results = load_all(rd)
    exports = {}
    for p in sorted(rd.glob("*/export/export_report.json")):
        exports[p.parent.parent.name] = json.load(open(p))
    build(results, exports, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
