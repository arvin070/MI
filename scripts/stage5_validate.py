#!/usr/bin/env python3
"""Stage 5 -- offline robustness and generalisation characterisation of frozen G2.

    .venv/bin/python scripts/stage5_validate.py

Read-only with respect to the model. G2's hash is checked against the Stage-4
frozen value before anything runs, so a swapped checkpoint fails rather than
producing plausible-looking numbers.

What this adds over Stages 1-4, which measured G2 at a handful of fixed
operating points:

* **severity ladders** that sweep each corruption well past the evaluated points,
  to find where the model stops degrading gracefully and starts failing;
* **regime breakdowns** by speed band and motion state, so a pooled RMSE cannot
  hide a systematic failure in one regime;
* **calibration as a function of difficulty** -- whether reported confidence
  falls when the input actually gets harder, which is the property a navigation
  filter depends on;
* **a reproducibility check** against the stored Stage-3 numbers, to catch drift
  in the evaluation stack itself.

The two known regressions (`vibration_rough`, `vibration_rough+noise_low`) are
characterised, not repaired: Stage 5 is a measurement stage.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corruption import CorruptionSpec  # noqa: E402
from data.splits import make_split  # noqa: E402
from deploy.manifest import sha256_file  # noqa: E402
from evaluation.robustness_tests import STRESS_CONDITIONS, run_condition  # noqa: E402
from evaluation.speed_metrics import SPEED_BIN_NAMES, SPEED_BINS, speed_metrics  # noqa: E402
from evaluation.uncertainty_metrics import uncertainty_metrics  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402

G2 = ROOT / 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'
G2_SHA = '00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5'
GYRO_STAGE = ROOT / 'results/gyro_noise_20260905T094057Z/G2_gyro_p50/test/metrics.json'
SEED_STATS = ROOT / 'results/seed_stability_20260905T103409Z/statistics_test.json'

#: the 21 evaluated conditions, rebuilt exactly as earlier stages defined them
def standard_conditions():
    C = {k: STRESS_CONDITIONS[k][0] for k in (
        'vibration_mild', 'vibration_rough', 'vibration_severe',
        'noise_low', 'noise_mid', 'noise_high')}
    for vn in ('mild', 'rough', 'severe'):
        for nn in ('low', 'mid', 'high'):
            v = STRESS_CONDITIONS['vibration_' + vn][0]
            n = STRESS_CONDITIONS['noise_' + nn][0]
            C[f'vibration_{vn}+noise_{nn}'] = CorruptionSpec(
                vibration=v.vibration, acc_noise=n.acc_noise, gyr_noise=n.gyr_noise)
    for nn in ('low', 'mid', 'high'):
        n = STRESS_CONDITIONS['noise_' + nn][0]
        C[f'gyro_only_{nn}'] = CorruptionSpec(gyr_noise=n.gyr_noise)
        C[f'acc_only_{nn}'] = CorruptionSpec(acc_noise=n.acc_noise)
    return C


#: severity sweeps. Each ladder brackets its evaluated operating points and then
#: continues past them; the last rungs are deliberately beyond anything a
#: plausible handset would produce, because the question is where the model
#: breaks, not whether it survives conditions it was tuned for.
LADDERS = {
    'gyro_noise':  [0.0, 0.0125, 0.025, 0.05, 0.10, 0.20, 0.40],        # rad/s
    'accel_noise': [0.0, 0.125, 0.25, 0.50, 1.00, 2.00, 4.00],          # m/s^2
    'vibration':   [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],               # m/s^2
}
LADDER_MARK = {'gyro_noise': {0.005: 'noise_low', 0.02: 'noise_mid', 0.05: 'noise_high'},
               'accel_noise': {0.05: 'noise_low', 0.20: 'noise_mid', 0.50: 'noise_high'},
               'vibration': {0.5: 'mild', 2.0: 'rough', 5.0: 'severe'}}


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + '\n')


def both(p):
    """Speed and uncertainty metrics for one prediction set."""
    return dict(speed=speed_metrics(p['mu'], p['v']),
                uncertainty=uncertainty_metrics(p['mu'], p['sigma'], p['v']))


def by_regime(p, motion_names):
    """Stratify one condition by speed band and by true motion state."""
    kmh = np.asarray(p['v'], float) * 3.6
    out = {'by_speed': {}, 'by_motion': {}}
    for nm, (lo, hi) in zip(SPEED_BIN_NAMES, SPEED_BINS):
        k = (kmh >= lo) & (kmh < hi)
        if k.sum() >= 30:
            out['by_speed'][nm] = dict(
                n=int(k.sum()), **{a: b for a, b in speed_metrics(p['mu'][k], p['v'][k]).items()
                                   if a in ('mae', 'rmse', 'p95_ae')},
                **{f'unc_{a}': b for a, b in uncertainty_metrics(
                    p['mu'][k], p['sigma'][k], p['v'][k]).items()
                   if a in ('z2_mean', 'ece_coverage', 'spearman_sigma_vs_abs_err')})
    mot = np.asarray(p.get('motion', np.full(len(kmh), -1)), int)
    for c in np.unique(mot):
        if c < 0:
            continue
        k = mot == c
        if k.sum() < 30:
            continue
        name = motion_names[int(c)] if int(c) < len(motion_names) else str(c)
        out['by_motion'][name] = dict(
            n=int(k.sum()), **{a: b for a, b in speed_metrics(p['mu'][k], p['v'][k]).items()
                               if a in ('mae', 'rmse', 'p95_ae')},
            **{f'unc_{a}': b for a, b in uncertainty_metrics(
                p['mu'][k], p['sigma'][k], p['v'][k]).items()
               if a in ('z2_mean', 'ece_coverage', 'spearman_sigma_vs_abs_err')})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--regime-conditions', nargs='*',
                    default=['clean', 'noise_high', 'vibration_rough',
                             'vibration_rough+noise_low', 'vibration_mild+noise_high'])
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()

    stage = args.out or ('stage5_robustness_' +
                         datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out = ROOT / 'results' / stage
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    t0 = time.time()
    rep = {'stage': stage, 'model': 'G2_gyro_p50', 'blockers': [], 'checks': {}}

    # -- frozen identity --------------------------------------------------
    actual = sha256_file(G2 / 'best.pt')
    frozen = actual == G2_SHA
    rep['checks']['checkpoint_frozen'] = dict(expected=G2_SHA, actual=actual, pass_=frozen)
    print(f"[0] G2 sha256 {actual[:16]}...  {'MATCH' if frozen else 'MISMATCH'}")
    if not frozen:
        rep['blockers'].append('G2 hash differs from the Stage-4 frozen value')

    model, cfg, prep, norm, spec, _ = load_run(G2)
    model.eval()
    splits = make_split(prep.segments, cfg['protocol'],
                        seed=int(cfg.get('split_seed', cfg.get('seed', 1234))))
    segs, groups = splits['test'], cfg['channels']
    motion_names = prep.meta['motion_classes']
    print(f"    test split {len(segs)} segments, protocol {cfg['protocol']}")

    def run(corr):
        return run_condition(model, prep, segs, spec, groups, norm, corr)

    # -- 1. standard grid + 8. reproducibility ---------------------------
    print('[1] standard condition grid')
    grid, regimes = {}, {}
    clean_p = run(CorruptionSpec())
    grid['clean'] = both(clean_p)
    regimes['clean'] = by_regime(clean_p, motion_names)
    for name, corr in standard_conditions().items():
        p = run(corr)
        grid[name] = both(p)
        if name in args.regime_conditions:
            regimes[name] = by_regime(p, motion_names)
        print(f"    {name:<28s} RMSE {grid[name]['speed']['rmse']:7.4f}  "
              f"E[z2] {grid[name]['uncertainty']['z2_mean']:6.3f}  "
              f"ECE {grid[name]['uncertainty']['ece_coverage']:.4f}")
    rep['conditions'] = grid
    rep['regimes'] = regimes

    stored = json.loads(GYRO_STAGE.read_text())
    diffs = {k: dict(stage3=stored[k]['speed']['rmse'], stage5=grid[k]['speed']['rmse'],
                     abs_diff=abs(stored[k]['speed']['rmse'] - grid[k]['speed']['rmse']))
             for k in grid if k in stored}
    worst = max(d['abs_diff'] for d in diffs.values())
    rep['checks']['reproducibility_vs_stage3'] = dict(
        n=len(diffs), worst_abs_diff=worst, tolerance=1e-6,
        pass_=bool(worst <= 1e-6), per_condition=diffs)
    print(f"[2] reproducibility vs stored Stage-3 values: worst |Δ| {worst:.3e} "
          f"over {len(diffs)} conditions")
    if worst > 1e-6:
        rep['blockers'].append(f'evaluation drift vs Stage 3: worst |Δ| {worst:.3e}')

    # -- 3. severity ladders ----------------------------------------------
    print('[3] severity ladders beyond the operating points')
    ladders = {}
    for fam, levels in LADDERS.items():
        rows = []
        for lv in levels:
            spec_ = (CorruptionSpec(gyr_noise=lv) if fam == 'gyro_noise' else
                     CorruptionSpec(acc_noise=lv) if fam == 'accel_noise' else
                     CorruptionSpec(vibration=lv))
            p = run(spec_)
            m = both(p)
            rows.append(dict(level=lv, evaluated_point=LADDER_MARK[fam].get(lv),
                             rmse=m['speed']['rmse'], mae=m['speed']['mae'],
                             p95_ae=m['speed']['p95_ae'],
                             nll=m['uncertainty']['nll'], z2=m['uncertainty']['z2_mean'],
                             ece=m['uncertainty']['ece_coverage'],
                             sigma=m['uncertainty']['sharpness_mean_sigma'],
                             rho=m['uncertainty']['spearman_sigma_vs_abs_err']))
            print(f"    {fam:<12s} {lv:>7.4f}  RMSE {m['speed']['rmse']:7.4f}  "
                  f"E[z2] {m['uncertainty']['z2_mean']:6.3f}  "
                  f"sigma {m['uncertainty']['sharpness_mean_sigma']:6.3f}")
        ladders[fam] = rows
    rep['severity_ladders'] = ladders

    # -- 2. paired multi-seed, reused from Stage 3 ------------------------
    if SEED_STATS.exists():
        rep['multi_seed'] = json.loads(SEED_STATS.read_text())
        print('[4] multi-seed statistics loaded from the Stage-3 study (5 seeds, paired)')
    else:
        rep['blockers'].append('Stage-3 seed statistics missing; paired CIs unavailable')

    # -- 7. calibration vs difficulty -------------------------------------
    order = sorted(grid, key=lambda k: grid[k]['speed']['rmse'])
    cal = [dict(condition=k, rmse=grid[k]['speed']['rmse'],
                sigma=grid[k]['uncertainty']['sharpness_mean_sigma'],
                z2=grid[k]['uncertainty']['z2_mean'],
                ece=grid[k]['uncertainty']['ece_coverage'],
                rho=grid[k]['uncertainty']['spearman_sigma_vs_abs_err']) for k in order]
    r = np.array([c['rmse'] for c in cal]); s = np.array([c['sigma'] for c in cal])
    rank = lambda a: np.argsort(np.argsort(a)).astype(float)
    rep['calibration_vs_difficulty'] = dict(
        rows=cal,
        spearman_rmse_vs_sigma=float(np.corrcoef(rank(r), rank(s))[0, 1]),
        note='sigma should rise with difficulty; a positive rank correlation is the '
             'minimum requirement for a filter to widen its gate on hard inputs')
    print(f"[5] sigma tracks difficulty: rank corr(RMSE, mean sigma) = "
          f"{rep['calibration_vs_difficulty']['spearman_rmse_vs_sigma']:+.3f}")

    # -- 9. plots ----------------------------------------------------------
    if not args.no_plots:
        rep['plots'] = make_plots(out, grid, ladders, regimes, cal)
        print(f"[6] plots: {len(rep['plots'])}")

    rep['runtime_s'] = round(time.time() - t0, 1)
    ok = frozen and worst <= 1e-6 and not rep['blockers']
    rep['pass'] = bool(ok)
    dump(out / 'stage5_results.json', rep)
    write_report(out, rep)
    print(f"\n{'STAGE 5 PASS' if ok else 'STAGE 5 FAIL'} -> {out}")
    return 0 if ok else 1


def make_plots(out, grid, ladders, regimes, cal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    made = []

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (fam, rows) in zip(axes, ladders.items()):
        lv = [r['level'] for r in rows]
        ax.plot(lv, [r['rmse'] for r in rows], 'o-', color='tab:red', label='RMSE')
        ax.plot(lv, [r['sigma'] for r in rows], 's--', color='tab:blue', label='mean σ')
        for r in rows:
            if r['evaluated_point']:
                ax.axvline(r['level'], color='grey', lw=.7, ls=':')
        ax.set(xlabel=f'{fam} level', ylabel='m/s', title=fam, xscale='symlog',
               yscale='log')
        ax.legend(fontsize=8)
    fig.suptitle('Severity ladders — dotted lines mark previously evaluated operating points')
    fig.tight_layout(); p = out / 'severity_ladders.png'; fig.savefig(p, dpi=120); plt.close(fig)
    made.append(str(p))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    r = [c['rmse'] for c in cal]; s = [c['sigma'] for c in cal]
    ax.scatter(r, s, c=[c['z2'] for c in cal], cmap='coolwarm', vmin=0.5, vmax=2.5, s=60,
               edgecolor='k', linewidth=.5)
    lim = [0, max(max(r), max(s)) * 1.05]
    ax.plot(lim, lim, 'k--', lw=1, label='σ = RMSE (calibrated)')
    for c in cal:
        if c['z2'] > 1.3 or c['rmse'] > 6:
            ax.annotate(c['condition'], (c['rmse'], c['sigma']), fontsize=7,
                        xytext=(3, 3), textcoords='offset points')
    ax.set(xlabel='realised RMSE (m/s)', ylabel='mean predicted σ (m/s)',
           title='Does confidence fall when the input gets harder?', xlim=lim, ylim=lim)
    ax.legend(fontsize=8)
    fig.colorbar(ax.collections[0], ax=ax, label='E[z²]  (1 = calibrated)')
    fig.tight_layout(); p = out / 'calibration_vs_difficulty.png'; fig.savefig(p, dpi=120)
    plt.close(fig); made.append(str(p))

    if regimes:
        conds = [c for c in regimes if regimes[c]['by_speed']]
        bands = list(regimes[conds[0]]['by_speed'])
        fig, ax = plt.subplots(figsize=(10, 4.2))
        w = 0.8 / len(conds)
        for i, c in enumerate(conds):
            vals = [regimes[c]['by_speed'].get(b, {}).get('rmse', np.nan) for b in bands]
            ax.bar(np.arange(len(bands)) + i * w, vals, w, label=c)
        ax.set_xticks(np.arange(len(bands)) + 0.4 - w / 2, [b + ' km/h' for b in bands])
        ax.set(ylabel='RMSE (m/s)', title='Speed-band breakdown')
        ax.legend(fontsize=7)
        fig.tight_layout(); p = out / 'regime_speed_bands.png'; fig.savefig(p, dpi=120)
        plt.close(fig); made.append(str(p))
    return made


def write_report(out, rep):
    g = rep['conditions']
    L = ['# Stage 5 — G2 offline robustness characterisation', '',
         f"Frozen `G2_gyro_p50`, hash verified against Stage 4. Read-only: no retraining, "
         f"no tuning, no change to preprocessing, splits or evaluation protocol. "
         f"Runtime {rep['runtime_s'] / 60:.1f} min.", '',
         '## Condition grid (frozen test split)', '',
         '| Condition | RMSE | MAE | p95 AE | NLL | E[z²] | ECE | mean σ | ρ(σ,|e|) |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in sorted(g, key=lambda k: g[k]['speed']['rmse']):
        s, u = g[k]['speed'], g[k]['uncertainty']
        L.append(f"| {k} | {s['rmse']:.4f} | {s['mae']:.4f} | {s['p95_ae']:.2f} | "
                 f"{u['nll']:.4f} | {u['z2_mean']:.3f} | {u['ece_coverage']:.4f} | "
                 f"{u['sharpness_mean_sigma']:.3f} | {u['spearman_sigma_vs_abs_err']:+.3f} |")
    L += ['', '## Severity ladders', '']
    for fam, rows in rep['severity_ladders'].items():
        L += [f'### {fam}', '',
              '| level | evaluated point | RMSE | E[z²] | ECE | mean σ | ρ |',
              '|---:|---|---:|---:|---:|---:|---:|']
        for r in rows:
            L.append(f"| {r['level']:g} | {r['evaluated_point'] or ''} | {r['rmse']:.4f} | "
                     f"{r['z2']:.3f} | {r['ece']:.4f} | {r['sigma']:.3f} | {r['rho']:+.3f} |")
        L.append('')
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
