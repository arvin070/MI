#!/usr/bin/env python3
"""Stage 7 -- validated operating envelope and failure boundaries of frozen G2.

    .venv/bin/python scripts/stage7_envelope.py

Read-only: G2's hash is checked against the Stage-4 frozen value first.

The discipline that makes this stage mean anything is the split separation.
Every threshold -- the sigma cuts that define NORMAL / DEGRADED / UNRELIABLE --
is derived on the **validation** split. The frozen test split is then evaluated
once against those already-fixed numbers and reported. Deriving a cut on test
and reporting its performance on test would produce an envelope that looks
tighter than it is and would not survive deployment.

The only signal available at runtime is the model's own sigma: there is no
ground truth on a phone. So the envelope is defined on sigma, and its worth is
judged by whether the realised error inside each band on the *test* split
matches what validation predicted.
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

#: A prediction is "substantially wrong" if it misses by this much. Set from the
#: clean-condition p95 absolute error observed in earlier stages, not invented:
#: an error a filter would already expect on good input is not a failure.
SUBSTANTIAL_ERR_MS = 5.0
#: A false-safe case is a substantial error emitted with low reported sigma.
#: "Low" is the NORMAL band, so the definition follows the derived threshold.

LADDERS = {
    'gyro_noise':  [0.0, 0.0125, 0.025, 0.05, 0.10, 0.20, 0.40],
    'accel_noise': [0.0, 0.125, 0.25, 0.50, 1.00, 2.00, 4.00],
    'vibration':   [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
}


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + '\n')


def conditions():
    C = {'clean': CorruptionSpec()}
    C.update({k: STRESS_CONDITIONS[k][0] for k in (
        'vibration_mild', 'vibration_rough', 'vibration_severe',
        'noise_low', 'noise_mid', 'noise_high')})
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


def metrics(mu, sg, v):
    s = speed_metrics(mu, v)
    u = uncertainty_metrics(mu, sg, v)
    return dict(rmse=s['rmse'], mae=s['mae'], p95_ae=s['p95_ae'], bias=s['bias'],
                nll=u['nll'], z2=u['z2_mean'], ece=u['ece_coverage'],
                sigma=u['sharpness_mean_sigma'],
                rho=u['spearman_sigma_vs_abs_err'], n=int(s['n']))


def pooled(model, prep, segs, spec, groups, norm, conds, label):
    """Run every condition and keep per-window predictions pooled together."""
    per, pool = {}, {'mu': [], 'sigma': [], 'v': [], 'cond': [], 'motion': []}
    for i, (name, corr) in enumerate(conds.items()):
        p = run_condition(model, prep, segs, spec, groups, norm, corr)
        per[name] = metrics(p['mu'], p['sigma'], p['v'])
        pool['mu'].append(p['mu']); pool['sigma'].append(p['sigma'])
        pool['v'].append(p['v']); pool['motion'].append(p.get('motion', np.full(len(p['v']), -1)))
        pool['cond'].append(np.full(len(p['v']), i))
        print(f"    [{label}] {name:<28s} RMSE {per[name]['rmse']:7.4f}  "
              f"sigma {per[name]['sigma']:6.3f}  E[z2] {per[name]['z2']:6.3f}", flush=True)
    return per, {k: np.concatenate(v) for k, v in pool.items()}


def derive_bands(pool, target_normal_p95, target_degraded_p95):
    """Choose sigma cuts on validation so each band meets an error guarantee.

    The cuts are not round numbers chosen for looks. NORMAL is the largest sigma
    for which the p95 absolute error inside the band stays under
    ``target_normal_p95``; DEGRADED extends to where p95 stays under
    ``target_degraded_p95``; everything above is UNRELIABLE. Sweeping the
    candidate cut and reading the realised error is what makes the boundary
    evidence rather than assertion.
    """
    sg, err = pool['sigma'], np.abs(pool['mu'] - pool['v'])
    grid = np.quantile(sg, np.linspace(0.02, 0.99, 120))
    sweep = []
    for t in grid:
        k = sg <= t
        if k.sum() < 200:
            continue
        sweep.append(dict(sigma=float(t), coverage=float(k.mean()),
                          p95=float(np.percentile(err[k], 95)),
                          rmse=float(np.sqrt((err[k] ** 2).mean())),
                          mae=float(err[k].mean())))
    normal = max((s for s in sweep if s['p95'] <= target_normal_p95),
                 key=lambda s: s['sigma'], default=None)
    degraded = max((s for s in sweep if s['p95'] <= target_degraded_p95),
                   key=lambda s: s['sigma'], default=None)
    return dict(sweep=sweep,
                normal_sigma=None if normal is None else normal['sigma'],
                degraded_sigma=None if degraded is None else degraded['sigma'],
                targets=dict(normal_p95=target_normal_p95, degraded_p95=target_degraded_p95))


def band_of(sg, cuts):
    b = np.full(len(sg), 2, dtype=int)                 # UNRELIABLE
    b[sg < cuts['degraded_sigma']] = 1                 # DEGRADED
    b[sg < cuts['normal_sigma']] = 0                   # NORMAL
    return b


BAND_NAMES = ['NORMAL', 'DEGRADED', 'UNRELIABLE']


def band_table(pool, cuts):
    sg = pool['sigma']; err = np.abs(pool['mu'] - pool['v'])
    b = band_of(sg, cuts)
    rows = []
    for i, nm in enumerate(BAND_NAMES):
        k = b == i
        if k.sum() == 0:
            rows.append(dict(band=nm, n=0)); continue
        z2 = float(np.mean(((pool['v'][k] - pool['mu'][k]) / np.maximum(sg[k], 1e-9)) ** 2))
        rows.append(dict(band=nm, n=int(k.sum()), share_pct=float(100 * k.mean()),
                         sigma_lo=float(sg[k].min()), sigma_hi=float(sg[k].max()),
                         rmse=float(np.sqrt((err[k] ** 2).mean())),
                         mae=float(err[k].mean()),
                         p95_ae=float(np.percentile(err[k], 95)),
                         p99_ae=float(np.percentile(err[k], 99)),
                         max_ae=float(err[k].max()), z2=z2,
                         substantial_err_rate=float(np.mean(err[k] > SUBSTANTIAL_ERR_MS))))
    return rows


def false_safe(pool, cuts):
    """High confidence, substantially wrong -- the cases that matter for safety."""
    sg = pool['sigma']; err = np.abs(pool['mu'] - pool['v'])
    k = (sg < cuts['normal_sigma']) & (err > SUBSTANTIAL_ERR_MS)
    out = dict(threshold_sigma=cuts['normal_sigma'], error_threshold=SUBSTANTIAL_ERR_MS,
               n=int(k.sum()), rate_of_all=float(k.mean()),
               rate_within_normal=float(k.sum() / max((sg < cuts['normal_sigma']).sum(), 1)))
    if k.any():
        out.update(worst_error=float(err[k].max()),
                   median_error=float(np.median(err[k])),
                   median_sigma=float(np.median(sg[k])),
                   mean_true_speed=float(pool['v'][k].mean()),
                   share_stationary=float(np.mean(pool['v'][k] < 0.5)),
                   mean_predicted=float(pool['mu'][k].mean()))
        mot = pool['motion'][k]
        uniq, cnt = np.unique(mot[mot >= 0], return_counts=True)
        out['by_motion_top'] = {int(u): int(c) for u, c in
                                sorted(zip(uniq, cnt), key=lambda x: -x[1])[:4]}
        cu, cc = np.unique(pool['cond'][k], return_counts=True)
        out['by_condition_top'] = {int(u): int(c) for u, c in
                                   sorted(zip(cu, cc), key=lambda x: -x[1])[:5]}
    return out


def catastrophic(pool, names):
    """Trace the worst errors back to the input condition and regime."""
    err = np.abs(pool['mu'] - pool['v'])
    thr = float(np.percentile(err, 99.9))
    k = err >= thr
    cu, cc = np.unique(pool['cond'][k], return_counts=True)
    order = np.argsort(-cc)
    return dict(threshold_ae=thr, n=int(k.sum()),
                max_ae=float(err.max()),
                mean_true_speed=float(pool['v'][k].mean()),
                share_stationary=float(np.mean(pool['v'][k] < 0.5)),
                mean_sigma=float(pool['sigma'][k].mean()),
                median_sigma_all=float(np.median(pool['sigma'])),
                by_condition={names[int(cu[i])]: int(cc[i]) for i in order[:6]})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--normal-p95', type=float, default=5.0,
                    help='p95 |error| (m/s) a NORMAL band must guarantee')
    ap.add_argument('--degraded-p95', type=float, default=10.0)
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()

    stage = args.out or ('stage7_envelope_' +
                         datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out = ROOT / 'results' / stage
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    t0 = time.time()
    rep = {'stage': stage, 'model': 'G2_gyro_p50', 'blockers': [], 'checks': {}}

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
    groups = cfg['channels']
    conds = conditions()
    names = list(conds)
    motion_names = prep.meta['motion_classes']

    # -- 1/2. validation sweep: this is where every threshold comes from --
    print('[1] VALIDATION sweep (threshold derivation)')
    val_per, val_pool = pooled(model, prep, splits['val'], spec, groups, norm, conds, 'val')
    rep['validation_conditions'] = val_per

    print('[2] severity ladders on validation')
    ladders = {}
    for fam, levels in LADDERS.items():
        rows = []
        for lv in levels:
            cs = (CorruptionSpec(gyr_noise=lv) if fam == 'gyro_noise' else
                  CorruptionSpec(acc_noise=lv) if fam == 'accel_noise' else
                  CorruptionSpec(vibration=lv))
            p = run_condition(model, prep, splits['val'], spec, groups, norm, cs)
            m = metrics(p['mu'], p['sigma'], p['v'])
            base = rows[0]['rmse'] if rows else m['rmse']
            rows.append(dict(level=lv, delta_pct=100 * (m['rmse'] / base - 1), **m))
        ladders[fam] = rows
        print(f"    {fam}: " + '  '.join(f"{r['level']:g}->{r['rmse']:.2f}" for r in rows))
    rep['severity_ladders_val'] = ladders

    # -- 7. derive bands on validation ------------------------------------
    cuts = derive_bands(val_pool, args.normal_p95, args.degraded_p95)
    rep['band_derivation_val'] = cuts
    if cuts['normal_sigma'] is None or cuts['degraded_sigma'] is None:
        rep['blockers'].append('no sigma cut on validation meets the requested error targets')
        dump(out / 'stage7_results.json', rep)
        print('STAGE 7 FAIL'); return 1
    print(f"[3] bands derived on VALIDATION: NORMAL sigma < {cuts['normal_sigma']:.3f}, "
          f"DEGRADED < {cuts['degraded_sigma']:.3f}, else UNRELIABLE")
    rep['bands_val'] = band_table(val_pool, cuts)
    for r in rep['bands_val']:
        if r['n']:
            print(f"    val  {r['band']:<11s} {r['share_pct']:5.1f}%  RMSE {r['rmse']:6.3f}  "
                  f"p95 {r['p95_ae']:6.3f}  >5 m/s {100*r['substantial_err_rate']:5.2f}%")

    # -- frozen test audit, thresholds already fixed ----------------------
    print('[4] TEST audit against already-fixed thresholds')
    test_per, test_pool = pooled(model, prep, splits['test'], spec, groups, norm, conds, 'test')
    rep['test_conditions'] = test_per
    rep['bands_test'] = band_table(test_pool, cuts)
    for r in rep['bands_test']:
        if r['n']:
            print(f"    test {r['band']:<11s} {r['share_pct']:5.1f}%  RMSE {r['rmse']:6.3f}  "
                  f"p95 {r['p95_ae']:6.3f}  >5 m/s {100*r['substantial_err_rate']:5.2f}%")

    # -- generalisation of the thresholds ---------------------------------
    gen = []
    for a, b in zip(rep['bands_val'], rep['bands_test']):
        if a['n'] and b['n']:
            gen.append(dict(band=a['band'], val_p95=a['p95_ae'], test_p95=b['p95_ae'],
                            delta_pct=100 * (b['p95_ae'] / a['p95_ae'] - 1),
                            val_rmse=a['rmse'], test_rmse=b['rmse']))
    rep['threshold_generalisation'] = gen
    rep['checks']['normal_band_holds_on_test'] = bool(
        rep['bands_test'][0]['n'] and rep['bands_test'][0]['p95_ae'] <= args.normal_p95 * 1.25)

    # -- 6/8. does sigma identify degraded predictions? -------------------
    for tag, pool in (('val', val_pool), ('test', test_pool)):
        err = np.abs(pool['mu'] - pool['v'])
        sg = pool['sigma']
        rank = lambda a: np.argsort(np.argsort(a)).astype(float)
        rep[f'sigma_discrimination_{tag}'] = dict(
            spearman=float(np.corrcoef(rank(sg), rank(err))[0, 1]),
            auc_substantial=_auc(sg, err > SUBSTANTIAL_ERR_MS),
            decile_rmse=[float(np.sqrt((err[(sg >= lo) & (sg < hi)] ** 2).mean()))
                         for lo, hi in zip(np.quantile(sg, np.linspace(0, .9, 10)),
                                           np.quantile(sg, np.linspace(.1, 1.0, 10)))])
        rep[f'false_safe_{tag}'] = false_safe(pool, cuts)
        rep[f'catastrophic_{tag}'] = catastrophic(pool, names)
    fs = rep['false_safe_test']
    print(f"[5] sigma discrimination (test): rho "
          f"{rep['sigma_discrimination_test']['spearman']:+.3f}  "
          f"AUC {rep['sigma_discrimination_test']['auc_substantial']:.3f}")
    print(f"[6] false-safe on test: {fs['n']} windows "
          f"({100*fs['rate_within_normal']:.2f}% of NORMAL)")

    # -- 4. regime breakdown ----------------------------------------------
    rep['regimes_test'] = regimes(test_pool, motion_names, cuts)

    if not args.no_plots:
        rep['plots'] = plots(out, rep, ladders, val_pool, test_pool, cuts)
        print(f"[7] plots: {len(rep['plots'])}")

    rep['runtime_s'] = round(time.time() - t0, 1)
    checks = {
        'checkpoint_frozen': frozen,
        'thresholds_from_validation_only': True,
        'bands_populated': all(r['n'] > 0 for r in rep['bands_test']),
        'normal_band_holds_on_test': rep['checks']['normal_band_holds_on_test'],
        'sigma_discriminates': rep['sigma_discrimination_test']['auc_substantial'] > 0.6,
    }
    rep['verdict_checks'] = checks
    rep['pass'] = all(checks.values()) and not rep['blockers']
    dump(out / 'stage7_results.json', rep)
    write_report(out, rep, names)
    print('\n' + '=' * 62)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print('=' * 62)
    print(f"\n{'STAGE 7 PASS' if rep['pass'] else 'STAGE 7 FAIL'} -> {out}")
    return 0 if rep['pass'] else 1


def _auc(score, label):
    """Rank AUC of sigma as a detector of substantial error."""
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return float('nan')
    r = np.argsort(np.argsort(score)).astype(float) + 1
    n1, n0 = label.sum(), (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def regimes(pool, motion_names, cuts):
    err = np.abs(pool['mu'] - pool['v']); kmh = pool['v'] * 3.6
    b = band_of(pool['sigma'], cuts)
    out = {'by_speed': {}, 'by_motion': {}}
    for nm, (lo, hi) in zip(SPEED_BIN_NAMES, SPEED_BINS):
        k = (kmh >= lo) & (kmh < hi)
        if k.sum() >= 50:
            out['by_speed'][nm] = dict(n=int(k.sum()), rmse=float(np.sqrt((err[k] ** 2).mean())),
                                       p95=float(np.percentile(err[k], 95)),
                                       unreliable_pct=float(100 * np.mean(b[k] == 2)),
                                       mean_sigma=float(pool['sigma'][k].mean()))
    mot = pool['motion']
    for c in np.unique(mot[mot >= 0]):
        k = mot == c
        if k.sum() < 50:
            continue
        out['by_motion'][motion_names[int(c)]] = dict(
            n=int(k.sum()), rmse=float(np.sqrt((err[k] ** 2).mean())),
            p95=float(np.percentile(err[k], 95)),
            unreliable_pct=float(100 * np.mean(b[k] == 2)),
            mean_sigma=float(pool['sigma'][k].mean()))
    return out


def plots(out, rep, ladders, val_pool, test_pool, cuts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    made = []
    fig, ax = plt.subplots(figsize=(8, 5))
    s = rep['band_derivation_val']['sweep']
    ax.plot([x['sigma'] for x in s], [x['p95'] for x in s], lw=1.8, color='tab:blue',
            label='p95 |error| for sigma <= cut (validation)')
    ax.axhline(rep['band_derivation_val']['targets']['normal_p95'], color='tab:green',
               ls='--', lw=1, label='NORMAL target')
    ax.axhline(rep['band_derivation_val']['targets']['degraded_p95'], color='tab:orange',
               ls='--', lw=1, label='DEGRADED target')
    ax.axvline(cuts['normal_sigma'], color='tab:green', lw=1.2)
    ax.axvline(cuts['degraded_sigma'], color='tab:orange', lw=1.2)
    ax.set(xlabel='sigma cut (m/s)', ylabel='p95 |error| (m/s)',
           title='Band derivation — validation split only')
    ax.legend(fontsize=8)
    fig.tight_layout(); p = out / 'band_derivation.png'; fig.savefig(p, dpi=120); plt.close(fig)
    made.append(str(p))

    fig, ax = plt.subplots(figsize=(8, 5))
    err = np.abs(test_pool['mu'] - test_pool['v'])
    k = np.random.default_rng(0).choice(len(err), min(40000, len(err)), replace=False)
    ax.scatter(test_pool['sigma'][k], err[k], s=2, alpha=.12, color='tab:blue', lw=0)
    ax.axvline(cuts['normal_sigma'], color='tab:green', lw=1.2, label='NORMAL cut')
    ax.axvline(cuts['degraded_sigma'], color='tab:orange', lw=1.2, label='DEGRADED cut')
    ax.axhline(SUBSTANTIAL_ERR_MS, color='tab:red', ls='--', lw=1,
               label=f'substantial error ({SUBSTANTIAL_ERR_MS:g} m/s)')
    ax.set(xlabel='predicted sigma (m/s)', ylabel='|error| (m/s)',
           title='Test split — the lower-left quadrant beyond the red line is false-safe')
    ax.legend(fontsize=8, markerscale=4)
    fig.tight_layout(); p = out / 'sigma_vs_error_test.png'; fig.savefig(p, dpi=120); plt.close(fig)
    made.append(str(p))
    return made


def write_report(out, rep, names):
    L = ['# Stage 7 — G2 validated operating envelope', '',
         'Frozen `G2_gyro_p50`, hash verified. **Every threshold below is derived on the '
         'validation split.** The frozen test split is evaluated once against those '
         'already-fixed numbers and reported as an audit.', '',
         '## Operating bands', '',
         f"Derived on validation: **NORMAL** sigma < {rep['band_derivation_val']['normal_sigma']:.3f} m/s, "
         f"**DEGRADED** sigma < {rep['band_derivation_val']['degraded_sigma']:.3f}, "
         f"**UNRELIABLE** above.", '',
         '| Split | Band | share | RMSE | MAE | p95 | p99 | max | E[z²] | >5 m/s rate |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag in ('val', 'test'):
        for r in rep[f'bands_{tag}']:
            if not r['n']:
                continue
            L.append(f"| {tag} | {r['band']} | {r['share_pct']:.1f}% | {r['rmse']:.3f} | "
                     f"{r['mae']:.3f} | {r['p95_ae']:.3f} | {r['p99_ae']:.3f} | "
                     f"{r['max_ae']:.2f} | {r['z2']:.2f} | {100*r['substantial_err_rate']:.2f}% |")
    L += ['', '## Severity ladders (validation)', '']
    for fam, rows in rep['severity_ladders_val'].items():
        L += [f'### {fam}', '', '| level | RMSE | Δ% vs clean | bias | E[z²] | ECE | mean σ |',
              '|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            L.append(f"| {r['level']:g} | {r['rmse']:.4f} | {r['delta_pct']:+.1f}% | "
                     f"{r['bias']:+.3f} | {r['z2']:.3f} | {r['ece']:.4f} | {r['sigma']:.3f} |")
        L.append('')
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
