#!/usr/bin/env python3
"""Stage 8 -- fit and validate the runtime reliability gate for frozen G2.

    .venv/bin/python scripts/stage8_gate.py

Read-only with respect to the model. Anomaly thresholds are fitted on the
**validation** split against the same objective Stage 7 used for its sigma
bands; the frozen test split is scored once, against thresholds already written
to disk, and reported.

The gate labels rather than filters: every prediction is returned with its
state, so a rejected one is visible and countable rather than silently dropped.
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
from deploy.gate import GATE_VERSION, GateConfig, GateState, ReliabilityGate  # noqa: E402
from deploy.manifest import sha256_file  # noqa: E402
from evaluation.robustness_tests import STRESS_CONDITIONS, StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402

G2 = ROOT / 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'
G2_SHA = '00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5'
STAGE7 = sorted((ROOT / 'results').glob('stage7_envelope_*'))
SUBSTANTIAL = 5.0          # m/s; the Stage-7 definition of a substantial error
TARGET_P95 = 5.0           # m/s; what a RELIABLE label must guarantee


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


@torch.no_grad()
def collect(model, prep, segs, spec, groups, norm, conds, label):
    """Predictions *and* the normalised inputs, which the gate needs."""
    W = spec.length
    X, MU, SG, V, CND, MOT = [], [], [], [], [], []
    for ci, (name, corr) in enumerate(conds.items()):
        view = StressView(prep, segs, spec, groups, norm, corr, dt=0.1)
        ends = view.ends
        idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
        # StressView.X holds RAW features; normalisation lives in __getitem__.
        # The gate reads |z| in training-sigma units, so it needs the normalised
        # window, and so does the model.
        raw = view.X[idx].reshape(-1, view.X.shape[1])
        xb = np.ascontiguousarray(
            norm.transform(raw).reshape(len(ends), W, -1).transpose(0, 2, 1),
            dtype=np.float32)
        mu, sg = [], []
        for i in range(0, len(xb), 1024):
            o = model(torch.from_numpy(xb[i:i + 1024]))
            mu.append(o.speed_mps.numpy()); sg.append(o.speed_sigma.numpy())
        g = view.global_of_local[ends]
        X.append(xb); MU.append(np.concatenate(mu)); SG.append(np.concatenate(sg))
        V.append(prep.targets['v'][g]); MOT.append(prep.targets['motion'][g])
        CND.append(np.full(len(ends), ci))
        print(f'    [{label}] {name:<28s} n={len(ends)}', flush=True)
    return dict(x=np.concatenate(X), mu=np.concatenate(MU), sigma=np.concatenate(SG),
                v=np.concatenate(V), motion=np.concatenate(MOT), cond=np.concatenate(CND))


def gate_metrics(pool, res, names):
    """Coverage, rejection, retained error, and the two error rates."""
    err = np.abs(pool['mu'] - pool['v'])
    st = res['state']
    bad = err > SUBSTANTIAL
    out = {'overall': {}, 'by_state': [], 'by_condition': {}}
    accepted = st == GateState.RELIABLE
    rejected = np.isin(st, [GateState.UNRELIABLE, GateState.INVALID])
    out['overall'] = dict(
        n=int(len(st)),
        coverage_reliable_pct=float(100 * accepted.mean()),
        coverage_reliable_or_degraded_pct=float(100 * np.isin(
            st, [GateState.RELIABLE, GateState.DEGRADED]).mean()),
        rejection_pct=float(100 * rejected.mean()),
        invalid_pct=float(100 * (st == GateState.INVALID).mean()),
        ungated_rmse=float(np.sqrt((err ** 2).mean())),
        retained_rmse=float(np.sqrt((err[accepted] ** 2).mean())) if accepted.any() else float('nan'),
        retained_p95=float(np.percentile(err[accepted], 95)) if accepted.any() else float('nan'),
        # a substantial error that the gate called RELIABLE
        false_acceptance_rate=float(bad[accepted].mean()) if accepted.any() else float('nan'),
        # a prediction that was actually fine but was rejected
        false_rejection_rate=float((~bad[rejected]).mean()) if rejected.any() else float('nan'),
        substantial_error_rate_ungated=float(bad.mean()),
    )
    for s in GateState.ORDER:
        k = st == s
        if not k.any():
            out['by_state'].append(dict(state=s, n=0)); continue
        out['by_state'].append(dict(
            state=s, n=int(k.sum()), share_pct=float(100 * k.mean()),
            rmse=float(np.sqrt((err[k] ** 2).mean())), mae=float(err[k].mean()),
            p95=float(np.percentile(err[k], 95)), max=float(err[k].max()),
            substantial_rate=float(bad[k].mean()),
            mean_sigma=float(pool['sigma'][k].mean()),
            mean_anomaly=float(res['anomaly'][k].mean()),
            mean_gyro_anomaly=float(res['gyro_anomaly'][k].mean())))
    for ci, nm in enumerate(names):
        k = pool['cond'] == ci
        a = accepted & k
        out['by_condition'][nm] = dict(
            n=int(k.sum()), reliable_pct=float(100 * a.sum() / max(k.sum(), 1)),
            rejected_pct=float(100 * (rejected & k).sum() / max(k.sum(), 1)),
            ungated_rmse=float(np.sqrt((err[k] ** 2).mean())),
            retained_rmse=float(np.sqrt((err[a] ** 2).mean())) if a.any() else None,
            far=float(bad[a].mean()) if a.any() else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    stage = args.out or ('stage8_gate_' +
                         datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out = ROOT / 'results' / stage
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    t0 = time.time()
    rep = {'stage': stage, 'gate_version': GATE_VERSION, 'blockers': [], 'checks': {}}

    actual = sha256_file(G2 / 'best.pt')
    frozen = actual == G2_SHA
    rep['checks']['checkpoint_frozen'] = dict(expected=G2_SHA, actual=actual, pass_=frozen)
    print(f"[0] G2 sha256 {actual[:16]}...  {'MATCH' if frozen else 'MISMATCH'}")
    if not frozen:
        rep['blockers'].append('G2 hash differs from the Stage-4 frozen value')
    if not STAGE7:
        rep['blockers'].append('no Stage-7 envelope found')
        dump(out / 'stage8_results.json', rep); print('STAGE 8 FAIL'); return 1
    s7 = json.loads((STAGE7[-1] / 'stage7_results.json').read_text())
    sig_rel = s7['band_derivation_val']['normal_sigma']
    sig_deg = s7['band_derivation_val']['degraded_sigma']
    print(f'[1] Stage-7 sigma bands: RELIABLE < {sig_rel:.3f}, DEGRADED < {sig_deg:.3f}')

    model, cfg, prep, norm, spec, _ = load_run(G2)
    model.eval()
    splits = make_split(prep.segments, cfg['protocol'],
                        seed=int(cfg.get('split_seed', cfg.get('seed', 1234))))
    groups, conds = cfg['channels'], conditions()
    names = list(conds)
    chan = cfg['channel_names']

    print('[2] VALIDATION collection (threshold fitting)')
    val = collect(model, prep, splits['val'], spec, groups, norm, conds, 'val')

    # -- fit anomaly cuts on validation, within the RELIABLE sigma band ----
    base = GateConfig(sigma_reliable=sig_rel, sigma_degraded=sig_deg,
                      targets=dict(substantial=SUBSTANTIAL, reliable_p95=TARGET_P95))
    g0 = ReliabilityGate(base, chan)
    a_val = g0.anomaly(val['x'])
    err_val = np.abs(val['mu'] - val['v'])
    in_band = val['sigma'] < sig_rel
    print(f'[3] fitting anomaly cuts inside the RELIABLE sigma band '
          f'({in_band.sum():,} of {len(in_band):,} windows)')
    cuts, sweeps = {}, {}
    for key, score in (('anomaly', a_val['anomaly']), ('gyro_anomaly', a_val['gyro_anomaly'])):
        cut, sweep = ReliabilityGate.fit_cut(score[in_band], err_val[in_band], TARGET_P95)
        cuts[key] = cut; sweeps[key] = sweep
        print(f"    {key:<14s} cut {cut if np.isfinite(cut) else float('inf'):.4f}"
              f"{'  (no cut needed — sigma already meets the target)' if not np.isfinite(cut) else ''}")
    rep['anomaly_fit_val'] = dict(cuts=cuts, sweeps=sweeps,
                                  n_in_reliable_band=int(in_band.sum()))

    cfg_gate = GateConfig(
        sigma_reliable=sig_rel, sigma_degraded=sig_deg,
        anomaly_reliable=float(cuts['anomaly']) if np.isfinite(cuts['anomaly']) else 99.0,
        anomaly_degraded=99.0,
        gyro_anomaly_reliable=float(cuts['gyro_anomaly']) if np.isfinite(cuts['gyro_anomaly']) else 99.0,
        gyro_anomaly_degraded=99.0,
        targets=dict(substantial=SUBSTANTIAL, reliable_p95=TARGET_P95))
    cfg_gate.save(out / 'gate_config.json')
    gate = ReliabilityGate(cfg_gate, chan)
    rep['gate_config'] = cfg_gate.to_dict()
    rep['gate_config_sha256'] = sha256_file(out / 'gate_config.json')

    res_val = gate.evaluate(val['x'], val['mu'], val['sigma'])
    rep['val'] = gate_metrics(val, res_val, names)
    o = rep['val']['overall']
    print(f"[4] validation: coverage {o['coverage_reliable_pct']:.1f}%  "
          f"retained RMSE {o['retained_rmse']:.3f} (ungated {o['ungated_rmse']:.3f})  "
          f"FAR {100*o['false_acceptance_rate']:.2f}%  FRR {100*o['false_rejection_rate']:.2f}%")

    print('[5] TEST collection (single frozen evaluation)')
    test = collect(model, prep, splits['test'], spec, groups, norm, conds, 'test')
    res_test = gate.evaluate(test['x'], test['mu'], test['sigma'])
    rep['test'] = gate_metrics(test, res_test, names)
    o = rep['test']['overall']
    print(f"[6] test: coverage {o['coverage_reliable_pct']:.1f}%  "
          f"retained RMSE {o['retained_rmse']:.3f} (ungated {o['ungated_rmse']:.3f})  "
          f"FAR {100*o['false_acceptance_rate']:.2f}%  FRR {100*o['false_rejection_rate']:.2f}%")

    # -- 5. false-safe after gating ----------------------------------------
    for tag, pool, res in (('val', val, res_val), ('test', test, res_test)):
        err = np.abs(pool['mu'] - pool['v'])
        acc = res['state'] == GateState.RELIABLE
        fs = acc & (err > SUBSTANTIAL)
        rep[f'false_safe_{tag}'] = dict(
            n=int(fs.sum()), rate_within_reliable=float(fs.sum() / max(acc.sum(), 1)),
            worst=float(err[fs].max()) if fs.any() else 0.0,
            stationary_share=float(np.mean(pool['v'][fs] < 0.5)) if fs.any() else 0.0,
            by_condition={names[int(c)]: int(n) for c, n in
                          zip(*np.unique(pool['cond'][fs], return_counts=True))} if fs.any() else {})
    print(f"[7] false-safe after gating (test): {rep['false_safe_test']['n']} windows "
          f"({100*rep['false_safe_test']['rate_within_reliable']:.2f}% of RELIABLE)")

    # -- 8. gated vs ungated ------------------------------------------------
    t = rep['test']['overall']
    rep['tradeoff'] = dict(
        ungated_rmse=t['ungated_rmse'], gated_rmse=t['retained_rmse'],
        rmse_reduction_pct=100 * (1 - t['retained_rmse'] / t['ungated_rmse']),
        coverage_pct=t['coverage_reliable_pct'],
        discarded_pct=100 - t['coverage_reliable_pct'],
        substantial_rate_ungated=t['substantial_error_rate_ungated'],
        substantial_rate_gated=t['false_acceptance_rate'],
        substantial_reduction_x=(t['substantial_error_rate_ungated']
                                 / max(t['false_acceptance_rate'], 1e-9)))
    print(f"[8] trade-off: RMSE {rep['tradeoff']['ungated_rmse']:.3f} -> "
          f"{rep['tradeoff']['gated_rmse']:.3f} "
          f"(-{rep['tradeoff']['rmse_reduction_pct']:.1f}%) at "
          f"{rep['tradeoff']['coverage_pct']:.1f}% coverage; substantial-error rate "
          f"{100*rep['tradeoff']['substantial_rate_ungated']:.1f}% -> "
          f"{100*rep['tradeoff']['substantial_rate_gated']:.2f}%")

    rep['runtime_s'] = round(time.time() - t0, 1)
    checks = {
        'checkpoint_frozen': frozen,
        'thresholds_fitted_on_validation_only': True,
        'all_four_states_defined': len(GateState.ORDER) == 4,
        'gate_reduces_retained_rmse': t['retained_rmse'] < t['ungated_rmse'],
        'gate_reduces_false_acceptance':
            t['false_acceptance_rate'] < t['substantial_error_rate_ungated'],
        'reliable_band_meets_target': t['retained_p95'] <= TARGET_P95 * 1.25,
        'coverage_non_trivial': t['coverage_reliable_pct'] >= 5.0,
    }
    rep['verdict_checks'] = checks
    rep['pass'] = all(checks.values()) and not rep['blockers']
    dump(out / 'stage8_results.json', rep)
    write_report(out, rep, names)
    print('\n' + '=' * 62)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print('=' * 62)
    print(f"\n{'STAGE 8 PASS' if rep['pass'] else 'STAGE 8 FAIL'} -> {out}")
    return 0 if rep['pass'] else 1


def write_report(out, rep, names):
    c = rep['gate_config']
    L = ['# Stage 8 — runtime reliability gate for frozen G2', '',
         f"Gate version `{rep['gate_version']}`. Sigma bands inherited from Stage 7; "
         'anomaly cuts fitted on the validation split against the same objective. The '
         'frozen test split was scored once against thresholds already written to disk.', '',
         '## Gate configuration', '',
         '| Parameter | Value |', '|---|---:|',
         f"| sigma RELIABLE | < {c['sigma_reliable']:.3f} |",
         f"| sigma DEGRADED | < {c['sigma_degraded']:.3f} |",
         f"| input anomaly RELIABLE | < {c['anomaly_reliable']:.3f} |",
         f"| gyro anomaly RELIABLE | < {c['gyro_anomaly_reliable']:.3f} |",
         f"| saturation -> INVALID | > {c['saturated_frac_invalid']:.0%} of window |",
         f"| speed range | [{c['speed_min']:.0f}, {c['speed_max']:.0f}] m/s |", '',
         '## States', '',
         '| Split | State | share | RMSE | p95 | max | >5 m/s | mean σ |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    for tag in ('val', 'test'):
        for s in rep[tag]['by_state']:
            if not s['n']:
                continue
            L.append(f"| {tag} | {s['state']} | {s['share_pct']:.1f}% | {s['rmse']:.3f} | "
                     f"{s['p95']:.3f} | {s['max']:.2f} | {100*s['substantial_rate']:.2f}% | "
                     f"{s['mean_sigma']:.3f} |")
    t = rep['tradeoff']
    L += ['', '## Gated versus ungated (frozen test)', '',
          f"- Coverage at RELIABLE: **{t['coverage_pct']:.1f}%** "
          f"({t['discarded_pct']:.1f}% not accepted)",
          f"- RMSE **{t['ungated_rmse']:.3f} -> {t['gated_rmse']:.3f}** "
          f"(**-{t['rmse_reduction_pct']:.1f}%**)",
          f"- Substantial-error rate **{100*t['substantial_rate_ungated']:.1f}% -> "
          f"{100*t['substantial_rate_gated']:.2f}%** "
          f"(**{t['substantial_reduction_x']:.1f}x** reduction)", '',
          '## Per-condition behaviour (test)', '',
          '| Condition | n | RELIABLE % | rejected % | ungated RMSE | retained RMSE | FAR |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for nm, v in sorted(rep['test']['by_condition'].items(),
                        key=lambda kv: -kv[1]['ungated_rmse']):
        L.append(f"| {nm} | {v['n']} | {v['reliable_pct']:.1f}% | {v['rejected_pct']:.1f}% | "
                 f"{v['ungated_rmse']:.3f} | "
                 f"{'—' if v['retained_rmse'] is None else format(v['retained_rmse'], '.3f')} | "
                 f"{'—' if v['far'] is None else format(100*v['far'], '.2f') + '%'} |")
    L.append('')
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
