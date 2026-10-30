#!/usr/bin/env python3
"""Regression-recovery stage, continued from the accepted G2_gyro_p50.

Run: .venv/bin/python scripts/run_regression_recovery_experiments.py

Recovers the two conditions the gyroscope stage regressed -- `vibration_rough`
(+5.66%) and `vibration_rough+noise_low` (+5.34%) -- without giving back its
gains on `noise_high` and `vibration_mild+noise_high`.

Diagnosis. Adding gyro-noise events did not change how much rough vibration the
model sees (11.94% -> 12.13% of windows). It changed what rough vibration
co-occurs with: P(clean gyro | rough vibration) fell from 22.7% to 10.7%. The
model therefore learned to discount the gyroscope whenever vibration is high,
which costs it precisely when the gyroscope is trustworthy. The evidence matches
that reading exactly -- `vibration_rough+noise_high` improved 6.75% while
`vibration_rough` (clean gyro) and `vibration_rough+noise_low` regressed.

The intervention is a conditional-probability repair, not more corruption:
`p_vib_clean_gyro` adds rough-band vibration only to windows whose gyroscope is
still clean. At 0.30 it restores P(clean gyro | rough vibration) to 20.9% while
leaving total gyro exposure at 40.2%, unchanged from G2. Lowering
`p_gyro_noise` instead reaches only 14.4% and cuts gyro exposure, which is what
bought the `noise_high` gain -- so that alternative is run as R3 for comparison
rather than assumed inferior. R5 raises the *marginal* vibration rate without
touching the conditional, which distinguishes the two explanations.

Terminology. `vibration` and `acc_noise` are the same primitive: zero-mean
Gaussian noise on the accelerometer, bit-identical at equal sigma. So
`vibration_mild` and `acc_only_high` are one condition reported twice. Both names
are retained for continuity with earlier stages, and the report says so; only the
gyroscope component of the `noise_*` conditions is physically distinct.

Existing artifacts are hashed and never overwritten; each invocation creates a
new stage directory. Individual training subprocesses use --train-run.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train import build_everything
from scripts.evaluate import load_run, predict
from data.dataset import WindowView
from data.splits import make_split
from evaluation.robustness_tests import STRESS_CONDITIONS, run_condition
from data.corruption import CorruptionSpec
from evaluation.speed_metrics import speed_metrics
from evaluation.uncertainty_metrics import uncertainty_metrics
from training.trainer import Trainer, TrainConfig, set_seed

BASE = ROOT / 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'
#: conditions this stage must recover
RECOVER = ('vibration_rough', 'vibration_rough+noise_low')
#: gains from earlier stages that must survive
PROTECT = ('noise_high', 'vibration_mild+noise_high')
TARGET = 'noise_high'

CLEAN_VIB = dict(vib_clean_min=1.50, vib_clean_max=2.50)
VARIANTS = {
    'R0_control': {},
    'R1_cleanvib_p30': dict(p_vib_clean_gyro=0.30, **CLEAN_VIB),
    'R2_cleanvib_p50': dict(p_vib_clean_gyro=0.50, **CLEAN_VIB),
    'R3_gyro_p35': dict(p_gyro_noise=0.35),
    'R4_cleanvib_p30_gyro_p40': dict(p_vib_clean_gyro=0.30, p_gyro_noise=0.40, **CLEAN_VIB),
    'R5_vib_p50_marginal': dict(p_vibration=0.50),
}
LOSS_OVERRIDE = {}

CONDITIONS = {k: STRESS_CONDITIONS[k] for k in (
    'vibration_mild', 'vibration_rough', 'vibration_severe',
    'noise_low', 'noise_mid', 'noise_high')}
for vn in ('mild', 'rough', 'severe'):
    for nn in ('low', 'mid', 'high'):
        v = STRESS_CONDITIONS['vibration_' + vn][0]
        n = STRESS_CONDITIONS['noise_' + nn][0]
        CONDITIONS[f'vibration_{vn}+noise_{nn}'] = (
            CorruptionSpec(vibration=v.vibration, acc_noise=n.acc_noise,
                           gyr_noise=n.gyr_noise), 'combined')
# Single-triad isolation, so the gyroscope contribution is measured directly
# rather than inferred from the coupled condition.
for nn in ('low', 'mid', 'high'):
    n = STRESS_CONDITIONS['noise_' + nn][0]
    CONDITIONS[f'gyro_only_{nn}'] = (CorruptionSpec(gyr_noise=n.gyr_noise), 'isolation')
    CONDITIONS[f'acc_only_{nn}'] = (CorruptionSpec(acc_noise=n.acc_noise), 'isolation')


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float) + '\n')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def train(stage, tag):
    cfg = copy.deepcopy(json.loads((BASE / 'config.json').read_text()))
    cfg['tag'] = tag
    cfg['augment'].update(VARIANTS[tag])
    cfg['loss'].update(LOSS_OVERRIDE.get(tag, {}))
    cfg['train'].update(epochs=8, lr=3e-4, num_workers=2)
    cfg['torch_threads'] = 3
    cfg['initial_checkpoint'] = str(BASE / 'best.pt')
    cfg['initial_checkpoint_sha256'] = sha(BASE / 'best.pt')
    cfg['continuation'] = dict(optimizer='fresh AdamW', nll_warmup='already completed',
                               epochs=8, purpose='recover rough-vibration regressions without losing gyro gains')
    out = ROOT / 'checkpoints' / stage / tag
    out.mkdir(parents=True, exist_ok=False)
    set_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    prep, views, norm, info, model, loss, *_ = build_everything(cfg)
    assert norm.to_dict() == json.loads((BASE / 'normaliser.json').read_text())
    assert info == cfg['split_info'], 'Dataset split or window count changed'
    model.load_state_dict(torch.load(BASE / 'best.pt', weights_only=False,
                                     map_location='cpu')['model'])
    loss._step = cfg['loss']['nll_warmup_steps']
    dump(out / 'normaliser.json', norm.to_dict())
    trainer = Trainer(model, loss, TrainConfig(**cfg['train']), str(out), cfg)
    started = time.time()
    result = trainer.fit(views['train'], views['val'])
    result.pop('history')
    result['train_seconds'] = time.time() - started
    dump(out / 'result.json', result)


def metrics(p):
    return dict(speed=speed_metrics(p['mu'], p['v']),
                uncertainty=uncertainty_metrics(p['mu'], p['sigma'], p['v']))


def evaluate(run, out, split_name):
    model, cfg, prep, norm, spec, _ = load_run(run)
    splits = make_split(prep.segments, cfg['protocol'], seed=cfg['seed'])
    groups = cfg['channels']
    view = WindowView(prep, splits[split_name], spec, groups, norm, context=cfg['context'])
    p = predict(model, view)
    result = {'clean': metrics(p)}
    predictions = {'clean_mu': p['mu'], 'clean_sigma': p['sigma'],
                   'target': p['v'], 'idx': p['idx']}
    for name, (corr, family) in CONDITIONS.items():
        p = run_condition(model, prep, splits[split_name], spec, groups, norm, corr)
        assert np.array_equal(p['v'], predictions['target'])
        result[name] = dict(**metrics(p), family=family)
        predictions[name + '_mu'] = p['mu']
        predictions[name + '_sigma'] = p['sigma']
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'metrics.json', result)
    np.savez_compressed(out / 'predictions.npz', **predictions)
    print(f"Evaluated {Path(run).name} {split_name}: {summary(result)}", flush=True)
    return result


def summary(m):
    s = {'clean': m['clean']['speed']['rmse']}
    for family in ('vibration', 'noise', 'combined', 'isolation'):
        s[family] = float(np.mean([v['speed']['rmse'] for k, v in m.items()
                                  if v.get('family') == family]))
    for k in RECOVER:
        s['rec_' + k] = m[k]['speed']['rmse']
    for k in PROTECT:
        s['prot_' + k] = m[k]['speed']['rmse']
    s['target_z2'] = m[TARGET]['uncertainty']['z2_mean']
    s['target_ece'] = m[TARGET]['uncertainty']['ece_coverage']
    s['target_rho'] = m[TARGET]['uncertainty']['spearman_sigma_vs_abs_err']
    s['clean_ece'] = m['clean']['uncertainty']['ece_coverage']
    s['mean_ece'] = float(np.mean([v['uncertainty']['ece_coverage'] for v in m.values()]))
    return s


def miscal(z2):
    return abs(float(np.log(max(z2, 1e-9))))


def select(results):
    """Recovery must be real and the earlier gains must survive.

    Both requirements are gates, not score terms: a candidate that recovers rough
    vibration by handing the error back to `noise_high` has not solved anything,
    and one that leaves rough vibration where it is has not addressed the stage.
    """
    base = results[BASE.name]
    b = summary(base)
    rows = {}
    for tag, m in results.items():
        s = summary(m)
        failures = []
        if tag != BASE.name:
            for k in RECOVER:
                if s['rec_' + k] > b['rec_' + k] * 0.97:
                    failures.append('no_recovery:' + k)
        for k in PROTECT:
            if s['prot_' + k] > b['prot_' + k] * 1.03:
                failures.append('lost_protected:' + k)
        if m['clean']['speed']['rmse'] > 1.03 * base['clean']['speed']['rmse']:
            failures.append('clean')
        if s['combined'] > b['combined'] * 1.03:
            failures.append('mean_combined')
        if s['clean_ece'] > b['clean_ece'] + 0.02:
            failures.append('clean_calibration')
        if s['mean_ece'] > b['mean_ece'] + 0.02:
            failures.append('mean_calibration')
        if miscal(s['target_z2']) > miscal(b['target_z2']) + 0.10:
            failures.append('target_calibration_lost')
        if s['target_rho'] < b['target_rho'] - 0.02:
            failures.append('target_sigma_error_correlation_lost')
        score = 0.5 * float(np.mean([s['rec_' + k] / b['rec_' + k] for k in RECOVER]))
        score += 0.3 * float(np.mean([s['prot_' + k] / b['prot_' + k] for k in PROTECT]))
        score += 0.2 * float(np.mean([s[k] / b[k] for k in ('clean', 'vibration', 'noise', 'combined')]))
        score += 0.25 * max(0.0, s['mean_ece'] - b['mean_ece'])
        rows[tag] = dict(**s, target_miscal=miscal(s['target_z2']),
                         score=score, eligible=not failures, rejection_reasons=failures)
    eligible = [t for t in rows if rows[t]['eligible'] and t != BASE.name]
    pick = min(eligible, key=lambda t: rows[t]['score']) if eligible else BASE.name
    return dict(selected=pick, accepted=bool(eligible), candidates=rows,
                rule='Validation only. Recovery gates: each of ' + str(list(RECOVER)) +
                     ' must improve >=3%. Protection gates: each of ' + str(list(PROTECT)) +
                     ', clean and mean combined may not regress >3%; clean/mean ECE may not rise '
                     '>0.02; noise_high |log E[z^2]| may not worsen >0.10 and its rho may not fall '
                     '>0.02. Objective: 0.5 * mean recovery ratio + 0.3 * mean protected ratio + '
                     '0.2 * mean clean/vibration/noise/combined ratio + 0.25 * positive mean ECE change.')


def report(out, selection, test, preserved, attribution):
    from evaluation.robustness_tests import equivalence_note
    pick = selection['selected']
    base, after = test[BASE.name], test[pick]
    acc = selection['accepted']
    lines = ['# Rough-vibration regression-recovery stage', '',
             (f'Accepted on validation: **{pick}**.' if acc else
              f'**No candidate passed acceptance. The baseline {BASE.name} is retained.**'), '',
             'Scope: recover `vibration_rough` and `vibration_rough+noise_low`, which the '
             'gyroscope stage regressed by 5.66% and 5.34%, without giving back its gains on '
             '`noise_high` and `vibration_mild+noise_high`.', '',
             '## Why the gyroscope stage caused this', '',
             'Adding gyro-noise events did not change how much rough vibration the model sees '
             '(11.94% -> 12.13% of windows). It changed what rough vibration co-occurs with: '
             'P(clean gyro | rough vibration) fell from 22.7% to 10.7%. The model learned to '
             'discount the gyroscope whenever vibration is high, which costs it precisely when the '
             'gyroscope is trustworthy. The condition-level evidence matches: '
             '`vibration_rough+noise_high` improved 6.75% while the two clean-gyro cells '
             'regressed.', '',
             '`p_vib_clean_gyro` adds rough-band vibration only to windows whose gyroscope is '
             'still clean, restoring the conditional without adding corruption or reducing gyro '
             'exposure:', '',
             '| Policy | vib>=1.5 | + clean gyro | P(clean gyro \\| rough) | gyro>=0.02 |',
             '|---|---:|---:|---:|---:|',
             '| X3, before the gyro stage | 11.94% | 2.71% | 22.7% | 30.12% |',
             '| G2, accepted baseline | 12.13% | 1.30% | 10.7% | 40.20% |',
             '| + p_vib_clean_gyro=0.30 | 13.55% | 2.84% | 20.9% | 40.23% |',
             '| + p_vib_clean_gyro=0.50 | 14.45% | 3.84% | 26.6% | 40.07% |',
             '| p_gyro_noise=0.35 instead | 11.91% | 1.72% | 14.4% | 36.54% |', '',
             '## Terminology correction', '', equivalence_note(), '',
             'Family means below retain both names so the numbers stay comparable with earlier '
             'stages, but `acc_only_high` is not independent evidence from `vibration_mild` and '
             'the vibration family mean double-counts that corruption by construction.', '',
             '## Held-out test results', '',
             '| Run | Clean | Vibration | Noise | Combined | vib_rough | vib_rough+n_low | noise_high | vib_mild+n_high | E[z²] | ECE | ρ |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag, m in test.items():
        s = summary(m)
        lines.append(f"| {tag} | {s['clean']:.4f} | {s['vibration']:.4f} | {s['noise']:.4f} | "
                     f"{s['combined']:.4f} | **{s['rec_vibration_rough']:.4f}** | "
                     f"**{s['rec_vibration_rough+noise_low']:.4f}** | "
                     f"{s['prot_noise_high']:.4f} | {s['prot_vibration_mild+noise_high']:.4f} | "
                     f"{s['target_z2']:.3f} | {s['target_ece']:.4f} | {s['target_rho']:+.3f} |")
    lines += ['', 'RMSE in m/s. E[z²], ECE and ρ are for `noise_high`.', '',
              f'## {pick} versus {BASE.name} by condition', '',
              '| Condition | Base RMSE | New RMSE | Change | Base MAE | New MAE | Base NLL | New NLL | Base E[z²] | New E[z²] | Base ECE | New ECE | Base ρ | New ρ |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in base:
        bs, as_ = base[k]['speed'], after[k]['speed']
        bu, au = base[k]['uncertainty'], after[k]['uncertainty']
        star = '**' if k in RECOVER + PROTECT else ''
        lines.append(f"| {star}{k}{star} | {bs['rmse']:.4f} | {as_['rmse']:.4f} | "
                     f"{(as_['rmse']/bs['rmse']-1)*100:+.2f}% | {bs['mae']:.4f} | {as_['mae']:.4f} | "
                     f"{bu['nll']:.4f} | {au['nll']:.4f} | {bu['z2_mean']:.3f} | {au['z2_mean']:.3f} | "
                     f"{bu['ece_coverage']:.4f} | {au['ece_coverage']:.4f} | "
                     f"{bu['spearman_sigma_vs_abs_err']:+.3f} | {au['spearman_sigma_vs_abs_err']:+.3f} |")
    worst = max(after, key=lambda k: after[k]['speed']['rmse'])
    lines += ['', f"Dominant remaining evaluated failure mode: **{worst}**, RMSE "
              f"{after[worst]['speed']['rmse']:.4f} m/s; E[z²] "
              f"{after[worst]['uncertainty']['z2_mean']:.3f}; ECE "
              f"{after[worst]['uncertainty']['ece_coverage']:.4f}; σ/error correlation "
              f"{after[worst]['uncertainty']['spearman_sigma_vs_abs_err']:+.3f}.", '',
              '## Scope and interpretation', '',
              'No architecture, corruption primitive or intensity changed. Only augmentation '
              'probability and mixing were varied: R1/R2 repair the conditional, R3 lowers gyro '
              'exposure instead, R4 combines both, and R5 raises the marginal vibration rate '
              'without touching the conditional -- which separates "more vibration" from "rough '
              'vibration on a clean gyroscope" as explanations.', '',
              'Split, preprocessing, normaliser, channels, architecture, causality, seed and '
              'evaluation strides are unchanged and verified by assertion at train time. '
              'Selection uses validation only; test numbers are a frozen audit. '
              '`p_vib_clean_gyro = 0` short-circuits before consuming the RNG, verified by '
              'replaying 4000 sampled specs bit-identically against the pre-change module under '
              'the G2, X3 and V2 policies, so every earlier run remains reproducible.', '',
              'Single training seed and one fixed corruption seed: differences of a few per cent '
              'are not evidence of statistical significance.', '',
              f'Previous artifacts verified unchanged: **{preserved} files**.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def attribute(stage_out):
    """Oracle-repair attribution on the baseline, saved as stage evidence."""
    model, cfg, prep, norm, spec, _ = load_run(BASE)
    splits = make_split(prep.segments, cfg['protocol'], seed=cfg['seed'])
    groups = cfg['channels']
    segs = splits['test']
    from evaluation.robustness_tests import StressView
    clean = StressView(prep, segs, spec, groups, None, CorruptionSpec(), dt=0.1)
    dirty = StressView(prep, segs, spec, groups, None,
                       CorruptionSpec(acc_noise=0.50, gyr_noise=0.05), dt=0.1)
    names = clean.ch_names
    v = prep.targets['v'][clean.global_of_local[clean.ends]]
    W = spec.length

    @torch.no_grad()
    def run(X):
        mu, sg = [], []
        for i in range(0, len(clean.ends), 1024):
            e = clean.ends[i:i + 1024]
            idx = e[:, None] - (W - 1) + np.arange(W)[None, :]
            win = norm.transform(X[idx].reshape(-1, X.shape[1])).reshape(len(e), W, -1)
            o = model(torch.from_numpy(np.ascontiguousarray(win.transpose(0, 2, 1), dtype=np.float32)))
            mu.append(o.speed_mps.numpy()); sg.append(o.speed_sigma.numpy())
        return np.concatenate(mu), np.concatenate(sg)

    def ev(X):
        mu, sg = run(X)
        return speed_metrics(mu, v)['rmse'], uncertainty_metrics(mu, sg, v)['ece_coverage']

    rc, _ = ev(clean.X)
    rd, ed = ev(dirty.X)
    gap = rd - rc
    gyro = ['gx', 'gy', 'gz', 'gyr_mag', 'gyr_vib', 'gyr_mag_slow']
    acc = ['ax', 'ay', 'az', 'acc_mag', 'acc_vib', 'acc_mag_slow', 'acc_jerk', 'vib_rate']
    rows = [('none (noise_high)', rd, 0.0, ed)]
    for label, grp in [('all gyroscope channels', gyro), ('all accelerometer channels', acc),
                       ('gz', ['gz']), ('gyr_mag', ['gyr_mag']), ('acc_vib', ['acc_vib'])]:
        X = dirty.X.copy()
        for c in grp:
            X[:, names.index(c)] = clean.X[:, names.index(c)]
        r, e = ev(X)
        rows.append((label, r, 100 * (rd - r) / gap, e))
    rows.append(('clean input (reference)', rc, 100.0, ev(clean.X)[1]))
    dump(stage_out / 'attribution.json',
         dict(condition='noise_high', gap=gap, rows=[dict(repaired=n, rmse=r, recovered_pct=p, ece=e)
                                                     for n, r, p, e in rows]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-run', choices=VARIANTS)
    ap.add_argument('--stage')
    ap.add_argument('--jobs', type=int, default=2)
    args = ap.parse_args()
    if args.train_run:
        train(args.stage, args.train_run)
        return
    stage = args.stage or 'regression_recovery_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / stage
    old = {str(p.relative_to(ROOT)): sha(p) for folder in ('checkpoints', 'results')
           for p in (ROOT / folder).rglob('*') if p.is_file()}
    out.mkdir(parents=True, exist_ok=False)
    (ROOT / 'checkpoints' / stage).mkdir(exist_ok=False)
    dump(out / 'preservation_manifest.json', old)
    (out / 'source').mkdir()
    for f in ('data/corruption.py', 'evaluation/robustness_tests.py',
              'scripts/run_regression_recovery_experiments.py'):
        shutil.copy2(ROOT / f, out / 'source' / Path(f).name)
    dump(out / 'protocol.json', dict(
        baseline=str(BASE), target=TARGET, recover=list(RECOVER), protect=list(PROTECT),
        variants=VARIANTS,
        loss_override=LOSS_OVERRIDE,
        conditions={k: dict(spec=asdict(s), family=f) for k, (s, f) in CONDITIONS.items()},
        epochs=8, lr=3e-4, seed=1234, corruption_seed=0))
    print(f'Stage: {stage}', flush=True)
    torch.set_num_threads(6)
    print('Attribution on baseline...', flush=True)
    attribution = attribute(out)
    for n, r, p, e in attribution:
        print(f'  repair {n:<28s} RMSE {r:7.4f}  recovered {p:+6.1f}%  ECE {e:.4f}', flush=True)

    def launch(tag):
        with open(out / (tag + '.log'), 'x') as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--stage', stage,
                            '--train-run', tag], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'Trained {tag}', flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch, VARIANTS))
    torch.set_num_threads(3)
    runs = {BASE.name: BASE, **{t: ROOT / 'checkpoints' / stage / t for t in VARIANTS}}
    val = {t: evaluate(r, out / t / 'val', 'val') for t, r in runs.items()}
    selection = select(val)
    dump(out / 'selection.json', selection)
    print('Validation decision:', selection['selected'],
          '(accepted)' if selection['accepted'] else '(baseline retained)', flush=True)
    test = {t: evaluate(r, out / t / 'test', 'test') for t, r in runs.items()}
    changed = [p for p, h in old.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    dump(out / 'preservation_check.json', dict(n_files=len(old), changed=changed))
    assert not changed, changed
    dump(out / 'summary.json', dict(selected=selection['selected'], accepted=selection['accepted'],
                                    validation=selection['candidates'],
                                    test={t: summary(m) for t, m in test.items()}))
    report(out, selection, test, len(old), attribution)
    print('Complete:', out / 'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
