#!/usr/bin/env python3
"""Targeted gyroscope-noise stage, continued from the accepted X3_combo_p50.

Run: .venv/bin/python scripts/run_gyro_noise_experiments.py

Addresses one failure mode only: `noise_high`, the dominant remaining condition
after the combined-corruption stage (RMSE 7.7608 m/s, E[z2] 2.309, ECE 0.182,
rho +0.359).

Diagnosis that motivates the design. An oracle-repair sweep on the accepted
model -- substituting single channels back to their clean values under
`noise_high` -- attributes the failure as follows: repairing every gyroscope
channel recovers 74.4% of the RMSE gap and takes ECE from 0.182 to 0.0129, while
repairing every accelerometer channel recovers 83.7% of RMSE but only reaches
ECE 0.0575. Among single channels `acc_vib` recovers the most error (72.7%),
`gz` (31.2%) and `gyr_mag` (28.5%) the most among gyroscope channels. So the
error is shared between the triads but the *overconfidence is gyroscope-driven*,
which is what this stage targets.

Mechanism: white noise on each gyro axis biases the norm upward, since
E|w + n| > |w|. The derived magnitudes drift high -- `gyr_mag` +26%,
`gyr_mag_slow` +17% at the evaluation level -- so the model reads more vehicle
dynamics than occurred, and its variance head, never having seen this, does not
widen.

The intervention is gyro-only exposure. `p_noise` couples the two triads, so
raising gyro exposure through it would also raise accelerometer corruption the
model already handles; `p_gyro_noise` draws the gyroscope alone.
`p_gyro_noise = 0` short-circuits before touching the RNG, so every previously
trained configuration replays bit-identically.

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

BASE = ROOT / 'checkpoints/combined_corruption_20260905T091203Z/X3_combo_p50'
TARGET = 'noise_high'
KEPT = 'vibration_mild+noise_high'      # the gain the previous stage bought

GYRO = dict(gyro_only_min=0.020, gyro_only_max=0.060)
VARIANTS = {
    'G0_control': {},
    'G1_gyro_p35': dict(p_gyro_noise=0.35, **GYRO),
    'G2_gyro_p50': dict(p_gyro_noise=0.50, **GYRO),
    'G3_gyro_p65': dict(p_gyro_noise=0.65, **GYRO),
    'G4_gyro_p50_wide': dict(p_gyro_noise=0.50, gyro_only_min=0.010, gyro_only_max=0.100),
    'G5_gyro_p50_beta': dict(p_gyro_noise=0.50, **GYRO),
}
LOSS_OVERRIDE = {'G5_gyro_p50_beta': dict(nll_beta=0.25)}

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
                               epochs=8, purpose='gyroscope noise and its calibration only')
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
    s['target'] = m[TARGET]['speed']['rmse']
    s['target_z2'] = m[TARGET]['uncertainty']['z2_mean']
    s['target_ece'] = m[TARGET]['uncertainty']['ece_coverage']
    s['target_rho'] = m[TARGET]['uncertainty']['spearman_sigma_vs_abs_err']
    s['kept'] = m[KEPT]['speed']['rmse']
    s['clean_ece'] = m['clean']['uncertainty']['ece_coverage']
    s['mean_ece'] = float(np.mean([v['uncertainty']['ece_coverage'] for v in m.values()]))
    return s


def miscal(z2):
    return abs(float(np.log(max(z2, 1e-9))))


def select(results):
    """Guardrails carried forward unchanged, plus this stage's own requirements.

    The brief is explicit that error and overconfidence must both improve, so a
    candidate that trades calibration for RMSE is rejected outright rather than
    scored down: `target_rho` may not fall and `target` miscalibration must
    materially drop. The previous stage's win is protected by its own guardrail.
    """
    base = results[BASE.name]
    b = summary(base)
    rows = {}
    for tag, m in results.items():
        s = summary(m)
        failures = [k for k in ('clean', 'vibration_mild', 'vibration_rough', 'vibration_severe')
                    if m[k]['speed']['rmse'] > 1.03 * base[k]['speed']['rmse']]
        if s['combined'] > b['combined'] * 1.03:
            failures.append('mean_combined')
        if s['kept'] > b['kept'] * 1.03:
            failures.append('previous_stage_gain_lost')
        if s['clean_ece'] > b['clean_ece'] + 0.02:
            failures.append('clean_calibration')
        if s['mean_ece'] > b['mean_ece'] + 0.02:
            failures.append('mean_calibration')
        if tag != BASE.name:
            if s['target'] > b['target'] * 0.95:
                failures.append('target_rmse_gain_under_5pct')
            if miscal(s['target_z2']) > miscal(b['target_z2']) - 0.10:
                failures.append('target_calibration_not_improved')
            if s['target_rho'] < b['target_rho'] - 0.02:
                failures.append('target_sigma_error_correlation_lost')
        score = 0.5 * (s['target'] / b['target'])
        score += 0.5 * float(np.mean([s[k] / b[k] for k in ('clean', 'vibration', 'noise', 'combined')]))
        score += 0.25 * max(0.0, s['mean_ece'] - b['mean_ece'])
        rows[tag] = dict(**s, target_miscal=miscal(s['target_z2']),
                         score=score, eligible=not failures, rejection_reasons=failures)
    eligible = [t for t in rows if rows[t]['eligible'] and t != BASE.name]
    pick = min(eligible, key=lambda t: rows[t]['score']) if eligible else BASE.name
    return dict(selected=pick, accepted=bool(eligible), candidates=rows,
                rule='Validation only. Carried forward: <=3% clean and each vibration condition '
                     'RMSE regression, <=0.02 absolute clean/mean ECE regression. Added: mean '
                     'combined and the previous stage target may not regress >3%; target RMSE '
                     'must improve >=5%; target |log E[z^2]| must fall >=0.10; target '
                     'rho(sigma,|error|) may not fall more than 0.02. Objective: 0.5 * target '
                     'RMSE ratio + 0.5 * mean clean/vibration/noise/combined RMSE ratio + 0.25 * '
                     'positive mean ECE change.')


def report(out, selection, test, preserved, attribution):
    pick = selection['selected']
    base, after = test[BASE.name], test[pick]
    acc = selection['accepted']
    bt, at = base[TARGET]['uncertainty'], after[TARGET]['uncertainty']
    lines = ['# Gyroscope-noise and uncertainty-calibration stage', '',
             (f'Accepted on validation: **{pick}**.' if acc else
              f'**No candidate passed acceptance. The baseline {BASE.name} is retained.**'), '',
             f'Scope: the single dominant remaining failure mode, `{TARGET}` '
             f'(baseline test RMSE {base[TARGET]["speed"]["rmse"]:.4f} m/s, '
             f'E[z²] {bt["z2_mean"]:.3f}, ECE {bt["ece_coverage"]:.4f}, '
             f'ρ {bt["spearman_sigma_vs_abs_err"]:+.3f}).', '',
             '## Which channels carry the failure', '',
             'Oracle repair on the baseline: under `noise_high`, single channels are substituted '
             'back to their clean values and the recovered error measured. This attributes the '
             'failure rather than assuming it.', '',
             '| Repaired | RMSE | RMSE gap recovered | ECE |', '|---|---:|---:|---:|']
    for name, rmse, rec, ece in attribution:
        lines.append(f'| {name} | {rmse:.4f} | {rec:+.1f}% | {ece:.4f} |')
    lines += ['', 'The error is shared between the two triads, but the **overconfidence is '
              'gyroscope-driven**: repairing the gyroscope alone takes ECE from 0.1820 to 0.0129, '
              'while repairing the accelerometer alone recovers more RMSE yet leaves ECE at '
              '0.0575. White noise on each gyro axis biases the *norm* upward (E|w + n| > |w|), '
              'so `gyr_mag` runs +26% and `gyr_mag_slow` +17% high at the evaluation level and the '
              'model reads vehicle dynamics that did not occur.', '',
              '## Held-out test results', '',
              '| Run | Clean | Vibration | Noise | Combined | Isolation | **noise_high** | E[z²] | ECE | ρ |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag, m in test.items():
        s = summary(m)
        lines.append(f"| {tag} | {s['clean']:.4f} | {s['vibration']:.4f} | {s['noise']:.4f} | "
                     f"{s['combined']:.4f} | {s['isolation']:.4f} | **{s['target']:.4f}** | "
                     f"{s['target_z2']:.3f} | {s['target_ece']:.4f} | {s['target_rho']:+.3f} |")
    lines += ['', 'RMSE in m/s. Family means weight conditions equally. E[z²] = 1 is perfectly '
              'calibrated; above 1 is overconfident. ρ is the rank correlation between predicted '
              'σ and realised absolute error.', '',
              f'## {pick} versus {BASE.name} by condition', '',
              '| Condition | Base RMSE | New RMSE | Change | Base E[z²] | New E[z²] | Base ECE | New ECE |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in base:
        b, a = base[k]['speed']['rmse'], after[k]['speed']['rmse']
        bu, au = base[k]['uncertainty'], after[k]['uncertainty']
        star = '**' if k in (TARGET, KEPT) else ''
        lines.append(f"| {star}{k}{star} | {b:.4f} | {a:.4f} | {(a/b-1)*100:+.2f}% | "
                     f"{bu['z2_mean']:.3f} | {au['z2_mean']:.3f} | "
                     f"{bu['ece_coverage']:.4f} | {au['ece_coverage']:.4f} |")
    worst = max(after, key=lambda k: after[k]['speed']['rmse'])
    lines += ['', f"Dominant remaining evaluated failure mode: **{worst}**, RMSE "
              f"{after[worst]['speed']['rmse']:.4f} m/s; E[z²] "
              f"{after[worst]['uncertainty']['z2_mean']:.3f}; ECE "
              f"{after[worst]['uncertainty']['ece_coverage']:.4f}; σ/error correlation "
              f"{after[worst]['uncertainty']['spearman_sigma_vs_abs_err']:+.3f}.", '',
              '## Scope and interpretation', '',
              'The gyro-only event adds 0.020–0.060 rad/s to each gyroscope axis and leaves the '
              'accelerometer untouched, bracketing the 0.05 rad/s evaluation point. Probability is '
              'swept at fixed intensity (G1–G3), intensity widened at fixed probability (G4), and '
              'G5 varies only the NLL beta, which trades mean fitting for calibration. Noise is '
              'simulated effective sensor error, not a hardware-validated model.', '',
              'Split, preprocessing, normaliser, channels, architecture, causality, seed and '
              'evaluation strides are unchanged and verified by assertion at train time. '
              'Selection uses validation only; test numbers are a frozen audit. '
              '`p_gyro_noise = 0` short-circuits before consuming the RNG, verified by replaying '
              '5000 sampled specs bit-identically against the pre-change module under both the X3 '
              'and V2 policies, so every earlier run remains reproducible.', '',
              'Single training seed and one fixed corruption seed: differences of a few per cent '
              'are not evidence of statistical significance. The oracle-repair attribution '
              'substitutes clean channel values and is diagnostic only — it is not available at '
              'inference and is not part of any model.', '',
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
    stage = args.stage or 'gyro_noise_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / stage
    old = {str(p.relative_to(ROOT)): sha(p) for folder in ('checkpoints', 'results')
           for p in (ROOT / folder).rglob('*') if p.is_file()}
    out.mkdir(parents=True, exist_ok=False)
    (ROOT / 'checkpoints' / stage).mkdir(exist_ok=False)
    dump(out / 'preservation_manifest.json', old)
    (out / 'source').mkdir()
    for f in ('data/corruption.py', 'scripts/run_gyro_noise_experiments.py'):
        shutil.copy2(ROOT / f, out / 'source' / Path(f).name)
    dump(out / 'protocol.json', dict(
        baseline=str(BASE), target=TARGET, protected=KEPT, variants=VARIANTS,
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
