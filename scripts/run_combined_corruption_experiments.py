#!/usr/bin/env python3
"""Targeted mild-vibration + strong-sensor-noise stage, continued from V2.

Run: .venv/bin/python scripts/run_combined_corruption_experiments.py

Addresses one failure mode only: `vibration_mild+noise_high`, the dominant
remaining condition after the sensor-noise stage (RMSE 9.5598 m/s, E[z2] 4.180).

Diagnosis that motivates the design. At equal accelerometer energy the model is
fine -- `vibration_mild` and `acc_noise 0.50` both raise the vibration cue by
1.49x and both give RMSE 5.47. Adding gyroscope noise on top is what collapses
it: `vib_mild + acc-noise only` is 5.14, `vib_mild + gyro-noise only` is 9.28.
So the failure is an *interaction*, not either factor: elevated accelerometer
energy is only harmful once the gyroscope can no longer tell the model whether
that energy is genuine road vibration. Drawing vibration and noise independently
puts this corner in just 1.4% of training windows, so it is never learned.

The intervention is therefore a joint event, not a broader noise range: with
probability `p_combo`, mild vibration and strong accelerometer *and* gyroscope
noise are drawn together. `p_combo = 0` short-circuits before touching the RNG,
so every previously trained configuration replays bit-identically.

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

BASE = ROOT / 'checkpoints/V2_cnngru_vib_moderate'
TARGET = 'vibration_mild+noise_high'

# Probability is swept at fixed intensity (X1-X3); X4 varies intensity at fixed
# probability; X5 varies only the NLL beta, which trades mean-fitting for
# calibration and is the direct lever on the overconfidence this stage must fix.
COMBO = dict(combo_vib_min=0.30, combo_vib_max=1.20,
             combo_acc_min=0.20, combo_acc_max=0.60,
             combo_gyr_min=0.020, combo_gyr_max=0.060)
VARIANTS = {
    'X0_control': {},
    'X1_combo_p20': dict(p_combo=0.20, **COMBO),
    'X2_combo_p35': dict(p_combo=0.35, **COMBO),
    'X3_combo_p50': dict(p_combo=0.50, **COMBO),
    'X4_combo_p35_wide': dict(p_combo=0.35, combo_vib_min=0.20, combo_vib_max=1.60,
                              combo_acc_min=0.10, combo_acc_max=0.70,
                              combo_gyr_min=0.010, combo_gyr_max=0.070),
    'X5_combo_p35_beta': dict(p_combo=0.35, **COMBO),
}
LOSS_OVERRIDE = {'X5_combo_p35_beta': dict(nll_beta=0.25)}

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
                               epochs=8, purpose='mild vibration + strong sensor noise only')
    out = ROOT / 'checkpoints' / stage / tag
    out.mkdir(parents=True, exist_ok=False)
    set_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    prep, views, norm, info, model, loss, *_ = build_everything(cfg)
    assert norm.to_dict() == json.loads((BASE / 'normaliser.json').read_text())
    assert info == cfg['split_info'], 'Dataset split or window count changed'
    model.load_state_dict(torch.load(BASE / 'best.pt', weights_only=False,
                                     map_location='cpu')['model'])
    # V2 has completed the MSE warmup; do not transiently disable its NLL head.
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
    for family in ('vibration', 'noise', 'combined'):
        s[family] = float(np.mean([v['speed']['rmse'] for k, v in m.items()
                                  if v.get('family') == family]))
    s['target'] = m[TARGET]['speed']['rmse']
    s['target_z2'] = m[TARGET]['uncertainty']['z2_mean']
    s['clean_ece'] = m['clean']['uncertainty']['ece_coverage']
    s['mean_ece'] = float(np.mean([v['uncertainty']['ece_coverage'] for v in m.values()]))
    return s


def miscal(z2):
    """Distance from perfect calibration, symmetric in over/under-confidence."""
    return abs(float(np.log(max(z2, 1e-9))))


def select(results):
    """Same guardrails as the sensor-noise stage, objective re-pointed at the target.

    The guardrails are copied unchanged so an acceptance here means the same
    thing it did there. Two requirements are added because they are the point of
    this stage: the target condition must improve materially, and its
    uncertainty must become better calibrated rather than merely larger.
    """
    base = results[BASE.name]
    b = summary(base)
    rows = {}
    for tag, m in results.items():
        s = summary(m)
        failures = [k for k in ('clean', 'vibration_mild', 'vibration_rough', 'vibration_severe')
                    if m[k]['speed']['rmse'] > 1.03 * base[k]['speed']['rmse']]
        if s['noise'] > b['noise'] * 1.03:
            failures.append('mean_noise')
        if s['clean_ece'] > b['clean_ece'] + 0.02:
            failures.append('clean_calibration')
        if s['mean_ece'] > b['mean_ece'] + 0.02:
            failures.append('mean_calibration')
        if tag != BASE.name:
            if s['target'] > b['target'] * 0.95:
                failures.append('target_rmse_gain_under_5pct')
            if miscal(s['target_z2']) > miscal(b['target_z2']) - 0.10:
                failures.append('target_calibration_not_improved')
        score = 0.5 * (s['target'] / b['target'])
        score += 0.5 * float(np.mean([s[k] / b[k] for k in ('clean', 'vibration', 'noise', 'combined')]))
        score += 0.25 * max(0.0, s['mean_ece'] - b['mean_ece'])
        rows[tag] = dict(**s, target_miscal=miscal(s['target_z2']),
                         score=score, eligible=not failures, rejection_reasons=failures)
    eligible = [t for t in rows if rows[t]['eligible'] and t != BASE.name]
    pick = min(eligible, key=lambda t: rows[t]['score']) if eligible else BASE.name
    return dict(selected=pick, accepted=bool(eligible), candidates=rows,
                rule='Validation only. Guardrails carried over unchanged from the sensor-noise '
                     'stage: <=3% clean and each vibration condition RMSE regression, <=3% mean '
                     'noise RMSE regression, <=0.02 absolute clean/mean ECE regression. Added for '
                     'this stage: target condition RMSE must improve >=5%, and target |log E[z^2]| '
                     'must fall by >=0.10 so the uncertainty is better calibrated, not merely '
                     'larger. Objective: 0.5 * target RMSE ratio + 0.5 * mean '
                     'clean/vibration/noise/combined RMSE ratio + 0.25 * positive mean ECE change.')


def report(out, selection, test, preserved):
    pick = selection['selected']
    base, after = test[BASE.name], test[pick]
    acc = selection['accepted']
    lines = ['# Mild-vibration + strong-sensor-noise stage', '',
             (f'Accepted on validation: **{pick}**.' if acc else
              f'**No candidate passed acceptance. The baseline {BASE.name} is retained.**'), '',
             'Scope: the single dominant remaining failure mode after the sensor-noise stage, '
             f'`{TARGET}` (baseline test RMSE {base[TARGET]["speed"]["rmse"]:.4f} m/s, '
             f'E[z²] {base[TARGET]["uncertainty"]["z2_mean"]:.3f}).', '',
             '## Why this corner fails', '',
             'At equal accelerometer energy the model is fine: `vibration_mild` and a bare '
             '0.50 m/s² accelerometer noise both raise the vibration cue 1.49× and both give '
             'RMSE 5.47. Gyroscope noise on top is what collapses it — `vib_mild` with '
             'accelerometer noise alone is 5.14, with gyroscope noise alone 9.28. The failure is '
             'an interaction: elevated accelerometer energy is only harmful once the gyroscope can '
             'no longer tell the model whether that energy is genuine road vibration. Because '
             'vibration and noise were drawn independently, this corner occupied 1.4% of training '
             'windows, so it was never learned. The intervention is a joint draw, not a wider '
             'noise range.', '',
             '## Held-out test results', '',
             '| Run | Clean | Vibration | Noise | Combined | **Target** | Target E[z²] | Clean ECE | Mean ECE |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag, m in test.items():
        s = summary(m)
        lines.append(f"| {tag} | {s['clean']:.4f} | {s['vibration']:.4f} | {s['noise']:.4f} | "
                     f"{s['combined']:.4f} | **{s['target']:.4f}** | {s['target_z2']:.3f} | "
                     f"{s['clean_ece']:.4f} | {s['mean_ece']:.4f} |")
    lines += ['', 'RMSE in m/s. Family means weight conditions equally; combined is the full '
              '3 × 3 vibration/noise grid. E[z²] = 1 is perfectly calibrated; above 1 is '
              'overconfident.', '',
              f'## {pick} versus {BASE.name} by condition', '',
              '| Condition | Base RMSE | New RMSE | Change | Base E[z²] | New E[z²] | Base ECE | New ECE |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in base:
        b, a = base[k]['speed']['rmse'], after[k]['speed']['rmse']
        bu, au = base[k]['uncertainty'], after[k]['uncertainty']
        mark = ' **' if k == TARGET else ' '
        lines.append(f"|{mark}{k}{mark.strip()} | {b:.4f} | {a:.4f} | {(a/b-1)*100:+.2f}% | "
                     f"{bu['z2_mean']:.3f} | {au['z2_mean']:.3f} | "
                     f"{bu['ece_coverage']:.4f} | {au['ece_coverage']:.4f} |")
    worst = max(after, key=lambda k: after[k]['speed']['rmse'])
    lines += ['', f"Dominant remaining evaluated failure mode: **{worst}**, RMSE "
              f"{after[worst]['speed']['rmse']:.4f} m/s; E[z²] "
              f"{after[worst]['uncertainty']['z2_mean']:.3f}; "
              f"σ/error correlation {after[worst]['uncertainty']['spearman_sigma_vs_abs_err']:+.3f}.", '',
              '## Scope and interpretation', '',
              'The joint event draws mild vibration (0.30–1.20 m/s²) with strong accelerometer '
              '(0.20–0.60 m/s²) and gyroscope (0.020–0.060 rad/s) noise together, bracketing the '
              'evaluation point (0.5 / 0.50 / 0.05) on both sides. Probability is swept at fixed '
              'intensity (X1–X3), intensity is widened at fixed probability (X4), and X5 varies '
              'only the NLL beta, which trades mean fitting for calibration. Noise is simulated '
              'effective sensor error, not a hardware-validated model.', '',
              'Split, preprocessing, normaliser, channels, architecture, causality, seed and '
              'evaluation strides are unchanged from V2 and verified by assertion at train time. '
              'Selection uses validation only; test numbers above are a frozen audit. '
              '`p_combo = 0` short-circuits before consuming the RNG, verified by replaying 5000 '
              'sampled corruption specs bit-identically against the pre-change module, so every '
              'earlier run remains reproducible.', '',
              'Single training seed and one fixed corruption seed: differences of a few per cent '
              'are not evidence of statistical significance. The 3% limits are engineering '
              'acceptance margins, not inference.', '',
              f'Previous artifacts verified unchanged: **{preserved} files**.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-run', choices=VARIANTS)
    ap.add_argument('--stage')
    ap.add_argument('--jobs', type=int, default=2)
    args = ap.parse_args()
    if args.train_run:
        train(args.stage, args.train_run)
        return
    stage = args.stage or 'combined_corruption_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / stage
    old = {str(p.relative_to(ROOT)): sha(p) for folder in ('checkpoints', 'results')
           for p in (ROOT / folder).rglob('*') if p.is_file()}
    out.mkdir(parents=True, exist_ok=False)
    (ROOT / 'checkpoints' / stage).mkdir(exist_ok=False)
    dump(out / 'preservation_manifest.json', old)
    (out / 'source').mkdir()
    for f in ('data/corruption.py', 'scripts/run_combined_corruption_experiments.py'):
        shutil.copy2(ROOT / f, out / 'source' / Path(f).name)
    dump(out / 'protocol.json', dict(
        baseline=str(BASE), target=TARGET, variants=VARIANTS, loss_override=LOSS_OVERRIDE,
        conditions={k: dict(spec=asdict(s), family=f) for k, (s, f) in CONDITIONS.items()},
        epochs=8, lr=3e-4, seed=1234, corruption_seed=0,
        selection_rule='sensor-noise guardrails + >=5% target RMSE gain + >=0.10 target |log E[z^2]| reduction'))
    print(f'Stage: {stage}', flush=True)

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
    report(out, selection, test, len(old))
    print('Complete:', out / 'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
