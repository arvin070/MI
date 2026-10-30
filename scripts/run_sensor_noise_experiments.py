#!/usr/bin/env python3
"""Controlled V2 continuation; validation-only selection, then frozen test audit.

Run: .venv/bin/python scripts/run_sensor_noise_experiments.py
Existing artifacts are hashed and never overwritten. Each invocation creates a
new stage directory. Individual training subprocesses use --train-run internally.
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
VARIANTS = {
    'N0_control': {},
    'N1_noise_mild': dict(p_noise=0.70, acc_noise_min=0.02, acc_noise_max=0.10,
                          gyr_noise_min=0.002, gyr_noise_max=0.010),
    'N2_noise_moderate': dict(p_noise=0.70, acc_noise_min=0.05, acc_noise_max=0.30,
                              gyr_noise_min=0.005, gyr_noise_max=0.030),
    'N3_noise_strong': dict(p_noise=0.70, acc_noise_min=0.10, acc_noise_max=0.50,
                            gyr_noise_min=0.010, gyr_noise_max=0.050),
}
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
    cfg['train'].update(epochs=8, lr=3e-4, num_workers=2)
    cfg['torch_threads'] = 3
    cfg['initial_checkpoint'] = str(BASE / 'best.pt')
    cfg['initial_checkpoint_sha256'] = sha(BASE / 'best.pt')
    cfg['continuation'] = dict(optimizer='fresh AdamW', nll_warmup='already completed',
                               epochs=8, purpose='sensor noise only')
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
    view = WindowView(prep, splits[split_name], spec, groups, norm,
                      context=cfg['context'])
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
    s['clean_ece'] = m['clean']['uncertainty']['ece_coverage']
    s['mean_ece'] = float(np.mean([v['uncertainty']['ece_coverage'] for v in m.values()]))
    return s


def select(results):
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
        score = float(np.mean([s[k] / b[k] for k in ('clean', 'vibration', 'noise', 'combined')]))
        score += 0.25 * max(0.0, s['mean_ece'] - b['mean_ece'])
        rows[tag] = dict(**s, score=score, eligible=not failures, rejection_reasons=failures)
    pick = min((t for t in rows if rows[t]['eligible']), key=lambda t: rows[t]['score'])
    return dict(selected=pick, candidates=rows,
                rule='Validation only: <=3% clean, each vibration and mean noise RMSE regression; '
                     '<=0.02 absolute clean/mean ECE regression. Minimize equally weighted '
                     'clean/vibration/noise/combined RMSE ratios + 0.25 * positive mean ECE change.')


def report(out, selection, test, preserved):
    pick = selection['selected']
    lines = ['# Sensor-noise robustness stage', '', f'Selected on validation: **{pick}**.', '',
             'All runs start from V2 best.pt with its exact normaliser, split, channels, architecture, '
             'and moderate vibration policy. Eight full continuation epochs, fresh AdamW at 0.0003; '
             'completed NLL warmup retained. N0 controls for extra training. Epoch checkpoint selection '
             'retains the original validation RMSE/calibration criterion.', '',
             selection['rule'], '',
             '## Held-out test results', '',
             '| Run | Clean RMSE | Mean vibration RMSE | Mean noise RMSE | Mean combined RMSE | Clean ECE | Mean ECE |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for tag, m in test.items():
        s = summary(m)
        lines.append('| ' + tag + ' | ' + ' | '.join(f'{v:.4f}' for v in s.values()) + ' |')
    lines += ['', 'RMSE in m/s. Family means weight conditions equally; combined is the full '
              '3 × 3 vibration/noise grid. Every condition includes NLL, E[z²], coverage, ECE and '
              'uncertainty/error correlation in the saved metrics.', '',
              '## Selected versus V2 by condition', '',
              '| Condition | V2 RMSE | Selected RMSE | Change | V2 ECE | Selected ECE |',
              '|---|---:|---:|---:|---:|---:|']
    base, after = test[BASE.name], test[pick]
    for k in base:
        b, a = base[k]['speed']['rmse'], after[k]['speed']['rmse']
        lines.append(f"| {k} | {b:.4f} | {a:.4f} | {(a/b-1)*100:+.2f}% | "
                     f"{base[k]['uncertainty']['ece_coverage']:.4f} | {after[k]['uncertainty']['ece_coverage']:.4f} |")
    worst = max(after, key=lambda k: after[k]['speed']['rmse'])
    lines += ['', f"Dominant remaining evaluated failure mode: **{worst}**, RMSE "
              f"{after[worst]['speed']['rmse']:.4f} m/s; E[z²] "
              f"{after[worst]['uncertainty']['z2_mean']:.3f}.", '',
              '## Scope and interpretation', '',
              'Noise is independent zero-mean Gaussian error on each raw accelerometer and gyro axis, '
              'specified as effective sample SD (m/s² and rad/s), not noise density. Mild/moderate/strong '
              'training ranges are 0.02–0.10 / 0.05–0.30 / 0.10–0.50 m/s² and one tenth numerically '
              'in rad/s. The noise event probability is 0.70 conditional on the retained 50% non-clean '
              'branch; existing device errors may add to this. The unchanged control uses V2’s 0.35 '
              'noise probability and original ranges. These are simulated effective sensor errors, '
              'not a hardware-validated sensor model. The strong endpoint is a stress envelope.', '',
              'Vibration uses the existing broadband Gaussian approximation (0.5–2.5 m/s² training; '
              '0.5/2/5 evaluation). Vibration and acceleration noise therefore add in variance; the '
              'combined test also independently corrupts the gyro. Derived channels are recomputed '
              'causally using existing training left context and segment-level stress evaluation. '
              'No preprocessing, split, labels, or evaluation strides changed.', '',
              'Single training seed and original fixed corruption seed: small differences are not '
              'proof of statistical significance. The 3% limit is an engineering acceptance margin. '
              'No test data are used for model selection. No subsequent combined-corruption training '
              'stage was run.', '', f'Previous artifacts verified unchanged: **{preserved} files**.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-run', choices=VARIANTS)
    ap.add_argument('--stage')
    args = ap.parse_args()
    if args.train_run:
        train(args.stage, args.train_run)
        return
    stage = args.stage or 'sensor_noise_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / stage
    old = {str(p.relative_to(ROOT)): sha(p) for folder in ('checkpoints', 'results')
           for p in (ROOT / folder).rglob('*') if p.is_file()}
    out.mkdir(parents=True, exist_ok=False)
    (ROOT / 'checkpoints' / stage).mkdir(exist_ok=False)
    dump(out / 'preservation_manifest.json', old)
    dump(out / 'protocol.json', dict(baseline=str(BASE), variants=VARIANTS,
         conditions={k: dict(spec=asdict(s), family=f) for k, (s, f) in CONDITIONS.items()},
         epochs=8, lr=3e-4, selection_rule='3% RMSE, +0.02 ECE guardrails; validation only',
         seed=1234, corruption_seed=0))
    print(f'Stage: {stage}', flush=True)
    def launch(tag):
        with open(out / (tag + '.log'), 'x') as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--stage', stage,
                            '--train-run', tag], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'Trained {tag}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, VARIANTS))
    torch.set_num_threads(3)
    runs = {BASE.name: BASE, **{t: ROOT / 'checkpoints' / stage / t for t in VARIANTS}}
    val = {t: evaluate(r, out / t / 'val', 'val') for t, r in runs.items()}
    selection = select(val)
    dump(out / 'selection.json', selection)
    print('Validation selection:', selection['selected'], flush=True)
    test = {t: evaluate(r, out / t / 'test', 'test') for t, r in runs.items()}
    changed = [p for p, h in old.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    dump(out / 'preservation_check.json', dict(n_files=len(old), changed=changed))
    assert not changed, changed
    dump(out / 'summary.json', dict(selected=selection['selected'],
                                   validation=selection['candidates'],
                                   test={t: summary(m) for t, m in test.items()}))
    report(out, selection, test, len(old))
    print('Complete:', out / 'REPORT.md', flush=True)

if __name__ == '__main__':
    main()
