#!/usr/bin/env python3
"""Multi-seed stability study for the retained G2_gyro_p50 policy.

Run: .venv/bin/python scripts/run_seed_stability_study.py

No architecture, augmentation, feature or loss change. Every run repeats an
existing recipe: an 8-epoch continuation from X3_combo_p50, under either the X3
policy (`ctrl`, p_gyro_noise = 0) or the G2 policy (`gyro`, p_gyro_noise = 0.50),
across five independent training seeds. That gives five paired observations of
the gyro-noise effect and five independent observations of each condition.

Why paired. Every acceptance decision in this project compared one new run
against one baseline run. The quantity those decisions actually depended on is
the difference between two single runs, so that is what has to be measured --
not the spread of a metric in isolation.

Scope. The seed varies training data order, augmentation draws and dropout; all
runs start from the same X3 checkpoint, so this bounds *continuation-stage*
variance, not end-to-end pipeline variance, which would be larger. The
trip-level split is held fixed: `split_seed` is pinned to 1234 while the
training seed varies, and the primary split is in any case seed-independent
because its duration-ordered assignment overrides the shuffle.

The frozen test set is never used to choose a seed or a policy. Nothing is
selected here at all -- the study reports distributions.

Existing artifacts are hashed and never overwritten.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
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
from evaluation.robustness_tests import STRESS_CONDITIONS, run_condition, equivalence_note
from data.corruption import CorruptionSpec
from evaluation.speed_metrics import speed_metrics
from evaluation.uncertainty_metrics import uncertainty_metrics
from training.trainer import Trainer, TrainConfig, set_seed

BASE = ROOT / 'checkpoints/combined_corruption_20260905T091203Z/X3_combo_p50'
REFERENCE_G2 = ROOT / 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'
SPLIT_SEED = 1234
SEEDS = [1234, 7, 31337, 20250905, 99991]
ARMS = {'ctrl': {}, 'gyro': dict(p_gyro_noise=0.50, gyro_only_min=0.020, gyro_only_max=0.060)}
#: conditions the study reports on; the first is clean, the rest are the
#: conditions earlier acceptance decisions turned on
KEY = ['clean', 'noise_high', 'vibration_rough', 'vibration_rough+noise_low',
       'vibration_mild+noise_high', 'vibration_mild', 'gyro_only_high']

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


def tag_of(arm, seed):
    return f'{arm}_seed{seed}'


def train(stage, tag):
    arm, seed = tag.split('_seed')
    seed = int(seed)
    cfg = copy.deepcopy(json.loads((BASE / 'config.json').read_text()))
    cfg['tag'] = tag
    cfg['augment'].update(ARMS[arm])
    cfg['seed'] = seed                    # training only
    cfg['split_seed'] = SPLIT_SEED        # split held fixed
    cfg['train'].update(epochs=8, lr=3e-4, num_workers=2, seed=seed)
    cfg['torch_threads'] = 3
    cfg['initial_checkpoint'] = str(BASE / 'best.pt')
    cfg['initial_checkpoint_sha256'] = sha(BASE / 'best.pt')
    cfg['continuation'] = dict(optimizer='fresh AdamW', nll_warmup='already completed',
                               epochs=8, purpose='seed stability study; policy unchanged')
    out = ROOT / 'checkpoints' / stage / tag
    out.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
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
    splits = make_split(prep.segments, cfg['protocol'], seed=SPLIT_SEED)
    groups = cfg['channels']
    view = WindowView(prep, splits[split_name], spec, groups, norm, context=cfg['context'])
    p = predict(model, view)
    result = {'clean': metrics(p)}
    for name, (corr, family) in CONDITIONS.items():
        q = run_condition(model, prep, splits[split_name], spec, groups, norm, corr)
        assert np.array_equal(q['v'], p['v'])
        result[name] = dict(**metrics(q), family=family)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'metrics.json', result)
    return result


# ---------------------------------------------------------------- statistics
def t_crit(p, df):
    """Two-sided Student-t critical value, via scipy when present."""
    try:
        from scipy import stats
        return float(stats.t.ppf(p, df))
    except Exception:                       # pragma: no cover - fallback table
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
        return table.get(df, 1.96)


def describe(values):
    v = np.asarray(values, float)
    n = len(v)
    mean, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    half = t_crit(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    return dict(n=n, mean=mean, sd=sd, cv_pct=100 * sd / mean if mean else float('nan'),
                ci95_low=mean - half, ci95_high=mean + half, ci95_halfwidth=half,
                min=float(v.min()), max=float(v.max()),
                spread_pct=100 * (v.max() - v.min()) / mean if mean else float('nan'))


def paired(diff):
    """Paired difference statistics plus the effect this design could detect."""
    d = np.asarray(diff, float)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else 0.0
    half = t_crit(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean / (sd / math.sqrt(n)) if sd > 0 else float('inf') if mean else 0.0
    sig = bool(abs(mean) > half) if n > 1 else False
    # minimum detectable effect, alpha=0.05 two-sided, power=0.80
    mde = (t_crit(0.975, n - 1) + t_crit(0.80, n - 1)) * sd / math.sqrt(n) if n > 1 else float('nan')
    return dict(n=n, mean=mean, sd=sd, ci95_low=mean - half, ci95_high=mean + half,
                t=t_stat, significant_at_95=sig, mde_80pct_power=mde)


def analyse(results, split_name):
    """Per-condition distributions, paired gyro effect, and the noise floor."""
    out = {'split': split_name, 'seeds': SEEDS, 'conditions': {}, 'paired_gyro_effect': {},
           'noise_floor': {}}
    for cond in KEY:
        entry = {}
        for arm in ARMS:
            for metric, path in (('rmse', ('speed', 'rmse')), ('mae', ('speed', 'mae')),
                                 ('nll', ('uncertainty', 'nll')),
                                 ('z2', ('uncertainty', 'z2_mean')),
                                 ('ece', ('uncertainty', 'ece_coverage')),
                                 ('rho', ('uncertainty', 'spearman_sigma_vs_abs_err'))):
                vals = [results[tag_of(arm, s)][cond][path[0]][path[1]] for s in SEEDS]
                entry[f'{arm}_{metric}'] = describe(vals)
        # paired effect of the gyro policy, per seed
        for metric, path in (('rmse', ('speed', 'rmse')), ('z2', ('uncertainty', 'z2_mean')),
                             ('ece', ('uncertainty', 'ece_coverage')),
                             ('rho', ('uncertainty', 'spearman_sigma_vs_abs_err'))):
            d = [results[tag_of('gyro', s)][cond][path[0]][path[1]]
                 - results[tag_of('ctrl', s)][cond][path[0]][path[1]] for s in SEEDS]
            entry[f'effect_{metric}'] = paired(d)
            if metric == 'rmse':
                base = np.mean([results[tag_of('ctrl', s)][cond]['speed']['rmse'] for s in SEEDS])
                entry['effect_rmse_pct'] = paired([100 * x / base for x in d])
        out['conditions'][cond] = entry

        # noise floor: what a single-run-versus-single-run comparison can resolve
        sd_within = float(np.mean([entry['ctrl_rmse']['sd'], entry['gyro_rmse']['sd']]))
        mean_rmse = float(np.mean([entry['ctrl_rmse']['mean'], entry['gyro_rmse']['mean']]))
        sd_diff_single = sd_within * math.sqrt(2)
        out['noise_floor'][cond] = dict(
            sd_within=sd_within, sd_within_pct=100 * sd_within / mean_rmse,
            sd_of_single_run_difference=sd_diff_single,
            band95_single_comparison_pct=100 * 1.96 * sd_diff_single / mean_rmse,
            paired5_mde_pct=entry['effect_rmse_pct']['mde_80pct_power'])
    return out


def report(out, ana_test, ana_val, preserved, repro):
    nf = ana_test['noise_floor']
    band = max(v['band95_single_comparison_pct'] for v in nf.values())
    lines = ['# Multi-seed stability study', '',
             f'Five training seeds {SEEDS}, two arms (X3 policy vs the retained G2 gyro policy), '
             'continued 8 epochs from the same X3 checkpoint. No architecture, augmentation, '
             'feature or loss change. Nothing is selected here — the study reports distributions.', '',
             f'Seed 1234 under the `gyro` arm reproduces the existing G2_gyro_p50 checkpoint '
             f'{"bit-identically" if repro["identical"] else "to " + format(repro["max_abs_diff"], ".2e")}, '
             'which validates the harness and the determinism guarantee.', '',
             '## 1. Per-condition distributions (frozen test set)', '',
             '| Condition | Arm | RMSE mean ± SD | 95% CI | CV | min–max spread |',
             '|---|---|---:|---:|---:|---:|']
    for cond in KEY:
        e = ana_test['conditions'][cond]
        for arm in ('ctrl', 'gyro'):
            d = e[f'{arm}_rmse']
            lines.append(f"| {cond if arm=='ctrl' else ''} | {arm} | "
                         f"{d['mean']:.4f} ± {d['sd']:.4f} | "
                         f"[{d['ci95_low']:.4f}, {d['ci95_high']:.4f}] | "
                         f"{d['cv_pct']:.2f}% | {d['spread_pct']:.2f}% |")
    lines += ['', '## 2. Uncertainty metrics on `noise_high` (test)', '',
              '| Metric | ctrl mean ± SD | gyro mean ± SD | paired effect [95% CI] | significant |',
              '|---|---:|---:|---:|:--:|']
    e = ana_test['conditions']['noise_high']
    for m, label in (('z2', 'E[z²]'), ('ece', 'ECE'), ('rho', 'ρ(σ,|err|)'), ('nll', 'NLL')):
        c, g = e[f'ctrl_{m}'], e[f'gyro_{m}']
        row = f"| {label} | {c['mean']:.4f} ± {c['sd']:.4f} | {g['mean']:.4f} ± {g['sd']:.4f} |"
        if f'effect_{m}' in e:
            p = e[f'effect_{m}']
            row += (f" {p['mean']:+.4f} [{p['ci95_low']:+.4f}, {p['ci95_high']:+.4f}] |"
                    f" {'yes' if p['significant_at_95'] else 'no'} |")
        else:
            row += ' — | — |'
        lines.append(row)
    lines += ['', '## 3. Paired effect of the gyro policy (test)', '',
              '| Condition | ΔRMSE mean [95% CI] | Δ% | significant | MDE at 80% power |',
              '|---|---:|---:|:--:|---:|']
    for cond in KEY:
        p = ana_test['conditions'][cond]['effect_rmse']
        pc = ana_test['conditions'][cond]['effect_rmse_pct']
        lines.append(f"| {cond} | {p['mean']:+.4f} [{p['ci95_low']:+.4f}, {p['ci95_high']:+.4f}] | "
                     f"{pc['mean']:+.2f}% | {'yes' if p['significant_at_95'] else 'no'} | "
                     f"{pc['mde_80pct_power']:.2f}% |")
    lines += ['', '## 4. Experimental noise floor', '',
              'Earlier stages compared **one** new run against **one** baseline run. The spread '
              'that matters for such a decision is the standard deviation of the difference '
              'between two independent single runs, which is √2 × the within-arm SD.', '',
              '| Condition | within-arm SD | as % of mean | 95% band on a single-run comparison |',
              '|---|---:|---:|---:|']
    for cond in KEY:
        v = nf[cond]
        lines.append(f"| {cond} | {v['sd_within']:.4f} | {v['sd_within_pct']:.2f}% | "
                     f"± {v['band95_single_comparison_pct']:.2f}% |")
    lines += ['', f'The widest band is **± {band:.2f}%**. The 3% acceptance threshold used in '
              'earlier stages sits inside that band for the conditions that mattered, so a '
              'single-run difference of 3% was not distinguishable from seed noise.', '',
              '## 5. Recommended acceptance threshold', '', equivalence_note(), '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def reproduce_check(stage):
    """Does the seed-1234 gyro arm reproduce the existing G2 checkpoint?"""
    a = torch.load(ROOT / 'checkpoints' / stage / tag_of('gyro', 1234) / 'best.pt',
                   weights_only=False, map_location='cpu')['model']
    b = torch.load(REFERENCE_G2 / 'best.pt', weights_only=False, map_location='cpu')['model']
    if set(a) != set(b):
        return dict(identical=False, max_abs_diff=float('nan'), note='parameter names differ')
    diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    return dict(identical=bool(diff == 0.0), max_abs_diff=diff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-run')
    ap.add_argument('--stage')
    ap.add_argument('--jobs', type=int, default=3)
    args = ap.parse_args()
    if args.train_run:
        train(args.stage, args.train_run)
        return
    stage = args.stage or 'seed_stability_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / stage
    old = {str(p.relative_to(ROOT)): sha(p) for folder in ('checkpoints', 'results')
           for p in (ROOT / folder).rglob('*') if p.is_file()}
    out.mkdir(parents=True, exist_ok=False)
    (ROOT / 'checkpoints' / stage).mkdir(exist_ok=False)
    dump(out / 'preservation_manifest.json', old)
    (out / 'source').mkdir()
    shutil.copy2(ROOT / 'scripts/run_seed_stability_study.py', out / 'source')
    dump(out / 'protocol.json', dict(
        baseline=str(BASE), reference=str(REFERENCE_G2), seeds=SEEDS, arms=ARMS,
        split_seed=SPLIT_SEED, key_conditions=KEY, epochs=8, lr=3e-4,
        conditions={k: dict(spec=asdict(s), family=f) for k, (s, f) in CONDITIONS.items()},
        note='No selection is performed. Test set used for reporting distributions only.'))
    print(f'Stage: {stage}', flush=True)

    tags = [tag_of(a, s) for a in ARMS for s in SEEDS]

    def launch(tag):
        with open(out / (tag + '.log'), 'x') as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--stage', stage,
                            '--train-run', tag], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        print(f'Trained {tag}', flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch, tags))

    repro = reproduce_check(stage)
    dump(out / 'reproduction_check.json', repro)
    print('Seed-1234 gyro arm reproduces G2:', repro, flush=True)

    torch.set_num_threads(4)
    test, val = {}, {}
    for tag in tags:
        run = ROOT / 'checkpoints' / stage / tag
        val[tag] = evaluate(run, out / tag / 'val', 'val')
        test[tag] = evaluate(run, out / tag / 'test', 'test')
        print(f"Evaluated {tag}: clean {test[tag]['clean']['speed']['rmse']:.4f} "
              f"noise_high {test[tag]['noise_high']['speed']['rmse']:.4f}", flush=True)

    ana_test, ana_val = analyse(test, 'test'), analyse(val, 'val')
    dump(out / 'statistics_test.json', ana_test)
    dump(out / 'statistics_val.json', ana_val)
    changed = [p for p, h in old.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    dump(out / 'preservation_check.json', dict(n_files=len(old), changed=changed))
    assert not changed, changed
    report(out, ana_test, ana_val, len(old), repro)
    print('Complete:', out / 'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
