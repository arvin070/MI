"""Audit a completed sensor-noise stage without changing its model selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_sensor_noise_experiments import BASE, CONDITIONS, summary
from data.dataset import PreparedDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', type=Path)
    args = ap.parse_args()
    stage = args.stage
    selection = json.loads((stage / 'selection.json').read_text())
    selected = selection['selected']
    candidate = min((t for t in selection['candidates'] if t.startswith('N') and t != 'N0_control'),
                    key=lambda t: selection['candidates'][t]['score'])
    load = lambda t: json.loads((stage / t / 'test/metrics.json').read_text())
    b, a = load(BASE.name), load(candidate)
    bs, ass = summary(b), summary(a)
    failures = [k for k in ('clean', 'vibration_mild', 'vibration_rough', 'vibration_severe')
                if a[k]['speed']['rmse'] > 1.03 * b[k]['speed']['rmse']]
    if ass['noise'] > bs['noise'] * 1.03:
        failures.append('mean_noise')
    for k in ('clean_ece', 'mean_ece'):
        if ass[k] > bs[k] + .02:
            failures.append(k)
    # Cluster bootstrap by recording/trip, never resample overlapping windows independently.
    cfg = json.loads((BASE / 'config.json').read_text())
    prep = PreparedDataset.load(cfg['dataset'])
    p = np.load(stage / BASE.name / 'test/predictions.npz')
    q = np.load(stage / candidate / 'test/predictions.npz')
    assert np.array_equal(p['idx'], q['idx']) and np.array_equal(p['target'], q['target'])
    labels = np.full(len(p['idx']), '', dtype=object)
    for i, seg in enumerate(prep.segments):
        mask = (p['idx'] >= seg['start_row']) & (p['idx'] < seg['stop_row'])
        labels[mask] = str(seg.get('trip_id', seg.get('trip', i)))
    assert all(labels)
    unique = np.unique(labels)
    groups = [np.flatnonzero(labels == x) for x in unique]
    families = {'clean': ['clean']}
    for family in ('vibration', 'noise', 'combined'):
        families[family] = [k for k, (_, f) in CONDITIONS.items() if f == family]
    rng = np.random.default_rng(9341)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    count = np.array([len(g) for g in groups])
    ci = {}
    for family, names in families.items():
        ss = []
        for pred in (p, q):
            errors = np.array([(pred[k + '_mu'] - p['target']) ** 2 for k in names])
            sums = np.array([errors[:, g].sum(axis=1) for g in groups])
            means = np.sqrt(sums[draws].sum(axis=1) / count[draws].sum(axis=1)[:, None]).mean(axis=1)
            ss.append(means)
        changes = (ss[1] / ss[0] - 1) * 100
        ci[family] = dict(change_pct=(ass[family] / bs[family] - 1) * 100,
                          paired_cluster_bootstrap_95pct=list(np.percentile(changes, [2.5, 97.5])))
    audit = dict(selected=selected, analyzed_candidate=candidate, test_guardrails_pass=not failures,
                 test_guardrail_failures=failures, n_clusters=len(groups), bootstrap=ci)
    (stage / 'test_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    text = ['# Held-out audit', '', f'Validation-selected configuration: **{selected}**.', '',
            f'Candidate analyzed below: **{candidate}**, the new noise policy with the lowest '
            'validation robustness score before guardrails. Its validation rejection remains binding; '
            'the test audit cannot reverse model selection.', '',
            f'Test guardrails: **{"PASS" if not failures else "FAIL"}**. ' +
            (f'Regressions: {", ".join(failures)}. Do not promote this candidate.' if failures else
             'No clean, vibration, mean-noise, or calibration limit was exceeded.'), '',
            f'Paired bootstrap: 2,000 resamples of {len(groups)} test recording/trip clusters. '
            'Intervals describe this test set and corruption seed, not variation across training seeds.', '',
            '| Family | RMSE change | 95% cluster interval |', '|---|---:|---:|']
    for family, row in ci.items():
        lo, hi = row['paired_cluster_bootstrap_95pct']
        text.append(f"| {family} | {row['change_pct']:+.2f}% | [{lo:+.2f}%, {hi:+.2f}%] |")
    if candidate != BASE.name:
        control = summary(load('N0_control'))
        text += ['', 'Changes relative to unchanged-augmentation continuation control: ' +
                 ', '.join(f'{k} {(ass[k]/control[k]-1)*100:+.2f}%' for k in families) + '.',
                 'This comparison separates added-noise policy effects from the shared continuation schedule.']
    original = json.loads((BASE.parents[1] / 'results' / BASE.name / 'metrics.json').read_text())
    diffs = {'clean': b['clean']['speed']['rmse'] - original['speed']['rmse']}
    for k in ('vibration_mild', 'vibration_rough', 'vibration_severe', 'noise_low', 'noise_mid', 'noise_high'):
        diffs[k] = b[k]['speed']['rmse'] - original['stress'][k]['speed']['rmse']
    (stage / 'baseline_reproduction.json').write_text(json.dumps(diffs, indent=2) + '\n')
    text += ['', f'Largest absolute RMSE difference from archived V2 evaluation: '
             f'{max(abs(x) for x in diffs.values()):.8f} m/s.', '']
    text += ['## Validation acceptance decisions', '',
             '| Run | Clean RMSE change | Decision |', '|---|---:|---|']
    vb = selection['candidates'][BASE.name]['clean']
    for tag, row in selection['candidates'].items():
        reason = ', '.join(row['rejection_reasons']) or 'eligible'
        text.append(f"| {tag} | {(row['clean']/vb-1)*100:+.2f}% | {reason} |")
    text += ['', '## Strongest new candidate versus V2', '',
             '| Condition | V2 RMSE | Candidate RMSE | V2 E[z²] | Candidate E[z²] |',
             '|---|---:|---:|---:|---:|']
    for k in b:
        text.append(f"| {k} | {b[k]['speed']['rmse']:.4f} | {a[k]['speed']['rmse']:.4f} | "
                    f"{b[k]['uncertainty']['z2_mean']:.3f} | {a[k]['uncertainty']['z2_mean']:.3f} |")
    worst = max(a, key=lambda k: a[k]['speed']['rmse'])
    text += ['', f"Remaining dominant candidate failure mode: **{worst}**, "
             f"{a[worst]['speed']['rmse']:.4f} m/s versus V2's {b[worst]['speed']['rmse']:.4f} m/s. "
             'Uncertainty remains overconfident under this condition.', '']
    (stage / 'AUDIT.md').write_text('\n'.join(text))
    print(json.dumps(audit, indent=2))

if __name__ == '__main__':
    main()
