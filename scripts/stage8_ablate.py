#!/usr/bin/env python3
"""Stage 8 addendum -- which evidence type is actually carrying the gate?

The gate combines three independent signals (integrity, input anomaly, model
sigma). This re-scores the frozen test split with each signal disabled in turn,
so the report can say what each one buys rather than assuming all three matter.
Adds no tuning: every threshold comes from the already-written gate_config.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import dataclasses
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from deploy.gate import GateConfig, GateState, ReliabilityGate  # noqa: E402
from scripts.stage8_gate import G2, SUBSTANTIAL, collect, conditions  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from data.splits import make_split  # noqa: E402

stage = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT/'results').glob('stage8_gate_*'))[-1]
cfg = GateConfig.load(stage / 'gate_config.json')
torch.set_num_threads(6)
model, mcfg, prep, norm, spec, _ = load_run(G2); model.eval()
splits = make_split(prep.segments, mcfg['protocol'],
                    seed=int(mcfg.get('split_seed', mcfg.get('seed', 1234))))
conds = conditions()
test = collect(model, prep, splits['test'], spec, mcfg['channels'], norm, conds, 'test')
err = np.abs(test['mu'] - test['v']); bad = err > SUBSTANTIAL

def score(c):
    st = ReliabilityGate(c, mcfg['channel_names']).evaluate(test['x'], test['mu'], test['sigma'])['state']
    a = st == GateState.RELIABLE
    return dict(coverage_pct=float(100*a.mean()),
                retained_rmse=float(np.sqrt((err[a]**2).mean())) if a.any() else None,
                retained_p95=float(np.percentile(err[a], 95)) if a.any() else None,
                far=float(bad[a].mean()) if a.any() else None)

OFF = 1e9
variants = {
    'full gate': cfg,
    'sigma only (anomaly off)': dataclasses.replace(cfg, anomaly_reliable=OFF, gyro_anomaly_reliable=OFF),
    'sigma + general anomaly': dataclasses.replace(cfg, gyro_anomaly_reliable=OFF),
    'sigma + gyro anomaly': dataclasses.replace(cfg, anomaly_reliable=OFF),
    'anomaly only (sigma off)': dataclasses.replace(cfg, sigma_reliable=OFF, sigma_degraded=OFF),
    'integrity only': dataclasses.replace(cfg, sigma_reliable=OFF, sigma_degraded=OFF,
                                  anomaly_reliable=OFF, gyro_anomaly_reliable=OFF),
}
res = {k: score(v) for k, v in variants.items()}
(stage / 'ablation_evidence.json').write_text(json.dumps(res, indent=2, default=float) + '\n')
L = ['', '## Addendum — which evidence carries the gate (frozen test)', '',
     '| Gate variant | coverage | retained RMSE | retained p95 | false acceptance |',
     '|---|---:|---:|---:|---:|']
print(f"\n{'variant':<28s} {'cov':>7s} {'RMSE':>8s} {'p95':>7s} {'FAR':>7s}")
for k, v in res.items():
    print(f"  {k:<26s} {v['coverage_pct']:>6.1f}% {v['retained_rmse']:>8.3f} "
          f"{v['retained_p95']:>7.3f} {100*v['far']:>6.2f}%")
    L.append(f"| {k} | {v['coverage_pct']:.1f}% | {v['retained_rmse']:.3f} | "
             f"{v['retained_p95']:.3f} | {100*v['far']:.2f}% |")
with open(stage / 'REPORT.md', 'a') as f:
    f.write('\n'.join(L) + '\n')
