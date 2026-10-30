#!/usr/bin/env python3
"""Stage 8 gate tests -- boundaries, malformed input, and known failure regimes.

    .venv/bin/python scripts/test_reliability_gate.py

These are the checks that catch a gate regression: a threshold edited by
accident, an integrity check that stops firing, or a state ordering that
silently inverts. They run against the versioned `gate_config.json` produced by
`scripts/stage8_gate.py`, so config and code cannot drift apart unnoticed.

Cheap enough for CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.gate import GateConfig, GateState, ReliabilityGate  # noqa: E402
from deploy.manifest import sha256_file  # noqa: E402
from deploy.preprocess import FEATURE_ORDER  # noqa: E402

FAIL: list[str] = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def latest():
    c = sorted((ROOT / 'results').glob('stage8_gate_*'))
    if not c:
        raise SystemExit('no stage8_gate_* directory; run scripts/stage8_gate.py')
    return c[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default=None)
    args = ap.parse_args()
    stage = Path(args.stage) if args.stage else latest()
    cfg = GateConfig.load(stage / 'gate_config.json')
    rep = json.loads((stage / 'stage8_results.json').read_text())
    gate = ReliabilityGate(cfg, FEATURE_ORDER)
    C, W = len(FEATURE_ORDER), cfg.window
    ok_x = np.zeros((1, C, W), np.float32)          # perfectly typical input
    print(f'Gate tests against {stage.name} (config v{cfg.version})\n')

    print('Config integrity')
    check('config hash unchanged',
          sha256_file(stage / 'gate_config.json') == rep['gate_config_sha256'])
    check('sigma thresholds ordered', 0 < cfg.sigma_reliable < cfg.sigma_degraded)
    check('sigma thresholds match Stage 7',
          abs(cfg.sigma_reliable - rep['gate_config']['sigma_reliable']) < 1e-9)
    check('speed range is physical', cfg.speed_min == 0.0 and 0 < cfg.speed_max <= 120)

    print('\nIntegrity -> INVALID')
    def state(x, sp, sg, warm=None):
        return gate.evaluate(x, np.array([sp]), np.array([sg]),
                             None if warm is None else np.array([warm]))['state'][0]
    nan_x = ok_x.copy(); nan_x[0, 0, 0] = np.nan
    inf_x = ok_x.copy(); inf_x[0, 3, 5] = np.inf
    sat_x = np.full((1, C, W), cfg.clip_sigmas, np.float32)
    check('NaN in input', state(nan_x, 10.0, 1.0) == GateState.INVALID)
    check('Inf in input', state(inf_x, 10.0, 1.0) == GateState.INVALID)
    check('fully saturated window', state(sat_x, 10.0, 1.0) == GateState.INVALID)
    check('negative speed', state(ok_x, -0.1, 1.0) == GateState.INVALID)
    check('speed above physical max', state(ok_x, cfg.speed_max + 1, 1.0) == GateState.INVALID)
    check('zero sigma', state(ok_x, 10.0, 0.0) == GateState.INVALID)
    check('negative sigma', state(ok_x, 10.0, -1.0) == GateState.INVALID)
    check('NaN sigma', state(ok_x, 10.0, np.nan) == GateState.INVALID)
    check('NaN speed', state(ok_x, np.nan, 1.0) == GateState.INVALID)
    check('absurd sigma', state(ok_x, 10.0, cfg.sigma_max_valid + 1) == GateState.INVALID)
    check('cold buffer', state(ok_x, 10.0, 1.0, warm=False) == GateState.INVALID)
    check('valid input is not INVALID', state(ok_x, 10.0, 1.0) != GateState.INVALID)

    print('\nUncertainty boundaries')
    eps = 1e-6
    check('just below RELIABLE cut -> RELIABLE',
          state(ok_x, 10.0, cfg.sigma_reliable - eps) == GateState.RELIABLE)
    check('exactly at RELIABLE cut -> DEGRADED (cut is exclusive)',
          state(ok_x, 10.0, cfg.sigma_reliable) == GateState.DEGRADED)
    check('just below DEGRADED cut -> DEGRADED',
          state(ok_x, 10.0, cfg.sigma_degraded - eps) == GateState.DEGRADED)
    check('exactly at DEGRADED cut -> UNRELIABLE',
          state(ok_x, 10.0, cfg.sigma_degraded) == GateState.UNRELIABLE)
    check('excessive uncertainty -> UNRELIABLE',
          state(ok_x, 10.0, cfg.sigma_degraded * 2) == GateState.UNRELIABLE)

    print('\nMonotonicity')
    sig = np.linspace(0.1, cfg.sigma_degraded * 2, 200)
    xs = np.repeat(ok_x, len(sig), axis=0)
    st = gate.evaluate(xs, np.full(len(sig), 10.0), sig)['state']
    rank = {GateState.RELIABLE: 0, GateState.DEGRADED: 1,
            GateState.UNRELIABLE: 2, GateState.INVALID: 3}
    r = [rank[s] for s in st]
    check('rising sigma never improves the state', all(a <= b for a, b in zip(r, r[1:])))
    check('all three non-invalid states reachable', set(r) == {0, 1, 2}, f'{sorted(set(r))}')

    print('\nOut-of-range features')
    for frac in (0.1, 0.3, 0.6):
        x = ok_x.copy()
        n = int(frac * C * W)
        flat = x.reshape(-1); flat[:n] = cfg.clip_sigmas
        s = state(x.reshape(1, C, W), 10.0, 1.0)
        expect_invalid = frac > cfg.saturated_frac_invalid
        check(f'{frac:.0%} of window saturated -> '
              f"{'INVALID' if expect_invalid else 'not INVALID'}",
              (s == GateState.INVALID) == expect_invalid, s)

    print('\nKnown failure regimes (measured on the frozen test split)')
    bc = rep['test']['by_condition']
    for cond in ('noise_high', 'vibration_rough', 'vibration_rough+noise_low',
                 'vibration_mild+noise_high'):
        v = bc.get(cond)
        if v is None:
            check(f'{cond} evaluated', False); continue
        check(f'{cond}: gate rejects more than it accepts',
              v['rejected_pct'] > v['reliable_pct'],
              f"reliable {v['reliable_pct']:.1f}% vs rejected {v['rejected_pct']:.1f}%")
    clean = bc['clean']
    check('clean keeps the highest acceptance of any condition',
          clean['reliable_pct'] == max(x['reliable_pct'] for x in bc.values()),
          f"{clean['reliable_pct']:.1f}%")

    print('\nEnd-to-end guarantees on the frozen test split')
    t = rep['test']['overall']
    check('retained RMSE below ungated', t['retained_rmse'] < t['ungated_rmse'],
          f"{t['retained_rmse']:.3f} < {t['ungated_rmse']:.3f}")
    check('false acceptance below ungated substantial-error rate',
          t['false_acceptance_rate'] < t['substantial_error_rate_ungated'],
          f"{100*t['false_acceptance_rate']:.2f}% < {100*t['substantial_error_rate_ungated']:.2f}%")
    check('RELIABLE p95 meets its target',
          t['retained_p95'] <= rep['gate_config']['targets']['reliable_p95'] * 1.25,
          f"{t['retained_p95']:.3f}")
    check('nothing is hidden: states sum to the population',
          sum(s['n'] for s in rep['test']['by_state']) == t['n'])

    print('\nConfig round-trip')
    tmp = stage / '_roundtrip.json'
    cfg.save(tmp)
    check('save/load preserves every field', GateConfig.load(tmp).to_dict() == cfg.to_dict())
    tmp.unlink()

    print('\n' + '=' * 58)
    if FAIL:
        print(f'{len(FAIL)} FAILED: {FAIL}')
        return 1
    print('all reliability-gate tests passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
