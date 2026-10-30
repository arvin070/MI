#!/usr/bin/env python3
"""Stage 4 regression tests -- run against saved golden vectors.

    .venv/bin/python scripts/test_deployment_equivalence.py
    .venv/bin/python scripts/test_deployment_equivalence.py --stage results/stage4_export_<ts>

These are the checks that catch drift *after* Stage 4: a swapped checkpoint, a
re-ordered channel list, a preprocessing constant edited by accident, or an
export that silently changed numerics. They read the frozen golden vectors and
manifest rather than recomputing them, so they fail loudly if the artefacts and
the code stop agreeing.

Cheap enough to run in CI on every commit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.manifest import sha256_file  # noqa: E402
from deploy.preprocess import (  # noqa: E402
    FEATURE_ORDER, EWMean, EWStd, FeatureSpec, StreamingPreprocessor,
)

FAIL: list[str] = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def latest_stage() -> Path:
    cands = sorted((ROOT / 'results').glob('stage4_export_*'))
    if not cands:
        raise SystemExit('no stage4_export_* directory found; run scripts/stage4_validate.py')
    return cands[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default=None)
    args = ap.parse_args()
    stage = Path(args.stage) if args.stage else latest_stage()
    man = json.loads((stage / 'frozen_manifest.json').read_text())
    rep = json.loads((stage / 'stage4_report.json').read_text())
    print(f'Stage 4 regression tests against {stage.name}\n')

    print('Frozen artefacts')
    for key in ('checkpoint', 'config', 'normaliser', 'onnx_fp32'):
        a = man['artifacts'].get(key)
        if not a:
            check(f'{key} present in manifest', False)
            continue
        p = Path(a['path'])
        if not p.exists():
            check(f'{key} exists', False, str(p))
            continue
        check(f'{key} sha256 unchanged', sha256_file(p) == a['sha256'], a['sha256'][:16] + '...')

    print('\nContracts')
    ic = man['input_contract']
    check('channel order matches the deploy constant', ic['channel_order'] == FEATURE_ORDER)
    check('input shape is (1, 15, 30) float32 channel-first',
          ic['shape'] == [1, 15, 30] and ic['dtype'] == 'float32'
          and ic['layout'] == 'channel-first', str(ic['shape']))
    check('normaliser has one centre and scale per channel',
          len(man['normaliser']['center']) == len(FEATURE_ORDER)
          and len(man['normaliser']['scale']) == len(FEATURE_ORDER))
    check('all scales are strictly positive', all(s > 0 for s in man['normaliser']['scale']))
    check('GNSS is not an input', ic['gnss'] == 'never an input')
    check('output order is fixed', man['output_contract']['order'][0] == 'speed_mps'
          and man['output_contract']['order'][1] == 'speed_sigma')

    print('\nPreprocessing recursions vs pandas')
    try:
        import pandas as pd
        s = FeatureSpec()
        rng = np.random.default_rng(0)
        x = rng.normal(2.0, 1.5, 3000) + np.sin(np.arange(3000) / 37)
        worst_m = worst_s = 0.0
        for tau in (s.vib_tau_s, s.slow_tau_s):
            a, span = s.alpha(tau), s.span(tau)
            m, sd = EWMean(a), EWStd(a)
            om = np.array([m.update(v) for v in x])
            os_ = np.array([sd.update(v) for v in x])
            pm = pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()
            ps = pd.Series(x).ewm(span=span, adjust=False).std().to_numpy()
            k = np.isfinite(ps) & np.isfinite(os_)
            worst_m = max(worst_m, float(np.nanmax(np.abs(om - pm))))
            worst_s = max(worst_s, float(np.nanmax(np.abs(os_[k] - ps[k]))))
        check('EW mean matches pandas', worst_m < 1e-12, f'{worst_m:.2e}')
        check('EW std matches pandas', worst_s < 1e-9, f'{worst_s:.2e}')
    except ImportError:
        check('pandas available for recursion check', False, 'pandas not installed')

    print('\nStreaming preprocessor causality')
    c = np.array(man['normaliser']['center']); sc = np.array(man['normaliser']['scale'])
    rng = np.random.default_rng(3)
    acc = rng.normal(0, 1.0, (600, 3)); acc[:, 2] += 9.81
    gyr = rng.normal(0, 0.1, (600, 3))
    full = StreamingPreprocessor(c, sc)
    rows_full = np.stack([full.update(acc[i], gyr[i]) for i in range(600)])
    worst = 0.0
    for cut in (40, 120, 350):
        p = StreamingPreprocessor(c, sc)
        rows = np.stack([p.update(acc[i], gyr[i]) for i in range(cut)])
        worst = max(worst, float(np.abs(rows - rows_full[:cut]).max()))
    check('truncating the stream leaves earlier rows identical', worst == 0.0, f'{worst:.2e}')
    p = StreamingPreprocessor(c, sc)
    for i in range(29):
        p.update(acc[i], gyr[i])
    check('no window is emitted before the buffer is full', p.window() is None)
    p.update(acc[29], gyr[29])
    w = p.window()
    check('window is (1, 15, 30) float32', w is not None and w.shape == (1, 15, 30)
          and w.dtype == np.float32, str(None if w is None else w.shape))
    check('normalised values respect the clip limit',
          bool(np.abs(w).max() <= man['normaliser']['clip'] + 1e-6))

    print('\nGolden vectors reproduce through the exported graph')
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(man['artifacts']['onnx_fp32']['path'],
                                    providers=['CPUExecutionProvider'])
        worst_mu = worst_sg = 0.0
        n_cond = 0
        for name, meta in rep['golden_vectors'].items():
            f = stage / 'golden' / f'{name}.npz'
            check(f'golden {name} sha256 unchanged', sha256_file(f) == meta['sha256'])
            z = np.load(f)
            out = sess.run(None, {'imu_window': z['input_fp32']})
            worst_mu = max(worst_mu, float(np.abs(out[0] - z['speed_mps']).max()))
            worst_sg = max(worst_sg, float(np.abs(out[1] - z['speed_sigma']).max()))
            n_cond += 1
        check(f'speed_mps reproduces across {n_cond} conditions', worst_mu < 1e-5, f'{worst_mu:.2e}')
        check(f'speed_sigma reproduces across {n_cond} conditions', worst_sg < 1e-5, f'{worst_sg:.2e}')
    except ImportError:
        check('onnxruntime available', False)

    print('\nRecorded equivalence within tolerance')
    tol, worstd = rep['tolerances'], rep['worst']
    check('preprocessing', worstd['preprocessing'] <= tol['preprocess_max_abs'],
          f"{worstd['preprocessing']:.2e} <= {tol['preprocess_max_abs']:.0e}")
    check('graph', worstd['graph'] <= tol['graph_max_abs'],
          f"{worstd['graph']:.2e} <= {tol['graph_max_abs']:.0e}")
    check('end-to-end', worstd['end_to_end'] <= tol['e2e_speed_max_abs'],
          f"{worstd['end_to_end']:.2e} <= {tol['e2e_speed_max_abs']:.0e}")

    print('\n' + '=' * 60)
    if FAIL:
        print(f'{len(FAIL)} FAILED: {FAIL}')
        return 1
    print('all deployment-equivalence tests passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
