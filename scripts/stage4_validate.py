#!/usr/bin/env python3
"""Stage 4 -- freeze G2, export it, and prove the deployment path is equivalent.

One command reproduces the whole validation:

    .venv/bin/python scripts/stage4_validate.py

Nothing is trained, tuned, quantised or pruned. G2 is loaded read-only and its
hash is checked against the manifest on every run, so a silently swapped
checkpoint fails the stage rather than passing it quietly.

Three things are validated, and they fail for different reasons:

1. **Preprocessing** -- a streaming, ring-buffer implementation (what an Android
   client must write) against the pandas/whole-segment research path. This is
   the largest risk: the features are exponentially weighted statistics, and a
   small recursion difference shifts every channel without raising an error.
2. **Model graph** -- exported ONNX FP32 against PyTorch on identical inputs.
3. **End-to-end** -- raw IMU in, speed and sigma out, deployment stack versus
   research stack, across clean, noise, gyro-noise, vibration and combined
   corruption conditions.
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
from deploy.manifest import build_manifest, sha256_file  # noqa: E402
from deploy.preprocess import FEATURE_ORDER, FeatureSpec, StreamingPreprocessor  # noqa: E402
from evaluation.robustness_tests import STRESS_CONDITIONS, StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from scripts.export_onnx import ExportWrapper  # noqa: E402

G2 = ROOT / 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'
G2_SHA = '00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5'

#: Golden conditions. Chosen to span every corruption family the model was
#: evaluated against, including the two the Stage 3 seed study showed to be
#: significant, so a deployment regression in any of them is caught.
GOLDEN = {
    'clean':                     CorruptionSpec(),
    'noise_low':                 STRESS_CONDITIONS['noise_low'][0],
    'noise_mid':                 STRESS_CONDITIONS['noise_mid'][0],
    'noise_high':                STRESS_CONDITIONS['noise_high'][0],
    'gyro_only_high':            CorruptionSpec(gyr_noise=0.05),
    'acc_only_high':             CorruptionSpec(acc_noise=0.50),
    'vibration_mild':            STRESS_CONDITIONS['vibration_mild'][0],
    'vibration_rough':           STRESS_CONDITIONS['vibration_rough'][0],
    'vibration_severe':          STRESS_CONDITIONS['vibration_severe'][0],
    'vibration_mild+noise_high': CorruptionSpec(vibration=0.5, acc_noise=0.50, gyr_noise=0.05),
    'vibration_rough+noise_low': CorruptionSpec(vibration=2.0, acc_noise=0.05, gyr_noise=0.005),
}

TOL = dict(preprocess_max_abs=1e-5, graph_max_abs=1e-4, e2e_speed_max_abs=1e-3)


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + '\n')


def stats(a, b):
    """Difference statistics between two arrays, with shape/dtype/NaN checks."""
    a = np.asarray(a); b = np.asarray(b)
    out = dict(shape_a=list(a.shape), shape_b=list(b.shape),
               dtype_a=str(a.dtype), dtype_b=str(b.dtype),
               shape_match=bool(a.shape == b.shape), dtype_match=bool(a.dtype == b.dtype))
    if not out['shape_match']:
        out.update(max_abs_diff=float('nan'), mean_abs_diff=float('nan'), rmse=float('nan'))
        return out
    fa, fb = np.isfinite(a), np.isfinite(b)
    out['nan_inf_match'] = bool(np.array_equal(fa, fb))
    out['n_nonfinite_a'] = int((~fa).sum()); out['n_nonfinite_b'] = int((~fb).sum())
    m = fa & fb
    d = (a[m].astype(np.float64) - b[m].astype(np.float64))
    out.update(n=int(m.sum()),
               max_abs_diff=float(np.abs(d).max()) if d.size else 0.0,
               mean_abs_diff=float(np.abs(d).mean()) if d.size else 0.0,
               rmse=float(np.sqrt((d ** 2).mean())) if d.size else 0.0)
    return out


# --------------------------------------------------------------------- export
def export_onnx(model, C, W, out_path, opset=17):
    wrapper = ExportWrapper(model).eval()
    x = torch.randn(1, C, W)
    dyn = {'imu_window': {0: 'batch'},
           **{n: {0: 'batch'} for n in ExportWrapper.OUTPUT_NAMES}}
    last = None
    for kwargs, mode in ((dict(dynamo=False, dynamic_axes=dyn), 'legacy-dynamic'),
                         (dict(dynamo=False), 'legacy-fixed-batch1'),
                         ({}, 'dynamo-fixed-batch1')):
        try:
            torch.onnx.export(wrapper, (x,), str(out_path), opset_version=opset,
                              input_names=['imu_window'],
                              output_names=ExportWrapper.OUTPUT_NAMES,
                              do_constant_folding=True, **kwargs)
            return wrapper, mode
        except Exception as exc:
            last = exc
    raise RuntimeError(f'ONNX export failed in every mode: {last}')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--n-windows', type=int, default=64,
                    help='golden windows per condition')
    ap.add_argument('--bench', type=int, default=500)
    args = ap.parse_args()

    stage = args.out or ('stage4_export_' +
                         datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out = ROOT / 'results' / stage
    out.mkdir(parents=True, exist_ok=False)
    (out / 'golden').mkdir()
    torch.set_num_threads(4)
    report = {'stage': stage, 'checks': {}, 'blockers': []}
    print(f'Stage 4: {stage}\n')

    # -- 1. audit + hash ------------------------------------------------
    actual = sha256_file(G2 / 'best.pt')
    frozen_ok = actual == G2_SHA
    report['checks']['checkpoint_hash'] = dict(expected=G2_SHA, actual=actual, pass_=frozen_ok)
    print(f"[1] checkpoint sha256 {actual[:16]}...  {'MATCH' if frozen_ok else 'MISMATCH'}")
    if not frozen_ok:
        report['blockers'].append('G2 checkpoint hash does not match the frozen value')

    model, cfg, prep, norm, spec, head_cfg = load_run(G2)
    model.eval()
    C, W = int(cfg['n_channels']), int(cfg['window']['length'])
    assert cfg['channel_names'] == FEATURE_ORDER, 'channel order drift'
    print(f'    arch {cfg["arch"]}  params {sum(p.numel() for p in model.parameters()):,}  '
          f'input (1,{C},{W})  heads {[k for k,v in cfg["heads"].items() if v is True]}')

    # -- 2. export -------------------------------------------------------
    onnx_path = out / 'G2_gyro_p50_fp32.onnx'
    wrapper, mode = export_onnx(model, C, W, onnx_path)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    size_mb = onnx_path.stat().st_size / 1e6
    report['export'] = dict(runtime='ONNX Runtime (Android AAR: '
                                    'com.microsoft.onnxruntime:onnxruntime-android)',
                            mode=mode, opset=17, precision='FP32',
                            path=str(onnx_path), sha256=sha256_file(onnx_path),
                            size_bytes=onnx_path.stat().st_size, size_mb=size_mb,
                            input=[i.name + str(i.shape) for i in sess.get_inputs()],
                            outputs=[o.name + str(o.shape) for o in sess.get_outputs()])
    print(f'[2] exported FP32 ONNX via {mode}  {size_mb:.3f} MB')

    # -- 3/4. golden vectors + reference predictions ---------------------
    splits = make_split(prep.segments, cfg['protocol'],
                        seed=int(cfg.get('split_seed', cfg.get('seed', 1234))))
    segs = splits['test']
    pre_rows, e2e_rows, graph_rows = [], [], []
    golden_index = {}

    for name, corr in GOLDEN.items():
        view = StressView(prep, segs[:3], spec, cfg['channels'], None, corr, dt=0.1)
        raw = np.asarray(view.X, np.float64)          # un-normalised research features
        acc, gyr = raw[:, 0:3], raw[:, 3:6]
        dtn = raw[:, FEATURE_ORDER.index('dt_norm')]

        # (a) deployment preprocessing, streamed per recording segment.
        # State is reset at each segment boundary because that is what both
        # sides mean by a segment: the research pipeline cuts a trip at every
        # gap and computes its features from the start of each piece, and a
        # device likewise begins a new recording session with empty state.
        # Streaming straight across a concatenation instead makes the two
        # disagree for ~100 samples after every boundary, which is a harness
        # bug and not a preprocessing difference.
        dep = np.empty_like(raw)
        sp = StreamingPreprocessor(np.array(norm.center, np.float64),
                                   np.array(norm.scale, np.float64), FeatureSpec())
        for a0, b0 in zip(view.local_starts, view.local_stops):
            sp.reset()
            for i in range(int(a0), int(b0)):
                dep[i] = sp.update(acc[i], gyr[i], dtn[i] * 0.1)
        pre = stats(dep, raw)
        pre['condition'] = name
        pre_rows.append(pre)

        # (b) golden windows + reference outputs
        ends = view.ends[:: max(1, len(view.ends) // args.n_windows)][:args.n_windows]
        idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
        res_win = norm.transform(raw[idx].reshape(-1, C)).reshape(len(ends), W, C)
        res_x = np.ascontiguousarray(res_win.transpose(0, 2, 1), dtype=np.float32)
        dep_win = norm.transform(dep[idx].reshape(-1, C)).reshape(len(ends), W, C)
        dep_x = np.ascontiguousarray(dep_win.transpose(0, 2, 1), dtype=np.float32)

        with torch.no_grad():
            ref = wrapper(torch.from_numpy(res_x))
        mu_t, sg_t = ref[0].numpy(), ref[1].numpy()
        onnx_out = sess.run(None, {'imu_window': res_x})
        mu_o, sg_o = onnx_out[0], onnx_out[1]
        onnx_dep = sess.run(None, {'imu_window': dep_x})

        g = stats(mu_t, mu_o); g['condition'] = name; g['tensor'] = 'speed_mps'
        graph_rows.append(g)
        g2 = stats(sg_t, sg_o); g2['condition'] = name; g2['tensor'] = 'speed_sigma'
        graph_rows.append(g2)
        e = stats(mu_t, onnx_dep[0]); e['condition'] = name; e['tensor'] = 'speed_mps'
        e2e_rows.append(e)
        e2 = stats(sg_t, onnx_dep[1]); e2['condition'] = name; e2['tensor'] = 'speed_sigma'
        e2e_rows.append(e2)

        v = prep.targets['v'][view.global_of_local[ends]]
        np.savez_compressed(out / 'golden' / f'{name}.npz',
                            input_fp32=res_x, speed_mps=mu_t, speed_sigma=sg_t,
                            target_speed=v, raw_acc=acc[idx][:, -1, :], raw_gyr=gyr[idx][:, -1, :])
        golden_index[name] = dict(n_windows=int(len(ends)),
                                  sha256=sha256_file(out / 'golden' / f'{name}.npz'),
                                  ref_speed_mean=float(mu_t.mean()),
                                  ref_sigma_mean=float(sg_t.mean()),
                                  target_speed_mean=float(v.mean()))
        print(f'    {name:<28s} pre max|d| {pre["max_abs_diff"]:.2e}  '
              f'graph max|d| {g["max_abs_diff"]:.2e}  e2e max|d| {e["max_abs_diff"]:.2e}')

    report['checks']['preprocessing_equivalence'] = pre_rows
    report['checks']['graph_equivalence'] = graph_rows
    report['checks']['end_to_end_equivalence'] = e2e_rows
    report['golden_vectors'] = golden_index

    # -- 5. latency ------------------------------------------------------
    x1 = np.random.randn(1, C, W).astype(np.float32)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s1 = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    for _ in range(100):
        s1.run(None, {'imu_window': x1})
    ts = []
    for _ in range(args.bench):
        t0 = time.perf_counter(); s1.run(None, {'imu_window': x1})
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    lat = dict(n=len(ts), median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)),
               p99_ms=float(np.percentile(ts, 99)), mean_ms=float(ts.mean()),
               min_ms=float(ts.min()), threads=1,
               budget_ms=100.0, budget_pct=float(np.median(ts)))
    report['latency_batch1_1thread'] = lat
    print(f'[3] latency batch-1 1-thread: median {lat["median_ms"]:.3f} ms  '
          f'p95 {lat["p95_ms"]:.3f}  p99 {lat["p99_ms"]:.3f}  '
          f'({lat["median_ms"]:.2f}% of the 100 ms budget)')

    # -- 6. manifest -----------------------------------------------------
    man = build_manifest(G2, onnx_path)
    man_sha = man.write(out / 'frozen_manifest.json')
    report['manifest'] = dict(path=str(out / 'frozen_manifest.json'), sha256=man_sha)
    print(f'[4] manifest {man_sha[:16]}...')

    # -- 7. verdict ------------------------------------------------------
    def worst(rows, key='max_abs_diff'):
        return max((r[key] for r in rows if np.isfinite(r[key])), default=float('nan'))
    pre_w, graph_w, e2e_w = worst(pre_rows), worst(graph_rows), worst(e2e_rows)
    shape_ok = all(r['shape_match'] and r['dtype_match'] for r in pre_rows + graph_rows + e2e_rows)
    nan_ok = all(r.get('nan_inf_match', True) for r in pre_rows + graph_rows + e2e_rows)
    checks = {
        'checkpoint_frozen': frozen_ok,
        'preprocessing_within_tol': pre_w <= TOL['preprocess_max_abs'],
        'graph_within_tol': graph_w <= TOL['graph_max_abs'],
        'end_to_end_within_tol': e2e_w <= TOL['e2e_speed_max_abs'],
        'shapes_and_dtypes_match': shape_ok,
        'no_nan_inf_mismatch': nan_ok,
    }
    report['tolerances'] = TOL
    report['worst'] = dict(preprocessing=pre_w, graph=graph_w, end_to_end=e2e_w)
    report['verdict_checks'] = checks
    report['pass'] = all(checks.values()) and not report['blockers']
    dump(out / 'stage4_report.json', report)
    print('\n' + '=' * 66)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print('=' * 66)
    print(f'worst max_abs_diff  preprocessing {pre_w:.3e}  graph {graph_w:.3e}  '
          f'end-to-end {e2e_w:.3e}')
    if report['blockers']:
        for b in report['blockers']:
            print(f'BLOCKER: {b}')
    print(f"\n{'STAGE 4 PASS' if report['pass'] else 'STAGE 4 FAIL'}  -> {out}")
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
