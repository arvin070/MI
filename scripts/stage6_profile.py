#!/usr/bin/env python3
"""Stage 6 -- computational profile of the frozen G2 offline pipeline.

    .venv/bin/python scripts/stage6_profile.py

Read-only with respect to the model: G2's hash is checked against the Stage-4
frozen value first. Nothing is retrained, quantised or pruned, and preprocessing
is the Stage-4 reference implementation unchanged.

The pipeline is profiled in the four parts that scale differently:

    data load  ->  per-sample preprocessing  ->  window assembly  ->  ONNX graph

The split matters because only the last two are decimated when inference runs
below the sensor rate. Per-sample feature construction maintains exponentially
weighted state and a ring buffer, so it has to run at the full 10 Hz IMU rate
whatever the inference rate is -- which is what sets the floor on duty cycle.

Energy: this machine exposes no readable energy counter (RAPL `energy_uj` is
permission-blocked, `perf`/`powerstat`/`turbostat` are absent, and the battery
reports zero draw on AC). Joules are therefore **not** reported. CPU-time per
inference is reported instead: it is measurable, hardware-independent, and is
the quantity that would be multiplied by a platform's power figure. No claim is
made about phone battery consumption from desktop measurements.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.manifest import sha256_file  # noqa: E402
from deploy.preprocess import FeatureSpec, StreamingPreprocessor  # noqa: E402

G2 = ROOT / 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'
G2_SHA = '00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5'
REFERENCE = dict(size_mb_reported=0.336, median_ms_reported=0.111,
                 note='Stage-4 reference figures quoted in the brief')
RATES_HZ = [1, 2, 5, 10]
IMU_HZ = 10.0


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + '\n')


def summarise(samples_ms) -> dict:
    a = np.asarray(samples_ms, float)
    return dict(n=int(a.size), mean_ms=float(a.mean()), sd_ms=float(a.std(ddof=1)),
                median_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)),
                p99_ms=float(np.percentile(a, 99)), min_ms=float(a.min()),
                max_ms=float(a.max()))


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cpu_times():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def energy_probe() -> dict:
    """Report what energy instrumentation exists, and why it cannot be used."""
    out = {'joules_measurable': False, 'interfaces': {}}
    rapl = Path('/sys/class/powercap/intel-rapl:0/energy_uj')
    if rapl.exists():
        try:
            rapl.read_text()
            out['interfaces']['rapl'] = 'readable'
            out['joules_measurable'] = True
        except PermissionError:
            out['interfaces']['rapl'] = 'present but permission-denied (root required)'
    else:
        out['interfaces']['rapl'] = 'absent'
    for tool in ('perf', 'powerstat', 'turbostat'):
        import shutil
        out['interfaces'][tool] = shutil.which(tool) or 'absent'
    ac = Path('/sys/class/power_supply/ACAD/online')
    pw = Path('/sys/class/power_supply/BAT1/power_now')
    if ac.exists():
        on_ac = ac.read_text().strip() == '1'
        draw = pw.read_text().strip() if pw.exists() else 'absent'
        out['interfaces']['battery'] = (f'on_ac={on_ac}, power_now={draw} '
                                        f'({"no discharge to measure" if on_ac else "on battery"})')
    out['reason'] = ('No readable energy counter on this host, so joules per inference '
                     'are not reported. CPU-seconds per inference is reported instead; '
                     'multiplying it by a target platform power figure is the caller\'s '
                     'decision, not an inference this profile can make.')
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--trials', type=int, default=3000)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--soak-minutes', type=float, default=10.0)
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()

    stage = args.out or ('stage6_profile_' +
                         datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out = ROOT / 'results' / stage
    out.mkdir(parents=True, exist_ok=False)
    rep = {'stage': stage, 'blockers': [], 'checks': {}}
    print(f'Stage 6: {stage}\n')

    # -- frozen identity ---------------------------------------------------
    actual = sha256_file(G2 / 'best.pt')
    frozen = actual == G2_SHA
    rep['checks']['checkpoint_frozen'] = dict(expected=G2_SHA, actual=actual, pass_=frozen)
    print(f"[0] G2 sha256 {actual[:16]}...  {'MATCH' if frozen else 'MISMATCH'}")
    if not frozen:
        rep['blockers'].append('G2 hash differs from the Stage-4 frozen value')

    # newest Stage-4 export
    exports = sorted((ROOT / 'results').glob('stage4_export_*/G2_gyro_p50_fp32.onnx'))
    if not exports:
        rep['blockers'].append('no Stage-4 ONNX export found; run scripts/stage4_validate.py')
        dump(out / 'stage6_results.json', rep)
        print('STAGE 6 FAIL'); return 1
    onnx_path = exports[-1]
    manifest = json.loads((onnx_path.parent / 'frozen_manifest.json').read_text())

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    base_rss = rss_mb()
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    load_ms = (time.perf_counter() - t0) * 1e3
    loaded_rss = rss_mb()

    C, W = 15, 30
    centre = np.array(manifest['normaliser']['center'], np.float64)
    scale = np.array(manifest['normaliser']['scale'], np.float64)
    size_mb = onnx_path.stat().st_size / 1e6
    rep['artifact'] = dict(path=str(onnx_path), sha256=sha256_file(onnx_path),
                           size_bytes=onnx_path.stat().st_size, size_mb=size_mb,
                           session_load_ms=load_ms,
                           rss_before_mb=base_rss, rss_after_load_mb=loaded_rss,
                           runtime_overhead_mb=loaded_rss - base_rss,
                           threads=args.threads)
    print(f'[1] ONNX {size_mb:.3f} MB  session load {load_ms:.1f} ms  '
          f'runtime +{loaded_rss - base_rss:.1f} MB RSS  threads={args.threads}')

    rep['environment'] = dict(
        python=sys.version.split()[0], platform=platform.platform(),
        processor=platform.processor(), onnxruntime=ort.__version__,
        numpy=np.__version__, cpu_count=__import__('os').cpu_count(),
        governor=_read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
        note='desktop/laptop CPU; not a phone. No result here transfers to a handset.')

    # -- synthetic but realistic IMU stream --------------------------------
    rng = np.random.default_rng(0)
    N = max(args.trials + args.warmup + W, 20000)
    acc = rng.normal(0, 0.8, (N, 3)); acc[:, 2] += 9.81
    gyr = rng.normal(0, 0.08, (N, 3))

    # -- 2. component timings ----------------------------------------------
    print('[2] component timings (batch-1)')
    pre = StreamingPreprocessor(centre, scale, FeatureSpec())
    for i in range(args.warmup):
        pre.update(acc[i], gyr[i])
    t_pre = []
    for i in range(args.warmup, args.warmup + args.trials):
        t = time.perf_counter(); pre.update(acc[i], gyr[i]); t_pre.append((time.perf_counter() - t) * 1e3)
    t_win = []
    for _ in range(args.trials):
        t = time.perf_counter(); x = pre.window(); t_win.append((time.perf_counter() - t) * 1e3)
    x1 = pre.window()
    for _ in range(args.warmup):
        sess.run(None, {'imu_window': x1})
    t_inf = []
    for _ in range(args.trials):
        t = time.perf_counter(); sess.run(None, {'imu_window': x1}); t_inf.append((time.perf_counter() - t) * 1e3)
    # end-to-end: one new sample -> window -> inference
    t_e2e = []
    j = args.warmup + args.trials
    for k in range(args.trials):
        i = (j + k) % (N - 1)
        t = time.perf_counter()
        pre.update(acc[i], gyr[i]); xw = pre.window(); sess.run(None, {'imu_window': xw})
        t_e2e.append((time.perf_counter() - t) * 1e3)

    comp = dict(preprocess_per_sample=summarise(t_pre),
                window_assembly=summarise(t_win),
                onnx_graph=summarise(t_inf),
                end_to_end_per_window=summarise(t_e2e))
    rep['components'] = comp
    for k, v in comp.items():
        print(f"    {k:<26s} median {v['median_ms']:8.4f}  mean {v['mean_ms']:8.4f} "
              f"± {v['sd_ms']:.4f}  p95 {v['p95_ms']:8.4f}  p99 {v['p99_ms']:8.4f}")

    share = comp['onnx_graph']['median_ms'] / comp['end_to_end_per_window']['median_ms']
    rep['inference_share_of_end_to_end'] = float(share)
    print(f'    graph is {100*share:.1f}% of end-to-end per-window cost')

    # -- data-loading overhead (separate from compute) ---------------------
    ds = ROOT / 'datasets/iovnbd_v1/X.npy'
    t_load = []
    for _ in range(20):
        t = time.perf_counter()
        arr = np.load(ds, mmap_mode='r')
        _ = np.asarray(arr[:3000])
        t_load.append((time.perf_counter() - t) * 1e3)
        del arr
    rep['data_loading'] = dict(**summarise(t_load),
                               note='mmap open + 3000-row read from the prepared dataset; '
                                    'offline evaluation only, absent from a streaming deployment')
    print(f"    data loading (offline only)  median {np.median(t_load):.3f} ms")

    # -- 3. duty cycle at deployment rates ---------------------------------
    print('[3] duty cycle by inference rate (preprocessing always runs at 10 Hz)')
    pre_ms = comp['preprocess_per_sample']['median_ms']
    win_ms = comp['window_assembly']['median_ms']
    inf_ms = comp['onnx_graph']['median_ms']
    rates = []
    for f in RATES_HZ:
        ms_per_s = IMU_HZ * pre_ms + f * (win_ms + inf_ms)
        p99_per_s = IMU_HZ * comp['preprocess_per_sample']['p99_ms'] + \
            f * (comp['window_assembly']['p99_ms'] + comp['onnx_graph']['p99_ms'])
        rates.append(dict(rate_hz=f, cpu_ms_per_second=ms_per_s,
                          duty_cycle_pct=100 * ms_per_s / 1000.0,
                          duty_cycle_p99_pct=100 * p99_per_s / 1000.0,
                          budget_ms_per_inference=1000.0 / f,
                          headroom_x=(1000.0 / f) / (win_ms + inf_ms),
                          cpu_seconds_per_inference=(win_ms + inf_ms) / 1e3,
                          cpu_seconds_per_hour=ms_per_s * 3600 / 1e3))
        print(f"    {f:2d} Hz  CPU {ms_per_s:7.3f} ms/s  duty {100*ms_per_s/1000:6.3f}%  "
              f"(p99 {100*p99_per_s/1000:6.3f}%)  headroom {(1000.0/f)/(win_ms+inf_ms):8.0f}x")
    rep['rates'] = rates

    # -- 4. energy ----------------------------------------------------------
    rep['energy'] = energy_probe()
    cpu_before = cpu_times()
    t = time.perf_counter()
    for k in range(2000):
        i = k % (N - 1)
        pre.update(acc[i], gyr[i]); sess.run(None, {'imu_window': pre.window()})
    wall = time.perf_counter() - t
    cpu_used = cpu_times() - cpu_before
    rep['energy']['cpu_seconds_per_inference'] = cpu_used / 2000
    rep['energy']['cpu_utilisation_during_burst'] = cpu_used / wall
    rep['energy']['continuous_10hz_cpu_seconds_per_hour'] = \
        rates[-1]['cpu_seconds_per_hour']
    print(f"[4] energy: joules {'measurable' if rep['energy']['joules_measurable'] else 'NOT measurable on this host'}")
    print(f"    CPU-seconds per inference {cpu_used/2000:.3e}  "
          f"({rates[-1]['cpu_seconds_per_hour']:.2f} CPU-s per hour at 10 Hz)")

    # -- 7. soak test -------------------------------------------------------
    print(f'[5] soak: {args.soak_minutes:.0f} min of continuous 10 Hz streaming (compressed)')
    soak = soak_test(pre, sess, acc, gyr, N, args.soak_minutes)
    soak_samples = np.asarray(soak.pop('_samples'))   # raw array goes to the npz, not the JSON
    rep['soak'] = soak
    print(f"    windows {soak['n_windows']:,}  latency drift "
          f"{soak['latency_drift_pct']:+.2f}%  RSS {soak['rss_start_mb']:.1f} -> "
          f"{soak['rss_end_mb']:.1f} MB (+{soak['rss_growth_mb']:.2f})")

    # -- 8. comparison ------------------------------------------------------
    rep['reference_comparison'] = dict(
        **{k: v for k, v in REFERENCE.items() if k != 'note'},
        reference_note=REFERENCE['note'], size_mb_measured=size_mb,
        median_ms_measured=comp['onnx_graph']['median_ms'],
        size_delta_mb=size_mb - REFERENCE['size_mb_reported'],
        median_delta_ms=comp['onnx_graph']['median_ms'] - REFERENCE['median_ms_reported'],
        note='0.336 MB is the A7_full multi-head export from the architecture stage; '
             'the frozen G2 graph carries only the speed and uncertainty heads and is '
             'smaller. Latency is directly comparable.')

    # -- verdict ------------------------------------------------------------
    checks = {
        'checkpoint_frozen': frozen,
        'components_profiled': all(k in comp for k in
                                   ('preprocess_per_sample', 'window_assembly',
                                    'onnx_graph', 'end_to_end_per_window')),
        'all_rates_covered': [r['rate_hz'] for r in rates] == RATES_HZ,
        'sufficient_trials': comp['onnx_graph']['n'] >= 1000,
        'no_latency_drift': abs(soak['latency_drift_pct']) < 10.0,
        'no_memory_growth': soak['rss_growth_mb'] < 5.0,
        'highest_rate_feasible': rates[-1]['duty_cycle_p99_pct'] < 50.0,
    }
    rep['verdict_checks'] = checks
    rep['pass'] = all(checks.values()) and not rep['blockers']
    dump(out / 'stage6_results.json', rep)
    np.savez_compressed(out / 'raw_timings.npz', preprocess_ms=np.array(t_pre),
                        window_ms=np.array(t_win), graph_ms=np.array(t_inf),
                        end_to_end_ms=np.array(t_e2e),
                        soak_latency_ms=soak_samples)
    write_report(out, rep)
    print('\n' + '=' * 62)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print('=' * 62)
    print(f"\n{'STAGE 6 PASS' if rep['pass'] else 'STAGE 6 FAIL'} -> {out}")
    return 0 if rep['pass'] else 1


def soak_test(pre, sess, acc, gyr, N, minutes):
    """Continuous streaming; watch for latency creep and RSS growth."""
    target = int(minutes * 60 * IMU_HZ)
    gc.collect()
    rss0 = rss_mb()
    lat, marks = [], []
    t_start = time.perf_counter()
    for k in range(target):
        i = k % (N - 1)
        t = time.perf_counter()
        pre.update(acc[i], gyr[i])
        w = pre.window()
        if w is not None:
            sess.run(None, {'imu_window': w})
        lat.append((time.perf_counter() - t) * 1e3)
        if k % max(1, target // 10) == 0:
            marks.append(dict(step=k, rss_mb=rss_mb(),
                              median_ms=float(np.median(lat[-500:] or lat))))
    lat = np.array(lat)
    q = len(lat) // 4
    first, last = float(np.median(lat[:q])), float(np.median(lat[-q:]))
    return dict(n_windows=len(lat), wall_seconds=time.perf_counter() - t_start,
                simulated_seconds=target / IMU_HZ,
                mode='compressed: windows are processed back-to-back rather than paced '
                     'at 10 Hz, so this stresses allocator and latency drift harder than '
                     'real time but does NOT reproduce thermal behaviour over the same '
                     'elapsed wall-clock duration',
                rss_start_mb=rss0, rss_end_mb=rss_mb(), rss_growth_mb=rss_mb() - rss0,
                median_first_quarter_ms=first, median_last_quarter_ms=last,
                latency_drift_pct=100 * (last / first - 1) if first else 0.0,
                checkpoints=marks, **{'_samples': lat})


def _read(p):
    try:
        return Path(p).read_text().strip()
    except Exception:
        return 'unknown'


def write_report(out, rep):
    c, r = rep['components'], rep['rates']
    L = ['# Stage 6 — offline computational profile of frozen G2', '',
         f"ONNX FP32 **{rep['artifact']['size_mb']:.3f} MB**, "
         f"{rep['artifact']['threads']} thread, batch 1. "
         f"Host: {rep['environment']['processor'] or 'x86_64'}, governor "
         f"`{rep['environment']['governor']}`. **Desktop CPU — no result here "
         f"transfers to a handset.**", '',
         '## Component latency (ms)', '',
         '| Stage | n | mean | SD | median | p95 | p99 |', '|---|---:|---:|---:|---:|---:|---:|']
    for k, v in c.items():
        L.append(f"| {k.replace('_',' ')} | {v['n']} | {v['mean_ms']:.4f} | {v['sd_ms']:.4f} | "
                 f"{v['median_ms']:.4f} | {v['p95_ms']:.4f} | {v['p99_ms']:.4f} |")
    L += ['', f"The graph is **{100*rep['inference_share_of_end_to_end']:.1f}%** of the "
          'end-to-end per-window cost; the remainder is feature construction and window '
          'assembly, which a deployment must also pay.', '',
          '## Duty cycle by inference rate', '',
          'Per-sample feature construction maintains exponentially weighted state and a '
          'ring buffer, so it runs at the full 10 Hz IMU rate at every inference rate. '
          'Only window assembly and the graph are decimated.', '',
          '| Rate | CPU ms per second | duty cycle | duty cycle p99 | headroom |',
          '|---|---:|---:|---:|---:|']
    for x in r:
        L.append(f"| {x['rate_hz']} Hz | {x['cpu_ms_per_second']:.3f} | "
                 f"{x['duty_cycle_pct']:.3f}% | {x['duty_cycle_p99_pct']:.3f}% | "
                 f"{x['headroom_x']:,.0f}x |")
    s = rep['soak']
    L += ['', '## Long-run stability', '',
          f"{s['n_windows']:,} windows ({s['simulated_seconds']/60:.0f} simulated minutes). "
          f"Median latency {s['median_first_quarter_ms']:.4f} ms in the first quarter versus "
          f"{s['median_last_quarter_ms']:.4f} ms in the last — **{s['latency_drift_pct']:+.2f}%**. "
          f"RSS {s['rss_start_mb']:.1f} -> {s['rss_end_mb']:.1f} MB "
          f"(**+{s['rss_growth_mb']:.2f} MB**).", '',
          '## Energy', '', rep['energy']['reason'], '',
          '| Interface | State |', '|---|---|']
    for k, v in rep['energy']['interfaces'].items():
        L.append(f'| {k} | {v} |')
    L += ['', f"CPU-seconds per inference: **{rep['energy']['cpu_seconds_per_inference']:.3e}**. "
          f"Continuous 10 Hz operation costs "
          f"**{rep['energy']['continuous_10hz_cpu_seconds_per_hour']:.2f} CPU-seconds per hour**.", '']
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
