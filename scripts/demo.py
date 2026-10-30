#!/usr/bin/env python3
"""Stream a real trip through the accepted model, one sample at a time.

    python scripts/demo.py
    python scripts/demo.py --trip S1 --corrupt noise_high
    python scripts/demo.py --list

This is the closest thing this repository has to an application: there is no UI,
no navigation filter and no map integration -- all three were out of scope -- so
what it shows is the model doing its job. Windows are fed in causal order
exactly as a phone would produce them, and each step prints the speed estimate,
its 1-sigma band, and whether the truth fell inside that band.

`--corrupt` applies one of the evaluated stress conditions to the raw stream and
recomputes every derived channel from it, so the demo shows the property the
whole project is built around: when the input degrades, the reported uncertainty
should widen rather than the model quietly staying confident and wrong.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.corruption import CorruptionSpec  # noqa: E402
from data.splits import make_split  # noqa: E402
from evaluation.robustness_tests import STRESS_CONDITIONS, StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402

DEFAULT_RUN = 'checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50'


def bar(value, lo, hi, width=28, mark='#'):
    """A fixed-scale text bar, so successive rows line up and can be scanned."""
    if not np.isfinite(value):
        return ' ' * width
    frac = (value - lo) / max(hi - lo, 1e-9)
    n = int(np.clip(frac, 0, 1) * width)
    return mark * n + '·' * (width - n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=DEFAULT_RUN)
    ap.add_argument('--trip', default=None, help='trip id; default = first test trip')
    ap.add_argument('--corrupt', default='clean',
                    help='clean, or any stress condition (see --list)')
    ap.add_argument('--seconds', type=float, default=60.0, help='how much to stream')
    ap.add_argument('--every', type=int, default=10, help='print every Nth window')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--plot', default=None, help='write a PNG here')
    args = ap.parse_args()

    if args.list:
        print('stress conditions:')
        for k, (_, fam) in sorted(STRESS_CONDITIONS.items(), key=lambda kv: (kv[1][1], kv[0])):
            print(f'  {fam:<12s} {k}')
        return 0

    torch.set_num_threads(4)
    model, cfg, prep, norm, spec, _ = load_run(args.run)
    splits = make_split(prep.segments, cfg['protocol'],
                        seed=int(cfg.get('split_seed', cfg.get('seed', 1234))))
    segs = splits['test']
    by_trip = {}
    for i in segs:
        by_trip.setdefault(prep.segments[i]['trip_id'], []).append(i)
    trip = args.trip or sorted(by_trip)[0]
    if trip not in by_trip:
        print(f'trip {trip!r} not in the test split; available: {sorted(by_trip)}',
              file=sys.stderr)
        return 1

    corr = CorruptionSpec() if args.corrupt == 'clean' else STRESS_CONDITIONS[args.corrupt][0]
    view = StressView(prep, by_trip[trip], spec, cfg['channels'], norm, corr,
                      dt=float(prep.meta.get('dt', 0.1)))
    dt = float(prep.meta.get('dt', 0.1))
    n_show = min(len(view), int(args.seconds / (dt * spec.stride)))
    if n_show < 2:
        print('segment too short to stream', file=sys.stderr)
        return 1

    print(f'model    {Path(args.run).name}   ({sum(p.numel() for p in model.parameters()):,} params)')
    print(f'trip     {trip}   segments {len(by_trip[trip])}   window {spec.seconds:.1f} s causal')
    print(f'input    {args.corrupt}')
    print()
    print(f"{'t':>7} {'true':>7} {'pred':>7} {'sigma':>6} {'err':>7}  {'speed 0-110 km/h':<28} in 1σ")
    print('-' * 78)

    truth, pred, sig = [], [], []
    with torch.no_grad():
        for i in range(n_show):
            item = view[i]
            out = model(item['x'].unsqueeze(0))
            mu = float(out.speed_mps[0])
            sg = float(out.speed_sigma[0]) if out.speed_sigma is not None else float('nan')
            v = float(item['v'])
            truth.append(v); pred.append(mu); sig.append(sg)
            if i % args.every == 0:
                inside = abs(v - mu) <= sg
                print(f'{i*dt*spec.stride:7.1f} {v*3.6:7.1f} {mu*3.6:7.1f} {sg*3.6:6.1f} '
                      f'{(mu-v)*3.6:+7.1f}  {bar(mu*3.6, 0, 110):<28} '
                      f"{'yes' if inside else 'NO '}")

    truth, pred, sig = np.array(truth), np.array(pred), np.array(sig)
    err = pred - truth
    cover = float(np.mean(np.abs(err) <= sig)) if np.isfinite(sig).all() else float('nan')
    print('-' * 78)
    print(f'{len(truth)} windows | RMSE {np.sqrt((err**2).mean()):.3f} m/s '
          f'({np.sqrt((err**2).mean())*3.6:.1f} km/h) | MAE {np.abs(err).mean():.3f} '
          f'| mean sigma {sig.mean():.3f}')
    print(f'1σ coverage {100*cover:.1f}% (68% is calibrated) | '
          f'E[z²] {np.mean((err/np.maximum(sig,1e-9))**2):.2f} (1.0 is calibrated)')

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        t = np.arange(len(truth)) * dt * spec.stride
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.fill_between(t, (pred - sig) * 3.6, (pred + sig) * 3.6, alpha=.25,
                        color='tab:orange', label='±1σ')
        ax.plot(t, truth * 3.6, color='black', lw=1.4, label='true (CAN)')
        ax.plot(t, pred * 3.6, color='tab:orange', lw=1.2, label='predicted')
        ax.set(xlabel='time (s)', ylabel='speed (km/h)',
               title=f'{trip} — {args.corrupt} — RMSE {np.sqrt((err**2).mean()):.2f} m/s')
        ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout(); fig.savefig(args.plot, dpi=120)
        print(f'plot -> {args.plot}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
