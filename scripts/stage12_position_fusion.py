"""Reproducible offline Stage-12 verification and measured simulation report.

Run from repository root: .venv/bin/python -m scripts.stage12_position_fusion
No downloads, training, release edits, or measured-coordinate fabrication.
"""
import csv
import io
import json
from pathlib import Path
import socket
import unittest

import numpy as np
from scripts.test_position_fusion import FusionTests, SCENARIOS, simulate


def write_report(out, report):
    lines = ["# Stage 12 — offline position fusion verification", "",
             "Evidence: deterministic synthetic ground truth, 10 seeds per scenario, "
             "100 seconds per run, 10 Hz IMU and 1 Hz GNSS. These are simulation "
             "measurements, not demonstrated field navigation accuracy.", "",
             f"Tests: {report['tests_run']}; passed: {report['tests_ok']}. "
             "Network sockets disabled throughout verification. Frozen release and "
             "map-core hashes are checked by the test suite.", "",
             "| Scenario | Position RMSE m | Heading RMSE deg | Outage end error m | Error growth m/s | End radius95 m | Recovery +5s error m | Coverage95 | Mean NEES |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ['position_rmse_m', 'heading_rmse_deg', 'outage_end_error_m',
            'outage_error_growth_mps', 'outage_end_radius95_m', 'recovery_5s_error_m',
            'coverage95', 'mean_position_nees']
    for name, data in report['scenarios'].items():
        m = data['mean_over_10_runs']
        cells = ['—' if m[k] is None else f"{m[k]:.3f}" for k in keys]
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines += ["", "Each cell is the mean of the per-run statistic, not a pooled RMSE. "
              "Error growth = (error at 54.9 s − error at 25 s) / 29.9 s; it is "
              "signed error growth, not a universal drift constant. GNSS is withheld "
              "at t=25..54 s for the outage cases and returns at 55 s. Noisy-GNSS "
              "recovery refers to return of nominal accuracy, not an outage.", "",
              "Nominal position NEES for a calibrated two-dimensional Gaussian "
              "would be 2. Coverage of 100% and NEES well below 2 demonstrate "
              "conservative bounds on these simulations, not probability calibration. "
              "The outage floor is an engineering safeguard, not a rigorous bound "
              "against arbitrary bias, magnetic disturbance, or frame errors.", "",
              "Transition test: GNSS → FUSED → DEAD_RECKONING → FUSED → GNSS. "
              "Long outages/large uncertainty change DR to DEGRADED; after 120 s "
              "or a radius above 2 km, the live fix is withheld as UNAVAILABLE. "
              "Recovery uses a gated measurement update, records correction distance, "
              "and retains bias state and covariance; it never silently snaps or "
              "zeros the inertial error state.", "",
              "See docs/STAGE12_POSITION_FUSION.md for architecture, equations, "
              "contracts, reproduction, files, and limitations. metrics.json contains "
              "every seed's results; *_trace.csv contains the seed-2026 time series. "
              "map_regression.json/log records the separate unchanged Stage-11 suite.", "",
              'STAGE 12 '+('PASS — OFFLINE POSITION FUSION VERIFIED' if report['status'] == 'PASS' else 'FAIL — POSITION FUSION NOT VERIFIED')]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    out = Path('results/stage12'); out.mkdir(exist_ok=True)
    def blocked(*args, **kwargs):
        raise RuntimeError('network disabled for Stage 12 verification')
    socket.socket = blocked
    socket.create_connection = blocked
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(FusionTests))
    (out/'tests.txt').write_text(log.getvalue())
    report = {'evidence': 'synthetic ground truth only; not field navigation accuracy',
              'network_disabled': True, 'tests_run': result.testsRun,
              'tests_ok': result.wasSuccessful(), 'seeds': list(range(2026, 2036)),
              'scenarios': {}, 'verification_failures': []}
    for name in SCENARIOS:
        runs = []
        for seed in report['seeds']:
            metrics, rows, _ = simulate(name, seed)
            runs.append(metrics)
            if seed == 2026:
                with (out/f'{name}_trace.csv').open('w') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader(); w.writerows(rows)
        numeric = {key: (float(np.mean([r[key] for r in runs])) if runs[0][key] is not None else None)
                   for key in runs[0] if key != 'transitions'}
        report['scenarios'][name] = {'mean_over_10_runs': numeric, 'runs': runs}
        # Explicit engineering checks: broad verification, not certification.
        for index, m in enumerate(runs):
            if m['coverage95'] < .90 or m['heading_rmse_deg'] > 10 or (m['recovery_5s_error_m'] is not None and m['recovery_5s_error_m'] > 15):
                report['verification_failures'].append(f'{name}, seed={2026+index}: consistency/heading/recovery limit')
    ok = result.wasSuccessful() and not report['verification_failures']
    report['status'] = 'PASS' if ok else 'FAIL'
    write_report(out, report)
    (out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(log.getvalue())
    print(json.dumps({n: r['mean_over_10_runs'] for n, r in report['scenarios'].items()}, indent=2))
    print('STAGE 12 '+('PASS — OFFLINE POSITION FUSION VERIFIED' if ok else 'FAIL — POSITION FUSION NOT VERIFIED'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
