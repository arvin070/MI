"""Noise policy invariants and existing causality/split checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from data.corruption import Corruptor, CorruptionSpec, apply_corruption
from scripts.run_sensor_noise_experiments import VARIANTS
from scripts import run_checks as checks

# Explicit legacy defaults must consume exactly the same random sequence.
a = Corruptor(rng=np.random.default_rng(1234))
b = Corruptor(acc_noise_min=.02, acc_noise_max=.30,
              gyr_noise_min=.002, gyr_noise_max=.030,
              rng=np.random.default_rng(1234))
assert all(a.sample() == b.sample() for _ in range(1000))
for tag, policy in VARIANTS.items():
    if not policy:
        continue
    c = Corruptor(**policy, p_clean=0, p_device=0, rng=np.random.default_rng(4))
    samples = [c.sample() for _ in range(1000)]
    noisy = [s for s in samples if s.acc_noise > 0]
    assert 650 < len(noisy) < 750
    assert all(policy['acc_noise_min'] <= s.acc_noise <= policy['acc_noise_max']
               and policy['gyr_noise_min'] <= s.gyr_noise <= policy['gyr_noise_max'] for s in noisy)
# Both triads: empirical SD, zero mean, independent axes, and no sampling mutation.
n = 100000
zero = np.zeros((n, 3))
dt = np.full(n, .1)
spec = CorruptionSpec(acc_noise=.2, gyr_noise=.02, seed=7)
a, g, d, _ = apply_corruption(zero, zero, dt, spec)
assert np.allclose(a.std(0), .2, rtol=.015)
assert np.allclose(g.std(0), .02, rtol=.015)
assert np.max(np.abs(a.mean(0))) < .003
assert np.max(np.abs(g.mean(0))) < .0003
assert np.array_equal(d, dt)
a2, g2, _, _ = apply_corruption(zero, zero, dt, spec)
assert np.array_equal(a, a2) and np.array_equal(g, g2)
assert np.max(np.abs(np.corrcoef(np.column_stack((a, g)).T) - np.eye(6))) < .015
assert np.count_nonzero(zero) == 0
print('PASS: legacy defaults, range control, both-triad statistics, reproducibility, input preservation')
for fn in (checks.check_model_causality, checks.check_alignment_causality,
           checks.check_windowing, checks.check_splits, checks.check_normaliser,
           checks.check_corruption):
    fn()
assert not checks.FAILURES, checks.FAILURES
