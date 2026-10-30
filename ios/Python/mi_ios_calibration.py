"""iOS-only pandas-free rolling statistics for the existing bias estimator.

Centered windows, pandas' even-window labeling, min_periods=W//2 and sample
standard deviation (ddof=1) are retained. NumPy reduction order can differ from
pandas' rolling implementation; numerical equivalence has not been tested.
The original estimator, thresholds, calibration horizon and bias application
remain unchanged. This module is used only in the staged iOS source tree.
"""
import numpy as np


def detect_stationary(acc, gyr, cfg=None):
    from data.preprocessing import PreprocConfig
    cfg = cfg or PreprocConfig()
    width = max(3, int(round(cfg.stat_win_s / cfg.dt)))
    an = np.linalg.norm(np.nan_to_num(acc), axis=1)
    gn = np.linalg.norm(np.nan_to_num(gyr), axis=1)
    result = np.zeros(len(an), dtype=bool)
    for i in range(len(an)):
        lo, hi = max(0, i-width//2), min(len(an), i-width//2+width)
        window_count = hi - lo
        if window_count >= width//2:
            # pandas rolling.std uses ddof=1, so a one-item window is NaN
            # (and the source path converts that to a failing sentinel). The
            # rolling mean still uses min_periods=W//2 independently.
            acc_std = np.std(an[lo:hi], ddof=1) if window_count > 1 else np.nan
            gyr_mean = np.mean(gn[lo:hi])
            result[i] = (np.nan_to_num(acc_std, nan=1e9) < cfg.stat_acc_std and
                         np.nan_to_num(gyr_mean, nan=1e9) < cfg.stat_gyr_mag)
    return result
