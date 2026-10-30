"""Causal window construction.

A window ending at sample ``t`` contains ``X[t-W+1 .. t]`` inclusive, and every
target is read at ``t``.  No sample after ``t`` enters the input, so the same
tensor can be produced online by a ring buffer.

Windows are stored as *indices* into one concatenated per-sample feature array
rather than as materialised tensors: at 10 Hz with a 3 s window and 14 channels,
materialising would cost ~30x more memory than slicing on demand and would rule
out cheap experiments with several window lengths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["WindowSpec", "make_window_index", "slice_windows"]


@dataclass
class WindowSpec:
    length: int = 30        # samples (3.0 s at 10 Hz)
    stride: int = 1         # samples between consecutive window ends
    dt: float = 0.1

    @property
    def seconds(self) -> float:
        return self.length * self.dt


def make_window_index(seg_starts: np.ndarray, seg_stops: np.ndarray,
                      spec: WindowSpec, valid: np.ndarray | None = None,
                      require_full_valid: bool = False) -> np.ndarray:
    """End indices of every causal window that fits entirely inside a segment.

    ``seg_starts``/``seg_stops`` are half-open bounds into the concatenated
    array.  A window ending at ``t`` is emitted only when ``t - W + 1`` is still
    inside the same segment, so no window ever spans a recording gap, a lag
    discontinuity or a segment boundary.

    ``valid`` masks samples whose *target* is untrustworthy (wheel slip, CAN
    dropout).  By default only the window's own end sample must be valid, since
    that is where the target is read; ``require_full_valid`` additionally
    demands a clean input history.
    """
    W, S = int(spec.length), max(1, int(spec.stride))
    ends: list[np.ndarray] = []
    for a, b in zip(np.asarray(seg_starts, int), np.asarray(seg_stops, int)):
        if b - a < W:
            continue
        e = np.arange(a + W - 1, b, S, dtype=np.int64)
        if valid is not None and len(e):
            if require_full_valid:
                cs = np.concatenate([[0], np.cumsum(valid[a:b].astype(np.int64))])
                loc = e - a
                full = (cs[loc + 1] - cs[loc + 1 - W]) == W
                e = e[full]
            else:
                e = e[valid[e]]
        if len(e):
            ends.append(e)
    return np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64)


def slice_windows(X: np.ndarray, ends: np.ndarray, W: int) -> np.ndarray:
    """Gather ``(len(ends), W, C)`` windows by fancy indexing."""
    ends = np.asarray(ends, np.int64)
    idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
    return X[idx]
