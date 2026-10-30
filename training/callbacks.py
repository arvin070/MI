"""Training callbacks: early stopping, checkpointing, metric logging.

Kept deliberately small and dependency-free so an experiment can be reproduced
from the JSON these classes write, without a tracking server.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

__all__ = ["EarlyStopping", "Checkpointer", "MetricLogger", "selection_score"]


def selection_score(metrics: dict, w_cal: float = 0.25) -> float:
    """Model-selection criterion: validation speed RMSE, penalised by miscalibration.

    Selecting purely on RMSE rewards a model that is accurate but reports
    meaningless uncertainty, which is useless to a navigation filter.  The
    penalty is built from the standardised residual ``z = (y - mu) / sigma``: a
    well-calibrated model has ``E[z^2] = 1``, so ``|log E[z^2]|`` is zero when
    calibrated and grows symmetrically for over- and under-confidence.  Lower is
    better.
    """
    rmse = float(metrics.get("speed_rmse", np.inf))
    z2 = metrics.get("z2_mean")
    if z2 is None or not np.isfinite(z2) or z2 <= 0:
        return rmse
    return rmse * (1.0 + w_cal * abs(float(np.log(z2))))


@dataclass
class EarlyStopping:
    """Stop when the monitored score has not improved for ``patience`` epochs."""

    patience: int = 10
    min_delta: float = 1e-4
    best: float = float("inf")
    best_epoch: int = -1
    n_bad: int = 0

    def step(self, score: float, epoch: int) -> bool:
        """Return True when training should stop."""
        if score < self.best - self.min_delta:
            self.best, self.best_epoch, self.n_bad = score, epoch, 0
            return False
        self.n_bad += 1
        return self.n_bad >= self.patience

    @property
    def improved(self) -> bool:
        return self.n_bad == 0


class Checkpointer:
    """Writes ``best.pt`` and ``last.pt`` plus the config needed to rebuild."""

    def __init__(self, out_dir: str | Path, config: dict | None = None):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}
        self.best = float("inf")
        if self.config:
            with open(self.dir / "config.json", "w") as f:
                json.dump(self.config, f, indent=2, default=str)

    def save(self, model: torch.nn.Module, epoch: int, score: float,
             metrics: dict, extra: dict | None = None) -> bool:
        payload = {"model": model.state_dict(), "epoch": epoch, "score": score,
                   "metrics": metrics, "config": self.config, **(extra or {})}
        torch.save(payload, self.dir / "last.pt")
        if score < self.best:
            self.best = score
            torch.save(payload, self.dir / "best.pt")
            return True
        return False


class MetricLogger:
    """Appends per-epoch metrics to a JSONL file and prints a compact line."""

    def __init__(self, out_dir: str | Path, quiet: bool = False):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "metrics.jsonl"
        self.path.write_text("")
        self.rows: list[dict] = []
        self.quiet = quiet
        self.t0 = time.time()

    def log(self, epoch: int, train: dict, val: dict, lr: float, score: float) -> None:
        row = {"epoch": epoch, "lr": lr, "score": score,
               "elapsed_s": round(time.time() - self.t0, 1),
               **{f"train/{k}": v for k, v in train.items()},
               **{f"val/{k}": v for k, v in val.items()}}
        self.rows.append(row)
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        if not self.quiet:
            print(f"  ep{epoch:3d} lr {lr:.2e} | train loss {train.get('loss', 0):.4f} "
                  f"rmse {train.get('speed_rmse', 0):.3f} | "
                  f"val rmse {val.get('speed_rmse', 0):.3f} "
                  f"mae {val.get('speed_mae', 0):.3f} "
                  f"z2 {val.get('z2_mean', float('nan')):.2f} "
                  f"| score {score:.4f} | {row['elapsed_s']:.0f}s", flush=True)
