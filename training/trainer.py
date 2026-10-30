"""Training loop for every architecture in this project.

Fixed choices, and why:

* **AdamW** with cosine decay after a linear warm-up.  The warm-up matters here
  because the speed head starts behind a softplus and the uncertainty head
  behind a tanh-bounded log-variance; a large first step pushes both into flat
  regions they recover from slowly.
* **Gradient clipping** by global norm, always on.  The GRU baselines diverge
  without it once the NLL term switches on.
* **Deterministic seeding** of Python, NumPy and Torch, with per-worker seeds
  derived from the run seed so augmentation is reproducible.
* **Selection** on validation speed RMSE penalised by calibration error, not on
  training loss and not on the test set.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from .callbacks import Checkpointer, EarlyStopping, MetricLogger, selection_score
from .losses import MultiTaskLoss

__all__ = ["TrainConfig", "Trainer", "set_seed", "evaluate_epoch"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(False)   # cuDNN RNN has no deterministic path
    torch.backends.cudnn.benchmark = True


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 3e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.02
    grad_clip: float = 1.0
    patience: int = 8
    num_workers: int = 4
    amp: bool = False
    seed: int = 1234
    max_steps_per_epoch: int = 0        # 0 = full pass
    eval_max_batches: int = 0           # 0 = full validation set
    device: str = "cpu"
    log_every: int = 0
    cal_weight: float = 0.25


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 31)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


@torch.no_grad()
def evaluate_epoch(model, loader, loss_fn: MultiTaskLoss, device: str,
                   max_batches: int = 0) -> dict:
    """Validation pass returning averaged losses plus calibration statistics."""
    model.eval()
    agg: dict[str, float] = {}
    n = 0
    z2_sum, z_n = 0.0, 0
    nll_sum = 0.0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(batch["x"])
        _, logs = loss_fn(out, batch, training=False)
        bs = batch["x"].shape[0]
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + float(v) * bs
        n += bs
        if out.speed_sigma is not None:
            resid = (batch["v"].float() - out.speed_mps)
            sig = out.speed_sigma.clamp_min(1e-6)
            z = resid / sig
            z2_sum += float((z ** 2).sum())
            nll_sum += float((0.5 * (z ** 2) + torch.log(sig)
                              + 0.5 * math.log(2 * math.pi)).sum())
            z_n += bs
    out_metrics = {k: v / max(n, 1) for k, v in agg.items()}
    if z_n:
        out_metrics["z2_mean"] = z2_sum / z_n
        out_metrics["nll"] = nll_sum / z_n
    return out_metrics


class Trainer:
    """Standard supervised loop with the callbacks wired in."""

    def __init__(self, model, loss_fn: MultiTaskLoss, cfg: TrainConfig,
                 out_dir: str, run_config: dict | None = None, quiet: bool = False):
        self.model = model.to(cfg.device)
        self.loss_fn = loss_fn.to(cfg.device)
        self.cfg = cfg
        self.ckpt = Checkpointer(out_dir, run_config)
        self.logger = MetricLogger(out_dir, quiet=quiet)
        self.stopper = EarlyStopping(patience=cfg.patience)
        self.history: list[dict] = []

    def _make_loader(self, view, shuffle: bool) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(self.cfg.seed)
        return DataLoader(
            view, batch_size=self.cfg.batch_size, shuffle=shuffle,
            num_workers=self.cfg.num_workers, drop_last=shuffle,
            pin_memory=(self.cfg.device != "cpu"),
            persistent_workers=self.cfg.num_workers > 0,
            worker_init_fn=_worker_init, generator=g)

    def fit(self, train_view, val_view) -> dict:
        cfg = self.cfg
        set_seed(cfg.seed)
        train_loader = self._make_loader(train_view, True)
        val_loader = self._make_loader(val_view, False)

        steps_per_epoch = (cfg.max_steps_per_epoch or len(train_loader))
        total_steps = max(1, steps_per_epoch * cfg.epochs)
        warmup = max(1, int(cfg.warmup_frac * total_steps))

        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                weight_decay=cfg.weight_decay)

        def lr_at(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            p = (step - warmup) / max(1, total_steps - warmup)
            cos = 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
            return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * cos

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        scaler = torch.amp.GradScaler(enabled=cfg.amp and cfg.device.startswith("cuda"))

        gstep = 0
        for epoch in range(cfg.epochs):
            self.model.train()
            agg: dict[str, float] = {}
            n = 0
            for i, batch in enumerate(train_loader):
                if cfg.max_steps_per_epoch and i >= cfg.max_steps_per_epoch:
                    break
                batch = {k: v.to(cfg.device, non_blocking=True) for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                if cfg.amp:
                    dev = "cuda" if cfg.device.startswith("cuda") else "cpu"
                    dtype = torch.float16 if dev == "cuda" else torch.bfloat16
                    with torch.autocast(device_type=dev, dtype=dtype):
                        out = self.model(batch["x"])
                        loss, logs = self.loss_fn(out, batch, training=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    out = self.model(batch["x"])
                    loss, logs = self.loss_fn(out, batch, training=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                    opt.step()
                sched.step()
                gstep += 1
                bs = batch["x"].shape[0]
                for k, v in logs.items():
                    agg[k] = agg.get(k, 0.0) + float(v) * bs
                n += bs
                if cfg.log_every and gstep % cfg.log_every == 0:
                    print(f"    step {gstep} loss {logs['loss']:.4f} "
                          f"rmse {logs.get('speed_rmse', 0):.3f}", flush=True)

            train_metrics = {k: v / max(n, 1) for k, v in agg.items()}
            val_metrics = evaluate_epoch(self.model, val_loader, self.loss_fn,
                                         cfg.device, cfg.eval_max_batches)
            score = selection_score(val_metrics, cfg.cal_weight)
            lr_now = opt.param_groups[0]["lr"]
            self.logger.log(epoch, train_metrics, val_metrics, lr_now, score)
            self.history.append({"epoch": epoch, "train": train_metrics,
                                 "val": val_metrics, "score": score})
            self.ckpt.save(self.model, epoch, score, val_metrics)
            if self.stopper.step(score, epoch):
                print(f"  early stop at epoch {epoch} "
                      f"(best {self.stopper.best:.4f} @ {self.stopper.best_epoch})",
                      flush=True)
                break

        return {"best_score": self.stopper.best, "best_epoch": self.stopper.best_epoch,
                "history": self.history, "checkpoint_dir": str(self.ckpt.dir)}
