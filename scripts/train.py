#!/usr/bin/env python3
"""Train one configuration.

    python scripts/train.py --config configs/multitask.yaml
    python scripts/train.py --config configs/baseline.yaml --set arch=gru --tag B2

Every run writes ``checkpoints/<run>/`` containing ``best.pt``, ``last.pt``,
``config.json``, ``metrics.jsonl`` and ``normaliser.json`` — enough to rebuild
the model and reproduce its inputs without consulting this script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.corruption import Corruptor  # noqa: E402
from data.dataset import PreparedDataset, build_views  # noqa: E402
from data.windowing import WindowSpec  # noqa: E402
from models import build_model, count_params  # noqa: E402
from models.heads import HeadConfig  # noqa: E402
from training.losses import LossConfig, MultiTaskLoss  # noqa: E402
from training.trainer import TrainConfig, Trainer, set_seed  # noqa: E402


def deep_set(d: dict, dotted: str, value: str) -> None:
    cur = d
    parts = dotted.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    try:
        cur[parts[-1]] = yaml.safe_load(value)
    except Exception:
        cur[parts[-1]] = value


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(open(path))
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        deep_set(cfg, k.strip(), v.strip())
    return cfg


def build_everything(cfg: dict, quiet: bool = False):
    """Instantiate dataset views, model and loss from a config dictionary."""
    prep = PreparedDataset.load(cfg["dataset"])
    spec = WindowSpec(length=int(cfg["window"]["length"]),
                      stride=int(cfg["window"].get("stride", 1)),
                      dt=float(prep.meta.get("dt", 0.1)))
    groups = list(cfg["channels"])
    corr = None
    if cfg.get("augment", {}).get("enabled", False):
        acfg = {k: v for k, v in cfg["augment"].items() if k != "enabled"}
        corr = Corruptor(rng=np.random.default_rng(cfg.get("seed", 1234)), **acfg)
    # The split seed is deliberately separate from the training seed. They were
    # the same value until a multi-seed study needed to vary training without
    # moving the trip-level split underneath it -- a different split means a
    # different test set, and the comparison stops meaning anything. Configs
    # without `split_seed` fall back to `seed`, so every earlier run is
    # unaffected.
    split_seed = int(cfg.get("split_seed", cfg.get("seed", 1234)))
    views, norm, info = build_views(prep, spec, groups,
                                    protocol=cfg.get("protocol", "primary"),
                                    seed=split_seed, corruptor=corr,
                                    context=int(cfg.get("context", 120)))
    # evaluation views use a coarser stride: adjacent windows overlap by 29/30,
    # so a dense sweep costs 10x the time for a statistically identical answer
    eval_stride = int(cfg["window"].get("eval_stride", 1))
    if eval_stride > 1:
        from data.dataset import WindowView
        from data.splits import make_split
        split = make_split(prep.segments, cfg.get("protocol", "primary"),
                           seed=split_seed)
        espec = WindowSpec(length=spec.length, stride=eval_stride, dt=spec.dt)
        for k in ("val", "test"):
            views[k] = WindowView(prep, split[k], espec, groups, normaliser=norm,
                                  context=int(cfg.get("context", 120)))
        info["n_windows"] = {k: len(v) for k, v in views.items()}

    n_ch = len(views["train"].ch_names)
    head_cfg = HeadConfig(**cfg.get("heads", {}))
    model = build_model(cfg["arch"], n_ch, spec.length, head_cfg,
                        **cfg.get("model", {}))

    lcfg = LossConfig(**cfg.get("loss", {}))
    if lcfg.class_weights is None and head_cfg.motion:
        lcfg.class_weights = MultiTaskLoss.weights_from_counts(
            views["train"].class_counts(head_cfg.n_motion), lcfg.class_weight_cap)
    loss_fn = MultiTaskLoss(lcfg)
    return prep, views, norm, info, model, loss_fn, spec, head_cfg, lcfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides k=v")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tag = args.tag or cfg.get("tag") or Path(args.config).stem
    run_dir = Path(args.out or f"checkpoints/{tag}")
    set_seed(int(cfg.get("seed", 1234)))
    torch.set_num_threads(int(cfg.get("torch_threads", 12)))

    prep, views, norm, info, model, loss_fn, spec, head_cfg, lcfg = build_everything(cfg)
    n_params = count_params(model)
    if not args.quiet:
        print(f"[train] {tag}: arch={cfg['arch']} channels={len(views['train'].ch_names)} "
              f"window={spec.length} ({spec.seconds:.1f}s) params={n_params:,}")
        print(f"        protocol={cfg.get('protocol','primary')} windows={info['n_windows']}")
        print(f"        heads={head_cfg.active()} augment={cfg.get('augment',{}).get('enabled',False)}")

    tcfg = TrainConfig(**cfg.get("train", {}))
    # keep the *group* names under "channels" (that is what WindowView consumes)
    # and record the expanded channel list separately, so evaluate.py can rebuild
    # the identical input without guessing
    run_config = {**cfg, "tag": tag, "n_params": n_params,
                  "channel_names": views["train"].ch_names,
                  "n_channels": len(views["train"].ch_names), "split_info": info}
    trainer = Trainer(model, loss_fn, tcfg, str(run_dir), run_config, quiet=args.quiet)

    t0 = time.time()
    result = trainer.fit(views["train"], views["val"])
    result["train_seconds"] = time.time() - t0
    result["n_params"] = n_params
    # Record the RMSE-optimal epoch alongside the selected one.  Selection uses
    # RMSE *penalised by miscalibration*, so the two can disagree; reporting both
    # separates "this head costs accuracy" from "the criterion traded accuracy
    # for calibration".
    hist = result.get("history", [])
    if hist:
        k = min(range(len(hist)), key=lambda i: hist[i]["val"].get("speed_rmse", 1e9))
        result["best_val_rmse"] = float(hist[k]["val"]["speed_rmse"])
        result["best_val_rmse_epoch"] = int(hist[k]["epoch"])
        be = result["best_epoch"]
        result["selected_val_rmse"] = (float(hist[be]["val"]["speed_rmse"])
                                       if 0 <= be < len(hist) else float("nan"))
        result["n_epochs_run"] = len(hist)

    with open(run_dir / "normaliser.json", "w") as f:
        json.dump(norm.to_dict(), f)
    with open(run_dir / "result.json", "w") as f:
        json.dump({k: v for k, v in result.items() if k != "history"}, f,
                  indent=2, default=float)
    if not args.quiet:
        print(f"[train] {tag} done in {result['train_seconds']/60:.1f} min; "
              f"best score {result['best_score']:.4f} @ epoch {result['best_epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
