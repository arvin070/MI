"""B0 - MLP over hand-computed statistics of the window.

The weakest sensible baseline: collapse the window to per-channel summary
statistics and regress from those.  It has no notion of temporal order, so the
gap between it and the sequence models measures how much of the task actually
needs dynamics rather than energy levels.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .heads import HeadConfig, ModelOutput, MultiHead

__all__ = ["MLPBaseline"]


class MLPBaseline(nn.Module):
    name = "B0_mlp_stats"

    def __init__(self, n_channels: int, window: int, head_cfg: HeadConfig,
                 hidden: int = 128, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_channels = n_channels
        self.window = window
        self.n_stats = 6                       # mean, std, min, max, last, slope
        d = n_channels * self.n_stats
        layers: list[nn.Module] = []
        for i in range(depth):
            layers += [nn.Linear(d if i == 0 else hidden, hidden), nn.GELU(),
                       nn.Dropout(dropout)]
        self.body = nn.Sequential(*layers)
        self.embed_dim = hidden
        self.heads = MultiHead(hidden, head_cfg)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, W)
        W = x.shape[-1]
        t = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)
        tc = t - t.mean()
        mean = x.mean(-1)
        std = x.std(-1)
        slope = (x * tc).sum(-1) / (tc * tc).sum().clamp_min(1e-8)
        return torch.cat([mean, std, x.amin(-1), x.amax(-1), x[..., -1], slope], dim=-1)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        return self.heads(self.body(self.features(x)))
