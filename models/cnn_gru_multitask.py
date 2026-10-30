"""B3 / proposed - shared causal CNN-GRU encoder with multi-task heads.

The convolutional stem compresses the 10 Hz stream into short-range motion
primitives (vibration bursts, jerk transients, angular-rate shapes); the GRU
carries the slow state those primitives modulate — how long the vehicle has been
rolling, how the mount has been behaving.  Every head reads the *same* embedding,
so the whole multi-task model costs barely more than the single-task one and the
ablation isolates each head's contribution rather than its parameter budget.

Optional temporal downsampling between stem and recurrence cuts the GRU's
sequential work, which dominates single-sample CPU latency.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import CausalConv1d, CausalResidualBlock, MaskedInstanceNorm
from .heads import HeadConfig, ModelOutput, MultiHead

__all__ = ["CNNGRUMultiTask"]


class CNNGRUMultiTask(nn.Module):
    name = "B3_cnn_gru"

    def __init__(self, n_channels: int, window: int, head_cfg: HeadConfig,
                 conv_width: int = 48, conv_depth: int = 2, kernel: int = 5,
                 gru_hidden: int = 64, gru_layers: int = 1, dropout: float = 0.1,
                 downsample: int = 1, instance_norm: bool = False,
                 dilations: tuple[int, ...] | None = None):
        super().__init__()
        self.instance_norm = MaskedInstanceNorm() if instance_norm else None
        self.stem = nn.Sequential(
            CausalConv1d(n_channels, conv_width, kernel),
            nn.GroupNorm(4, conv_width), nn.GELU())
        dil = dilations or tuple(2 ** i for i in range(conv_depth))
        self.blocks = nn.Sequential(*[
            CausalResidualBlock(conv_width, kernel, dilation=d, dropout=dropout)
            for d in dil])
        self.downsample = max(1, int(downsample))
        self.gru = nn.GRU(conv_width, gru_hidden, num_layers=gru_layers,
                          batch_first=True, bidirectional=False,
                          dropout=dropout if gru_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.embed_dim = gru_hidden
        self.heads = MultiHead(gru_hidden, head_cfg)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, W) -> (B, D) embedding of the window's final step."""
        if self.instance_norm is not None:
            x = self.instance_norm(x)
        h = self.blocks(self.stem(x))
        if self.downsample > 1:
            # keep the final step: it carries the target's time index
            h = h[..., (h.shape[-1] - 1) % self.downsample:: self.downsample]
        z, _ = self.gru(h.transpose(1, 2))
        return self.drop(z[:, -1])

    def forward(self, x: torch.Tensor) -> ModelOutput:
        return self.heads(self.encode(x))
