"""B4 - dilated temporal convolutional network."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import CausalConv1d, CausalResidualBlock
from .heads import HeadConfig, ModelOutput, MultiHead

__all__ = ["TCN"]


class TCN(nn.Module):
    """Exponentially dilated causal residual stack.

    Receptive field is ``1 + 2*(k-1)*(2^L - 1)`` samples, so a 4-level stack with
    kernel 3 already covers 3 s at 10 Hz without any recurrence — the point of
    comparing it against the GRU.
    """

    name = "B4_tcn"

    def __init__(self, n_channels: int, window: int, head_cfg: HeadConfig,
                 width: int = 48, levels: int = 4, kernel: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            CausalConv1d(n_channels, width, 1), nn.GroupNorm(4, width), nn.GELU())
        self.blocks = nn.Sequential(*[
            CausalResidualBlock(width, kernel, dilation=2 ** i, dropout=dropout)
            for i in range(levels)])
        self.receptive_field = 1 + 2 * (kernel - 1) * (2 ** levels - 1)
        self.embed_dim = width
        self.heads = MultiHead(width, head_cfg)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        return self.heads(self.blocks(self.stem(x))[..., -1])
