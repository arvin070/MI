"""B1 - causal 1-D CNN speed estimator."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import CausalConv1d, CausalResidualBlock
from .heads import HeadConfig, ModelOutput, MultiHead

__all__ = ["CNNSpeed"]


class CNNSpeed(nn.Module):
    """Stem convolution, a stack of causal residual blocks, then the last step.

    Only the final time step is read out, because that is the sample the targets
    belong to and the only one a streaming deployment would need.
    """

    name = "B1_cnn"

    def __init__(self, n_channels: int, window: int, head_cfg: HeadConfig,
                 width: int = 48, depth: int = 3, kernel: int = 5,
                 dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            CausalConv1d(n_channels, width, kernel), nn.GroupNorm(4, width), nn.GELU())
        self.blocks = nn.Sequential(*[
            CausalResidualBlock(width, kernel, dilation=1, dropout=dropout)
            for _ in range(depth)])
        self.embed_dim = width
        self.heads = MultiHead(width, head_cfg)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        h = self.blocks(self.stem(x))
        return self.heads(h[..., -1])
