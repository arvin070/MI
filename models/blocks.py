"""Causal temporal building blocks shared by the architectures.

Every block here is causal by construction: output ``t`` depends only on inputs
``<= t``.  Convolutions pad on the left and never on the right, so the same
weights give identical results whether the window is fed as a batch or streamed
sample by sample through a ring buffer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["CausalConv1d", "CausalResidualBlock", "MaskedInstanceNorm", "count_params"]


def count_params(m: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


class CausalConv1d(nn.Module):
    """1-D convolution with left-only padding.

    ``nn.Conv1d(padding=k//2)`` pads both sides, which lets output ``t`` see
    input ``t + k//2``.  Inside a fixed window that leaks the most recent
    samples backwards and, worse, makes the streaming implementation disagree
    with the batched one.  Padding ``(k-1)*dilation`` on the left and trimming
    the tail keeps the two identical.
    """

    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int = 1,
                 groups: int = 1, bias: bool = True):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation,
                              groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalResidualBlock(nn.Module):
    """Two causal convolutions with a gated residual path.

    GroupNorm rather than BatchNorm: inference runs at batch size 1, where
    BatchNorm either needs running statistics that drift away from the training
    distribution or degenerates outright.  GroupNorm is batch-independent, so
    the exported model behaves exactly as it did in training.
    """

    def __init__(self, channels: int, kernel: int = 5, dilation: int = 1,
                 dropout: float = 0.0, groups: int = 4):
        super().__init__()
        g = max(1, min(groups, channels))
        while channels % g:
            g -= 1
        self.conv1 = CausalConv1d(channels, channels, kernel, dilation)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv2 = CausalConv1d(channels, channels, kernel, dilation)
        self.norm2 = nn.GroupNorm(g, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.drop(self.norm2(self.conv2(h)))
        return self.act(x + h)


class MaskedInstanceNorm(nn.Module):
    """Per-sequence, per-channel standardisation computed causally.

    Normalising each window by statistics of its own *past* removes slow sensor
    drift and per-device scale differences without leaking anything forward.
    Disabled by default; the ablation measures whether it helps.
    """

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
        csum = torch.cumsum(x, dim=-1)
        csq = torch.cumsum(x * x, dim=-1)
        mean = csum / n
        var = (csq / n - mean * mean).clamp_min(0.0)
        return (x - mean) / torch.sqrt(var + self.eps)
