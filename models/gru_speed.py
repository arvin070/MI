"""B2 - GRU speed estimator on the raw channel stream."""

from __future__ import annotations

import torch
import torch.nn as nn

from .heads import HeadConfig, ModelOutput, MultiHead

__all__ = ["GRUSpeed"]


class GRUSpeed(nn.Module):
    """A recurrent encoder with no convolutional front end.

    Unidirectional by necessity: a bidirectional GRU would read the whole window
    including samples after the prediction point, which is exactly what this
    project forbids.
    """

    name = "B2_gru"

    def __init__(self, n_channels: int, window: int, head_cfg: HeadConfig,
                 hidden: int = 64, layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(n_channels, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0, bidirectional=False)
        self.drop = nn.Dropout(dropout)
        self.embed_dim = hidden
        self.heads = MultiHead(hidden, head_cfg)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        h, _ = self.gru(x.transpose(1, 2))     # (B, W, H)
        return self.heads(self.drop(h[:, -1]))
