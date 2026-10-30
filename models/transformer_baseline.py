"""B5 - small causal Transformer encoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .heads import HeadConfig, ModelOutput, MultiHead

__all__ = ["TransformerBaseline"]


class TransformerBaseline(nn.Module):
    """Pre-norm encoder with an explicit causal mask.

    Attention inside a window is already restricted to samples the model is
    allowed to see, but the mask is applied anyway so that the intermediate
    representations — not just the final read-out — are causal, which keeps the
    model honest if it is ever used to emit a prediction per step.
    """

    name = "B5_transformer"

    def __init__(self, n_channels: int, window: int, head_cfg: HeadConfig,
                 d_model: int = 48, n_heads: int = 4, layers: int = 2,
                 ff_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_channels, d_model)
        pe = torch.zeros(window, d_model)
        pos = torch.arange(window, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=ff_mult * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.register_buffer(
            "mask", torch.triu(torch.ones(window, window, dtype=torch.bool), 1),
            persistent=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed_dim = d_model
        self.heads = MultiHead(d_model, head_cfg)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        z = self.proj(x.transpose(1, 2)) + self.pe[:, : x.shape[-1]]
        z = self.enc(z, mask=self.mask[: x.shape[-1], : x.shape[-1]])
        return self.heads(self.norm(z)[:, -1])
