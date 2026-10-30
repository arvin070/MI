"""Model registry.

Every architecture takes the same constructor signature
``(n_channels, window, head_cfg, **kwargs)`` and returns a
:class:`models.heads.ModelOutput`, so the training script, the evaluator and the
ONNX exporter are architecture-agnostic and the baseline comparison is decided
by configuration rather than by code paths.
"""

from __future__ import annotations

import inspect

from .blocks import count_params  # noqa: F401
from .cnn_gru_multitask import CNNGRUMultiTask
from .cnn_speed import CNNSpeed
from .gru_speed import GRUSpeed
from .heads import HeadConfig, ModelOutput, MultiHead  # noqa: F401
from .mlp_baseline import MLPBaseline
from .tcn import TCN
from .transformer_baseline import TransformerBaseline

REGISTRY = {
    "mlp": MLPBaseline,
    "cnn": CNNSpeed,
    "gru": GRUSpeed,
    "cnn_gru": CNNGRUMultiTask,
    "tcn": TCN,
    "transformer": TransformerBaseline,
}


def build_model(arch: str, n_channels: int, window: int,
                head_cfg: HeadConfig, strict: bool = False, **kwargs):
    """Instantiate an architecture, keeping only the kwargs it accepts.

    One configuration file drives every architecture in a comparison, so it
    inevitably carries hyper-parameters that only some of them have (``gru_hidden``
    means nothing to the TCN).  Unknown keys are dropped and reported rather than
    raising, so the same config yields a fair like-for-like sweep; pass
    ``strict=True`` to turn a stray key back into an error.
    """
    if arch not in REGISTRY:
        raise KeyError(f"unknown arch {arch!r}; have {sorted(REGISTRY)}")
    cls = REGISTRY[arch]
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    used = {k: v for k, v in kwargs.items() if k in accepted}
    dropped = sorted(set(kwargs) - set(used))
    if dropped:
        if strict:
            raise TypeError(f"{cls.__name__} does not accept {dropped}")
        print(f"[build_model] {cls.__name__}: ignoring {dropped}", flush=True)
    return cls(n_channels, window, head_cfg, **used)


__all__ = ["REGISTRY", "build_model", "HeadConfig", "ModelOutput", "count_params",
           "MLPBaseline", "CNNSpeed", "GRUSpeed", "CNNGRUMultiTask", "TCN",
           "TransformerBaseline"]
