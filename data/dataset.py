"""Loading a prepared dataset and serving causal windows to PyTorch.

Augmentation is applied to the **raw six axes over a left context** and every
derived channel is then recomputed from the corrupted stream, so a window never
mixes a corrupted raw channel with a clean statistic of that same channel.  The
context exists because the derived features are exponentially-weighted with time
constants longer than the window itself; recomputing them from the window alone
would give a different — and systematically wrong — value.

Targets move with the corruption where physics says they should:

* **speed** does not change.  Degrading the handset does not slow the car, and
  that is exactly the invariance the robustness experiments probe.
* **motion class** becomes ``phone_movement`` wherever a handling event was
  injected, because it now is one.
* **attitude correction** is invariant to a static remount: rotating both triads
  by ``R`` maps the reference to ``R_ref R^T`` and the (equivariant) causal
  estimate to ``R_on R^T``, leaving the residual ``R_ref R_on^T`` unchanged.
* **reliability** is multiplied by the sub-score factors the corruption reports.

One approximation is made during *training* augmentation and nowhere else: the
``aligned`` channel group is not re-derived from the corrupted context, because
the alignment estimator's memory (60 s) is far longer than the augmentation
context and a re-derived value would be systematically unsettled rather than
merely corrupted.  The effect is that a model trained with the ``aligned`` group
sees those channels undisturbed and may over-trust them.  That can only make the
*reported* robustness worse, never better, because
``evaluation/robustness_tests.py`` re-derives them exactly over the whole
corrupted segment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corruption import Corruptor, CorruptionSpec, apply_corruption
from .preprocessing import FEATURE_GROUPS, Normaliser, PreprocConfig, causal_features
from .splits import make_split
from .windowing import WindowSpec, make_window_index

__all__ = ["PreparedDataset", "WindowView", "build_views"]

TARGET_KEYS = ["v", "motion", "att", "c_phone", "c_sensor", "c_sampling",
               "c_align", "c_mount", "c_motion", "c_device"]


@dataclass
class PreparedDataset:
    """Everything ``scripts/prepare_data.py`` wrote, memory-mapped."""

    X: np.ndarray
    targets: dict[str, np.ndarray]
    segments: list[dict]
    meta: dict

    @classmethod
    def load(cls, path: str | Path, mmap: bool = True) -> "PreparedDataset":
        p = Path(path)
        X = np.load(p / "X.npy", mmap_mode="r" if mmap else None)
        with np.load(p / "targets.npz") as z:
            targets = {k: z[k] for k in z.files}
        segments = json.load(open(p / "segments.json"))
        meta = json.load(open(p / "meta.json"))
        return cls(X=X, targets=targets, segments=segments, meta=meta)

    @property
    def channel_names(self) -> list[str]:
        return list(self.meta["channel_names"])

    def channel_index(self, groups: list[str]) -> np.ndarray:
        names = self.channel_names
        want: list[str] = []
        for g in groups:
            want += FEATURE_GROUPS[g]
        return np.array([names.index(c) for c in want], dtype=np.int64)


class WindowView:
    """A torch ``Dataset`` over one split of a prepared dataset."""

    def __init__(self, prep: PreparedDataset, seg_indices: list[int],
                 spec: WindowSpec, groups: list[str],
                 normaliser: Normaliser | None = None,
                 corruptor: Corruptor | None = None,
                 context: int = 120, require_full_valid: bool = False,
                 seed: int = 0):
        import torch  # noqa: F401  validated at construction

        self.prep = prep
        self.spec = spec
        self.groups = list(groups)
        self.ch_idx = prep.channel_index(self.groups)
        self.ch_names = [prep.channel_names[i] for i in self.ch_idx]
        self.normaliser = normaliser
        self.corruptor = corruptor
        self.context = int(context)
        self.seed = seed
        self.pre_cfg = PreprocConfig(dt=float(prep.meta.get("dt", 0.1)))

        segs = [prep.segments[i] for i in seg_indices]
        self.seg_starts = np.array([s["start_row"] for s in segs], dtype=np.int64)
        self.seg_stops = np.array([s["stop_row"] for s in segs], dtype=np.int64)
        self.ends = make_window_index(self.seg_starts, self.seg_stops, spec,
                                      valid=prep.targets.get("v_valid"),
                                      require_full_valid=require_full_valid)
        # map every row to the start of its segment, for context clipping
        self._seg_start_of = np.zeros(len(prep.X), dtype=np.int64)
        for a, b in zip(self.seg_starts, self.seg_stops):
            self._seg_start_of[a:b] = a

        # positions of the raw channels inside the *selected* channel block
        self._raw_pos = {nm: (self.ch_names.index(nm) if nm in self.ch_names else -1)
                         for nm in ["ax", "ay", "az", "gx", "gy", "gz", "dt_norm"]}
        self._derived_pos = {nm: (self.ch_names.index(nm) if nm in self.ch_names else -1)
                             for nm in FEATURE_GROUPS["derived"]}
        # absolute indices into X for the raw stream, needed by augmentation
        names = prep.channel_names
        self._abs_raw = np.array([names.index(c) for c in
                                  ["ax", "ay", "az", "gx", "gy", "gz"]], dtype=np.int64)
        self._abs_dt = names.index("dt_norm")
        self.augment_enabled = corruptor is not None

    def __len__(self) -> int:
        return len(self.ends)

    # -- augmentation ------------------------------------------------------
    def _augment(self, t: int, spec: CorruptionSpec) -> tuple[np.ndarray, dict]:
        W = self.spec.length
        lo_window = t - W + 1
        lo = max(int(self._seg_start_of[t]), lo_window - self.context)
        block = np.asarray(self.prep.X[lo: t + 1], dtype=np.float64)
        acc = block[:, self._abs_raw[:3]]
        gyr = block[:, self._abs_raw[3:]]
        dt = block[:, self._abs_dt] * self.pre_cfg.dt

        acc_c, gyr_c, dt_c, info = apply_corruption(acc, gyr, dt, spec)
        feats = causal_features(acc_c, gyr_c, self.pre_cfg)

        out = np.array(block[:, self.ch_idx], dtype=np.float32)
        for i, nm in enumerate(["ax", "ay", "az"]):
            p = self._raw_pos[nm]
            if p >= 0:
                out[:, p] = acc_c[:, i]
        for i, nm in enumerate(["gx", "gy", "gz"]):
            p = self._raw_pos[nm]
            if p >= 0:
                out[:, p] = gyr_c[:, i]
        for nm, p in self._derived_pos.items():
            if p >= 0:
                out[:, p] = feats[nm]
        p = self._raw_pos["dt_norm"]
        if p >= 0:
            out[:, p] = dt_c / self.pre_cfg.dt
        return out[-W:], info

    # -- item --------------------------------------------------------------
    def __getitem__(self, i: int) -> dict:
        import torch

        t = int(self.ends[i])
        W = self.spec.length
        item = {k: self.prep.targets[k][t] for k in TARGET_KEYS if k in self.prep.targets}

        if self.corruptor is not None:
            spec = self.corruptor.sample()
            if spec.is_identity():
                x = np.asarray(self.prep.X[t - W + 1: t + 1][:, self.ch_idx], np.float32)
            else:
                x, info = self._augment(t, spec)
                if info["move_mask"][-1]:
                    item["motion"] = np.int64(7)          # phone_movement
                    item["c_motion"] = np.float32(0.05)
                item["c_sensor"] = np.float32(item.get("c_sensor", 1.0) * info["sensor_scale"])
                item["c_sampling"] = np.float32(item.get("c_sampling", 1.0) * info["sampling_scale"])
                if spec.device != "reference":
                    from .corruption import DEVICE_PROFILES
                    item["c_device"] = np.float32(DEVICE_PROFILES[spec.device]["score"])
                item["c_phone"] = np.float32(_recombine(item))
        else:
            x = np.asarray(self.prep.X[t - W + 1: t + 1][:, self.ch_idx], np.float32)

        if self.normaliser is not None:
            x = self.normaliser.transform(x)
        out = {"x": torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32)),
               "idx": torch.tensor(t, dtype=torch.long)}
        for k, v in item.items():
            arr = np.asarray(v)
            out[k] = (torch.tensor(int(arr), dtype=torch.long) if arr.dtype.kind in "iu"
                      else torch.tensor(np.asarray(arr, np.float32)))
        return out

    # -- helpers -----------------------------------------------------------
    def fit_normaliser(self, max_rows: int = 400_000, seed: int = 0) -> Normaliser:
        """Fit standardisation statistics on this view's own rows.

        Called on the training view only; the returned object is then handed to
        the validation and test views unchanged.
        """
        rng = np.random.default_rng(seed)
        rows = np.concatenate([np.arange(a, b) for a, b in
                               zip(self.seg_starts, self.seg_stops)])
        if len(rows) > max_rows:
            rows = rng.choice(rows, max_rows, replace=False)
        rows.sort()
        block = np.asarray(self.prep.X[rows][:, self.ch_idx], np.float64)
        return Normaliser().fit(block, self.ch_names)

    def class_counts(self, n_classes: int = 8) -> np.ndarray:
        m = self.prep.targets["motion"][self.ends]
        return np.bincount(m, minlength=n_classes).astype(np.float64)


def _recombine(item: dict) -> float:
    """Recompute the aggregate reliability from its (possibly modified) parts."""
    from .labels import LabelConfig

    cfg = LabelConfig()
    parts = [(float(item.get("c_sensor", 1.0)), cfg.w_sensor),
             (float(item.get("c_sampling", 1.0)), cfg.w_sampling),
             (float(item.get("c_align", 1.0)), cfg.w_align),
             (float(item.get("c_mount", 1.0)), cfg.w_mount),
             (float(item.get("c_motion", 1.0)), cfg.w_motion),
             (float(item.get("c_device", 1.0)), cfg.w_device)]
    tot = sum(w for _, w in parts)
    acc = sum((w / tot) * np.log(np.clip(c, 1e-4, 1.0)) for c, w in parts)
    return float(np.clip(np.exp(acc), 0.0, 1.0))


def build_views(prep: PreparedDataset, spec: WindowSpec, groups: list[str],
                protocol: str = "primary", seed: int = 1234,
                corruptor: Corruptor | None = None,
                context: int = 120) -> tuple[dict[str, WindowView], Normaliser, dict]:
    """Create train/val/test views under one split protocol.

    The normaliser is fitted on the training view only and shared with the
    others, so no validation or test statistic ever influences training.
    """
    split = make_split(prep.segments, protocol, seed=seed)
    train = WindowView(prep, split["train"], spec, groups, context=context, seed=seed)
    norm = train.fit_normaliser(seed=seed)
    views = {
        "train": WindowView(prep, split["train"], spec, groups, normaliser=norm,
                            corruptor=corruptor, context=context, seed=seed),
        "val": WindowView(prep, split["val"], spec, groups, normaliser=norm,
                          context=context, seed=seed),
        "test": WindowView(prep, split["test"], spec, groups, normaliser=norm,
                           context=context, seed=seed),
    }
    info = {"protocol": protocol,
            "n_segments": {k: len(v) for k, v in split.items()},
            "n_windows": {k: len(v) for k, v in views.items()},
            "channels": views["train"].ch_names}
    return views, norm, info
