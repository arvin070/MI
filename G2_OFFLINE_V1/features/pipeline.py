"""Stage 9 -- the complete offline inference pipeline.

    raw sample -> validation -> preprocessing -> window -> G2 -> uncertainty
               -> reliability gate -> labelled prediction

One object, fed one timestamped sample at a time, holding a few hundred bytes of
state. It composes the frozen pieces rather than reimplementing any of them:
:class:`deploy.preprocess.StreamingPreprocessor` for features and normalisation,
the exported ONNX graph for inference, and :class:`deploy.gate.ReliabilityGate`
for labelling -- all unmodified.

What is new here is the **stream layer**: the part of a real deployment that the
offline evaluation never had to think about. Recorded windows are clean,
contiguous, and evenly spaced. A phone's sensor stream is not: samples arrive
late, twice, out of order, or not at all, and occasionally as NaN. Those are
handled before a sample is allowed to touch the exponentially-weighted
statistics, because a single NaN entering an EW accumulator poisons it for the
rest of the trip -- the failure would not be one bad window, it would be every
window afterwards.

The stream layer may only ever make a verdict *stricter*. The gate's own state
is preserved alongside the final one (``gate_state`` vs ``state``) so that
Stage-8 numbers stay directly comparable and it is always visible whether a
rejection came from the model's uncertainty or from the stream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from deploy.gate import GateState, ReliabilityGate
from deploy.preprocess import FEATURE_ORDER, FeatureSpec, StreamingPreprocessor

STREAM_VERSION = "1.0.0"

#: Worst-wins ordering. The final state is the max rank of every layer.
STATE_RANK = {GateState.RELIABLE: 0, GateState.DEGRADED: 1,
              GateState.UNRELIABLE: 2, GateState.INVALID: 3}
RANK_STATE = {v: k for k, v in STATE_RANK.items()}


class SampleFlag:
    """Bit flags recorded per raw sample. ``OK`` means it reached the model."""

    OK = 0
    NONFINITE = 1 << 0      # NaN or Inf in acc/gyr/timestamp
    OUT_OF_RANGE = 1 << 1   # physically impossible magnitude
    DUPLICATE = 1 << 2      # timestamp repeats the previous one
    OUT_OF_ORDER = 1 << 3   # timestamp goes backwards
    GAP = 1 << 4            # dt above dt_max: samples are missing
    IRREGULAR = 1 << 5      # dt outside the nominal band but not a gap
    RESET = 1 << 6          # gap long enough to invalidate the EW state

    NAMES = {NONFINITE: "nonfinite", OUT_OF_RANGE: "out_of_range",
             DUPLICATE: "duplicate", OUT_OF_ORDER: "out_of_order",
             GAP: "gap", IRREGULAR: "irregular", RESET: "reset"}
    #: Flags that mean the sample was rejected outright and never preprocessed.
    DROPPED = NONFINITE | OUT_OF_RANGE | DUPLICATE | OUT_OF_ORDER

    @classmethod
    def decode(cls, bits: int) -> list[str]:
        return [n for b, n in cls.NAMES.items() if bits & b]


@dataclass(frozen=True)
class StreamConfig:
    """Limits for the stream layer. Physical, not tuned on any split."""

    dt: float = 0.1               # nominal sampling interval (10 Hz)
    dt_min: float = 0.05          # below this the sample is early/irregular
    dt_max: float = 0.30          # above this, samples went missing
    dt_reset_s: float = 2.0       # a gap this long invalidates the EW state
    dup_eps: float = 1e-6         # timestamps closer than this are duplicates
    acc_abs_max: float = 160.0    # m/s^2 (~16 g), beyond consumer MEMS range
    gyr_abs_max: float = 35.0     # rad/s (~2000 deg/s), likewise
    window: int = 30

    def to_dict(self) -> dict:
        return {"stream_version": STREAM_VERSION, **asdict(self)}


@dataclass
class PipelineOutput:
    """One labelled prediction, plus everything needed to explain it."""

    t: float                      # timestamp of the sample that closed the window
    index: int                    # index of that sample in the raw stream
    speed_mps: float
    sigma: float
    state: str                    # final verdict, worst of gate and stream
    gate_state: str               # the Stage-8 gate's own verdict, unmodified
    stream_state: str             # what the stream layer alone would allow
    reasons: list[str] = field(default_factory=list)
    flags: int = 0                # union of sample flags inside the window
    anomaly: float = 0.0
    gyro_anomaly: float = 0.0
    latency_ns: dict = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.state == GateState.RELIABLE

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flag_names"] = SampleFlag.decode(self.flags)
        return d


@dataclass
class StreamStats:
    """Counters over the life of one stream. Cheap to keep, useful to assert on."""

    n_pushed: int = 0
    n_accepted_samples: int = 0
    n_dropped: int = 0
    n_emitted: int = 0
    n_resets: int = 0
    by_flag: dict = field(default_factory=dict)
    by_state: dict = field(default_factory=dict)
    first_t: float | None = None
    last_t: float | None = None
    expected_span_s: float = 0.0   # sum of accepted dt, for timing-drift checks

    def note_flags(self, bits: int) -> None:
        for name in SampleFlag.decode(bits):
            self.by_flag[name] = self.by_flag.get(name, 0) + 1

    def note_state(self, s: str) -> None:
        self.by_state[s] = self.by_state.get(s, 0) + 1

    def to_dict(self) -> dict:
        return asdict(self)


class InferencePipeline:
    """Raw timestamped IMU in, labelled speed out.

    ``infer`` takes a ``(1, C, W)`` float32 array and returns ``(speed, sigma)``
    -- an ONNX Runtime session wrapper or a torch callable, whichever the caller
    wants to validate. Nothing else in the pipeline knows which it is.
    """

    def __init__(self, infer: Callable[[np.ndarray], tuple[float, float]],
                 center, scale, gate: ReliabilityGate,
                 spec: FeatureSpec | None = None,
                 stream: StreamConfig | None = None):
        self.infer = infer
        self.gate = gate
        self.spec = spec or FeatureSpec()
        self.cfg = stream or StreamConfig()
        if self.cfg.window != self.spec.window:
            raise ValueError("stream and feature specs disagree on window length")
        self.pre = StreamingPreprocessor(center=center, scale=scale, spec=self.spec)
        self.reset(full=True)

    # -- lifecycle ---------------------------------------------------------
    def reset(self, full: bool = False) -> None:
        """Drop the feature state. ``full`` also clears the stream counters."""
        self.pre.reset()
        self._last_t: float | None = None
        # Flags seen in the last `window` accepted samples, as a ring of bits.
        self._flag_ring: list[int] = []
        if full:
            self.stats = StreamStats()

    # -- validation, before anything touches the EW accumulators -----------
    def _validate(self, t: float, acc, gyr) -> tuple[int, float]:
        """Return ``(flags, dt)``. A ``DROPPED`` flag means: do not preprocess."""
        c = self.cfg
        flags = 0
        a = np.asarray(acc, np.float64).reshape(-1)
        g = np.asarray(gyr, np.float64).reshape(-1)
        if not (np.isfinite(t) and np.all(np.isfinite(a)) and np.all(np.isfinite(g))):
            return flags | SampleFlag.NONFINITE, c.dt
        if np.max(np.abs(a)) > c.acc_abs_max or np.max(np.abs(g)) > c.gyr_abs_max:
            return flags | SampleFlag.OUT_OF_RANGE, c.dt

        if self._last_t is None:
            return flags, c.dt                      # first sample: assume nominal
        dt = t - self._last_t
        if dt < -c.dup_eps:
            return flags | SampleFlag.OUT_OF_ORDER, c.dt
        if abs(dt) <= c.dup_eps:
            return flags | SampleFlag.DUPLICATE, c.dt
        if dt >= c.dt_reset_s:
            flags |= SampleFlag.GAP | SampleFlag.RESET
        elif dt > c.dt_max:
            flags |= SampleFlag.GAP | SampleFlag.IRREGULAR
        elif dt < c.dt_min:
            flags |= SampleFlag.IRREGULAR
        return flags, dt

    # -- one sample --------------------------------------------------------
    def push(self, t: float, acc, gyr, emit: bool = True) -> PipelineOutput | None:
        """Feed one timestamped sample. Returns a prediction when one is due.

        ``emit=False`` advances the feature state without running the model --
        the caller's choice of prediction rate, not a property of the pipeline.
        """
        import time as _time

        s = self.stats
        s.n_pushed += 1
        t0 = _time.perf_counter_ns()
        flags, dt = self._validate(t, acc, gyr)
        s.note_flags(flags)

        if flags & SampleFlag.DROPPED:
            s.n_dropped += 1
            # A rejected sample never reaches the accumulators, but the window
            # it would have filled is no longer a faithful 3 s of motion, so it
            # is tainted for a full window's worth of accepted samples.
            self._taint(flags)
            return None

        if flags & SampleFlag.RESET:
            # The EW statistics have a time constant of 1-5 s; across a gap that
            # long they describe a different piece of road. Starting over is the
            # honest option, and the cold buffer makes the gate say INVALID.
            self.pre.reset()
            self._flag_ring.clear()
            s.n_resets += 1

        self.pre.update(acc, gyr, dt)
        self._last_t = t
        s.n_accepted_samples += 1
        s.expected_span_s += dt
        if s.first_t is None:
            s.first_t = t
        s.last_t = t
        self._taint(flags)
        t_pre = _time.perf_counter_ns()

        if not emit:
            return None
        x = self.pre.window()
        warm = x is not None
        if not warm:
            # Not enough history yet. The gate is still asked, so a cold buffer
            # is reported as INVALID rather than as silence.
            x = np.zeros((1, len(FEATURE_ORDER), self.spec.window), np.float32)
        t_win = _time.perf_counter_ns()

        speed, sigma = (float("nan"), float("nan"))
        if warm:
            speed, sigma = self.infer(x)
        t_inf = _time.perf_counter_ns()

        g = self.gate.evaluate(x, np.array([speed]), np.array([sigma]),
                               np.array([warm]))
        gate_state = str(g["state"][0])
        reasons = [k for k, v in g["reasons"].items() if bool(np.asarray(v)[0])]

        win_flags = 0
        for f in self._flag_ring:
            win_flags |= f
        stream_state = self._stream_state(win_flags, warm)
        state = RANK_STATE[max(STATE_RANK[gate_state], STATE_RANK[stream_state])]
        if win_flags:
            reasons += ["stream:" + n for n in SampleFlag.decode(win_flags)]
        t_gate = _time.perf_counter_ns()

        s.n_emitted += 1
        s.note_state(state)
        return PipelineOutput(
            t=float(t), index=s.n_pushed - 1, speed_mps=speed, sigma=sigma,
            state=state, gate_state=gate_state, stream_state=stream_state,
            reasons=reasons, flags=win_flags,
            anomaly=float(g["anomaly"][0]), gyro_anomaly=float(g["gyro_anomaly"][0]),
            latency_ns=dict(validate=t_pre - t0, window=t_win - t_pre,
                            infer=t_inf - t_win, gate=t_gate - t_inf,
                            total=t_gate - t0))

    # -- helpers -----------------------------------------------------------
    def _taint(self, flags: int) -> None:
        """Carry a sample's flags for one window, so the damage stays visible."""
        self._flag_ring.append(flags)
        if len(self._flag_ring) > self.cfg.window:
            del self._flag_ring[:-self.cfg.window]

    def _stream_state(self, win_flags: int, warm: bool) -> str:
        """The strictest verdict the stream layer alone would allow."""
        if not warm:
            return GateState.INVALID
        if win_flags & (SampleFlag.NONFINITE | SampleFlag.OUT_OF_RANGE
                        | SampleFlag.RESET):
            return GateState.INVALID
        if win_flags & SampleFlag.GAP:
            # A gap means the 30 rows are no longer 3.0 s of motion. The model
            # was never shown that; the prediction is not trustworthy but the
            # inputs are not nonsense either.
            return GateState.UNRELIABLE
        if win_flags & (SampleFlag.IRREGULAR | SampleFlag.DUPLICATE
                        | SampleFlag.OUT_OF_ORDER):
            return GateState.DEGRADED
        return GateState.RELIABLE

    # -- introspection -----------------------------------------------------
    def state_bytes(self) -> int:
        """Rough resident size of everything the pipeline carries forward."""
        rows = self.spec.window * len(FEATURE_ORDER) * 8
        return rows + len(self._flag_ring) * 8 + 8 * 24


def onnx_infer(session, input_name: str = "imu_window") -> Callable:
    """Wrap an ONNX Runtime session as the pipeline's ``infer`` callable."""
    out = ["speed_mps", "speed_sigma"]

    def _f(x: np.ndarray) -> tuple[float, float]:
        r = session.run(out, {input_name: x})
        return float(np.reshape(r[0], -1)[0]), float(np.reshape(r[1], -1)[0])

    return _f


def torch_infer(model) -> Callable:
    """Wrap the research torch model the same way, for cross-checking."""
    import torch

    def _f(x: np.ndarray) -> tuple[float, float]:
        with torch.no_grad():
            o = model(torch.from_numpy(x))
        return float(o.speed_mps[0]), float(o.speed_sigma[0])

    return _f


def replay(pipe: InferencePipeline, t, acc, gyr, emit_at=None,
           progress: Callable[[int], Any] | None = None) -> list[PipelineOutput]:
    """Push a whole recorded sequence in timestamp order.

    ``emit_at`` is an optional set of sample indices at which to run the model;
    everything else only advances the feature state.
    """
    outs: list[PipelineOutput] = []
    want = None if emit_at is None else set(int(i) for i in emit_at)
    for i in range(len(t)):
        o = pipe.push(float(t[i]), acc[i], gyr[i],
                      emit=True if want is None else (i in want))
        if o is not None:
            outs.append(o)
        if progress is not None and (i + 1) % 50_000 == 0:
            progress(i + 1)
    return outs
