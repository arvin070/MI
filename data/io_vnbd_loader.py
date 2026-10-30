"""IO-VNBD dataset discovery and raw CSV loading.

IO-VNBD (Inertial Odometry Vehicle Navigation Benchmark Dataset) ships two
parallel CSV families per trip:

  ``S-<trip>.csv``   smartphone: GNSS + accelerometer + gravity + gyroscope +
                    magnetometer + Android ORIENTATION, nominally 10 Hz.
  ``V-<trip>.csv``   vehicle CAN/GNSS logger: wheel speeds, indicated speed,
                    yaw rate, steering, brake, gear, ... nominally 10 Hz.

Files are latin-1 encoded (degree/superscript/micro signs), have leading spaces
in the header, and use ``YYYY-MM-DD HH:MM:SS:mmm`` timestamps (colon before
milliseconds).  This module normalises all of that into tidy DataFrames with
canonical snake_case column names and SI units.

Nothing here resamples, filters or windows; see ``data.preprocessing``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# canonical schema
# --------------------------------------------------------------------------

#: smartphone columns after normalisation (SI units, snake_case)
PHONE_COLUMNS = [
    "t",              # seconds since trip start (from device wall clock)
    "lat", "lon", "alt",
    "gnss_speed",     # m/s  (source column is km/h)
    "gnss_acc",       # m    horizontal accuracy estimate
    "gnss_bearing",   # deg
    "gnss_nsat",      # int  satellites used
    "ax", "ay", "az",     # m/s^2, includes gravity
    "gravx", "gravy", "gravz",  # m/s^2, Android GRAVITY virtual sensor
    "gx", "gy", "gz",     # rad/s  (source header names them Yaw/Pitch/Roll)
    "mx", "my", "mz",     # uT
    "yaw", "pitch", "roll",  # deg, Android ORIENTATION virtual sensor
]

#: vehicle columns after normalisation
VEHICLE_COLUMNS = [
    "t",                  # seconds since start of day
    "v_nsat", "v_lat", "v_lon", "v_alt",
    "v_gnss_speed",       # m/s
    "v_heading",          # deg
    "v_vert_speed",       # m/s
    "v_dt",               # s, logger-reported sample period
    "steer_angle",        # deg
    "ws_fl", "ws_fr", "ws_rl", "ws_rr",   # rad/s wheel speeds
    "yaw_rate",           # deg/s
    "v_speed",            # m/s  indicated (CAN) vehicle speed  <-- primary label
    "a_long", "a_lat",    # m/s^2 (source is g)
    "handbrake", "gear_req", "gear", "engine_rpm", "coolant_t",
    "clutch", "brake_pressure", "brake_on", "battery_v", "air_t", "accel_pedal",
]

_G = 9.80665
_KMH = 1.0 / 3.6


def _norm(s: str) -> str:
    """Aggressively normalise a raw header cell for fuzzy matching."""
    s = s.replace("﻿", "")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return " ".join(s.split())


# raw-header substring -> canonical name.  Matching is done on the normalised
# header; the first pattern whose tokens all appear (in order) wins.
_PHONE_MAP = [
    ("gps latitude", "lat"),
    ("gps longitude", "lon"),
    ("gps altitude", "alt"),
    ("gps speed", "gnss_speed"),
    ("gps accuracy", "gnss_acc"),
    ("gps orientation", "gnss_bearing"),
    ("gps satellites", "gnss_nsat"),
    ("time since start", "t_ms"),
    ("date", "date"),
    ("accelerometer x", "ax"),
    ("accelerometer y", "ay"),
    ("accelerometer z", "az"),
    ("gravity x", "gravx"),
    ("gravity y", "gravy"),
    ("gravity z", "gravz"),
    ("gyroscope yaw", "gx"),
    ("gyroscope pitch", "gy"),
    ("gyroscope roll", "gz"),
    ("magnetic field x", "mx"),
    ("magnetic field y", "my"),
    ("magnetic field z", "mz"),
    ("orientation yaw", "yaw"),
    ("orientation pitch", "pitch"),
    ("orientation roll", "roll"),
]

_VEHICLE_MAP = [
    ("no of gps satellites", "v_nsat"),
    ("time since start of day", "t"),
    ("latitude", "v_lat"),
    ("longitude", "v_lon"),
    ("velocity km hr", "v_gnss_speed"),
    ("heading", "v_heading"),
    ("height", "v_alt"),
    ("vertical velocity", "v_vert_speed"),
    ("sample period", "v_dt"),
    ("steering angle", "steer_angle"),
    ("wheel speed front left", "ws_fl"),
    ("wheel speed front right", "ws_fr"),
    ("wheel speed rear left", "ws_rl"),
    ("wheel speed rear right", "ws_rr"),
    ("yaw rate", "yaw_rate"),
    ("indicated vehicle speed", "v_speed"),
    ("indicated longitudinal acceleration", "a_long"),
    ("indicated lateral acceleration", "a_lat"),
    ("handbrake", "handbrake"),
    ("gear requested", "gear_req"),
    ("gear number", "gear"),
    ("engine speed", "engine_rpm"),
    ("coolant temperature", "coolant_t"),
    ("clutch position", "clutch"),
    ("brake pressure", "brake_pressure"),
    ("brake position", "brake_on"),
    ("battery voltage", "battery_v"),
    ("air temperature", "air_t"),
    ("accelerator pedal position", "accel_pedal"),
]


def _match_header(raw_cols: list[str], mapping: list[tuple[str, str]]) -> dict[str, str]:
    """Map raw header cells to canonical names using ordered substring rules."""
    out: dict[str, str] = {}
    taken: set[str] = set()
    normed = [(c, _norm(c)) for c in raw_cols]
    for pattern, canon in mapping:
        if canon in taken:
            continue
        toks = pattern.split()
        for raw, nc in normed:
            if raw in out:
                continue
            # all tokens present in order
            pos, ok = 0, True
            for tk in toks:
                idx = nc.find(tk, pos)
                if idx < 0:
                    ok = False
                    break
                pos = idx + len(tk)
            if ok:
                out[raw] = canon
                taken.add(canon)
                break
    return out


# --------------------------------------------------------------------------
# trip metadata
# --------------------------------------------------------------------------

#: folder-prefix -> (driver, vehicle, note).  Driver letters come from the
#: IO-VNBD directory names; the vehicle identity is inferred from the group
#: prefix (the authors use one prefix per recording campaign / car).
_GROUP_META = {
    "M":   ("B", "car_M",  "Driver B campaign"),
    "S":   ("A", "car_S",  "Driver A campaign"),
    "Y":   ("D", "car_Y",  "Driver D campaign"),
    "Vf":  ("E", "car_V",  "Driver E, motorway/free-flow"),
    "Vta": ("E", "car_V",  "Driver E, campaign A"),
    "Vtb": ("E", "car_V",  "Driver E, campaign B"),
    "Vw":  ("E", "car_V",  "Driver E, campaign W"),
}


@dataclass
class TripRef:
    """Locator + metadata for one synchronised smartphone/vehicle trip pair."""

    trip_id: str
    group: str
    driver: str
    vehicle: str
    phone_csv: str
    vehicle_csv: str
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trip:
    """A loaded trip: normalised phone and vehicle frames plus metadata."""

    ref: TripRef
    phone: pd.DataFrame
    vehicle: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    @property
    def trip_id(self) -> str:
        return self.ref.trip_id


def _group_of(path: Path) -> str:
    """Derive the campaign group from the '<G> (Driver X)' folder above a trip."""
    for parent in path.parents:
        m = re.match(r"^([A-Za-z]+)\s*\(Driver\s*([A-Z])\)$", parent.name)
        if m:
            return m.group(1)
    return "?"


def discover_trips(root: str | Path) -> list[TripRef]:
    """Find every synchronised S-/V- CSV pair under ``root``.

    Only the *Categorised* half of the archive is used: its directory names
    carry the driver identity needed for held-out-driver splits.
    """
    root = Path(root)
    base = root / "Synchronised V abd S datasets" / "Categorised IOVNB Dataset"
    if not base.exists():  # allow passing the categorised dir directly
        base = root
    refs: list[TripRef] = []
    for s_csv in sorted(base.rglob("S-*.csv")):
        stem = s_csv.stem[2:]                     # strip leading "S-"
        cands = list(s_csv.parent.glob("V-*.csv"))
        v_csv = None
        for c in cands:                           # prefer exact stem match
            if c.stem[2:].lower() == stem.lower():
                v_csv = c
                break
        if v_csv is None and len(cands) == 1:
            v_csv = cands[0]
        if v_csv is None:
            continue
        group = _group_of(s_csv)
        driver, vehicle, note = _GROUP_META.get(group, ("?", f"car_{group}", ""))
        refs.append(
            TripRef(
                trip_id=stem,
                group=group,
                driver=driver,
                vehicle=vehicle,
                phone_csv=str(s_csv),
                vehicle_csv=str(v_csv),
                note=note,
            )
        )
    return refs


# --------------------------------------------------------------------------
# CSV readers
# --------------------------------------------------------------------------

def _read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="latin-1",
        skipinitialspace=True,
        low_memory=False,
        on_bad_lines="skip",
    )


def _parse_nsat(series: pd.Series) -> pd.Series:
    """'18 / 19' -> 18 (satellites used).  Plain numbers pass through."""
    s = series.astype(str).str.split("/").str[0].str.strip()
    return pd.to_numeric(s, errors="coerce")


def _parse_phone_time(df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Seconds since trip start, preferring the wall-clock DATE column.

    ``TIME SINCE START (ms)`` is the device uptime counter and is used as a
    fallback / cross-check.  Returns (t_seconds, warnings).
    """
    warns: list[str] = []
    t_ms = pd.to_numeric(df.get("t_ms"), errors="coerce") if "t_ms" in df else None
    t_date = None
    if "date" in df.columns:
        raw = df["date"].astype(str).str.strip()
        # "2019-09-07 09:13:29:506" -> "2019-09-07 09:13:29.506"
        fixed = raw.str.replace(
            r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}[:-]\d{2}[:-]\d{2})[:.](\d{1,3})$",
            r"\1.\2",
            regex=True,
        ).str.replace(
            r"^(\d{4}-\d{2}-\d{2}[ T]\d{2})-(\d{2})-(\d{2})", r"\1:\2:\3", regex=True
        )
        dt = pd.to_datetime(fixed, format="mixed", errors="coerce")
        if dt.notna().sum() > 0.5 * len(dt):
            t_date = (dt - dt.dropna().iloc[0]).dt.total_seconds()
        else:
            warns.append("DATE column unparseable; fell back to uptime counter")
    if t_date is not None and t_date.notna().sum() > 0.9 * len(df):
        t = t_date
        if t_ms is not None:
            drift = float(np.nanmax(np.abs(t.to_numpy() - (t_ms - t_ms.iloc[0]).to_numpy() / 1e3)))
            if drift > 1.0:
                warns.append(f"DATE vs uptime disagree by up to {drift:.2f}s")
    elif t_ms is not None:
        t = (t_ms - t_ms.iloc[0]) / 1e3
        warns.append("using uptime counter as time base")
    else:
        raise ValueError("no usable time column in smartphone CSV")
    return t.astype("float64"), warns


def load_phone_csv(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Load an ``S-*.csv`` into the canonical smartphone schema (SI units)."""
    raw = _read_csv(path)
    ren = _match_header(list(raw.columns), _PHONE_MAP)
    df = raw.rename(columns=ren)
    warns: list[str] = []
    missing = {c for _, c in _PHONE_MAP} - set(df.columns)
    if missing:
        warns.append(f"missing raw columns: {sorted(missing)}")

    out = pd.DataFrame(index=df.index)
    t, tw = _parse_phone_time(df)
    warns += tw
    out["t"] = t

    for c in ["lat", "lon", "alt", "gnss_acc", "gnss_bearing",
              "ax", "ay", "az", "gravx", "gravy", "gravz",
              "gx", "gy", "gz", "mx", "my", "mz", "yaw", "pitch", "roll"]:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    # The header reads "GPS SPEED (Kmh)" but the values are metres per second.
    # Regressing this column on the CAN indicated speed gives a scale of 3.56
    # across every trip tested (1.00 would mean the header is right, 3.60 that
    # the column is already m/s), and the first row of every file reads ~5.8 here
    # against ~20 km/h on the CAN bus.  The label is simply wrong, so no
    # conversion is applied.
    out["gnss_speed"] = (pd.to_numeric(df["gnss_speed"], errors="coerce")
                         if "gnss_speed" in df else np.nan)
    out["gnss_nsat"] = _parse_nsat(df["gnss_nsat"]) if "gnss_nsat" in df else np.nan
    return out[PHONE_COLUMNS].astype("float64"), warns


def load_vehicle_csv(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Load a ``V-*.csv`` into the canonical vehicle schema (SI units)."""
    raw = _read_csv(path)
    ren = _match_header(list(raw.columns), _VEHICLE_MAP)
    df = raw.rename(columns=ren)
    warns: list[str] = []
    missing = {c for _, c in _VEHICLE_MAP} - set(df.columns)
    if missing:
        warns.append(f"missing raw columns: {sorted(missing)}")

    out = pd.DataFrame(index=df.index)
    for c in VEHICLE_COLUMNS:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    # unit conversions
    for c in ("v_gnss_speed", "v_speed", "v_vert_speed"):
        out[c] = out[c] * _KMH
    for c in ("a_long", "a_lat"):
        out[c] = out[c] * _G
    out["v_alt"] = out["v_alt"] * 1000.0          # source is km
    if "t" in out and out["t"].notna().any():
        out["t"] = out["t"] - out["t"].dropna().iloc[0]
    else:
        warns.append("vehicle time column missing; synthesising 10 Hz clock")
        out["t"] = np.arange(len(out)) * 0.1
    return out[VEHICLE_COLUMNS].astype("float64"), warns


def load_trip(ref: TripRef) -> Trip:
    """Load both halves of one trip."""
    phone, w1 = load_phone_csv(ref.phone_csv)
    veh, w2 = load_vehicle_csv(ref.vehicle_csv)
    return Trip(ref=ref, phone=phone, vehicle=veh,
                warnings=[f"phone: {w}" for w in w1] + [f"vehicle: {w}" for w in w2])


def iter_trips(root: str | Path) -> Iterator[Trip]:
    for ref in discover_trips(root):
        yield load_trip(ref)
