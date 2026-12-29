"""Instrument definition, OHLCV loading, resampling and features."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def _minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(":")
    return int(h) * 60 + int(m)


@dataclass(frozen=True)
class Instrument:
    """Contract specs and session. Times are local to ``tz``."""
    name: str
    tick: float
    point_value: float
    commission: float  # round trip, per contract
    tz: str = "America/New_York"
    entry_start: str = "09:35"
    entry_end: str = "15:00"
    flat: str = "15:50"
    session_roll: str = "18:00"  # when a new trading day starts

    @property
    def window(self) -> tuple[int, int, int]:
        w = _minutes(self.entry_start), _minutes(self.entry_end), _minutes(self.flat)
        if not w[0] < w[1] < w[2]:
            raise ValueError("need entry_start < entry_end < flat")
        return w

    @property
    def roll(self) -> int:
        return _minutes(self.session_roll)


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def _true_range(b: pd.DataFrame) -> pd.Series:
    pc = b.close.shift(1)
    return pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1)


def atr(b: pd.DataFrame, n: int = 14) -> pd.Series:
    return _true_range(b).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(b: pd.DataFrame, n: int = 14) -> pd.Series:
    up, dn = b.high.diff(), -b.low.diff()
    rma = lambda x: x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    tr = rma(_true_range(b))
    pdi = 100 * rma(up.where((up > dn) & (up > 0), 0.0)) / tr
    mdi = 100 * rma(dn.where((dn > up) & (dn > 0), 0.0)) / tr
    return rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan))


def load_ohlcv(path: str | Path, tz: str, source_tz: str = "UTC") -> pd.DataFrame:
    """Read CSV/Parquet with a time column (or index) plus open, high, low, close, volume.

    An optional ``delta`` column (buy minus sell volume) enables the real-delta
    filters. Naive timestamps are read as ``source_tz``.
    """
    path = Path(path)
    d = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    d.columns = [str(c).strip().lower() for c in d.columns]
    if not isinstance(d.index, pd.DatetimeIndex):
        col = next((c for c in ("time", "timestamp", "datetime", "date", "ts_event") if c in d.columns), None)
        if col is None:
            raise ValueError("no time column found (time, timestamp, datetime, date)")
        if pd.api.types.is_numeric_dtype(d[col]):
            raise ValueError("numeric timestamps are ambiguous; convert them to ISO dates first")
        d.index = pd.DatetimeIndex(pd.to_datetime(d[col]))
    if d.index.tz is None:
        d.index = d.index.tz_localize(source_tz, ambiguous="NaT", nonexistent="NaT")
        d = d[d.index.notna()]
    d.index = d.index.tz_convert(tz)
    missing = {"open", "high", "low", "close"} - set(d.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if "volume" not in d:
        d["volume"] = 1.0
    if "delta" not in d:
        d["delta"] = np.nan
    d = d[["open", "high", "low", "close", "volume", "delta"]].astype(float)
    return d[~d.index.duplicated()].sort_index()


class Data:
    """Base bars plus cached resampled bars and lines."""

    def __init__(self, base: pd.DataFrame, instrument: Instrument):
        self.base, self.instrument, self._cache = base, instrument, {}

    @classmethod
    def from_file(cls, path, instrument: Instrument, source_tz: str = "UTC") -> "Data":
        return cls(load_ohlcv(path, instrument.tz, source_tz), instrument)

    @property
    def has_delta(self) -> bool:
        return bool(self.base.delta.notna().any())

    def bars(self, tf: str) -> pd.DataFrame:
        if tf in self._cache:
            return self._cache[tf]
        b = self.base.resample(tf, label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        b["delta"] = self.base.delta.resample(tf, label="left", closed="left").sum(min_count=1)
        b = b.dropna(subset=["open"])
        c = b.close
        b["tod"] = b.index.hour * 60 + b.index.minute
        local = b.index.tz_localize(None)
        b["sday"] = (local + pd.Timedelta(minutes=1440 - self.instrument.roll)).normalize()
        b["day"] = pd.factorize(b.sday)[0]
        b["atr"], b["adx"], b["ema200"] = atr(b), adx(b), ema(c, 200)
        vol = b.volume.clip(lower=1e-9)
        tp = (b.high + b.low + c) / 3
        b["vwap"] = (tp * vol).groupby(b.sday).cumsum() / vol.groupby(b.sday).cumsum()
        # hourly EMA is only known once the hour has closed
        h1 = c.resample("60min", label="left", closed="left").last().dropna()
        e = ema(h1, 50)
        e.index = e.index + pd.Timedelta(hours=1)
        b["htf"] = np.sign(c - e.reindex(b.index, method="ffill"))
        prev = b.groupby("sday").agg(H=("high", "max"), L=("low", "min"), C=("close", "last")).shift(1)
        b["pivot"] = (prev.sum(axis=1, min_count=3) / 3).reindex(b.sday.values).values
        b["cvd_approx"] = (np.sign(c - b.open) * b.volume).groupby(b.sday).cumsum()
        b["cvd"] = b.groupby("sday").delta.cumsum()
        self._cache[tf] = b
        return b

    def line(self, tf: str, kind: str, n: int) -> np.ndarray:
        k = (tf, kind, n)
        if k not in self._cache:
            b = self.bars(tf)
            if kind == "VWAP":
                x = b.vwap
            elif kind == "EMA":
                x = ema(b.close, n)
            elif kind == "SMA":
                x = b.close.rolling(n).mean()
            else:
                raise ValueError(f"unknown line {kind!r}")
            self._cache[k] = x.values
        return self._cache[k]


def synthetic(days: int = 250, seed: int = 0, freq_minutes: int = 5) -> pd.DataFrame:
    """Driftless random walk in OHLCV form. By construction it contains no edge."""
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2024-01-02", periods=days):
        idx.append(pd.date_range(d + pd.Timedelta(hours=8), d + pd.Timedelta(hours=16), freq=f"{freq_minutes}min"))
    idx = pd.DatetimeIndex(np.concatenate(idx)).tz_localize("America/New_York")
    steps = rng.normal(0, 1.0, (len(idx), 20))
    path = 5000 + np.cumsum(steps.ravel()).reshape(steps.shape)
    path = np.round(path / 0.25) * 0.25
    o = np.r_[5000.0, path[:-1, -1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, path.max(axis=1)), "low": np.minimum(o, path.min(axis=1)),
                         "close": path[:, -1], "volume": rng.integers(100, 1000, len(idx)).astype(float),
                         "delta": np.nan}, index=idx)
