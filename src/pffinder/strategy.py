"""Parameter space, signal construction and single-configuration backtests."""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from .data import Data
from .sim import LIMIT, MARKET, STOP, simulate
from .validate import split_metrics

SPACE: dict[str, list] = {
    "tf": ["5min", "15min"],
    "line": ["EMA", "SMA", "VWAP"],
    "len": [5, 8, 9, 13, 20, 21, 34, 50, 89, 100, 200],
    "setup": ["reject", "reject_stop", "limit", "cross"],
    "dev": [-0.5, -0.25, 0.0, 0.25, 0.5, 1.0],  # distance from the line in ATR
    "trend": ["none", "slope", "ema200", "htf50", "stack"],
    "delta": ["none", "color", "cvd_approx", "bar", "cvd", "both"],
    "filter": ["none", "adx>20", "adx>30", "adx<20", "vwap", "pivot"],
    # bar = signal-bar extreme -/+ k ATR, atr = k ATR from entry
    "stop": [("bar", .1), ("bar", .5), ("bar", 1.), ("bar", 1.5),
             ("atr", .75), ("atr", 1.), ("atr", 1.5), ("atr", 2.), ("atr", 3.)],
    # R = multiple of risk, A = ATR, T = ATR trail, L = close beyond line, N = session end
    "exit": [("R", .5), ("R", 1.), ("R", 1.5), ("R", 2.), ("R", 3.), ("A", .5), ("A", 1.),
             ("A", 1.5), ("A", 2.), ("T", 1.5), ("T", 2.), ("T", 3.), ("L", 0.), ("N", 0.)],
    "session": ["full", "early", "late"],  # early = first 2.5 h, late = after that
    "max_trades": [3, 8],
    "max_losses": [2, 99],
}
REAL_DELTA = ("bar", "cvd", "both")


class Signal(NamedTuple):
    long: np.ndarray
    short: np.ndarray
    mode: int = MARKET
    long_level: np.ndarray | None = None
    short_level: np.ndarray | None = None


class Context(NamedTuple):
    data: Data
    bars: object  # DataFrame of resampled bars and features
    line: np.ndarray
    params: dict


SETUPS: dict[str, Callable[[Context], Signal]] = {}


def register_setup(name: str):
    """Decorator: add a setup. Use only values known at the close of each bar."""
    def deco(fn):
        SETUPS[name] = fn
        return fn
    return deco


def _prev(x):
    y = np.roll(np.asarray(x, float), 1)
    y[0] = np.nan
    return y


@register_setup("reject")
def _reject(ctx: Context) -> Signal:
    b, ln, dv = ctx.bars, ctx.line, ctx.params["dev"] * ctx.bars.atr.values
    c = b.close.values
    return Signal((b.low.values <= ln + dv) & (c > ln), (b.high.values >= ln - dv) & (c < ln))


@register_setup("reject_stop")
def _reject_stop(ctx: Context) -> Signal:
    s = _reject(ctx)
    return Signal(s.long, s.short, STOP, ctx.bars.high.values, ctx.bars.low.values)


@register_setup("limit")
def _limit(ctx: Context) -> Signal:
    dv = ctx.params["dev"] * ctx.bars.atr.values
    c, ln = ctx.bars.close.values, ctx.line
    return Signal(c > ln + np.maximum(dv, 0), c < ln - np.maximum(dv, 0), LIMIT, ln + dv, ln - dv)


@register_setup("cross")
def _cross(ctx: Context) -> Signal:
    dv = ctx.params["dev"] * ctx.bars.atr.values
    c, up, dn = ctx.bars.close.values, ctx.line + dv, ctx.line - dv
    return Signal((c > up) & (_prev(c) <= _prev(up)), (c < dn) & (_prev(c) >= _prev(dn)))


def _filters(data: Data, p: dict, b, ln):
    c = b.close.values
    long, short = np.ones(len(b), bool), np.ones(len(b), bool)

    def side(up, dn):
        nonlocal long, short
        long, short = long & up, short & dn

    def pick(kind, table):
        if kind == "none":
            return
        if kind not in table:
            raise ValueError(f"unknown option {kind!r}")
        for up, dn in table[kind]():
            side(up, dn)

    sign = lambda x: (np.asarray(x) > 0, np.asarray(x) < 0)
    pick(p["trend"], {
        "slope": lambda: [sign(ln - _prev(ln))],
        "ema200": lambda: [sign(c - b.ema200.values)],
        "htf50": lambda: [sign(b.htf.values)],
        "stack": lambda: [sign(ln - data.line(p["tf"], "EMA", int(p["len"] * 2.5) + 1))],
    })
    pick(p["delta"], {
        "color": lambda: [sign(c - b.open.values)],
        "cvd_approx": lambda: [sign(b.cvd_approx.values)],
        "bar": lambda: [sign(b.delta.values)],
        "cvd": lambda: [sign(b.cvd.values)],
        "both": lambda: [sign(b.delta.values), sign(b.cvd.values)],
    })
    a = b.adx.values
    pick(p["filter"], {
        "adx>20": lambda: [(a > 20, a > 20)],
        "adx>30": lambda: [(a > 30, a > 30)],
        "adx<20": lambda: [(a < 20, a < 20)],
        "vwap": lambda: [sign(c - b.vwap.values)],
        "pivot": lambda: [sign(c - b["pivot"].values)],
    })
    return long, short


def backtest(data: Data, p: dict, override=None, limit_through_ticks: int = 1):
    """Run one configuration. Returns (entry_times, side, pnl, (start, end), trading_days).

    ``override`` replaces the signals with (long, short) arrays; the random
    control uses it to keep orders, exits and costs identical.
    """
    ins = data.instrument
    w0, w1, flat = ins.window
    if p["session"] == "early":
        w1 = min(w1, w0 + 150)
    elif p["session"] == "late":
        w0 = w0 + 150
        if w0 >= w1:
            raise ValueError("entry window too short for session='late'")
    b = data.bars(p["tf"])
    ln = data.line(p["tf"], p["line"], p["len"])
    sig = SETUPS[p["setup"]](Context(data, b, ln, p))
    if override is None:
        fl, fs = _filters(data, p, b, ln)
        long, short = sig.long & fl, sig.short & fs
    else:
        long, short = override
    zero = np.zeros(len(b))
    # NaN levels compare False, so they never fill
    lvL = zero if sig.long_level is None else np.asarray(sig.long_level, float)
    lvS = zero if sig.short_level is None else np.asarray(sig.short_level, float)
    tod = b.tod.values.astype(np.int64)
    keep = (tod >= w0 - 5) & (tod <= flat + 5)
    if p["delta"] in REAL_DELTA:
        keep &= b.cvd.notna().values
    kind, k = p["stop"]
    ex, kv = p["exit"]
    c = b.close.values
    O, H, L, C, A = (b[x].values.astype(float) for x in ("open", "high", "low", "close", "atr"))
    oi, side, pnl = simulate(
        O, H, L, C, A, tod, b.day.values.astype(np.int64), keep,
        np.asarray(long, bool), np.asarray(short, bool), sig.mode, lvL, lvS, 3 if sig.mode == STOP else 6,
        1 if kind == "bar" else 0, float(k), {"R": 1, "A": 2}.get(ex, 0), float(kv),
        ex == "L", c < ln, c > ln, float(kv) if ex == "T" else 0.0,
        w0, w1, flat, int(p["max_trades"]), int(p["max_losses"]),
        ins.tick, ins.point_value, ins.commission, limit_through_ticks * ins.tick)
    idx = b.index.values
    rng = (idx[keep][0], idx[keep][-1]) if keep.any() else None
    return idx[oi], side, pnl, rng, len(np.unique(b.day.values[keep & (tod >= w0) & (tod < w1)]))


def evaluate(data: Data, p: dict, override=None) -> dict | None:
    t, _, pnl, rng, days = backtest(data, p, override)
    return split_metrics(t, pnl, rng, days) if rng is not None and len(pnl) else None
