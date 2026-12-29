"""Validation helpers. Independent of the simulator: feed them trades from any backtester."""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = ("IS", "VAL", "OOS")


def profit_factor(pnl, min_trades: int = 20) -> float:
    """Gross profit / gross loss; NaN when there are too few trades to say anything."""
    pnl = np.asarray(pnl, float)
    loss = -pnl[pnl <= 0].sum()
    return float(pnl[pnl > 0].sum() / loss) if loss > 0 and len(pnl) >= min_trades else float("nan")


def max_drawdown(pnl) -> float:
    eq = np.r_[0.0, np.cumsum(np.asarray(pnl, float))]
    return float((eq - np.maximum.accumulate(eq)).min())


def split_metrics(times, pnl, period, trading_days: int, split=(0.55, 0.80), min_trades: int = 20) -> dict:
    """Metrics per chronological period: IS (first 55 %), VAL (next 25 %), OOS (last 20 %).

    times: entry time per trade; pnl: net result per trade;
    period: (start, end) of the tested data, not of the trades.
    """
    t, u = pd.DatetimeIndex(times), np.asarray(pnl, float)
    if len(t) != len(u):
        raise ValueError("times and pnl differ in length")
    t0, t1 = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    s1, s2 = t0 + (t1 - t0) * split[0], t0 + (t1 - t0) * split[1]
    which = np.where(t < s1, 0, np.where(t < s2, 1, 2))
    share = (split[0], split[1] - split[0], 1 - split[1])
    r = {}
    for k, name in enumerate(PERIODS):
        x = u[which == k]
        r[f"n_{name}"] = len(x)
        r[f"tpd_{name}"] = round(len(x) / max(1.0, trading_days * share[k]), 3)
        r[f"pf_{name}"] = round(profit_factor(x, min_trades), 3)
        r[f"wr_{name}"] = round(float((x > 0).mean() * 100), 1) if len(x) else float("nan")
        r[f"net_{name}"] = round(float(x.sum()), 2)
    r.update(n=len(u), pf=round(profit_factor(u, min_trades), 3), net=round(float(u.sum()), 2),
             max_dd=round(max_drawdown(u), 2))
    return r


def active(df: pd.DataFrame, min_tpd: float = 1.0) -> pd.DataFrame:
    """Keep configurations that trade often enough in every period."""
    return df[(df.tpd_IS >= min_tpd) & (df.tpd_VAL >= 0.8 * min_tpd) & (df.tpd_OOS >= 0.8 * min_tpd)]


def survivors(df: pd.DataFrame, min_pf: float = 1.1) -> pd.DataFrame:
    """Configurations above ``min_pf`` in all periods, ranked by IS only."""
    return df[(df.pf_IS > min_pf) & (df.pf_VAL > min_pf) & (df.pf_OOS > min_pf)].sort_values("pf_IS", ascending=False)


def funnel(df: pd.DataFrame, min_pf: float = 1.1) -> dict:
    """How many configurations survive IS, then VAL, then OOS."""
    a = df[df.pf_IS > min_pf]
    b = a[a.pf_VAL > min_pf]
    c = b[b.pf_OOS > min_pf]
    return {"tested": len(df), "IS": len(a), "VAL": len(b), "OOS": len(c),
            "pass_rate": len(c) / len(df) if len(df) else float("nan")}
