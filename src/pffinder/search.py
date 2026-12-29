"""Random search, random-entry control, local refinement and robustness checks."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Data
from .strategy import REAL_DELTA, SPACE, evaluate
from .validate import active, survivors


def _valid(p: dict, data: Data) -> dict:
    if p["delta"] in REAL_DELTA and not data.has_delta:
        p["delta"] = "none"
    if p["setup"] == "limit" and p["stop"][0] == "bar":  # signal-bar stop is meaningless for a resting limit
        p["stop"] = ("atr", p["stop"][1] + 0.5)
    return p


def sample(rng, data: Data, space=SPACE) -> dict:
    return _valid({k: v[rng.integers(len(v))] for k, v in space.items()}, data)


def neighbor(p: dict, rng, data: Data, space=SPACE) -> dict:
    """Move two random parameters by one step."""
    q = dict(p)
    for key in rng.choice(list(space), size=2, replace=False):
        v = space[key]
        i = v.index(q[key]) if q[key] in v else 0
        q[key] = v[int(np.clip(i + rng.choice([-1, 1]), 0, len(v) - 1))]
    return _valid(q, data)


def random_entries(rng, n: int, rate: float = 0.03):
    q, up = rng.random(n) < rate, rng.random(n) < 0.5
    return q & up, q & ~up


def load_results(path) -> pd.DataFrame:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    if len(df):
        for k in ("stop", "exit"):
            df[k] = [tuple(x) for x in df[k]]
        df = df.drop_duplicates(subset=[*(k for k in SPACE), "kind"]) if set(SPACE) <= set(df) else df
    return df


def params_of(row, space=SPACE) -> dict:
    p = {k: row[k] for k in space}
    for k in ("len", "max_trades", "max_losses"):
        p[k] = int(p[k])
    p["dev"] = float(p["dev"])
    return p


def search(data: Data, out, mode: str = "random", n: int | None = None, seconds: float | None = None,
           seed: int | None = None, min_tpd: float = 1.0, space=SPACE) -> int:
    """Test configurations and append them to ``out`` (JSON lines). Returns how many were written."""
    if mode not in ("random", "control", "refine"):
        raise ValueError(f"unknown mode {mode!r}")
    if n is None and seconds is None:
        raise ValueError("give n or seconds")
    rng, out = np.random.default_rng(seed), Path(out)
    seeds = []
    if mode == "refine":
        df = load_results(out)
        df = df[(df.kind == "real") & (df.tpd_IS >= min_tpd)].sort_values("pf_IS", ascending=False).head(40)
        seeds = [params_of(r, space) for _, r in df.iterrows()]
        if not seeds:
            raise ValueError("nothing to refine: run a random search first")
    t0, tried, written = time.time(), 0, 0
    with open(out, "a") as f:
        while (n is None or tried < n) and (seconds is None or time.time() - t0 < seconds):
            tried += 1
            override = None
            if mode == "refine":
                p = neighbor(seeds[rng.integers(len(seeds))], rng, data, space)
            else:
                p = sample(rng, data, space)
            if mode == "control":
                p["delta"] = "none"
                override = random_entries(rng, len(data.bars(p["tf"])))
            r = evaluate(data, p, override)
            if r is None:
                continue
            f.write(json.dumps({**p, "kind": "control" if mode == "control" else "real", **r}) + "\n")
            written += 1
    return written


def robustness(data: Data, p: dict, space=SPACE) -> dict:
    """Shift every parameter by one step in both directions and collect the profit factors."""
    pf = []
    for key, v in space.items():
        if p[key] not in v:
            continue
        i = v.index(p[key])
        for j in (i - 1, i + 1):
            if 0 <= j < len(v):
                q = {**p, key: v[j]}
                if q["delta"] in REAL_DELTA and not data.has_delta:
                    continue
                r = evaluate(data, q)
                if r and not np.isnan(r["pf"]):
                    pf.append(r["pf"])
    pf = np.array(pf)
    if not len(pf):
        return {"neighbors": 0, "share_above_1": float("nan"), "median_pf": float("nan"), "min_pf": float("nan")}
    return {"neighbors": len(pf), "share_above_1": float((pf > 1).mean()),
            "median_pf": float(np.median(pf)), "min_pf": float(pf.min())}


def candidates(df: pd.DataFrame, min_tpd: float = 1.0, min_pf: float = 1.1) -> pd.DataFrame:
    return survivors(active(df[df.kind == "real"], min_tpd), min_pf)
