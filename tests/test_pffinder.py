import json

import numpy as np
import pandas as pd
import pytest

import pffinder as pf
from pffinder.cli import main
from pffinder.search import sample
from pffinder.sim import LIMIT, MARKET, STOP, simulate

INS = pf.Instrument("TEST", tick=0.25, point_value=5, commission=3.0)


def sim(bars, sig, side=1, mode=MARKET, level=0.0, slk=2.0, tpmode=1, tpk=1.0, day=None, flat=10_000, through=0.25):
    """Bars are (open, high, low, close); ATR fixed at 1; stop = slk points from entry."""
    O, H, L, C = np.array(bars, float).T
    n = len(O)
    s, z = np.zeros(n, bool), np.zeros(n, bool)
    s[sig] = True
    lv = np.full(n, float(level))
    day = np.zeros(n, np.int64) if day is None else np.array(day, np.int64)
    return simulate(O, H, L, C, np.ones(n), np.arange(n, dtype=np.int64), day, np.ones(n, bool),
                    s if side > 0 else z, s if side < 0 else z, mode, lv, lv, 3, 0, slk, tpmode, tpk,
                    False, z, z, 0.0, 0, 10_000, flat, 9, 9, 0.25, 5.0, 3.0, through)


FLAT = (100, 100, 100, 100)


def test_market_target():
    # entry 100.25, stop 98.25, target 102.25 -> +2 points
    i, d, u = sim([FLAT, FLAT, (100, 101, 99, 101), (101, 103, 101, 102)], 1)
    assert list(i) == [2] and list(d) == [1]
    assert u[0] == pytest.approx(2 * 5 - 3)


def test_target_needs_trade_through():
    _, _, u = sim([FLAT, FLAT, FLAT, (101, 102.25, 101, 101)], 1)
    assert u[0] == pytest.approx((101 - 0.25 - 100.25) * 5 - 3)  # closed at end of data instead


def test_stop_wins_in_same_bar():
    _, _, u = sim([FLAT, FLAT, (100, 105, 95, 100), FLAT], 1)
    assert u[0] == pytest.approx((98.25 - 0.25 - 100.25) * 5 - 3)


def test_gap_through_stop_fills_at_open():
    _, _, u = sim([FLAT, FLAT, FLAT, (90, 91, 89, 90)], 1)
    assert u[0] == pytest.approx((90 - 0.25 - 100.25) * 5 - 3)


def test_short_mirrors_long():
    _, d, u = sim([FLAT, FLAT, FLAT, (99, 99, 97, 98)], 1, side=-1)
    assert d[0] == -1 and u[0] == pytest.approx(7)


def test_limit_touch_is_not_a_fill():
    bars = [FLAT, FLAT, (100, 100, 99, 100), FLAT]
    assert len(sim(bars, 1, mode=LIMIT, level=99)[2]) == 0
    assert len(sim(bars, 1, mode=LIMIT, level=99, through=0.0)[2]) == 1


def test_stop_order_entry_has_slippage():
    _, _, u = sim([FLAT, FLAT, (100, 101, 100, 101), (101, 104, 101, 104)], 1, mode=STOP, level=101)
    assert u[0] == pytest.approx(7)  # entry 101.25, target 103.25


def test_position_never_survives_the_day():
    _, _, u = sim([FLAT, FLAT, FLAT, (150, 151, 149, 150), (150, 151, 149, 150)], 1, day=[0, 0, 0, 1, 1])
    assert len(u) == 1 and u[0] == pytest.approx((100 - 0.25 - 100.25) * 5 - 3)


def test_flat_time():
    _, _, u = sim([FLAT, FLAT, FLAT, FLAT, (101, 101, 101, 101)], 1, flat=3)
    assert u[0] == pytest.approx(-0.5 * 5 - 3)


def test_split_metrics():
    t = pd.date_range("2024-01-01", periods=101, freq="D")
    r = pf.split_metrics(t, np.where(np.arange(101) % 2, 2.0, -1.0), (t[0], t[-1]), 101)
    assert (r["n_IS"], r["n_VAL"], r["n_OOS"]) == (55, 25, 21)
    assert r["pf_IS"] == pytest.approx(2 * 27 / 28, abs=1e-3)
    assert pf.max_drawdown([1, -3, 1]) == -3


@pytest.fixture(scope="module")
def data():
    return pf.Data(pf.synthetic(days=120), INS)


def test_no_lookahead(data):
    """Trades before a cutoff must not change when later bars are removed."""
    cut = data.base.index[int(len(data.base) * 0.7)].normalize()
    part = pf.Data(data.base[data.base.index < cut], INS)
    rng = np.random.default_rng(3)
    for _ in range(80):
        p = sample(rng, data)
        t, _, u, _, _ = pf.backtest(data, p)
        t2, _, u2, _, _ = pf.backtest(part, p)
        m = t < np.datetime64(cut.tz_convert("UTC").tz_localize(None))
        assert np.array_equal(t[m], t2) and np.allclose(u[m], u2), p


def test_random_walk_has_no_gross_edge(data):
    free = pf.Data(data.base, pf.Instrument("FREE", tick=1e-9, point_value=1, commission=0))
    rng, z = np.random.default_rng(5), []
    for _ in range(60):
        u = pf.backtest(free, sample(rng, free))[2]
        if len(u) > 50:
            z.append(u.mean() / (u.std() / np.sqrt(len(u))))
    assert abs(np.mean(z)) < 0.6


def test_cli_roundtrip(tmp_path, data, capsys):
    csv, ins, res = tmp_path / "d.csv", tmp_path / "i.json", tmp_path / "r.jsonl"
    data.base.rename_axis("time").tz_convert("UTC").to_csv(csv)
    ins.write_text(json.dumps({"name": "T", "tick": 0.25, "point_value": 5, "commission": 3}))
    base = [str(csv), "--instrument", str(ins), "--results", str(res), "--min-tpd", "0.2"]
    for mode in ("random", "control", "refine"):
        main(["search", *base, "--mode", mode, "-n", "20", "--seed", "1"])
    main(["report", "--results", str(res), "--min-tpd", "0.2"])
    main(["robust", *base, "--min-pf", "0.3", "--top", "1"])
    out = capsys.readouterr().out
    assert "control" in out and "neighbors" in out


def test_custom_setup(data):
    @pf.register_setup("always_long")
    def _(ctx):
        n = len(ctx.bars)
        return pf.Signal(np.ones(n, bool), np.zeros(n, bool))
    p = {**sample(np.random.default_rng(0), data), "setup": "always_long", "trend": "none", "delta": "none",
         "filter": "none", "stop": ("atr", 1.0)}
    assert set(pf.backtest(data, p)[1]) == {1}
