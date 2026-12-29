# PFfinder

Search intraday futures strategy settings without fooling yourself.

An optimizer always finds something that looks good. PFfinder tests thousands of configurations and only keeps those that also hold up on later data, clearly beat random entries and survive small parameter changes. If nothing does, it says so.

> Research tool, not financial advice. A backtest that passes every check here can still lose money live.

## Install

```bash
pip install git+https://github.com/Mr1sty/pffinder
pffinder demo
```

The demo searches a random walk, where no edge can exist:

```
          tested     IS   +VAL   +OOS     pass
real         897     94     20      8    0.89%
control      798     78     30      9    1.13%

Real signals barely beat random entries: no evidence of an edge.
```

Eight configurations are profitable in all three periods, on pure noise. Without the control you would trade them.

## Use it on your data

You need OHLCV bars (CSV or Parquet; columns `time, open, high, low, close, volume`, optional `delta`) and a small instrument file, see [`examples/mes.json`](examples/mes.json). Check tick size, point value and commission against your own broker.

```bash
pffinder search bars.csv --instrument examples/mes.json --mode random  -n 3000
pffinder search bars.csv --instrument examples/mes.json --mode control -n 3000
pffinder search bars.csv --instrument examples/mes.json --mode refine  -n 1000
pffinder report
pffinder robust bars.csv --instrument examples/mes.json
```

Timestamps without a time zone are read as UTC; change that with `--source-tz`. Bar times must mark the start of the bar.

## How it decides

1. **Split by time.** First 55 % in-sample (IS), next 25 % validation (VAL), last 20 % out-of-sample (OOS). Ranking uses IS only.
2. **Random control.** The same orders, stops, exits and costs with random entries. If real signals do not survive clearly more often, there is no evidence of an edge.
3. **Neighbors.** Each parameter moves one step up and down. A real effect is a plateau, not a spike.
4. **Pessimistic fills.** The stop wins if stop and target fall in the same bar, targets and limits must trade through by a tick, market and stop orders pay one tick of slippage, and positions close the same day.

Report how many configurations you tested. Once you have looked at OOS results and changed something, that data is no longer out-of-sample.

## Use only the validation

The checks work on trades from any backtester:

```python
import pandas as pd
import pffinder as pf

rows = [pf.split_metrics(times, pnl, period=(start, end), trading_days=days)
        for times, pnl in my_backtests]
print(pf.funnel(pd.DataFrame(rows)))
```

## Add your own setup

```python
import pffinder as pf

@pf.register_setup("inside_bar")
def inside_bar(ctx):
    b = ctx.bars
    inside = (b.high < b.high.shift(1)) & (b.low > b.low.shift(1))
    up = b.close > b.open
    return pf.Signal((inside & up).values, (inside & ~up).values)

pf.SPACE["setup"].append("inside_bar")
data = pf.Data.from_file("bars.csv", pf.Instrument("MES", tick=0.25, point_value=5, commission=3.24))
pf.search(data, "results.jsonl", mode="random", n=2000)
```

Signals may only use values known at the close of each bar.

## Built-in search space

EMA, SMA or VWAP line; rejection, stop-order, limit and cross entries; trend, delta, ADX, VWAP and pivot filters; ATR and signal-bar stops; R, ATR, trailing, line and session-end exits. Edit `pffinder.SPACE` to change it.

## Agent skills

[`skills/`](skills) holds four skills for Claude and other agents that read `SKILL.md`:

| Skill | Does |
|---|---|
| `pffinder` | Runs the full search and validation workflow |
| `futures-paper-scout` | Turns academic papers into backtest-ready specs |
| `futures-github-scout` | Screens public repositories and rebuilds their rules |
| `futures-reddit-scout` | Extracts codable rules from Reddit threads |

## Limits

- One position at a time, one contract, bar data only. No tick or order-book simulation.
- VAL and OOS are single chronological blocks, not walk-forward.
- The control tests entries only; it does not correct for every form of multiple testing.

## Contributing

Issues and pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed.
