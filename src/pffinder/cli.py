"""Command line interface: pffinder search | report | robust | demo."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .data import Data, Instrument, synthetic
from .search import candidates, load_results, params_of, robustness, search
from .strategy import SPACE
from .validate import active, funnel


def report(path, min_tpd: float, min_pf: float, top: int = 10) -> str:
    df = load_results(path)
    if not len(df):
        return "No results yet."
    lines = [f"{'':8} {'tested':>7} {'IS':>6} {'+VAL':>6} {'+OOS':>6} {'pass':>8}"]
    f = {}
    for kind in ("real", "control"):
        f[kind] = x = funnel(active(df[df.kind == kind], min_tpd), min_pf)
        rate = f"{x['pass_rate']:.2%}" if x["tested"] else "-"
        lines.append(f"{kind:8} {x['tested']:7} {x['IS']:6} {x['VAL']:6} {x['OOS']:6} {rate:>8}")
    if not f["control"]["tested"]:
        lines.append("\nNo control runs: the numbers above mean nothing yet. Run --mode control.")
    elif not f["real"]["OOS"]:
        lines.append("\nNo configuration survives all three periods: no evidence of an edge.")
    elif f["real"]["pass_rate"] <= 2 * f["control"]["pass_rate"]:
        lines.append("\nReal signals barely beat random entries: no evidence of an edge.")
    ok = candidates(df, min_tpd, min_pf)
    if len(ok):
        cols = [*SPACE, "tpd_IS", "pf_IS", "pf_VAL", "pf_OOS", "net", "max_dd"]
        lines += [f"\nSurvivors, ranked by IS ({len(ok)} total):", ok[cols].head(top).to_string(index=False)]
    return "\n".join(lines)


def _data(a) -> Data:
    return Data.from_file(a.data, Instrument(**json.loads(Path(a.instrument).read_text())), a.source_tz)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pffinder", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("search", "robust"):
        s = sub.add_parser(name)
        s.add_argument("data", help="CSV or Parquet with OHLCV bars")
        s.add_argument("--instrument", required=True, help="JSON file, see examples/")
        s.add_argument("--source-tz", default="UTC", help="time zone of naive timestamps")
        s.add_argument("--results", default="results.jsonl")
        s.add_argument("--min-tpd", type=float, default=1.0, help="minimum trades per day")
        if name == "search":
            s.add_argument("--mode", choices=["random", "control", "refine"], default="random")
            s.add_argument("-n", type=int)
            s.add_argument("--seconds", type=float)
            s.add_argument("--seed", type=int)
        else:
            s.add_argument("--top", type=int, default=5)
            s.add_argument("--min-pf", type=float, default=1.1)
    s = sub.add_parser("report")
    s.add_argument("--results", default="results.jsonl")
    s.add_argument("--min-tpd", type=float, default=1.0)
    s.add_argument("--min-pf", type=float, default=1.1)
    s = sub.add_parser("demo", help="search a random walk, where no edge exists")
    s.add_argument("-n", type=int, default=1500)
    a = ap.parse_args(argv)

    if a.cmd == "report":
        print(report(a.results, a.min_tpd, a.min_pf))
    elif a.cmd == "search":
        if a.n is None and a.seconds is None:
            a.n = 1000
        print(search(_data(a), a.results, a.mode, a.n, a.seconds, a.seed, a.min_tpd), "configurations written")
    elif a.cmd == "robust":
        data = _data(a)
        ok = candidates(load_results(a.results), a.min_tpd, a.min_pf).head(a.top)
        if not len(ok):
            print("No survivors to check.")
        for _, row in ok.iterrows():
            p = params_of(row)
            r = robustness(data, p)
            print(json.dumps(p))
            print(f"  {r['neighbors']} neighbors, {r['share_above_1']:.0%} with PF > 1, "
                  f"median {r['median_pf']:.2f}, min {r['min_pf']:.2f}")
    else:
        data = Data(synthetic(), Instrument("DEMO", tick=0.25, point_value=5, commission=3.0))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "demo.jsonl"
            search(data, out, "random", n=a.n, seed=1)
            search(data, out, "control", n=a.n, seed=2)
            print(report(out, 0.5, 1.1))


if __name__ == "__main__":
    main()
