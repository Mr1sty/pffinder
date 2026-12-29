"""PFfinder: search intraday strategy settings without fooling yourself."""
from .data import Data, Instrument, load_ohlcv, synthetic
from .search import candidates, load_results, robustness, search
from .strategy import SPACE, Context, Signal, backtest, evaluate, register_setup
from .validate import active, funnel, max_drawdown, profit_factor, split_metrics, survivors

__version__ = "0.1.0"
__all__ = ["Data", "Instrument", "load_ohlcv", "synthetic", "candidates", "load_results", "robustness", "search",
           "SPACE", "Context", "Signal", "backtest", "evaluate", "register_setup",
           "active", "funnel", "max_drawdown", "profit_factor", "split_metrics", "survivors"]
