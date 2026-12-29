# Contributing

```bash
pip install -e ".[dev]"
pytest
```

- New setups go in `strategy.py` via `register_setup`. `test_no_lookahead` must cover them, so add them to `SPACE`.
- Changes to fills in `sim.py` need a hand-calculated test.
- Do not commit market data, and only add indicators you wrote yourself or whose license is compatible with MIT.
- Results in issues should state how many configurations were tested and how the control did.
