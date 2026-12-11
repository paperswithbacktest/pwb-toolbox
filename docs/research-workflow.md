# Research workflow smoke test

Run the offline synthetic test from a reviewed Toolbox checkout:

```sh
python -m pytest -q tests/test_research_tradewind.py
```

The test builds synthetic daily OHLCV bars, runs four predeclared momentum
variants through Tradewind with a commission on each fill, aligns their net
return paths, and computes PSR, DSR and CSCV PBO. It also labels events using
triple barriers, constructs meta-labels, fits a fresh illustrative model on
each purged CPCV split, stitches the held-out predictions, and runs each path
through one continuous Tradewind broker. No empirical trading claim follows
from this synthetic fixture. CPCV can fit on future relative dates; reserve
a separate prospective holdout. DSR trial independence is an illustrative
input, not inferred from the four variants.

Numerical modules: [research statistics](research-statistics.md),
[validation](research-validation.md), [overfitting](research-overfitting.md),
[labels, features, sampling and allocation](research-methods.md).
