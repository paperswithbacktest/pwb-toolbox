"""A book that goes through zero: short a name that triples overnight (``tests/test_ruin.py``).

Two names on 60 bars. ``B`` drifts, then gaps from 100 to 300 on bar ``JUMP`` and keeps
rising; ``A`` drifts. From bar 5 the book is 90 % short ``B`` and 50 % long ``A``,
re-targeted every bar, and it also sells one share of ``A`` on every bar -- a sale, which
the cash account accepts whatever the NAV, so an order is open when the ruin bar ends. On the
gap the short loses 2.7 times the capital: the NAV is far below zero at that close.
"""

import numpy as np

from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import offline, panel

N = 60
JUMP = 30


def prices():
    a = 50.0 * np.cumprod(np.full(N, 1.001))
    b = 100.0 * np.cumprod(np.full(N, 1.0005))
    b[JUMP:] = b[JUMP:] * 3.0
    return panel({"A": a, "B": b})


class ShortTheGap(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.sent = 0
        self.refused = 0

    def next(self):
        super().next()
        if len(self) < 5:
            return
        for data, weight in ((self.getdatabyname("B"), -0.9), (self.getdatabyname("A"), 0.5)):
            order = self.order_target_percent(data, weight)
            self.sent += 1
            if order is None:
                self.refused += 1
        self.sell(self.getdatabyname("A"), size=1)


def run(**kwargs):
    kwargs.setdefault("deleverage", False)
    with offline(prices()):
        return be.run_strategy(
            indicator_cls=None,
            indicator_kwargs={},
            strategy_cls=ShortTheGap,
            strategy_kwargs={},
            symbols=["A", "B"],
            start_date="2020-01-01",
            cash=100_000.0,
            broker_kwargs={"commission": 0.0005},
            **kwargs,
        )


def nav(strategy):
    return [row["value"] for row in strategy.log_data]
