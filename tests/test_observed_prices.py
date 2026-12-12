"""``run_strategy(extend=False)``: observed prices only, in every price read of the harness.

Cards that wanted no proxy series before an ETF's listing replaced
``pwb.datasets.get_pricing`` from their ``strategy.py`` (papers #891). The argument
replaces that patch; the default is the read of every release before it.
"""

import contextlib
import io
import unittest
from unittest import mock

import numpy as np

import pwb.datasets as pwb_ds
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import panel

N = 30


def _prices():
    rng = np.random.default_rng(11)
    return panel({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))})


class Hold(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True

    def next(self):
        super().next()
        if len(self) == 2:
            self.order_target_percent(self.datas[0], 0.5)


def _run(calls, **kwargs):
    prices = _prices()

    def loader(*args, **kw):
        calls.append(kw)
        return prices.copy()

    with mock.patch.object(pwb_ds, "get_pricing", loader), contextlib.redirect_stdout(io.StringIO()):
        return be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=Hold, strategy_kwargs={},
            symbols=["A"], start_date="2020-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, **kwargs,
        )


class ObservedPricesTest(unittest.TestCase):
    def test_default_reads_the_extended_panel(self):
        calls = []
        s = _run(calls)
        self.assertTrue(calls and all(c["extend"] is True for c in calls))
        self.assertTrue(s.run_report["extend"])

    def test_extend_false_reaches_the_loader(self):
        calls = []
        s = _run(calls, extend=False)
        self.assertTrue(calls and all(c["extend"] is False for c in calls))
        self.assertFalse(s.run_report["extend"])

    def test_same_panel_same_nav(self):
        a = _run([])
        b = _run([], extend=False)
        self.assertEqual([p["value"] for p in a.log_data], [p["value"] for p in b.log_data])

    def test_the_cost_fallback_is_read_the_same_way(self):
        seen = {}

        class Seen(Exception):
            pass

        def schedules(priced, **kw):
            seen.update(kw)
            raise Seen

        broker = mock.Mock()
        with mock.patch.object(be.pwb_bt, "get_cost_schedules", schedules), \
             mock.patch.object(be.pwb_bt, "cost_classes", lambda s: (set(), {})), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(Seen):
                be._apply_per_symbol_commissions(broker, ["A"], "2020-01-01", extend=False)
            self.assertIs(seen.get("extend"), False)
            seen.clear()
            with self.assertRaises(Seen):
                be._apply_per_symbol_commissions(broker, ["A"], "2020-01-01")
            self.assertNotIn("extend", seen)


if __name__ == "__main__":
    unittest.main()
