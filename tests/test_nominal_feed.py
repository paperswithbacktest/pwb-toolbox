"""``run_strategy(..., nominal=True)`` gives every feed ``data.nominal``.

The line carries ``nominal_close`` (the price of the date); the strategy keeps
trading on the adjusted close, so the NAV is the one of ``nominal=False``. A
name without a nominal price (an ETF) reads NaN. Runs on the engine the
package is bound to (``PWB_ENGINE``); on a Tradewind without feed lines,
``nominal=True`` stops before loading anything.
"""

import unittest
from unittest import mock

import numpy as np

from pwb import engine
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.backtesting import feeds

from _synthetic import offline, panel, walk


class _Recorder(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.seen = {d._name: [] for d in self.datas}
        self.month = None

    def next(self):
        super().next()
        for d in self.datas:
            self.seen[d._name].append((d.close[0], getattr(d, "nominal", None) is not None and d.nominal[0]))
        today = self.datas[0].datetime.date(0)
        if today.month != self.month:
            self.month = today.month
            for d in self.datas:
                self.order_target_percent(d, target=0.45)


def _panel(n=80):
    rng = np.random.default_rng(7)
    prices = panel({"STK": walk(rng, 50.0, 0.0, 0.01, n), "ETF": walk(rng, 100.0, 0.0, 0.01, n)})
    # a 4-for-1 split at the middle: the nominal price is 4 times the close before it
    factor = np.where(np.arange(n) < n // 2, 4.0, 1.0)
    prices[("STK", "nominal_close")] = prices[("STK", "close")].to_numpy() * factor
    return prices.sort_index(axis=1)


def _run(prices, nominal):
    with offline(prices):
        return be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=_Recorder, strategy_kwargs={},
            symbols=["STK", "ETF"], start_date="2020-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, nominal=nominal,
        )


@unittest.skipUnless(feeds.FEED_EXTRA_LINES, "this engine's feeds take no extra line")
class NominalFeedTest(unittest.TestCase):
    def test_data_nominal_is_the_nominal_close(self):
        prices = _panel()
        strategy = _run(prices, nominal=True)
        stk = np.array(strategy.seen["STK"])
        np.testing.assert_allclose(stk[:, 0], prices[("STK", "close")].to_numpy())
        np.testing.assert_allclose(stk[:, 1], prices[("STK", "nominal_close")].to_numpy())
        # an ETF has no nominal price
        etf = np.array(strategy.seen["ETF"])
        self.assertTrue(np.isnan(etf[:, 1]).all())

    def test_the_nav_does_not_move(self):
        prices = _panel()
        with_line = _run(prices, nominal=True)
        without = _run(prices.drop(columns=[("STK", "nominal_close")]), nominal=False)
        self.assertEqual(with_line.broker.getvalue(), without.broker.getvalue())
        self.assertFalse(any(isinstance(d, feeds.NominalPandasData) for d in without.datas))
        self.assertTrue(all(isinstance(d, feeds.NominalPandasData) for d in with_line.datas))


class NominalEngineGuardTest(unittest.TestCase):
    def test_an_engine_without_feed_lines_refuses_before_loading(self):
        with mock.patch.object(feeds, "FEED_EXTRA_LINES", False), \
             mock.patch.object(be.pwb_ds, "get_pricing", side_effect=AssertionError("loaded")) as loader:
            with self.assertRaisesRegex(RuntimeError, "extra lines"):
                be.run_strategy(
                    indicator_cls=None, indicator_kwargs={}, strategy_cls=_Recorder,
                    strategy_kwargs={}, symbols=["STK"], start_date="2020-01-01", cash=1.0,
                    broker_kwargs={"commission": 0.0}, nominal=True,
                )
        loader.assert_not_called()

    def test_backtrader_always_has_them(self):
        if engine.is_backtrader():
            self.assertTrue(feeds.FEED_EXTRA_LINES)


if __name__ == "__main__":
    unittest.main()
