"""No price before a series' first real bar, and holes still forward-filled.

Up to 0.2.2 ``run_strategy`` back-filled its panel: before a symbol's first
real bar its feed read that first bar, a price from the future. A strategy
reading a level there (a yield, a rate, a spread) knew a value it could not
have known. ``leading_fill="nan"`` leaves those bars empty; ``"bfill"`` is the
old panel, kept for the transition.
"""

import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import offline, panel

N = 60
LATE_FROM = 20  # LATE's first real bar
HOLE = range(35, 40)  # five bars without a print in OLD


def _prices() -> pd.DataFrame:
    old = 100.0 + np.arange(N, dtype=float)
    old[list(HOLE)] = np.nan
    late = np.full(N, np.nan)
    late[LATE_FROM:] = 3.0 + 0.01 * np.arange(N - LATE_FROM)
    return panel({"OLD": old, "LATE": late}, start="2021-01-04")


class Recorder(BaseStrategy):
    """Records every bar of every feed and what ``is_listed``/``is_tradable`` answer.

    ``target`` -- a weight sent on LATE with ``order_target_percent`` on every
    bar, listed or not, as a strategy that never checks would.
    """

    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("target", 0.0))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.bars = {}
        self.listed = {}
        self.tradable = {}

    def next(self):
        super().next()
        today = pd.Timestamp(self.datas[0].datetime.date(0))
        self.bars[today] = {
            d._name: (d.open[0], d.high[0], d.low[0], d.close[0]) for d in self.datas
        }
        self.listed[today] = {d._name: self.is_listed(d) for d in self.datas}
        self.tradable[today] = {d._name: self.is_tradable(d) for d in self.datas}
        if self.p.target:
            self.order_target_percent(data=self.getdatabyname("LATE"), target=self.p.target)
            self.order_target_percent(data=self.getdatabyname("OLD"), target=self.p.target)


def _run(prices, **kwargs):
    strategy_kwargs = kwargs.pop("strategy_kwargs", {})
    with offline(prices):
        return be.run_strategy(
            indicator_cls=None,
            indicator_kwargs={},
            strategy_cls=Recorder,
            strategy_kwargs=strategy_kwargs,
            symbols=["OLD", "LATE"],
            start_date="2021-01-04",
            cash=100_000.0,
            broker_kwargs={"commission": 0.0},
            **kwargs,
        )


class LateSeriesTest(unittest.TestCase):
    def setUp(self):
        self.prices = _prices()
        self.first = self.prices.index[LATE_FROM]

    def test_no_value_before_the_first_bar(self):
        strategy = _run(self.prices)
        self.assertEqual(strategy.leading_fill, "nan")
        before = [day for day in strategy.bars if day < self.first]
        self.assertEqual(len(before), LATE_FROM)
        for day in before:
            self.assertTrue(all(np.isnan(v) for v in strategy.bars[day]["LATE"]), day)
            self.assertFalse(strategy.listed[day]["LATE"])
            self.assertFalse(strategy.tradable[day]["LATE"])
        real = self.prices["LATE"].dropna()
        for day, row in real.iterrows():
            self.assertEqual(strategy.bars[day]["LATE"], tuple(row[["open", "high", "low", "close"]]))
            self.assertTrue(strategy.listed[day]["LATE"])

    def test_the_back_fill_read_the_future(self):
        # what 0.2.2 did, still there behind the parameter: the first real close,
        # on every bar before it
        strategy = _run(self.prices, leading_fill="bfill")
        future = self.prices.loc[self.first, ("LATE", "close")]
        for day in strategy.bars:
            if day < self.first:
                self.assertEqual(strategy.bars[day]["LATE"][3], future)
                self.assertFalse(strategy.listed[day]["LATE"])  # answered in both modes

    def test_environment_switches_the_mode(self):
        with mock.patch.dict(os.environ, {"PWB_LEADING_FILL": "bfill"}):
            strategy = _run(self.prices)
        self.assertEqual(strategy.leading_fill, "bfill")
        self.assertFalse(np.isnan(strategy.bars[self.prices.index[0]]["LATE"][3]))

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            _run(self.prices, leading_fill="zero")


class HoleTest(unittest.TestCase):
    def test_a_hole_is_still_forward_filled_flat(self):
        prices = _prices()
        last = prices.index[HOLE.start - 1]
        close = prices.loc[last, ("OLD", "close")]
        for mode in be.LEADING_FILLS:
            strategy = _run(prices, leading_fill=mode)
            for i in HOLE:
                day = prices.index[i]
                # a flat bar at the last real close: only the past is copied
                self.assertEqual(strategy.bars[day]["OLD"], (close,) * 4, (mode, day))
                self.assertTrue(strategy.listed[day]["OLD"])
            after = prices.index[HOLE.stop]
            self.assertEqual(
                strategy.bars[after]["OLD"][3], prices.loc[after, ("OLD", "close")]
            )

    def test_the_two_modes_differ_only_before_the_first_bar(self):
        prices = _prices()
        new = _run(prices).bars
        old = _run(prices, leading_fill="bfill").bars
        self.assertEqual(sorted(new), sorted(old))
        first = prices.index[LATE_FROM]
        for day in new:
            if day >= first:
                self.assertEqual(new[day], old[day], day)
            self.assertEqual(new[day]["OLD"], old[day]["OLD"], day)


class OrdersBeforeTheFirstBarTest(unittest.TestCase):
    def test_a_target_without_a_price_is_dropped_not_sized(self):
        prices = _prices()
        runs = {
            mode: _run(prices, leading_fill=mode, strategy_kwargs={"target": 0.4})
            for mode in be.LEADING_FILLS
        }
        new, old = runs["nan"], runs["bfill"]
        # refused before the listing in both modes: dropped by the wrapper under
        # "nan", rejected by the broker under "bfill"
        self.assertEqual(new.listing_audit["LATE"]["orders"], LATE_FROM)
        self.assertEqual(old.listing_audit["LATE"]["orders"], LATE_FROM)
        self.assertNotIn("OLD", new.listing_audit)
        nav_new = [row["value"] for row in new.log_data]
        nav_old = [row["value"] for row in old.log_data]
        self.assertEqual(nav_new, nav_old)
        self.assertGreater(new.getposition(new.getdatabyname("LATE")).size, 0)


class BaseStrategyTest(unittest.TestCase):
    def test_is_tradable_and_is_listed_on_nan(self):
        class Line(list):
            def __getitem__(self, i):
                return list.__getitem__(self, len(self) - 1 + i)

        class Feed:
            def __init__(self, closes):
                self.close = Line(closes)

        nan = float("nan")
        self.assertFalse(BaseStrategy.is_tradable(None, Feed([nan, nan, nan])))
        self.assertFalse(BaseStrategy.is_tradable(None, Feed([nan, 1.0, 2.0])))
        self.assertTrue(BaseStrategy.is_tradable(None, Feed([1.0, 1.5, 2.0])))
        self.assertFalse(BaseStrategy.is_tradable(None, Feed([2.0, 1.5, 2.0])))
        self.assertFalse(BaseStrategy.is_listed(None, Feed([nan, nan, nan])))
        self.assertTrue(BaseStrategy.is_listed(None, Feed([nan, nan, 3.0])))


if __name__ == "__main__":
    unittest.main()
