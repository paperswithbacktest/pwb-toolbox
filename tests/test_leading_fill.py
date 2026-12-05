"""No price before a series' first real bar, and holes still forward-filled.

Up to 0.2.2 ``run_strategy`` back-filled its panel: before a symbol's first
real bar its feed read that first bar, a price from the future. A strategy
reading a level there (a yield, a rate, a spread) knew a value it could not
have known. ``leading_fill="nan"`` leaves those bars empty; ``"bfill"`` is the
old panel, kept for the transition.
"""

import os
import re
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pwb.backtesting import BaseStrategy, bt
from pwb.backtesting import backtest_engine as be
from pwb.engine import name as engine_name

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


class SizesOnThePrice(BaseStrategy):
    """Buys LATE by ``int(value / close[0])``, as a strategy written around the back-fill.

    On a bar without a price ``int(nan)`` raises: the strategy that crashes in
    the sample (``regime_detection_based_risk_modeling_of_asset_classes``).
    ``always`` -- raise on every bar, whatever the panel.
    """

    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("always", False))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True

    def next(self):
        super().next()
        if self.p.always:
            raise RuntimeError("broken whatever the panel")
        late = self.getdatabyname("LATE")
        if len(late) % 10 == 1:
            size = int(10_000 / late.close[0])
            self.order_target_size(data=late, target=size)


def _run_cls(prices, cls, **kwargs):
    strategy_kwargs = kwargs.pop("strategy_kwargs", {})
    with offline(prices):
        return be.run_strategy(
            indicator_cls=None,
            indicator_kwargs={},
            strategy_cls=cls,
            strategy_kwargs=strategy_kwargs,
            symbols=["OLD", "LATE"],
            start_date="2021-01-04",
            cash=100_000.0,
            broker_kwargs={"commission": 0.0},
            **kwargs,
        )


def _nav(strategy):
    return [row["value"] for row in strategy.log_data]


class FallbackOnExceptionTest(unittest.TestCase):
    """A strategy that raises on the empty bars is re-run once on the back-filled panel."""

    def test_a_crash_under_nan_is_re_run_under_bfill(self):
        prices = _prices()
        with mock.patch("builtins.print") as printed:
            strategy = _run_cls(prices, SizesOnThePrice)
        report = strategy.run_report
        self.assertEqual(report["leading_fill"], "nan")  # what was asked
        self.assertEqual(report["leading_fill_used"], "bfill")  # what ran
        self.assertIn("ValueError", report["leading_fill_error"])
        self.assertEqual(strategy.leading_fill_used, "bfill")
        lines = [" ".join(map(str, c.args)) for c in printed.call_args_list]
        self.assertTrue(
            any("Leading fill" in line and "ValueError" in line for line in lines), lines
        )
        # the run returned is the 0.2.2 one, bar for bar
        old = _run_cls(prices, SizesOnThePrice, leading_fill="bfill")
        self.assertEqual(_nav(strategy), _nav(old))
        self.assertEqual(old.run_report["leading_fill_used"], "bfill")
        self.assertIsNone(old.run_report["leading_fill_error"])
        self.assertGreater(strategy.getposition(strategy.getdatabyname("LATE")).size, 0)

    def test_no_fallback_when_nothing_raises(self):
        strategy = _run(_prices())
        self.assertEqual(strategy.run_report["leading_fill_used"], "nan")
        self.assertIsNone(strategy.run_report["leading_fill_error"])

    def test_one_retry_then_the_exception(self):
        # broken whatever the panel: retried once under "bfill", then it raises
        with mock.patch("builtins.print") as printed, self.assertRaises(RuntimeError):
            _run_cls(_prices(), SizesOnThePrice, strategy_kwargs={"always": True})
        retries = [c for c in printed.call_args_list if "Leading fill" in " ".join(map(str, c.args))]
        self.assertEqual(len(retries), 1)
        # asked for "bfill": no retry at all
        with mock.patch("builtins.print") as printed, self.assertRaises(RuntimeError):
            _run_cls(
                _prices(), SizesOnThePrice, leading_fill="bfill",
                strategy_kwargs={"always": True},
            )
        self.assertFalse(
            [c for c in printed.call_args_list if "Leading fill" in " ".join(map(str, c.args))]
        )


class Smoothed(BaseStrategy):
    """An EMA (recursive) and an SMA (a window) on LATE, recorded on every bar."""

    PERIOD = 5
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        late = self.getdatabyname("LATE")
        self.ema = bt.indicators.EMA(late.close, period=self.PERIOD)
        self.sma = bt.indicators.SMA(late.close, period=self.PERIOD)
        self.rec = []

    def next(self):
        super().next()
        self.rec.append((self.ema[0], self.sma[0]))


def _engine_version() -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", getattr(bt, "__version__", "0"))[:4])


def _smoothing_waits_for_the_first_value() -> bool:
    """Whether the engine's exponential smoothing seeds on a late series' first value.

    tradewind 0.0.5 (tradewind#68) and pwb-backtrader 1.9.78.126 (pwb-backtrader#2).
    Earlier releases, and the original ``backtrader`` (1.9.78.123), seed on the NaN.
    """
    if engine_name() == "tradewind":
        return _engine_version() >= (0, 0, 5)
    return _engine_version() >= (1, 9, 78, 126)


class RecursiveIndicatorTest(unittest.TestCase):
    """What an indicator on a late feed reads under ``"nan"``.

    A window indicator is valid once it has seen ``period`` real bars. A
    recursive one (the EMA) is seeded with the mean of its first ``period``
    values, then computed from the value before. On tradewind >= 0.0.5 and
    pwb-backtrader >= 1.9.78.126 the smoothing waits for the series' first
    value: NaN up to the first bar, then the EMA of the series that starts
    there, valid after ``period`` real bars. On earlier engines the seed is the
    NaN in front and the EMA stays NaN for the whole run.
    """

    def _rec(self, mode):
        strategy = _run_cls(_prices(), Smoothed, leading_fill=mode)
        return np.array(strategy.rec), strategy

    def test_a_window_indicator_recovers_after_period_real_bars(self):
        rec, _ = self._rec("nan")
        sma = rec[:, 1]
        valid = np.flatnonzero(np.isfinite(sma))
        self.assertGreater(len(valid), 0)
        # the bars delivered to next() start once the warm-up is over, so the
        # first finite SMA is the bar whose window holds PERIOD real closes
        offset = len(_prices()) - len(rec)
        self.assertEqual(valid[0] + offset, LATE_FROM + Smoothed.PERIOD - 1)
        self.assertTrue(np.isfinite(sma[valid[0]:]).all())

    def test_a_recursive_indicator_starts_on_the_first_real_bar_under_nan(self):
        if not _smoothing_waits_for_the_first_value():
            self.skipTest(f"{engine_name()} {bt.__version__} seeds the EMA on the leading NaN")
        rec, _ = self._rec("nan")
        ema, sma = rec[:, 0], rec[:, 1]
        offset = len(_prices()) - len(rec)
        valid = np.flatnonzero(np.isfinite(ema))
        self.assertGreater(len(valid), 0)
        first = valid[0]
        # NaN before, valid after PERIOD real closes, as the SMA, and finite from there on
        self.assertEqual(first + offset, LATE_FROM + Smoothed.PERIOD - 1)
        self.assertTrue(np.isfinite(ema[first:]).all())
        # the EMA of the series that starts on LATE's first bar: seeded with the
        # mean of its first PERIOD closes, then the recursion on past closes only
        closes = _prices()[("LATE", "close")].to_numpy()[LATE_FROM:]
        alpha = 2.0 / (Smoothed.PERIOD + 1)
        expected = [closes[: Smoothed.PERIOD].mean()]
        for close in closes[Smoothed.PERIOD:]:
            expected.append(expected[-1] + alpha * (close - expected[-1]))
        self.assertAlmostEqual(ema[first], sma[first], places=12)
        np.testing.assert_allclose(ema[first:], expected[: len(ema) - first], rtol=1e-12)

    def test_a_recursive_indicator_stays_nan_on_an_engine_without_the_fix(self):
        if _smoothing_waits_for_the_first_value():
            self.skipTest(f"{engine_name()} {bt.__version__} waits for the first value")
        rec, _ = self._rec("nan")
        self.assertTrue(np.isnan(rec[:, 0]).all())

    def test_the_back_filled_panel_gives_a_recursive_indicator_a_value_from_the_first_bar(self):
        # the future close, which the smoothing then forgets; on every engine
        old, _ = self._rec("bfill")
        self.assertTrue(np.isfinite(old[:, 0]).all())


class Holder(BaseStrategy):
    """Buys OLD once and holds it through its hole; touches LATE before its first bar."""

    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("retarget", False))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.sizes = {}

    def next(self):
        super().next()
        old, late = self.getdatabyname("OLD"), self.getdatabyname("LATE")
        today = pd.Timestamp(old.datetime.date(0))
        # getposition creates a flat position: backtrader then values it at
        # LATE's close, NaN before its first bar
        self.getposition(late)
        if len(old) == 3 or self.p.retarget:
            self.order_target_percent(data=old, target=0.5)
        self.sizes[today] = self.getposition(old).size


class HeldThroughAHoleTest(unittest.TestCase):
    def test_a_position_held_over_a_hole_keeps_a_finite_flat_value(self):
        prices = _prices()
        hole = [prices.index[i] for i in HOLE]
        for retarget in (False, True):
            runs = {
                mode: _run_cls(
                    prices, Holder, leading_fill=mode, strategy_kwargs={"retarget": retarget}
                )
                for mode in be.LEADING_FILLS
            }
            new, old = runs["nan"], runs["bfill"]
            # LATE's leading gap is not OLD's business: same book, same NAV
            self.assertEqual(_nav(new), _nav(old), retarget)
            self.assertNotIn("OLD", new.listing_audit)
            size = new.sizes[hole[0]]
            self.assertGreater(size, 0)
            for day in hole:
                # the hole is a flat bar at the last close: nothing moves
                self.assertEqual(new.sizes[day], size, (retarget, day))
            self.assertTrue(np.isfinite(_nav(new)).all())


class BacktraderNavGuardTest(unittest.TestCase):
    """A full run on backtrader whose strategy looked at a feed before its first bar."""

    def test_the_nav_stays_finite(self):
        strategy = _run_cls(_prices(), Holder)
        self.assertTrue(np.isfinite(_nav(strategy)).all())
        self.assertTrue(np.isfinite(strategy.broker.getvalue()))

    @unittest.skipUnless(be.bt.__name__ == "backtrader", "backtrader's broker only")
    def test_without_the_guard_backtrader_nav_turns_nan(self):
        with mock.patch.object(be, "_value_held_positions_only", lambda broker: None):
            strategy = _run_cls(_prices(), Holder)
        self.assertTrue(np.isnan(_nav(strategy)).any())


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
