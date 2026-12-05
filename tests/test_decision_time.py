"""``run_strategy(..., decision_time="15:50")``: daily bars cut at a time of day.

Offline: the daily panel comes from ``_synthetic.offline`` and the minute bars
from a frame built here, given to the harness in place of ``Stocks-1Min-Price``.
"""

import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.backtesting import checks
from pwb.backtesting import decision_time as dt

from _synthetic import offline, panel

DAYS = pd.bdate_range("2015-01-05", periods=30)


def _minute(symbol, days, opens, lasts, scale=1.0, late=None):
    """Three regular-session bars a day plus one before and two after the session's cut.

    09:30 trades at the open, 12:00 at the day's extreme, 15:49 at ``last``;
    15:55 and 16:00 trade at ``late`` (a price the cut must not see), 08:00 at a
    pre-market price it must not see either. ``scale`` divides every price, as
    the unadjusted minute file does before a reverse split.
    """
    rows = []
    for i, day in enumerate(days):
        o, last = opens[i], lasts[i]
        hi, lo = max(o, last) * 1.01, min(o, last) * 0.99
        after = late[i] if late is not None else last * 1.05
        for hhmm, px_o, px_h, px_l, px_c in (
            ("08:00", o * 0.5, o * 0.5, o * 0.5, o * 0.5),
            ("09:30", o, o, o, o),
            ("12:00", o, hi, lo, (hi + lo) / 2),
            ("15:49", last, last, last, last),
            ("15:55", after, after * 1.2, after * 0.8, after),
            ("16:00", after, after, after, after),
        ):
            rows.append({"symbol": symbol, "datetime": f"{day.date()} {hhmm}:00",
                         "adj_open": px_o / scale, "adj_high": px_h / scale,
                         "adj_low": px_l / scale, "adj_close": px_c / scale})
    return pd.DataFrame(rows)


class ParseTest(unittest.TestCase):
    def test_a_time_inside_the_session(self):
        self.assertEqual(dt.parse_decision_time(" 15:50 "), "15:50")
        self.assertEqual(dt.parse_decision_time("16:00"), "16:00")
        for bad in ("09:30", "16:01", "3:50pm", "25:00", "", None):
            with self.assertRaises(ValueError):
                dt.parse_decision_time(bad)

    def test_a_name_outside_the_minute_dataset_is_refused(self):
        dt.check_routes(["SPY", "AAPL"], {"SPY": "ETFs-Daily-Price", "AAPL": "paperswithbacktest/Stocks-Daily-Price"})
        with self.assertRaises(ValueError) as caught:
            dt.check_routes(["SPY", "SPX"], {"SPY": "ETFs-Daily-Price", "SPX": "Indices-Daily-Price"})
        self.assertIn("SPX", str(caught.exception))


class CutTest(unittest.TestCase):
    def test_the_cut_sees_nothing_after_the_time(self):
        days = DAYS[:3]
        m = _minute("A", days, [10.0, 11.0, 12.0], [10.5, 10.8, 12.4], late=[99.0, 99.0, 99.0])
        snaps = dt.snapshot_bars(m, "15:50")
        row = snaps.loc[(days[0], "A")]
        self.assertEqual(row["m_open"], 10.0)  # not the 08:00 pre-market print
        self.assertEqual(row["last"], 10.5)  # the 15:49 bar, not 15:55 or 16:00
        self.assertAlmostEqual(row["high"], 10.5 * 1.01)
        self.assertAlmostEqual(row["low"], 10.0 * 0.99)
        self.assertLess(snaps["high"].max(), 99.0)

    def test_an_unadjusted_minute_file_is_rescaled_by_the_open(self):
        days = DAYS[:4]
        opens = np.array([40.0, 41.0, 42.0, 43.0])
        closes = opens + 0.5
        daily = panel({"A": closes}, start=str(days[0].date()), opens={"A": opens})
        # minute prices four times the adjusted ones on the first two days (before a 1-for-4)
        m = pd.concat([_minute("A", days[:2], opens[:2], opens[:2] + 0.3, scale=0.25),
                       _minute("A", days[2:], opens[2:], opens[2:] + 0.3)])
        cut, info = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        np.testing.assert_allclose(cut[("A", "close")].to_numpy(), opens + 0.3)
        np.testing.assert_allclose(cut[("A", "open")].to_numpy(), opens)
        self.assertEqual(info["cut_bars"], 4)

    def test_a_day_without_a_cut_is_a_hole_and_the_head_is_dropped(self):
        days = DAYS[:5]
        opens = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1, "B": opens + 2}, start=str(days[0].date()))
        m = pd.concat([_minute("A", days[1:], opens[1:], opens[1:] + 0.1),
                       _minute("B", days[2:4], opens[2:4], opens[2:4] + 0.2)])
        cut, info = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        self.assertEqual(cut.index[0], days[1])  # nothing was cut on the first day
        self.assertEqual(info["rows_dropped_before_first_cut"], 1)
        self.assertTrue(np.isnan(cut.loc[days[1], ("B", "close")]))
        self.assertTrue(np.isnan(cut.loc[days[4], ("B", "close")]))
        self.assertEqual(info["bars_without_cut"], 10 - 4 - 2)


class _BuyOnce(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.signal_close = None
        self.fills = []

    def notify_order(self, order):
        if order.status == order.Completed:
            # notified on the following bar: the fill's own date is in ``executed.dt``
            self.fills.append((self.datas[0].num2date(order.executed.dt).date(), order.executed.price))

    def next(self):
        super().next()
        if len(self) == 5:
            self.signal_close = float(self.datas[0].close[0])
            self.signal_date = self.datas[0].datetime.date(0)
            self.order_target_percent(self.datas[0], target=0.5)


def _daily_and_minute(n=30):
    rng = np.random.default_rng(3)
    opens = 50.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(n))
    lasts = opens * (1.0 + 0.002 * rng.standard_normal(n))
    closes = lasts * 1.03  # the official close, ten minutes after the cut
    daily = panel({"ETFX": closes}, start=str(DAYS[0].date()), opens={"ETFX": opens})
    daily.attrs["pwb_routes"] = {"ETFX": "ETFs-Daily-Price"}
    minute = _minute("ETFX", DAYS[:n], opens, lasts, late=closes)
    return daily, minute, opens, lasts, closes


def _run(daily, minute, **kwargs):
    loader = mock.Mock(return_value=minute)
    with offline(daily), mock.patch("pwb.datasets.load_dataset", loader), \
            mock.patch.dict(os.environ, {"PWB_HARNESS_CHECKS": "1"}):
        strategy = be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=_BuyOnce, strategy_kwargs={},
            symbols=["ETFX"], start_date="2015-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, **kwargs,
        )
    return strategy, loader


class RunTest(unittest.TestCase):
    def test_the_order_fills_at_the_cut_it_was_decided_on(self):
        daily, minute, opens, lasts, closes = _daily_and_minute()
        strategy, loader = _run(daily, minute, decision_time="15:50")
        self.assertEqual(loader.call_args.args[0], "Stocks-1Min-Price")
        self.assertIn("start", loader.call_args.kwargs)  # a bounded read, never every month
        i = 4
        self.assertAlmostEqual(strategy.signal_close, lasts[i])  # the strategy saw the cut
        self.assertAlmostEqual(strategy.fills[0][1], lasts[i])  # and filled there, same bar
        report = strategy.run_report["decision_time"]
        self.assertEqual(report["time"], "15:50")
        self.assertEqual(report["cut_bars"], 30)
        execution = {c["id"]: c for c in strategy.run_report["checks"]["items"]}["execution"]
        self.assertEqual(execution["status"], "pass")
        self.assertIn("15:50", execution["summary"])

    def test_without_it_nothing_changes(self):
        daily, minute, opens, lasts, closes = _daily_and_minute()
        strategy, loader = _run(daily, minute)
        loader.assert_not_called()
        self.assertAlmostEqual(strategy.signal_close, closes[4])  # the official close
        self.assertAlmostEqual(strategy.fills[0][1], opens[5])  # filled at the next open
        self.assertIsNone(strategy.run_report["decision_time"])
        execution = {c["id"]: c for c in strategy.run_report["checks"]["items"]}["execution"]
        self.assertEqual(execution["summary"], "signal at close, fill at next open")

    def test_cheat_on_close_without_a_cut_still_fails(self):
        flags = {"coc": True, "coo": False, "decision_time": None}
        journal = {"fills": 3, "same_bar": 3, "unmatched": 0, "examples": [], "exectypes": {"Market": 3}}
        self.assertEqual(checks.check_execution(journal, flags)["status"], "fail")
        flags["decision_time"] = "15:50"
        self.assertEqual(checks.check_execution(journal, flags)["status"], "pass")


if __name__ == "__main__":
    unittest.main()
