"""``run_strategy(..., decision_time="15:50")``: daily bars cut at a time of day.

Offline: the daily panel comes from ``_synthetic.offline`` and the minute bars
from a frame built here, given to the harness in place of ``Stocks-1Min-Price``.
One test reads a real shard of the Hub; it runs only with ``PWB_HUB_TESTS=1``.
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


def _minute(symbol, days, opens, lasts, scale=1.0, late=None, last_at="15:49", close_at="16:00"):
    """Regular-session bars plus a pre-market one and two after the cut.

    09:30 trades at the open, 12:00 at the day's extreme, ``last_at`` at
    ``last``; 15:55 and ``close_at`` trade at ``late`` (a price the cut must not
    see), 08:00 at a pre-market price it must not see either. ``scale`` divides
    every price, as the unadjusted minute file does before a reverse split.
    Each bar trades 100 shares.
    """
    rows = []
    for i, day in enumerate(days):
        o, last = opens[i], lasts[i]
        hi, lo = max(o, last) * 1.01, min(o, last) * 0.99
        after = late[i] if late is not None else last * 1.05
        bars = [("08:00", o * 0.5, o * 0.5, o * 0.5, o * 0.5), ("09:30", o, o, o, o),
                ("12:00", o, hi, lo, (hi + lo) / 2), (last_at, last, last, last, last)]
        if close_at == "16:00":
            bars += [("15:55", after, after * 1.2, after * 0.8, after), ("16:00", after, after, after, after)]
        else:
            bars += [(close_at, after, after, after, after)]
        for hhmm, px_o, px_h, px_l, px_c in bars:
            rows.append({"symbol": symbol, "datetime": f"{day.date()} {hhmm}:00",
                         "adj_open": px_o / scale, "adj_high": px_h / scale,
                         "adj_low": px_l / scale, "adj_close": px_c / scale, "volume": 100})
    return pd.DataFrame(rows)


class ParseTest(unittest.TestCase):
    def test_a_time_inside_the_session(self):
        self.assertEqual(dt.parse_decision_time(" 15:50 "), "15:50")
        self.assertEqual(dt.parse_decision_time("16:00"), "16:00")
        for bad in ("09:30", "16:01", "3:50pm", "25:00", "", None):
            with self.assertRaises(ValueError):
                dt.parse_decision_time(bad)
        with self.assertRaises(ValueError):
            dt.parse_max_staleness(0)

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
        self.assertEqual(row["volume"], 300)  # 09:30, 12:00, 15:49: summed to the cut
        self.assertFalse(row["stale"])
        self.assertLess(snaps["high"].max(), 99.0)

    def test_volume_is_summed_to_the_cut_not_blanked(self):
        days = DAYS[:3]
        opens = np.array([10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1}, start=str(days[0].date()), opens={"A": opens})
        daily[("A", "volume")] = 1e6  # the whole day's volume, after the cut
        daily = daily.sort_index(axis=1)
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(_minute("A", days, opens, opens + 0.1), "15:50"))
        # 3 of the session's 4 bars are before the cut. The first day has no day
        # before it to read the daily/minute ratio from: the minutes as they are.
        # Then 3/4 of the day before's 1e6, never of the day's own (after the cut).
        np.testing.assert_allclose(cut[("A", "volume")].to_numpy(), [300.0, 750000.0, 750000.0])

    def test_volume_is_in_the_daily_units_across_an_unadjusted_split(self):
        days = DAYS[:4]
        opens = np.array([40.0, 41.0, 42.0, 43.0])
        daily = panel({"A": opens + 0.5}, start=str(days[0].date()), opens={"A": opens})
        daily[("A", "volume")] = 1000.0  # split-adjusted shares, every day
        daily = daily.sort_index(axis=1)
        # before a 1-for-4: the minute file prices four times higher and counts a
        # quarter of the adjusted shares
        before = _minute("A", days[:2], opens[:2], opens[:2] + 0.3, scale=0.25)
        before["volume"] = 25
        m = pd.concat([before, _minute("A", days[2:], opens[2:], opens[2:] + 0.3)])
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        # 75 raw shares to the cut before, 300 after: no jump at the split
        np.testing.assert_allclose(cut[("A", "volume")].to_numpy(), [300.0, 750.0, 750.0, 750.0])

    def test_without_a_daily_volume_the_minutes_are_kept(self):
        days = DAYS[:2]
        opens = np.array([10.0, 10.0])
        daily = panel({"A": opens + 1}, start=str(days[0].date()), opens={"A": opens})
        daily[("A", "volume")] = np.nan
        daily = daily.sort_index(axis=1)
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(_minute("A", days, opens, opens + 0.1), "15:50"))
        np.testing.assert_allclose(cut[("A", "volume")].to_numpy(), [300.0, 300.0])

    def test_an_unadjusted_minute_file_is_rescaled_by_the_open(self):
        days = DAYS[:4]
        opens = np.array([40.0, 41.0, 42.0, 43.0])
        closes = opens + 0.5
        daily = panel({"A": closes}, start=str(days[0].date()), opens={"A": opens})
        # minute prices four times the adjusted ones on the first two days (before a 1-for-4)
        m = pd.concat([_minute("A", days[:2], opens[:2], opens[:2] + 0.3, scale=0.25),
                       _minute("A", days[2:], opens[2:], opens[2:] + 0.3)])
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        np.testing.assert_allclose(cut[("A", "close")].to_numpy(), opens + 0.3)
        np.testing.assert_allclose(cut[("A", "open")].to_numpy(), opens)
        self.assertEqual(info["cut_bars"], 4)
        self.assertEqual(info["factor_rejected"], 0)

    def test_an_aberrant_factor_rejects_the_day(self):
        days = DAYS[:6]
        opens = np.full(6, 50.0)
        daily = panel({"A": opens + 1}, start=str(days[0].date()), opens={"A": opens})
        m = _minute("A", days, opens, opens + 0.2)
        # a bad first print on day 3: the minute open 9 % above the daily open
        m.loc[(m["datetime"] == f"{days[3].date()} 09:30:00"), "adj_open"] = 50.0 * 1.09
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        self.assertEqual(info["factor_rejected"], 1)
        self.assertEqual(info["factor_rejected_days"], {"A": [str(days[3].date())]})
        self.assertTrue(np.isnan(cut.loc[days[3], ("A", "close")]))
        self.assertIn(days[3], uncut["A"])
        np.testing.assert_allclose(cut.loc[days[4]:, ("A", "close")].to_numpy(), 50.2)

    def test_factors_snap_to_a_split_and_keep_dividends(self):
        idx = pd.bdate_range("2016-11-01", periods=6)
        opens = pd.Series(12.5, index=idx)
        # the minute file prices a quarter of the daily open from day 3 (unadjusted 4-for-1 split)
        m_open = pd.Series([12.5, 12.5, 12.5 * 1.01, 3.125 * 1.01, 3.125 * 1.01, 3.125 * 1.01], index=idx)
        factor, rejected = dt.adjustment_factors(opens, m_open)
        self.assertEqual(rejected, [])
        self.assertAlmostEqual(factor.iloc[2], 1 / 1.01)  # a 1 % step, as a dividend: kept
        self.assertAlmostEqual(factor.iloc[3], 4.0, places=6)  # snapped: the reference (1) times 4
        self.assertAlmostEqual(factor.iloc[5], 4.0 / 1.01, places=6)  # then the day's own ratio again

    def test_a_level_confirmed_the_next_day_is_a_dividend_not_a_bad_print(self):
        idx = pd.bdate_range("2010-12-15", periods=8)
        opens = pd.Series(20.0, index=idx)
        # from day 3 the daily open is 5 % above the minute's: an ex-dividend date
        # of 5 % (above the 2 % tolerance), the level holds afterwards
        m_open = pd.Series([20.0, 20.0, 20.0] + [20.0 / 1.05] * 5, index=idx)
        factor, rejected = dt.adjustment_factors(opens, m_open)
        self.assertEqual(rejected, [idx[3]])  # the day itself: nothing confirms it yet
        np.testing.assert_allclose(factor.iloc[4:].to_numpy(), 1.05)  # confirmed, then kept
        # a single bad print is not confirmed by the day after
        m_bad = pd.Series([20.0, 20.0, 20.0, 20.0 / 1.05, 20.0, 20.0, 20.0, 20.0], index=idx)
        factor, rejected = dt.adjustment_factors(opens, m_bad)
        self.assertEqual(rejected, [idx[3]])
        np.testing.assert_allclose(factor.drop(idx[3]).to_numpy(), 1.0)

    def test_a_stale_cut_is_no_cut(self):
        days = DAYS[:3]
        opens = np.array([10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1}, start=str(days[0].date()))
        m = pd.concat([_minute("A", days[:2], opens[:2], opens[:2] + 0.1),
                       _minute("A", days[2:], opens[2:], opens[2:] + 0.1, last_at="14:30")])
        snaps = dt.snapshot_bars(m, "15:50", max_staleness=30)
        self.assertTrue(snaps.loc[(days[2], "A"), "stale"])  # 14:31 to 15:50: 79 minutes
        self.assertFalse(dt.snapshot_bars(m, "15:50", max_staleness=90).loc[(days[2], "A"), "stale"])
        cut, info, uncut = dt.cut_panel(daily, snaps)
        self.assertEqual(info["stale"], 1)
        self.assertTrue(np.isnan(cut.loc[days[2], ("A", "close")]))
        self.assertEqual(uncut, {"A": {days[2]}})

    def test_a_half_session_is_cut_before_its_own_close(self):
        days = pd.DatetimeIndex(["2015-11-25", "2015-11-27", "2015-11-30"])  # 27 Nov: Black Friday
        opens = np.array([20.0, 20.0, 20.0])
        m = pd.concat([_minute("A", days[[0]], opens[:1], opens[:1] + 0.1),
                       _minute("A", days[[1]], opens[1:2], opens[1:2] + 0.3, last_at="12:49", close_at="12:59",
                               late=[25.0]),
                       _minute("A", days[[2]], opens[2:], opens[2:] + 0.1)])
        snaps = dt.snapshot_bars(m, "15:50")
        row = snaps.loc[(days[1], "A")]
        self.assertTrue(row["early_close"])
        self.assertEqual(row["cut"], "12:50")
        self.assertEqual(row["last"], 20.3)  # the 12:49 bar, not the 12:59 one
        self.assertFalse(row["stale"])
        self.assertFalse(snaps.loc[(days[0], "A"), "early_close"])
        self.assertEqual(dt.cut_on_early_close("16:00"), "13:00")

    def test_a_day_without_a_cut_is_a_hole_and_the_head_is_dropped(self):
        days = DAYS[:5]
        opens = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1, "B": opens + 2}, start=str(days[0].date()))
        m = pd.concat([_minute("A", days[1:], opens[1:], opens[1:] + 0.1),
                       _minute("B", days[2:4], opens[2:4], opens[2:4] + 0.2)])
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        self.assertEqual(cut.index[0], days[1])  # nothing was cut on the first day
        self.assertEqual(info["rows_dropped_before_first_cut"], 1)
        self.assertTrue(np.isnan(cut.loc[days[1], ("B", "close")]))
        self.assertTrue(np.isnan(cut.loc[days[4], ("B", "close")]))
        self.assertEqual(uncut, {"B": {days[1], days[4]}})

    def test_the_minute_file_is_read_one_month_at_a_time(self):
        days = pd.bdate_range("2015-01-26", "2015-02-06")
        full = _minute("A", days, np.full(len(days), 10.0), np.full(len(days), 10.1))
        stamps = pd.to_datetime(full["datetime"])
        calls = []

        def loader(name, symbols, start, end, columns):
            calls.append((start, end))
            keep = (stamps >= pd.Timestamp(start)) & (stamps < pd.Timestamp(end) + pd.Timedelta(days=1))
            return full[keep]

        snaps = dt.load_snapshots(["A"], days[0], days[-1], "15:50", loader=loader)
        self.assertEqual(calls, [("2015-01-26", "2015-01-31"), ("2015-02-01", "2015-02-06")])
        self.assertEqual(len(snaps), len(days))


class _BuyOnce(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("on", 5))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.signal_close = None
        self.fills = []
        self.rejected = 0

    def notify_order(self, order):
        if order.status == order.Completed:
            self.fills.append(order.executed.price)
        elif order.status == order.Rejected:
            self.rejected += 1

    def next(self):
        super().next()
        if len(self) == self.p.on:
            self.signal_close = float(self.datas[0].close[0])
            self.order_target_percent(self.datas[0], target=0.5)


def _daily_and_minute(n=30, stale_day=None):
    rng = np.random.default_rng(3)
    opens = 50.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(n))
    lasts = opens * (1.0 + 0.002 * rng.standard_normal(n))
    closes = lasts * 1.03  # the official close, ten minutes after the cut
    # a second name, cut every day: a session without ETFX's cut is still a bar
    daily = panel({"ETFX": closes, "ETFY": closes}, start=str(DAYS[0].date()),
                  opens={"ETFX": opens, "ETFY": opens})
    daily.attrs["pwb_routes"] = {"ETFX": "ETFs-Daily-Price", "ETFY": "ETFs-Daily-Price"}
    minute = pd.concat([_minute("ETFX", DAYS[:n], opens, lasts, late=closes),
                        _minute("ETFY", DAYS[:n], opens, lasts, late=closes)], ignore_index=True)
    if stale_day is not None:
        day = str(DAYS[stale_day].date())
        moved = (minute["symbol"] == "ETFX") & (minute["datetime"] == f"{day} 15:49:00")
        minute.loc[moved, "datetime"] = f"{day} 11:00:00"
    return daily, minute, opens, lasts, closes


def _run(daily, minute, strategy_kwargs=None, **kwargs):
    stamps = pd.to_datetime(minute["datetime"])

    def load(name, symbols, start, end, columns):
        keep = (stamps >= pd.Timestamp(start)) & (stamps < pd.Timestamp(end) + pd.Timedelta(days=1))
        return minute[keep]

    loader = mock.Mock(side_effect=load)
    with offline(daily), mock.patch("pwb.datasets.load_dataset", loader), \
            mock.patch.dict(os.environ, {"PWB_HARNESS_CHECKS": "1"}):
        strategy = be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=_BuyOnce,
            strategy_kwargs=strategy_kwargs or {},
            symbols=["ETFX", "ETFY"], start_date="2015-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, **kwargs,
        )
    return strategy, loader


class RunTest(unittest.TestCase):
    def test_the_order_fills_at_the_cut_it_was_decided_on(self):
        daily, minute, opens, lasts, closes = _daily_and_minute()
        strategy, loader = _run(daily, minute, decision_time="15:50")
        self.assertEqual(loader.call_args.args[0], "Stocks-1Min-Price")
        self.assertIn("start", loader.call_args.kwargs)  # a bounded read, never every month
        self.assertAlmostEqual(strategy.signal_close, lasts[4])  # the strategy saw the cut
        self.assertAlmostEqual(strategy.fills[0], lasts[4])  # and filled there, same bar
        report = strategy.run_report["decision_time"]
        self.assertEqual(report["time"], "15:50")
        self.assertEqual(report["cut_bars"], 60)
        self.assertEqual(report["max_staleness_minutes"], 30)
        execution = {c["id"]: c for c in strategy.run_report["checks"]["items"]}["execution"]
        self.assertEqual(execution["status"], "pass")
        self.assertIn("15:50", execution["summary"])
        self.assertIn("strategy-loaded daily data are not cut", execution["summary"])

    def test_an_order_on_a_bar_without_a_cut_is_refused(self):
        daily, minute, opens, lasts, closes = _daily_and_minute(stale_day=4)
        strategy, _ = _run(daily, minute, decision_time="15:50")
        self.assertEqual(strategy.fills, [])  # no fill at the previous cut's stale price
        self.assertEqual(strategy.rejected, 1)
        report = strategy.run_report["decision_time"]
        self.assertEqual(report["stale"], 1)
        self.assertEqual(report["refused_orders"]["ETFX"]["orders"], 1)
        relaxed, _ = _run(daily, minute, decision_time="15:50", decision_max_staleness=300)
        # with a 5-hour limit the 12:00 trade is the cut, and the order fills there
        self.assertAlmostEqual(relaxed.fills[0], relaxed.signal_close)
        self.assertNotAlmostEqual(relaxed.fills[0], lasts[3])

    def test_with_the_panel_read_by_period(self):
        # load_period_years cuts the daily read; the minute file stays read one
        # month at a time, bounded, whatever the period: the same run.
        daily, minute, opens, lasts, closes = _daily_and_minute()
        whole, _ = _run(daily, minute, decision_time="15:50")
        asked = []

        def get_pricing(*args, **kwargs):
            asked.append(kwargs.get("period_years"))
            return daily.copy()

        with mock.patch("pwb.datasets.get_pricing", get_pricing):
            stamps = pd.to_datetime(minute["datetime"])
            reads = []

            def load(name, symbols, start, end, columns):
                reads.append((start, end))
                keep = (stamps >= pd.Timestamp(start)) & (stamps < pd.Timestamp(end) + pd.Timedelta(days=1))
                return minute[keep]

            with mock.patch("pwb.datasets.load_dataset", side_effect=load), \
                    mock.patch.dict(os.environ, {"PWB_HARNESS_CHECKS": "1"}):
                by_period = be.run_strategy(
                    indicator_cls=None, indicator_kwargs={}, strategy_cls=_BuyOnce, strategy_kwargs={},
                    symbols=["ETFX", "ETFY"], start_date="2015-01-01", cash=100_000.0,
                    broker_kwargs={"commission": 0.0}, decision_time="15:50", load_period_years=1,
                )
        self.assertEqual(asked, [1])
        self.assertEqual(reads, [("2015-01-05", "2015-01-31"), ("2015-02-01", "2015-02-13")])
        self.assertEqual(by_period.fills, whole.fills)
        self.assertEqual(by_period.run_report["decision_time"], whole.run_report["decision_time"])

    def test_without_it_nothing_changes(self):
        daily, minute, opens, lasts, closes = _daily_and_minute()
        strategy, loader = _run(daily, minute)
        loader.assert_not_called()
        self.assertAlmostEqual(strategy.signal_close, closes[4])  # the official close
        self.assertAlmostEqual(strategy.fills[0], opens[5])  # filled at the next open
        self.assertIsNone(strategy.run_report["decision_time"])
        execution = {c["id"]: c for c in strategy.run_report["checks"]["items"]}["execution"]
        self.assertEqual(execution["summary"], "signal at close, fill at next open")


class CheckTest(unittest.TestCase):
    JOURNAL = {"fills": 3, "same_bar": 3, "unmatched": 0, "examples": [], "exectypes": {"Market": 3}}

    def test_cheat_on_close_without_a_cut_still_fails(self):
        flags = {"coc": True, "coo": False, "decision_time": None}
        self.assertEqual(checks.check_execution(self.JOURNAL, flags)["status"], "fail")
        flags["decision_time"] = "15:50"
        item = checks.check_execution(self.JOURNAL, flags)
        self.assertEqual(item["status"], "pass")
        self.assertIn("strategy-loaded daily data are not cut", item["summary"])

    def test_a_strategy_that_loads_prices_itself_warns(self):
        flags = {"coc": True, "coo": False, "decision_time": "15:50", "loads_daily_data": True}
        item = checks.check_execution(self.JOURNAL, flags)
        self.assertEqual(item["status"], "warn")
        self.assertIn("loads prices itself", item["summary"])
        self.assertTrue(be._loads_daily_data([("s.py", "df = pwb_ds.load_dataset('ETFs-Daily-Price')")]))
        self.assertFalse(be._loads_daily_data([("s.py", "x = d.close[0]")]))


@unittest.skipUnless(os.getenv("PWB_HUB_TESTS") == "1", "reads a real shard of the Hub (PWB_HUB_TESTS=1)")
class HubTimeZoneTest(unittest.TestCase):
    """``Stocks-1Min-Price`` is stamped in New York time: 09:30 opens the session."""

    def test_spy_bars_are_new_york_time(self):
        import pwb.datasets as pwb_ds

        bars = pwb_ds.load_dataset("Stocks-1Min-Price", symbols=["SPY"], start="2015-06-01",
                                   end="2015-06-30", columns=["adj_open", "adj_close", "volume"])
        daily = pwb_ds.load_dataset("ETFs-Daily-Price", symbols=["SPY"], adjust=False)
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.set_index("date").loc["2015-06-01":"2015-06-30"]
        stamp = pd.to_datetime(bars["datetime"])
        hhmm = stamp.dt.strftime("%H:%M")
        day = stamp.dt.normalize()
        regular = bars[(hhmm >= "09:30") & (hhmm < "16:00")].assign(day=day, hhmm=hhmm)
        # 390 regular minutes a day, the busiest minute at the open or the close
        per_day = regular.groupby("day").size()
        self.assertGreaterEqual(per_day.median(), 385)
        busiest = regular.loc[regular.groupby("day")["volume"].idxmax(), "hhmm"]
        self.assertTrue(busiest.isin(["09:30", "15:59"]).mean() > 0.8)
        # the 09:30 bar opens at the official open, the 15:59 bar closes at the official close
        first = regular[regular.hhmm == "09:30"].set_index("day")["adj_open"]
        last = regular[regular.hhmm == "15:59"].set_index("day")["adj_close"]
        ratio_open = (first / daily["open"]).dropna()
        ratio_close = (last / daily["close"]).dropna()
        self.assertLess((ratio_open / ratio_open.median() - 1).abs().median(), 5e-4)
        self.assertLess((ratio_close / ratio_close.median() - 1).abs().median(), 5e-4)


if __name__ == "__main__":
    unittest.main()
