"""``run_strategy(..., decision_time="15:50")``: daily bars cut at a time of day.

Offline: the daily panel comes from ``_synthetic.offline`` and the minute bars
from a frame built here, given to the harness in place of ``Stocks-1Min-Price``.
One test reads a real shard of the Hub; it runs only with ``PWB_HUB_TESTS=1``.
"""

import contextlib
import os
import tempfile
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pwb.backtesting import backtest_engine as be
from pwb.backtesting import checks
from pwb.backtesting import decision_time as dt
import pwb.datasets as pwb_ds
from pwb.datasets import session_lag

from _decision_time_strategies import _BuyOnce
from _peek_strategy import _PeekAtTheClose, _index_closes
from _synthetic import offline, panel

DAYS = pd.bdate_range("2015-01-05", periods=30)


def _rows(stamps, start, end):
    """``load_dataset``'s window: a bare date covers its day, a bound with a time is taken as written."""
    hi = pd.Timestamp(end)
    upper = stamps < hi + pd.Timedelta(days=1) if len(str(end)) == 10 else stamps <= hi
    return (stamps >= pd.Timestamp(start)) & upper


def _rows_only():
    """No shard to read locally (a showcase key): the minute bars go through ``load_dataset``."""
    return mock.patch.object(pwb_ds, "shard_sources", lambda *a, **k: None)


def _sessions(days):
    return [(f"{d.date()} 09:30:00", f"{d.date()} 15:59:59") for d in days]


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

    def test_a_name_without_any_minute_bar_leaves_the_panel_instead_of_an_error(self):
        # an S&P 500 member gone before 2010: in the daily panel, never in the minute file
        days = DAYS[:3]
        opens = np.array([10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1, "GONE": opens + 2}, start=str(days[0].date()))
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(_minute("A", days, opens, opens + 0.1), "15:50"))
        # no feed of holes (the engine refuses one) and no full-day daily bars: it leaves the panel
        self.assertEqual(list(cut.columns.levels[0]), ["A"])
        self.assertEqual(info["names_without_cut"], ["GONE"])
        self.assertNotIn("GONE", uncut)
        self.assertEqual(info["no_minute_bar"], 3)
        self.assertTrue(cut[("A", "close")].notna().all())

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

    def test_the_minute_file_is_read_one_session_at_a_time(self):
        days = pd.bdate_range("2015-01-26", "2015-02-06")
        full = _minute("A", days, np.full(len(days), 10.0), np.full(len(days), 10.1))
        stamps = pd.to_datetime(full["datetime"])
        calls = []

        def loader(name, symbols, start, end, columns):
            calls.append((start, end))
            keep = _rows(stamps, start, end)
            return full[keep]

        snaps = dt.load_snapshots(["A"], days[0], days[-1], "15:50", loader=loader)
        self.assertEqual(calls, _sessions(days))  # one regular session a read, weekdays only
        self.assertEqual(len(snaps), len(days))

    def test_a_month_read_a_session_at_a_time_gives_the_same_result(self):
        # November 2015 holds Black Friday (an early close): a window holds whole
        # days, so the rule sees every name of the day either way
        days = pd.bdate_range("2015-11-02", "2015-11-30")
        opens = np.linspace(10.0, 12.0, len(days))
        frames = []
        for symbol, scale in (("A", 1.0), ("B", 2.0)):
            for day, o in zip(days, opens):
                friday = day == pd.Timestamp("2015-11-27")
                frames.append(_minute(symbol, [day], [o * scale], [o * scale + 0.1],
                                      last_at="12:49" if friday else "15:49",
                                      close_at="12:59" if friday else "16:00"))
        full = pd.concat(frames, ignore_index=True)
        stamps = pd.to_datetime(full["datetime"])
        calls = []

        def loader(name, symbols, start, end, columns):
            calls.append((start, end))
            keep = _rows(stamps, start, end)
            return full[keep]

        snaps = dt.load_snapshots(["A", "B"], days[0], days[-1], "15:50", loader=loader)
        self.assertEqual(calls, _sessions(days))
        whole = dt.snapshot_bars(full, "15:50")
        pd.testing.assert_frame_equal(snaps, whole)
        self.assertEqual(snaps.loc[(pd.Timestamp("2015-11-27"), "B"), "cut"], "12:50")
        self.assertEqual(int(snaps["early_close"].sum()), 2)
        # the default route: the month's shard fetched once, read a session at a time
        with tempfile.TemporaryDirectory() as tmp:
            shard = os.path.join(tmp, "train-2015-11.parquet")
            full.to_parquet(shard, index=False)
            asked = []

            def sources(path, start, end, **kwargs):
                asked.append((path, start, end))
                return [shard]

            with mock.patch.object(pwb_ds, "shard_sources", sources):
                from_shard = dt.load_snapshots(["A", "B"], days[0], days[-1], "15:50")
        self.assertEqual(asked, [("Stocks-1Min-Price", "2015-11-02", "2015-11-30")])
        pd.testing.assert_frame_equal(from_shard, whole)

    def test_string_and_datetime_stamps_give_the_same_cut(self):
        days = DAYS[:3]
        m = _minute("A", days, [10.0, 11.0, 12.0], [10.5, 10.8, 12.4], late=[99.0, 99.0, 99.0])
        typed = m.assign(datetime=pd.to_datetime(m["datetime"]))
        pd.testing.assert_frame_equal(dt.snapshot_bars(m, "15:50"), dt.snapshot_bars(typed, "15:50"))


def _month_of_two_names():
    """November 2015 (Black Friday, an early close), two names, as one minute frame."""
    days = pd.bdate_range("2015-11-02", "2015-11-30")
    opens = np.linspace(10.0, 12.0, len(days))
    frames = []
    for symbol, scale in (("A", 1.0), ("B", 2.0)):
        for day, o in zip(days, opens):
            friday = day == pd.Timestamp("2015-11-27")
            frames.append(_minute(symbol, [day], [o * scale], [o * scale + 0.1],
                                  last_at="12:49" if friday else "15:49",
                                  close_at="12:59" if friday else "16:00"))
    return days, pd.concat(frames, ignore_index=True)


class MemoryLayoutTest(unittest.TestCase):
    """0.2.14: the same values, held with fewer copies."""

    def _shard(self, tmp, full):
        shard = os.path.join(tmp, "train-2015-11.parquet")
        full.to_parquet(shard, index=False)
        return lambda path, start, end, **kwargs: [shard]

    def test_the_child_process_reads_what_this_process_reads(self):
        days, full = _month_of_two_names()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pwb_ds, "shard_sources", self._shard(tmp, full)):
                with mock.patch.dict(os.environ, {"PWB_DECISION_TIME_CHILD": "0"}):
                    here = dt.load_snapshots(["A", "B"], days[0], days[-1], "15:50")
                with mock.patch.object(dt, "_read_in_child", wraps=dt._read_in_child) as child:
                    there = dt.load_snapshots(["A", "B"], days[0], days[-1], "15:50")
        self.assertEqual(child.call_count, 1)
        pd.testing.assert_frame_equal(there, here)
        pd.testing.assert_frame_equal(there, dt.snapshot_bars(full, "15:50"))
        self.assertEqual(there.loc[(pd.Timestamp("2015-11-27"), "B"), "cut"], "12:50")

    def test_one_child_a_month_gives_the_same_frame(self):
        days, november = _month_of_two_names()
        october = pd.bdate_range("2015-10-26", "2015-10-30")
        frames = [_minute(symbol, october, np.full(len(october), 9.0), np.full(len(october), 9.1))
                  for symbol in ("A", "B")]
        full = pd.concat(frames + [november], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            shards = {}
            for month, part in (("2015-10", pd.concat(frames, ignore_index=True)), ("2015-11", november)):
                shards[month] = os.path.join(tmp, f"train-{month}.parquet")
                part.to_parquet(shards[month], index=False)
            sources = lambda path, start, end, **kwargs: [shards[start[:7]]]  # noqa: E731
            with mock.patch.object(pwb_ds, "shard_sources", sources), mock.patch.object(dt, "CHILD_MONTHS", 1):
                with mock.patch("subprocess.run", wraps=__import__("subprocess").run) as run:
                    snaps = dt.load_snapshots(["A", "B"], october[0], days[-1], "15:50")
        self.assertEqual(run.call_count, 2)
        pd.testing.assert_frame_equal(snaps, dt.snapshot_bars(full, "15:50"))

    def test_an_orphaned_child_removes_its_folder_and_stops(self):
        # the run that started the child was killed: its ``finally`` never ran
        days, full = _month_of_two_names()
        with tempfile.TemporaryDirectory() as tmp:
            shard = os.path.join(tmp, "train-2015-11.parquet")
            full.to_parquet(shard, index=False)
            folder = os.path.join(tmp, "pwb-decision-time-x")
            os.mkdir(folder)
            import pickle
            import subprocess

            plan = [([(a, b) for a, b in dt._sessions(days[0], days[-1])], [shard])]
            with open(os.path.join(folder, "plan.pkl"), "wb") as fh:
                pickle.dump({"plan": plan, "symbols": ["A", "B"], "at": "15:50", "max_staleness": 30}, fh)
            root = os.path.dirname(os.path.dirname(os.path.abspath(dt.__file__)))
            root = os.path.dirname(root)
            code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                    "from pwb.backtesting.decision_time import _child_main; "
                    "_child_main(sys.argv[2], 0, int(sys.argv[3]))")
            # the "parent" named is a process that has exited (and was reaped): the run that
            # started the child is gone
            gone = subprocess.Popen([sys.executable, "-c", "pass"])
            gone.wait()
            done = subprocess.run([sys.executable, "-c", code, root, folder, str(gone.pid)], check=False)
            self.assertEqual(done.returncode, 0)
            self.assertFalse(os.path.exists(folder))

    def test_a_launcher_between_the_run_and_the_child_is_not_an_orphan(self):
        # the named parent is alive (this process) but is not the child's parent, as when a
        # shell wrapper without ``exec`` sits between them: the child must not stop
        days, full = _month_of_two_names()
        with tempfile.TemporaryDirectory() as tmp:
            shard = os.path.join(tmp, "train-2015-11.parquet")
            full.to_parquet(shard, index=False)
            folder = os.path.join(tmp, "pwb-decision-time-y")
            os.mkdir(folder)
            import pickle
            import subprocess

            plan = [([(a, b) for a, b in dt._sessions(days[0], days[-1])], [shard])]
            with open(os.path.join(folder, "plan.pkl"), "wb") as fh:
                pickle.dump({"plan": plan, "symbols": ["A", "B"], "at": "15:50", "max_staleness": 30}, fh)
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(dt.__file__))))
            code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                    "from pwb.backtesting.decision_time import _child_main; "
                    "_child_main(sys.argv[2], 0, int(sys.argv[3]))")
            # a ``sh -c`` without ``exec`` is the child's parent; this process is the named run
            done = subprocess.run(["/bin/sh", "-c", f'"{sys.executable}" -c "$0" "$1" "$2" "$3"; exit $?',
                                   code, root, folder, str(os.getpid())], check=False)
            self.assertEqual(done.returncode, 0)
            self.assertTrue(os.path.exists(os.path.join(folder, "arrays.pkl")))

    def test_stale_folders_of_a_killed_run_are_removed(self):
        import time

        old = tempfile.mkdtemp(prefix="pwb-decision-time-")
        fresh = tempfile.mkdtemp(prefix="pwb-decision-time-")
        try:
            os.utime(old, (time.time() - 2 * dt.STALE_FOLDER_SECONDS,) * 2)
            dt._remove_stale_folders()
            self.assertFalse(os.path.exists(old))
            self.assertTrue(os.path.exists(fresh))
        finally:
            import shutil

            shutil.rmtree(old, ignore_errors=True)
            shutil.rmtree(fresh, ignore_errors=True)

    def test_a_failed_child_falls_back_to_the_read_in_this_process(self):
        days, full = _month_of_two_names()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pwb_ds, "shard_sources", self._shard(tmp, full)):
                with mock.patch.object(dt, "_read_in_child", side_effect=RuntimeError("no child")):
                    snaps = dt.load_snapshots(["A", "B"], days[0], days[-1], "15:50")
        pd.testing.assert_frame_equal(snaps, dt.snapshot_bars(full, "15:50"))

    def test_without_local_shards_nothing_goes_to_a_child(self):
        days = pd.bdate_range("2015-01-26", "2015-01-30")
        full = _minute("A", days, np.full(len(days), 10.0), np.full(len(days), 10.1))
        stamps = pd.to_datetime(full["datetime"])
        with _rows_only(), mock.patch.object(dt, "_read_in_child") as child:
            snaps = dt.load_snapshots(["A"], days[0], days[-1], "15:50",
                                      loader=lambda name, symbols, start, end, columns:
                                      full[_rows(stamps, start, end)])
        child.assert_not_called()
        self.assertEqual(len(snaps), len(days))

    def test_the_cut_panel_is_laid_out_in_columns_on_its_own_index(self):
        days = DAYS[:5]
        opens = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1, "GONE": opens + 2, "B": opens + 3}, start=str(days[0].date()))
        m = pd.concat([_minute("A", days, opens, opens + 0.1), _minute("B", days, opens, opens + 0.2)])
        cut, info, uncut = dt.cut_panel(daily, dt.snapshot_bars(m, "15:50"))
        values = cut.to_numpy(copy=False)
        self.assertTrue(values.flags.f_contiguous)  # _reindex_panel keeps it without a copy
        self.assertFalse(np.shares_memory(np.asarray(cut.index.asi8), np.asarray(daily.index.asi8)))
        self.assertEqual(list(cut.columns.levels[0]), ["A", "B"])
        for name in ("A", "B"):
            for field in cut[name].columns:
                np.testing.assert_array_equal(cut[(name, field)].to_numpy(), cut[name][field].to_numpy())

    def test_the_holes_can_be_kept_as_dates_and_refused_the_same(self):
        days = DAYS[:5]
        opens = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        daily = panel({"A": opens + 1, "B": opens + 2}, start=str(days[0].date()))
        m = pd.concat([_minute("A", days[1:], opens[1:], opens[1:] + 0.1),
                       _minute("B", days[2:4], opens[2:4], opens[2:4] + 0.2)])
        snaps = dt.snapshot_bars(m, "15:50")
        _, _, as_sets = dt.cut_panel(daily, snaps)
        _, _, as_dates = dt.cut_panel(daily, snaps, compact=True)
        self.assertEqual(as_sets, {"B": {days[1], days[4]}})
        self.assertEqual({k: set(v) for k, v in as_dates.items()}, as_sets)
        self.assertIsInstance(as_dates["B"], pd.DatetimeIndex)
        for holes in (as_sets, as_dates):
            broker = mock.Mock()
            accepted = []
            broker.submit = lambda order, check=True: accepted.append(order) or order
            audit = dt.refuse_uncut(broker, holes)
            for day in days:
                order = mock.Mock()
                order.data._name = "B"
                order.data.datetime.date.return_value = day.date()
                broker.submit(order)
            self.assertEqual(len(accepted), 3)
            self.assertEqual(audit["B"]["orders"], 2)
            self.assertEqual((audit["B"]["first"], audit["B"]["last"]), (days[1].date(), days[4].date()))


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
        keep = _rows(stamps, start, end)
        return minute[keep]

    loader = mock.Mock(side_effect=load)
    with offline(daily), mock.patch("pwb.datasets.load_dataset", loader), _rows_only(), \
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
        self.assertIn("strategy-loaded daily data are lagged one session", execution["summary"])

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
                keep = _rows(stamps, start, end)
                return minute[keep]

            with mock.patch("pwb.datasets.load_dataset", side_effect=load), _rows_only(), \
                    mock.patch.dict(os.environ, {"PWB_HARNESS_CHECKS": "1"}):
                by_period = be.run_strategy(
                    indicator_cls=None, indicator_kwargs={}, strategy_cls=_BuyOnce, strategy_kwargs={},
                    symbols=["ETFX", "ETFY"], start_date="2015-01-01", cash=100_000.0,
                    broker_kwargs={"commission": 0.0}, decision_time="15:50", load_period_years=1,
                )
        self.assertEqual(asked, [1])
        self.assertEqual(reads, _sessions(pd.bdate_range("2015-01-05", "2015-02-13")))
        self.assertEqual(by_period.fills, whole.fills)
        self.assertEqual(by_period.run_report["decision_time"], whole.run_report["decision_time"])

    def test_a_name_without_minute_bars_runs_without_its_feed(self):
        daily, minute, opens, lasts, closes = _daily_and_minute()
        minute = minute[minute["symbol"] == "ETFX"]  # ETFY: daily bars, no minute bar
        strategy, _ = _run(daily, minute, decision_time="15:50")
        self.assertEqual([d._name for d in strategy.datas], ["ETFX"])
        self.assertAlmostEqual(strategy.fills[0], lasts[4])
        self.assertEqual(strategy.run_report["decision_time"]["names_without_cut"], ["ETFY"])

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
        self.assertIn("strategy-loaded daily data are lagged one session", item["summary"])

    def test_a_strategy_that_loads_prices_itself_warns(self):
        flags = {"coc": True, "coo": False, "decision_time": "15:50", "loads_daily_data": True}
        item = checks.check_execution(self.JOURNAL, flags)
        self.assertEqual(item["status"], "warn")
        self.assertIn("loads data itself", item["summary"])
        self.assertTrue(be._loads_daily_data([("s.py", "df = pwb_ds.load_dataset('ETFs-Daily-Price')")]))
        self.assertFalse(be._loads_daily_data([("s.py", "x = d.close[0]")]))


def _peek_market(n=40):
    """A stock whose last ten minutes (cut to close) carry on overnight, and an index on its close.

    The cut (15:49 bar) trades at the open, the close is ``e`` away from it
    (signs alternating), and the next day opens at that close.
    """
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2015-01-05", periods=n)
    e = (0.01 + 0.02 * rng.random(n)) * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    opens, closes = np.empty(n), np.empty(n)
    price = 50.0
    for i in range(n):
        opens[i] = price
        closes[i] = price * (1.0 + e[i])
        price = closes[i]
    lasts = opens.copy()
    daily = panel({"ETFX": closes}, start=str(days[0].date()), opens={"ETFX": opens})
    daily.attrs["pwb_routes"] = {"ETFX": "ETFs-Daily-Price"}
    minute = _minute("ETFX", days, opens, lasts, late=closes)
    index = pd.DataFrame({"symbol": "IDX", "date": days.date, "open": opens, "high": np.fmax(opens, closes),
                          "low": np.fmin(opens, closes), "close": closes})
    return daily, minute, index


def _run_peek(at, lag=True, strategy_kwargs=None, before=None):
    daily, minute, index = _peek_market()
    stamps = pd.to_datetime(minute["datetime"])

    def load_minute(symbols, start, end, loader=None):
        keep = _rows(stamps, start, end)
        return minute[keep]

    def read(name, split, hf_token, symbols=None, **kwargs):
        assert name == "Indices-Daily-Price", name
        return index.copy()

    environ = {"PWB_HARNESS_CHECKS": "1", "HF_ACCESS_TOKEN": "offline"}
    patches = [offline(daily), mock.patch.object(dt, "load_minute", load_minute), _rows_only(),
               mock.patch.object(pwb_ds, "_load_dataset_from_hf", read),
               mock.patch.dict(os.environ, environ)]
    if not lag:
        # the releases before 0.2.10: the strategy's reads were not lagged
        patches.append(mock.patch.object(session_lag, "lag_value", lambda value: (value, "none")))
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        os.environ.pop("PWB_API_KEY", None)
        kwargs = dict(strategy_kwargs or {})
        if before is not None:
            kwargs["index_close"] = before()
        strategy = be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=_PeekAtTheClose, strategy_kwargs=kwargs,
            symbols=["ETFX"], start_date="2015-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, decision_time=at,
        )
    execution = {c["id"]: c for c in strategy.run_report["checks"]["items"]}["execution"]
    return strategy.broker.getvalue(), execution, strategy


class StrategyLoadedDailyDataTest(unittest.TestCase):
    """The pilot of 11 Dec. 2026: a strategy reading the day's VIX or SPX close beat its 16:00 control."""

    def setUp(self):
        session_lag.clear_journal()  # the reads of the tests before are not this test's

    def tearDown(self):
        session_lag.clear_journal()  # nor this test's reads the next test's

    def test_a_series_loaded_once_still_fails_the_check_of_every_later_run(self):
        kept = {}

        def before():
            kept.setdefault("series", _index_closes())
            return kept["series"]

        statuses = [_run_peek(at, before=before)[1]["status"] for at in ("15:50", "15:50", "16:00")]
        self.assertEqual(statuses, ["fail", "fail", "fail"])
        session_lag.clear_journal()
        self.assertEqual(_run_peek("15:50")[1]["status"], "warn")  # a run that loads its data itself

    def test_a_read_of_another_file_counts_against_the_next_run_only(self):
        # a read made by some other code (a notebook cell, a helper) before a run is reported once
        loader = session_lag.lag_strategy_reads("load_dataset")(
            lambda *a, **k: pd.DataFrame({"symbol": "IDX", "date": [pd.Timestamp("2015-01-05").date()],
                                          "close": [1.0]}))
        exec(compile("loader('Indices-Daily-Price')", "/elsewhere/cell_3.py", "exec"), {"loader": loader})
        first = _run_peek("15:50")[1]["status"]
        second = _run_peek("15:50")[1]["status"]
        self.assertEqual((first, second), ("fail", "warn"))

    def test_without_the_lag_the_toy_reads_the_close_and_wins(self):
        at_1550, execution, _ = _run_peek("15:50", lag=False)
        at_1600, _, _ = _run_peek("16:00", lag=False)
        self.assertGreater(at_1550, 100_000.0 * 1.3)  # every day's last ten minutes
        self.assertGreater(at_1550, at_1600)  # the look-ahead the control exposes
        self.assertEqual(execution["status"], "fail")  # read, and not lagged

    def test_lagged_one_session_it_cannot_beat_its_16_00_control(self):
        at_1550, execution, strategy = _run_peek("15:50")
        at_1600, _, _ = _run_peek("16:00")
        self.assertGreaterEqual(at_1600, at_1550)
        # the day before tells nothing: it holds its 5 % floor and gains next to nothing
        self.assertLess(at_1550, 100_000.0 * 1.01)
        self.assertEqual(execution["status"], "warn")
        self.assertIn("1 daily read(s) by the strategy lagged (Indices-Daily-Price)", execution["summary"])
        reads = strategy.run_report["decision_time"]["strategy_reads"]
        self.assertEqual((reads["lagged"], reads["not_lagged"]), (1, 0))
        # what the strategy held: the close of the session before, row by row
        days = pd.bdate_range("2015-01-05", periods=40)
        _, _, index = _peek_market()
        np.testing.assert_allclose(strategy.index_close.to_numpy(), index["close"].to_numpy()[:-1])
        self.assertTrue((strategy.index_close.index == days[1:]).all())

    def test_a_series_loaded_before_the_run_fails_the_check(self):
        # the pilot's n° 5: the regime from a function outside the class,
        # computed before run_strategy and passed in
        _, execution, _ = _run_peek("15:50", before=_index_closes)
        self.assertEqual(execution["status"], "fail")
        self.assertIn("before the run are not (Indices-Daily-Price)", execution["summary"])
        self.assertIn("lagged_daily_data", execution["summary"])

    def test_the_whole_script_inside_the_lag_passes_it_lagged(self):
        with session_lag.lagged_daily_data("15:50"):
            at_1550, execution, _ = _run_peek("15:50", before=_index_closes)
        self.assertLess(at_1550, 100_000.0 * 1.01)
        self.assertEqual(execution["status"], "warn")

    def test_the_check_reads_the_whole_script_not_only_the_class(self):
        source = "def load_regime():\n    return pwb_ds.load_dataset('Indices-Daily-Price')\n"
        self.assertTrue(be._loads_daily_data([("strategy.py", source)]))
        self.assertTrue(be._loads_daily_data([("strategy.py", "px = get_pricing (['SPY'])")]))
        self.assertFalse(be._loads_daily_data([("strategy.py", "# no load_dataset here, x = d.close[0]")]))
        # a docstring that names the loader is not a call (the pilot's n° 30)
        doc = '"""The harness builds its feeds with ``pwb_ds.get_pricing(...)``."""\nx = 1\n'
        self.assertFalse(be._loads_daily_data([("strategy.py", doc)]))


class SessionLagTest(unittest.TestCase):
    def test_a_daily_frame_reads_the_row_before_name_by_name(self):
        days = pd.bdate_range("2020-01-06", periods=4)
        frame = pd.DataFrame({
            "symbol": ["B", "A", "A", "B", "A", "B", "A"],
            "date": [days[0], days[0], days[1], days[2], days[2], days[3], days[3]],
            "close": [20.0, 10.0, 11.0, 22.0, 12.0, 23.0, 13.0],
        })
        frame["date"] = frame["date"].dt.date
        out, how = session_lag.lag_frame(frame)
        self.assertEqual(how, "row")
        # each name's first row is gone; the others carry the row before, in the caller's order
        self.assertEqual(list(out["symbol"]), ["A", "B", "A", "B", "A"])
        self.assertEqual(list(out["close"]), [10.0, 20.0, 11.0, 22.0, 12.0])
        self.assertEqual(list(out["date"]), [days[1].date(), days[2].date(), days[2].date(), days[3].date(),
                                             days[3].date()])
        self.assertEqual(len(frame), 7)  # the caller's frame is untouched

    def test_a_quarterly_frame_moves_one_business_day(self):
        frame = pd.DataFrame({"symbol": ["A", "A"], "date": [pd.Timestamp("2020-03-31").date(),
                                                             pd.Timestamp("2020-07-03").date()],
                              "eps": [1.0, 2.0]})
        out, how = session_lag.lag_frame(frame)
        self.assertEqual(how, "business_day")
        self.assertEqual(list(out["date"]), [pd.Timestamp("2020-04-01").date(), pd.Timestamp("2020-07-06").date()])
        self.assertEqual(list(out["eps"]), [1.0, 2.0])

    def test_a_daily_series_stamped_by_datetime_at_midnight_is_lagged_too(self):
        # ``All-Daily-RiskIndicators``, the daily short-volume files: a ``datetime`` column of midnights
        days = pd.bdate_range("2020-01-06", periods=4)
        frame = pd.DataFrame({"symbol": "A", "datetime": days, "close": [10.0, 11.0, 12.0, 13.0]})
        out, how = session_lag.lag_frame(frame)
        self.assertEqual(how, "row")
        self.assertEqual(list(out["datetime"]), list(days[1:]))
        self.assertEqual(list(out["close"]), [10.0, 11.0, 12.0])
        weekly = pd.DataFrame({"symbol": "A", "datetime": pd.to_datetime(["2020-01-03", "2020-01-10"]),
                               "short": [1.0, 2.0]})
        out, how = session_lag.lag_frame(weekly)
        self.assertEqual(how, "business_day")
        self.assertEqual(list(out["datetime"]), list(pd.to_datetime(["2020-01-06", "2020-01-13"])))
        self.assertEqual(session_lag._kind(frame), "daily")

    def test_a_datetime_frame_with_a_time_of_day_stays_intraday(self):
        stamps = pd.to_datetime(["2020-01-06 09:30", "2020-01-06 15:55"])
        news = pd.DataFrame({"symbol": "A", "datetime": stamps, "score": [1.0, 2.0]})
        self.assertEqual(session_lag._kind(news), "intraday")
        out, how = session_lag.lag_frame(news)
        self.assertEqual(how, "none")
        pd.testing.assert_frame_equal(out, news)

    def test_a_loader_returning_a_midnight_datetime_series_is_lagged_inside_the_block(self):
        days = pd.bdate_range("2020-01-06", periods=4)
        frame = pd.DataFrame({"symbol": "A", "datetime": days, "close": [10.0, 11.0, 12.0, 13.0]})
        loader = session_lag.lag_strategy_reads("load_dataset")(lambda *a, **k: frame.copy())
        start = session_lag.journal_mark()
        with session_lag.lagged_daily_data("15:50"):
            lagged = loader("X-Daily-Y")
        self.assertEqual(list(lagged["close"]), [10.0, 11.0, 12.0])
        self.assertEqual(session_lag.summarize(session_lag.journal_since(start))["lagged"], 1)
        self.assertEqual(len(loader("X-Daily-Y")), 4)  # outside the block nothing is lagged

    def test_a_panel_lags_column_by_column_and_keeps_its_holes(self):
        idx = pd.bdate_range("2020-01-06", periods=4)
        panel_ = pd.DataFrame({"A": [1.0, 2.0, np.nan, 4.0], "B": [np.nan, 5.0, 6.0, 7.0]}, index=idx)
        out = session_lag.lag_panel(panel_)
        np.testing.assert_array_equal(out["A"].to_numpy(), [np.nan, 1.0, np.nan, 2.0])
        np.testing.assert_array_equal(out["B"].to_numpy(), [np.nan, np.nan, 5.0, 6.0])

    def test_the_harness_reads_are_never_lagged(self):
        # a read whose caller is run_strategy itself, or the engine, is the harness's
        self.assertFalse(session_lag.strategy_read(None))
        self.assertTrue(session_lag.strategy_read(sys._getframe(0)))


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
