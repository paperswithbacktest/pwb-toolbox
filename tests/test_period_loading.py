"""``get_pricing(..., period_years=N)`` and ``run_strategy(..., load_period_years=N)``.

Reading the panel one period at a time must give the panel of the single read,
cell for cell (values, dates, column order, column *levels* -- the harness
walks ``columns.levels[0]`` -- and the routes), and therefore the same NAV to
the last bit. The fake repositories below hold what could break that: a
reused ticker, a ticker both the ETF and the stock feed carry, an ETF extended
by its proxy, a forex pair and an index (single files), a split for the
nominal price, a name whose rows carry no price (an unused column level), a
duplicated row, holes, late listings, and a point-in-time universe.

They are parquet files in monthly shards in a temporary directory, served
through mocks of the Hub snapshot and ``hf_hub_download``: the shard windows,
the memo and the parquet filters are the real ones. Nothing touches the network.
"""

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import pwb.datasets as ds
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.datasets import PIT_UNIVERSES
from pwb.datasets import pit_universe

STK = "paperswithbacktest/Stocks-Daily-Price"
ETF = "paperswithbacktest/ETFs-Daily-Price"
IDX = "paperswithbacktest/Indices-Daily-Price"
FXR = "paperswithbacktest/Forex-Daily-Price"
FIELDS = ["open", "high", "low", "close", "volume"]


def _walk(rng, start, n):
    # standard_normal and elementwise IEEE arithmetic: the same bits everywhere
    return start * np.cumprod(1.0 + (0.0003 + 0.012 * rng.standard_normal(n)))


def _daily(symbol, start, end, seed, price=50.0, adj=True, volume=True, holes=()):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    close = _walk(rng, price, len(days))
    frame = pd.DataFrame({
        "symbol": symbol,
        "date": days.strftime("%Y-%m-%d"),
        "open": close * (1 + 0.002 * rng.standard_normal(len(days))),
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
    })
    if volume:
        frame["volume"] = rng.integers(1, 100_000, len(days))
    if adj:
        # dividends: the adjusted close drifts below the close going back
        frame["adj_close"] = close * np.linspace(0.9, 1.0, len(days))
    for lo, hi in holes:
        frame = frame[~((frame["date"] >= lo) & (frame["date"] <= hi))]
    return frame


def _stocks():
    parts = [
        _daily("AAA", "2016-01-01", "2020-12-31", 1, holes=[("2017-03-01", "2017-03-20")]),
        _daily("BBB", "2016-01-01", "2020-12-31", 2, price=20.0),
        _daily("OLD", "2016-01-01", "2017-08-31", 3),          # delisted
        _daily("LATE", "2019-02-01", "2020-12-31", 4),         # listed late
        _daily("ZZZ", "2018-03-01", "2020-12-31", 5),          # a reused ticker, today's holder
        _daily("ZZZ_20170630", "2016-01-01", "2017-06-30", 6),  # ... and its earlier holder
        _daily("DUAL", "2016-01-01", "2020-12-31", 7),         # also in the ETF feed
        _daily("MEMB", "2016-01-01", "2020-12-31", 8),         # in and out of the PIT universe
    ]
    # a name whose rows carry no price: the pivot keeps it as an unused level
    empty = _daily("NOPX", "2018-01-01", "2018-03-31", 9)
    empty[["open", "high", "low", "close", "adj_close"]] = np.nan
    empty["volume"] = np.nan
    parts.append(empty)
    # duplicated rows: averaged by the pivot
    bbb = parts[1]
    dup = bbb[bbb["date"].isin(["2017-05-10", "2019-11-12"])].copy()
    dup[["open", "close", "adj_close"]] *= 1.01
    parts.append(dup)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)


def _etfs():
    out = pd.concat([
        _daily("SPY", "2017-06-01", "2020-12-31", 11, price=250.0),  # extended by SPX before
        _daily("XLK", "2016-01-01", "2020-12-31", 12),
        _daily("DUAL", "2019-01-02", "2019-03-29", 13, price=5.0),  # a short-lived fund
    ], ignore_index=True)
    return out.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)


SPLITS = pd.DataFrame({
    "symbol": ["AAA", "LATE"],
    "date": ["2018-06-01", "2020-03-02"],
    "split_from": [1.0, 4.0],
    "split_to": [2.0, 1.0],
})


def _monthly(df):
    months = sorted(df["date"].str[:7].unique())
    return {f"data/train-{m}.parquet": df[df["date"].str.startswith(m)] for m in months}


def _write(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False), path)


class _Hub:
    """Fake dataset repositories on disk, and the mocks that serve them."""

    def __init__(self, root, tables):
        self.root = root
        self.files = {}
        for name, table in tables.items():
            parts = table if isinstance(table, dict) else {"data/train-00000-of-00001.parquet": table}
            self.files[name] = []
            for fname, frame in parts.items():
                _write(frame, os.path.join(root, name, fname))
                self.files[name].append(fname)

    def snapshot(self, repo_id, token):
        return ("sha", sorted(self.files[repo_id.split("/")[1]]))

    def download(self, **kw):
        return os.path.join(self.root, kw["repo_id"].split("/")[1], kw["filename"])

    @contextlib.contextmanager
    def serving(self):
        with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "x"}), \
             mock.patch.object(ds, "_get_pwb_api_key", return_value=None), \
             mock.patch.object(ds, "_hub_snapshot", side_effect=self.snapshot), \
             mock.patch.object(ds, "hf_hub_download", side_effect=self.download), \
             contextlib.redirect_stdout(io.StringIO()):
            yield


def _pit_table():
    """``AAA`` always a member, ``MEMB`` out from mid-2018 to mid-2019, ``LATE`` from 2019."""
    rows = []
    for day in pd.bdate_range("2016-06-01", "2020-12-31"):
        rows.append((day, "AAA", 1))
        if not pd.Timestamp("2018-07-01") <= day < pd.Timestamp("2019-07-01"):
            rows.append((day, "MEMB", 2))
        if day >= pd.Timestamp("2019-03-01"):
            rows.append((day, "LATE", 3))
    return pd.DataFrame(rows, columns=["date", "symbol", "rank"])


class _Case(unittest.TestCase):
    def setUp(self):
        ds._READ_MEMO.clear()
        self.tmp = tempfile.mkdtemp()
        self.hub = _Hub(self.tmp, {
            "Stocks-Daily-Price": _monthly(_stocks()),
            "ETFs-Daily-Price": _monthly(_etfs()),
            "Indices-Daily-Price": _daily("SPX", "2010-01-01", "2020-12-31", 21, price=1000.0,
                                          adj=False, volume=False),
            "Forex-Daily-Price": _daily("EURUSD", "2010-01-01", "2020-12-31", 22, price=1.1,
                                        adj=False, volume=False),
            "Stocks-Daily-Splits": SPLITS,
            "Universe-Daily-Price": pd.DataFrame({
                "symbol": ["AAA", "BBB", "OLD", "LATE", "ZZZ", "ZZZ_20170630", "DUAL", "DUAL",
                           "MEMB", "NOPX", "SPY", "XLK", "SPX", "EURUSD"],
                "repo_id": [STK, STK, STK, STK, STK, STK, STK, ETF, STK, STK, ETF, ETF, IDX, FXR],
                "liquidity": 1.0,
                "max_pct_change": 0.1,
            }),
        })
        self.key = PIT_UNIVERSES["sp500"]
        self.saved = pit_universe._cache.get(self.key)
        pit_universe._cache[self.key] = _pit_table()

    def tearDown(self):
        if self.saved is None:
            pit_universe._cache.pop(self.key, None)
        else:
            pit_universe._cache[self.key] = self.saved
        ds._READ_MEMO.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)


ALL = ["AAA", "BBB", "OLD", "LATE", "ZZZ", "DUAL", "MEMB", "NOPX", "SPY", "XLK", "SPX", "EURUSD"]
# The harness cannot build a feed for a name without a single price (NOPX), with
# either read: the backtests leave it out.
TRADED = [name for name in ALL if name != "NOPX"]


class SamePanelTest(_Case):
    def _pair(self, symbols, years, **kw):
        kw.setdefault("fields", FIELDS)
        kw.setdefault("start_date", "2016-01-01")
        kw.setdefault("end_date", "2020-12-31")
        with self.hub.serving():
            ds._READ_MEMO.clear()
            ref = ds.get_pricing(list(symbols), **kw)
            ds._READ_MEMO.clear()
            out = ds.get_pricing(list(symbols), period_years=years, **kw)
        return ref, out

    def assertSamePanel(self, ref, out):
        self.assertFalse(ref.empty)
        pd.testing.assert_frame_equal(ref, out, check_exact=True)
        # bit for bit, NaN where NaN
        a, b = ref.to_numpy(), out.to_numpy()
        self.assertEqual(a.dtype, b.dtype)
        self.assertTrue(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
        self.assertEqual([list(level) for level in ref.columns.levels],
                         [list(level) for level in out.columns.levels])
        self.assertEqual(list(ref.columns.names), list(out.columns.names))
        self.assertEqual(ref.index.name, out.index.name)
        self.assertEqual(ref.index.freq, out.index.freq)
        self.assertEqual(dict(ref.attrs["pwb_routes"]), dict(out.attrs["pwb_routes"]))

    def test_every_kind_of_name_and_period_length(self):
        for years in (1, 2, 3, 10):
            for extend in (False, True):
                with self.subTest(years=years, extend=extend):
                    self.assertSamePanel(*self._pair(ALL, years, extend=extend))

    def test_nominal(self):
        for years in (1, 2):
            self.assertSamePanel(*self._pair(ALL, years, extend=True, nominal=True))

    def test_window_inside_years(self):
        for start, end in (("2016-03-15", "2020-10-20"), ("2017-07-01", "2017-07-31"),
                           ("2018-12-31", "2019-01-01"),
                           # periods before and after every shard
                           ("2013-05-01", "2026-06-30")):
            with self.subTest(start=start, end=end):
                for nominal in (False, True):
                    self.assertSamePanel(*self._pair(ALL, 1, start_date=start, end_date=end,
                                                     extend=True, nominal=nominal))

    def test_point_in_time_universe(self):
        for pit_cut in (True, False):
            for nominal in (False, True):
                with self.subTest(pit_cut=pit_cut, nominal=nominal):
                    self.assertSamePanel(*self._pair(["sp500", "SPY", "ZZZ"], 1, extend=True,
                                                     pit_cut=pit_cut, nominal=nominal))

    def test_unused_level_kept(self):
        ref, out = self._pair(["AAA", "NOPX"], 1)
        self.assertIn("NOPX", list(ref.columns.levels[0]))
        self.assertNotIn("NOPX", ref.columns.get_level_values(0))
        self.assertSamePanel(ref, out)

    def test_single_level(self):
        ref, out = self._pair(["AAA", "BBB", "SPY"], 1, fields=["close"], keep_single_level=True)
        pd.testing.assert_frame_equal(ref, out, check_exact=True)
        self.assertEqual(list(ref.columns), ["AAA", "BBB", "SPY"])   # the symbols, not "close" three times
        ref, out = self._pair(["AAA"], 1, fields=["open", "close"], keep_single_level=True)
        self.assertEqual(sorted(ref.columns), ["close", "open"])
        pd.testing.assert_frame_equal(ref, out, check_exact=True)

    def test_falls_back_when_nothing_is_in_the_window(self):
        with self.hub.serving():
            ref = ds.get_pricing(["OLD"], fields=FIELDS, start_date="2019-01-01", end_date="2020-12-31")
            out = ds.get_pricing(["OLD"], fields=FIELDS, start_date="2019-01-01",
                                 end_date="2020-12-31", period_years=1)
        pd.testing.assert_frame_equal(ref, out)

    def test_period_reads_stay_out_of_the_memo(self):
        def price_shards():
            return [key for key in ds._READ_MEMO._entries
                    if "-Daily-Price" in key[0][0] and "Universe" not in key[0][0]]

        with self.hub.serving():
            ds._READ_MEMO.clear()
            ds.get_pricing(["AAA", "BBB", "XLK"], fields=FIELDS, start_date="2016-01-01",
                           end_date="2020-12-31", period_years=1, nominal=True)
            self.assertEqual(price_shards(), [])
            # the split table behind ``nominal`` is still memoised
            self.assertTrue(any("Splits" in key[0][0] for key in ds._READ_MEMO._entries))
            ds.get_pricing(["AAA", "BBB", "XLK"], fields=FIELDS, start_date="2016-01-01",
                           end_date="2020-12-31")
            self.assertGreater(len(price_shards()), 0)

    def test_periods(self):
        periods = ds._pricing_periods("2016-03-15", "2020-10-20", 2)
        self.assertEqual(periods, [
            (pd.Timestamp("2016-03-15"), pd.Timestamp("2017-12-31")),
            (pd.Timestamp("2018-01-01"), pd.Timestamp("2019-12-31")),
            (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-10-20")),
        ])
        self.assertIsNone(ds._pricing_periods("2016-01-01", None, 1))
        self.assertIsNone(ds._pricing_periods("2016-01-01 10:00", "2020-01-01", 1))
        self.assertIsNone(ds._pricing_periods("2016-01-01", "2020-01-01", None))
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                ds._pricing_periods("2016-01-01", "2020-01-01", bad)


class Rebalance(BaseStrategy):
    """Monthly equal weight over the names with a price, sized on the volume too."""

    params = (("indicator_cls", None), ("indicator_kwargs", None))

    def __init__(self):
        super().__init__()
        self.month = None
        self.volumes = []

    def next(self):
        super().next()
        self.volumes.append(tuple(float(d.volume[0]) for d in self.datas))
        day = self.datas[0].datetime.date(0)
        if day.month == self.month:
            return
        self.month = day.month
        live = [d for d in self.datas if self.is_listed(d) and self.is_member(d)]
        # a tilt towards the traded names: the volume reaches the orders
        weights = {d._name: 1.0 + (d.volume[0] > 50_000) for d in live}
        total = sum(weights.values()) or 1.0
        for d in self.datas:
            target = 0.95 * weights[d._name] / total if d._name in weights else 0.0
            self.order_target_percent(d, target=target)


class SameNavTest(_Case):
    def _run(self, symbols, years, **kw):
        with self.hub.serving():
            ds._READ_MEMO.clear()
            strategy = be.run_strategy(
                None, {}, Rebalance, {}, list(symbols), "2016-01-01", 1_000_000.0,
                broker_kwargs={"commission": 0.0005}, load_period_years=years, **kw,
            )
        return strategy

    def assertSameRun(self, ref, out):
        navs = [row["value"] for row in ref.log_data]
        self.assertGreater(len(navs), 1000)
        self.assertNotEqual(navs[0], navs[-1])
        self.assertEqual([row["date"] for row in ref.log_data], [row["date"] for row in out.log_data])
        self.assertEqual(navs, [row["value"] for row in out.log_data])  # bit for bit
        a, b = np.array(ref.volumes), np.array(out.volumes)
        self.assertTrue(np.array_equal(a, b, equal_nan=True))
        self.assertTrue(np.isfinite(a).any())
        self.assertEqual([d._name for d in ref.datas], [d._name for d in out.datas])

    def test_same_nav(self):
        for years in (1, 3):
            with self.subTest(years=years):
                self.assertSameRun(self._run(TRADED, None), self._run(TRADED, years))

    def test_same_nav_point_in_time(self):
        for pit_exit in ("hold", "liquidate"):
            with self.subTest(pit_exit=pit_exit):
                ref = self._run(["sp500", "SPY"], None, pit_exit=pit_exit)
                self.assertSameRun(ref, self._run(["sp500", "SPY"], 1, pit_exit=pit_exit))

    def test_same_nav_nominal(self):
        self.assertSameRun(self._run(TRADED, None, nominal=True), self._run(TRADED, 2, nominal=True))

    def test_environment_and_zero(self):
        ref = self._run(TRADED, None)
        with mock.patch.dict(os.environ, {"PWB_LOAD_PERIOD_YEARS": "1"}):
            self.assertSameRun(ref, self._run(TRADED, None))
        self.assertSameRun(ref, self._run(TRADED, 0))

    def test_default_reads_once(self):
        seen = []
        real = ds.get_pricing

        def spy(*a, **k):
            seen.append(k.get("period_years"))
            return real(*a, **k)

        with mock.patch.object(ds, "get_pricing", side_effect=spy), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PWB_LOAD_PERIOD_YEARS", None)
            self._run(["AAA", "BBB"], None)
            self._run(["AAA", "BBB"], 2)
        self.assertEqual(seen, [None, 2])


if __name__ == "__main__":
    unittest.main()
