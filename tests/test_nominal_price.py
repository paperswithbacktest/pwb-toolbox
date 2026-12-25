"""``nominal_close``: the price a stock traded at on the date.

``Stocks-Daily-Price`` has no raw price: ``close`` and ``adj_close`` are both
back-adjusted for every later split. ``tests/data/nominal`` holds real rows of
``Stocks-Daily-Price`` and ``Stocks-Daily-Splits`` (Hub revisions of
2026-12-02) around the events the tests name, so the arithmetic is checked on
the published numbers, offline:

* AAPL 2020-08-28, the session before the 4-for-1 split: ``close`` 124.81,
  traded at 499.23;
* NVDA before the 4-for-1 of 2021 (recorded as ``stock_dividend``) and the
  10-for-1 of 2024;
* GE 2021-07-30, before the 1-for-8 reverse split, then two spin-offs recorded
  as splits (GE HealthCare 2023, GE Vernova 2024): 12.95, the raw price of
  ShortOverShorted that day;
* DD 2025-10-31, before the Qnity spin-off recorded as a 100-for-239 split
  (data-api#227), then a 1-for-3 reverse split in 2026;
* C 2011-05-06, before the 1-for-10 reverse split: 4.52;
* XOM, no split: the nominal price is ``close``.

``PWB_NETWORK_TESTS=1`` also runs the same checks on the Hub.
"""

import contextlib
import io
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import pwb.datasets as ds
from pwb.datasets import nominal as nom

DATA = Path(__file__).parent / "data" / "nominal"
PRICES = pd.read_csv(DATA / "prices.csv")
SPLITS_RAW = pd.read_csv(DATA / "splits.csv")
#: Last bar of each fixture symbol in Stocks-Daily-Price (Hub, 2026-12-05).
LAST_BARS = pd.read_csv(DATA / "last_bars.csv", parse_dates=["last_bar"]).set_index("symbol")["last_bar"]
STK = "paperswithbacktest/Stocks-Daily-Price"
ETF = "paperswithbacktest/ETFs-Daily-Price"


def _row(frame, symbol, day):
    hit = frame[(frame["symbol"] == symbol) & (pd.to_datetime(frame["date"]) == pd.Timestamp(day))]
    assert len(hit) == 1, (symbol, day, len(hit))
    return hit.iloc[0]


class NominalArithmeticTest(unittest.TestCase):
    """``nominal_price`` on the published rows, split table without ``event_type``."""

    @classmethod
    def setUpClass(cls):
        cls.splits = nom.prepare_splits(SPLITS_RAW)
        cls.out = nom.nominal_price(PRICES, cls.splits, last_bars=LAST_BARS)
        cls.no_dist = nom.nominal_price(PRICES, cls.splits, distributions=False, last_bars=LAST_BARS)

    def nominal(self, symbol, day, frame=None):
        return _row(self.out if frame is None else frame, symbol, day)["nominal_close"]

    def test_aapl_before_the_2020_split_is_about_499(self):
        self.assertAlmostEqual(self.nominal("AAPL", "2020-08-28"), 124.8075 * 4, places=3)
        self.assertAlmostEqual(self.nominal("AAPL", "2020-08-28"), 499.23, delta=0.05)
        # the ex-date is already the post-split price
        self.assertEqual(self.nominal("AAPL", "2020-08-31"), _row(PRICES, "AAPL", "2020-08-31")["close"])

    def test_nvda_through_both_splits(self):
        # 2021-07-19: x4 (2021-07-20, recorded as stock_dividend) and x10 (2024)
        self.assertAlmostEqual(self.nominal("NVDA", "2021-07-19"), 18.779751 * 40, places=3)
        self.assertAlmostEqual(self.nominal("NVDA", "2024-06-07"), 120.888 * 10, places=3)
        self.assertEqual(self.nominal("NVDA", "2024-06-10"), _row(PRICES, "NVDA", "2024-06-10")["close"])

    def test_reverse_split(self):
        # Citigroup, 1-for-10 on 2011-05-09: 4.52 the session before, 44.16 on the day
        self.assertAlmostEqual(self.nominal("C", "2011-05-06"), 4.52, places=3)
        self.assertAlmostEqual(self.nominal("C", "2011-05-09"), 44.16, places=3)

    def test_no_split_is_close(self):
        rows = PRICES[PRICES["symbol"] == "XOM"].index
        np.testing.assert_array_equal(self.out.loc[rows, "nominal_close"], PRICES.loc[rows, "close"])
        np.testing.assert_array_equal(self.out.loc[rows, "nominal_open"], PRICES.loc[rows, "open"])

    def test_open_high_low_share_the_factor(self):
        row = _row(self.out, "AAPL", "2020-08-28")
        for column in ("open", "high", "low"):
            self.assertAlmostEqual(row[f"nominal_{column}"], row[column] * 4, places=9)

    def test_distributions_are_applied_because_close_carries_them(self):
        # GE 2021-07-30: 1/8 reverse split, then GE HealthCare (x1.281) and GE Vernova
        # (x1.253). ShortOverShorted's raw price that week: 12.95.
        ge = 64.544548 / 8 * 1.281 * 1.253
        self.assertAlmostEqual(self.nominal("GE", "2021-07-30"), ge, places=4)
        self.assertAlmostEqual(self.nominal("GE", "2021-07-30"), 12.95, delta=0.01)
        # Leaving them out gives a price the stock never traded at
        self.assertAlmostEqual(self.nominal("GE", "2021-07-30", self.no_dist), 64.544548 / 8, places=4)
        # DD 2025-10-31: x2.39 (Qnity, a distribution) then 1/3 (2026); about 80 that day
        self.assertAlmostEqual(self.nominal("DD", "2025-10-31"), 102.48954 * 2.39 / 3, places=3)
        self.assertAlmostEqual(self.nominal("DD", "2025-10-31", self.no_dist), 102.48954 / 3, places=3)
        # The day of the distribution: only the 2026 reverse split is still ahead
        self.assertAlmostEqual(self.nominal("DD", "2025-11-03"), 104.07 / 3, places=3)
        self.assertAlmostEqual(self.nominal("DD", "2025-11-03", self.no_dist), 104.07 / 3, places=3)

    def test_the_frozen_list_marks_the_31_rows(self):
        self.assertEqual(len(nom.DISTRIBUTION_ROWS), 31)
        marked = self.splits[self.splits["event_type"] == "distribution"]
        self.assertEqual(
            sorted(zip(marked["symbol"], marked["date"].dt.strftime("%Y-%m-%d"))),
            [("DD", "2025-11-03"), ("GE", "2023-01-04"), ("GE", "2024-04-02"), ("XRX", "2017-01-03")],
        )
        # a real split keeps its own type
        aapl = self.splits[self.splits["symbol"] == "AAPL"]
        self.assertTrue((aapl["event_type"] == "forward_split").all())

    def test_event_type_column_wins_over_the_frozen_list(self):
        raw = SPLITS_RAW.copy()
        raw["event_type"] = raw["adjustment_type"]
        # the dataset says the DD row is a split: distributions=False keeps it
        splits = nom.prepare_splits(raw)
        out = nom.nominal_price(PRICES, splits, distributions=False, last_bars=LAST_BARS)
        self.assertAlmostEqual(self.nominal("DD", "2025-10-31", out), 102.48954 * 2.39 / 3, places=3)
        # and marks it a distribution: left out
        raw.loc[(raw["symbol"] == "DD") & (raw["date"] == "2025-11-03"), "event_type"] = "distribution"
        out = nom.nominal_price(PRICES, nom.prepare_splits(raw), distributions=False, last_bars=LAST_BARS)
        self.assertAlmostEqual(self.nominal("DD", "2025-10-31", out), 102.48954 / 3, places=3)

    def test_an_adjusted_frame_is_refused(self):
        adjusted = PRICES.drop(columns=["adj_close"])
        with self.assertRaisesRegex(ValueError, "split-adjusted"):
            nom.nominal_price(adjusted, self.splits, last_bars=LAST_BARS)
        out = nom.nominal_price(adjusted, self.splits, assume_split_adjusted=True, last_bars=LAST_BARS)
        self.assertIn("nominal_close", out.columns)

    def test_factor_on_dates_and_unknown_symbols(self):
        factor = nom.nominal_factor(
            ["AAPL", "AAPL", "AAPL", "ZZZZ"],
            ["2014-06-06", "2014-06-09", "2026-01-02", "2000-01-03"],
            self.splits,
        )
        np.testing.assert_allclose(factor, [28.0, 4.0, 1.0, 1.0])


class InstrumentTest(unittest.TestCase):
    """A split belongs to the instrument that traded under the ticker, not to the ticker."""

    @classmethod
    def setUpClass(cls):
        cls.splits = nom.prepare_splits(SPLITS_RAW)

    def factor(self, symbol, day, **kwargs):
        kwargs.setdefault("last_bars", LAST_BARS)
        return nom.nominal_factor([symbol], [day], self.splits, **kwargs)[0]

    def test_psft_does_not_take_the_split_of_the_next_holder(self):
        # PeopleSoft, last bar 2005-01-07 (Oracle paid 26.50); the 3-for-1 of 2007-11-09
        # is Powersafe's, which took the ticker later and has no price here.
        out = nom.nominal_price(PRICES, self.splits, last_bars=LAST_BARS)
        self.assertAlmostEqual(_row(out, "PSFT", "2005-01-07")["nominal_close"], 26.49, places=6)
        self.assertAlmostEqual(_row(out, "PSFT", "2005-01-07")["nominal_close"], 26.50, delta=0.02)
        # the rule of 0.2.2, still there on request
        old = nom.nominal_price(PRICES, self.splits, by_instrument=False)
        self.assertAlmostEqual(_row(old, "PSFT", "2005-01-07")["nominal_close"], 79.47, places=6)

    def test_a_split_on_the_last_bar_is_kept_one_after_it_is_not(self):
        # VSEE: last bar 2026-09-09, 1-for-80 on 2026-09-24. A series that stopped
        # before a split was not adjusted for it (99 ratio rows checked on the unadjusted
        # minute prices, 97 distinct events since RELV and AINC appear twice; 96 of the
        # 99 are reverse splits, so forward splits are barely tested by that sample;
        # module docstring): left out by default.
        self.assertEqual(nom.SPLIT_AFTER_LAST_BAR_DAYS, 0)
        self.assertEqual(self.factor("VSEE", "2026-09-09"), 1.0)
        # the ex-date is the last bar: the instrument traded the split, it is applied
        on_it = {"VSEE": pd.Timestamp("2026-09-24")}
        self.assertAlmostEqual(self.factor("VSEE", "2026-09-09", last_bars=on_it), 1 / 80)
        self.assertEqual(self.factor("VSEE", "2026-09-09", last_bars={"VSEE": pd.Timestamp("2026-09-23")}), 1.0)
        # a window after the last bar, on request; and the 0.2.2 rule
        self.assertAlmostEqual(self.factor("VSEE", "2026-09-09", after_last_bar_days=15), 1 / 80)
        self.assertEqual(self.factor("VSEE", "2026-09-09", after_last_bar_days=14), 1.0)
        self.assertAlmostEqual(self.factor("VSEE", "2026-09-09", by_instrument=False), 1 / 80)

    def test_tickers_that_were_not_reused_are_unchanged(self):
        rows = PRICES[PRICES["symbol"].isin(["AAPL", "NVDA", "GE", "DD", "C", "XOM", "XRX"])]
        new = nom.nominal_factor(rows["symbol"], rows["date"], self.splits, last_bars=LAST_BARS)
        old = nom.nominal_factor(rows["symbol"], rows["date"], self.splits, by_instrument=False)
        np.testing.assert_array_equal(new, old)
        self.assertFalse((new == 1.0).all())

    def test_aren_a_ticker_stitched_inside_the_prices_is_not_detected(self):
        # Documented limit: AREN is one bare series since 1996, so PetroGas's 1-for-100
        # of 2016-03-07 falls inside its bars and is applied, as in 0.2.2.
        self.assertAlmostEqual(self.factor("AREN", "2016-03-04"), 0.01)
        self.assertAlmostEqual(self.factor("AREN", "2016-03-04", by_instrument=False), 0.01)
        self.assertEqual(self.factor("AREN", "2016-03-07"), 1.0)

    def test_last_bars_are_looked_up_only_when_a_split_follows_the_rows(self):
        asked = []

        def lookup(symbols):
            asked.append(sorted(symbols))
            return LAST_BARS.reindex(list(symbols))

        with mock.patch.object(nom, "load_last_bars", side_effect=lookup):
            # AAPL's last split (2020-08-31) is before its last row: no look-up
            factor = nom.nominal_factor(["AAPL", "AAPL"], ["2020-08-28", "2026-01-02"], self.splits)
            np.testing.assert_allclose(factor, [4.0, 1.0])
            self.assertEqual(asked, [])
            # a split after the last row here: looked up, symbols with no later split are not
            factor = nom.nominal_factor(["AAPL", "XOM", "PSFT", "VSEE"],
                                        ["2020-08-28", "2020-08-28", "2005-01-07", "2026-09-09"], self.splits)
        self.assertEqual(asked, [["AAPL", "PSFT", "VSEE"]])
        np.testing.assert_allclose(factor, [4.0, 1.0, 1.0, 1.0])

    def test_a_symbol_without_prices_keeps_every_split(self):
        unknown = pd.Series({"PSFT": pd.NaT})
        self.assertEqual(self.factor("PSFT", "2005-01-07", last_bars=unknown), 3.0)

    def test_an_earlier_holder_takes_its_own_splits_only(self):
        # CPST: Capstone Turbine until 2021-04-21, 1-for-10 on 2019-10-22; the next
        # holder of the ticker split later. ``close`` of CPST_20210421 is adjusted.
        splits = nom.prepare_splits(pd.DataFrame(
            [("CPST", "2019-10-22", 10.0, 1.0, "reverse_split"),
             ("CPST", "2024-05-01", 1.0, 3.0, "forward_split")],
            columns=["symbol", "date", "split_from", "split_to", "adjustment_type"]))
        last = {"CPST_20210421": pd.Timestamp("2021-04-21"), "CPST_20210421b": pd.Timestamp("2021-04-21"),
                "CPST_20190101": pd.Timestamp("2018-12-31"), "CPST": pd.Timestamp("2026-11-02")}

        def factor(symbol, day, **kwargs):
            return nom.nominal_factor([symbol], [day], splits, last_bars=last, **kwargs)[0]

        self.assertAlmostEqual(factor("CPST_20210421", "2019-10-21"), 0.1)
        self.assertEqual(factor("CPST_20210421", "2019-10-22"), 1.0)   # not the 3-for-1 of 2024
        self.assertAlmostEqual(factor("CPST_20210421b", "2019-10-21"), 0.1)
        self.assertEqual(factor("CPST_20190101", "2018-12-31"), 1.0)   # stopped before the split
        self.assertAlmostEqual(factor("CPST", "2024-04-30"), 3.0)
        # the rule of 0.2.2, by name only
        self.assertEqual(factor("CPST_20210421", "2019-10-21", by_instrument=False), 1.0)

    def test_load_last_bars_reads_the_prices_once(self):
        nom._LAST_BAR_MEMO.clear()
        try:
            with _offline(), mock.patch.object(ds, "load_dataset", wraps=ds.load_dataset) as loader:
                first = nom.load_last_bars(["PSFT", "NOPE"])
                again = nom.load_last_bars(["PSFT"])
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(first["PSFT"], pd.Timestamp("2005-01-07"))
            self.assertTrue(pd.isna(first["NOPE"]))
            self.assertEqual(again["PSFT"], pd.Timestamp("2005-01-07"))
        finally:
            nom._LAST_BAR_MEMO.clear()


class _FakeHub:
    def __init__(self, tables):
        self.tables = tables

    def __call__(self, dataset_name, split, hf_token, symbols=None, window=None):
        df = self.tables[dataset_name].copy()
        if symbols is not None and "symbol" in df.columns:
            df = df[df["symbol"].isin(symbols)]
        if window is not None:
            df = df[pd.to_datetime(df["date"]) >= window.lo]
        return df.reset_index(drop=True)


SPY = pd.DataFrame({
    "symbol": "SPY", "date": ["2020-08-27", "2020-08-28", "2020-08-31"],
    "open": [348.0, 349.0, 350.0], "high": [349.0, 350.0, 351.0], "low": [347.0, 348.0, 349.0],
    "close": [348.3, 349.3, 349.3], "volume": 1, "adj_close": [348.3, 349.3, 349.3],
})
TABLES = {
    "Stocks-Daily-Price": PRICES,
    "Stocks-Daily-Splits": SPLITS_RAW,
    "ETFs-Daily-Price": SPY,
    "Universe-Daily-Price": pd.DataFrame({
        "symbol": ["AAPL", "DD", "GE", "SPY"], "repo_id": [STK, STK, STK, ETF],
        "liquidity": 1.0, "max_pct_change": 0.1,
    }),
}


@contextlib.contextmanager
def _offline():
    with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "x"}), \
         mock.patch.object(ds, "_get_pwb_api_key", return_value=None), \
         mock.patch.object(ds, "_load_dataset_from_hf", _FakeHub(TABLES)), \
         contextlib.redirect_stdout(io.StringIO()):
        yield


class LoaderTest(unittest.TestCase):
    def test_load_dataset_nominal_with_both_adjust_settings(self):
        with _offline():
            adjusted = ds.load_dataset("Stocks-Daily-Price", ["AAPL"], nominal=True)
            split_only = ds.load_dataset("Stocks-Daily-Price", ["AAPL"], adjust=False, nominal=True)
            plain = ds.load_dataset("Stocks-Daily-Price", ["AAPL"])
        for frame in (adjusted, split_only):
            self.assertAlmostEqual(_row(frame, "AAPL", "2020-08-28")["nominal_close"], 124.8075 * 4, places=3)
        # adjust=True: close is adj_close (dividends too), the nominal column is untouched
        self.assertAlmostEqual(_row(adjusted, "AAPL", "2020-08-28")["close"], 120.955673, places=5)
        self.assertNotIn("adj_close", adjusted.columns)
        # nominal=False (default): the frame of the releases before it
        self.assertEqual(list(plain.columns), [c for c in adjusted.columns if not c.startswith("nominal_")])
        pd.testing.assert_frame_equal(plain, adjusted[plain.columns])

    def test_adjust_false_keeps_close_and_adj_close(self):
        """What ``adjust=False`` returns, documented: split-adjusted OHLC and adj_close."""
        with _offline():
            df = ds.load_dataset("Stocks-Daily-Price", ["AAPL"], adjust=False)
        row = _row(df, "AAPL", "2020-08-28")
        self.assertAlmostEqual(row["close"], 124.8075, places=4)      # not 499: splits are in
        self.assertAlmostEqual(row["adj_close"], 120.955673, places=5)  # dividends too
        self.assertIn("open", df.columns)

    def test_load_dataset_bounds_splits_by_the_instrument(self):
        nom._LAST_BAR_MEMO.clear()
        try:
            # the whole history: the last bar is read from the frame, no look-up
            with _offline(), mock.patch.object(nom, "load_last_bars", side_effect=AssertionError):
                whole = ds.load_dataset("Stocks-Daily-Price", ["PSFT"], nominal=True)
            # a window: the last bar is looked up in the prices
            with _offline():
                window = ds.load_dataset("Stocks-Daily-Price", ["PSFT"], start="2005-01-06", nominal=True)
        finally:
            nom._LAST_BAR_MEMO.clear()
        for frame in (whole, window):
            self.assertAlmostEqual(_row(frame, "PSFT", "2005-01-07")["nominal_close"], 26.49, places=6)

    def test_nominal_is_for_stocks_only(self):
        with _offline(), self.assertRaisesRegex(ValueError, "Stocks-Daily-Price only"):
            ds.load_dataset("ETFs-Daily-Price", ["SPY"], nominal=True)

    def test_get_pricing_nominal(self):
        with _offline():
            prices = ds.get_pricing(["AAPL", "SPY"], fields=["close"], start_date="2020-08-26",
                                    end_date="2020-08-31", nominal=True)
            plain = ds.get_pricing(["AAPL", "SPY"], fields=["close"], start_date="2020-08-26",
                                   end_date="2020-08-31")
        self.assertAlmostEqual(prices[("AAPL", "nominal_close")].loc["2020-08-28"], 124.8075 * 4, places=3)
        # no nominal price outside the stocks
        self.assertNotIn(("SPY", "nominal_close"), prices.columns)
        pd.testing.assert_frame_equal(prices.drop(columns=[("AAPL", "nominal_close")]), plain)

    def test_get_pricing_nominal_field_implies_the_option(self):
        with _offline():
            prices = ds.get_pricing(["AAPL"], fields=["nominal_close"], start_date="2020-08-26",
                                    end_date="2020-08-31")
        self.assertEqual(list(prices.columns), [("AAPL", "nominal_close")])
        self.assertAlmostEqual(prices[("AAPL", "nominal_close")].loc["2020-08-28"], 124.8075 * 4, places=3)

    def test_get_pricing_nominal_without_stocks(self):
        with _offline():
            prices = ds.get_pricing(["SPY"], fields=["close"], start_date="2020-08-26",
                                    end_date="2020-08-31", nominal=True)
        self.assertEqual(list(prices.columns), [("SPY", "close")])


@unittest.skipUnless(os.getenv("PWB_NETWORK_TESTS") == "1",
                     "network test: set PWB_NETWORK_TESTS=1 to run it")
class HubTest(unittest.TestCase):
    """The same numbers from the Hub (``HF_ACCESS_TOKEN`` or ``PWB_API_KEY``)."""

    def test_published_prices(self):
        df = ds.load_dataset("Stocks-Daily-Price", ["AAPL", "NVDA", "GE", "DD", "C", "XOM"],
                             start="2011-05-01", nominal=True)
        expected = {
            ("AAPL", "2020-08-28"): 499.23,
            ("NVDA", "2024-06-07"): 1208.88,
            ("GE", "2021-07-30"): 12.95,
            ("C", "2011-05-06"): 4.52,
            ("DD", "2025-10-31"): 81.65,
        }
        for (symbol, day), price in expected.items():
            self.assertAlmostEqual(_row(df, symbol, day)["nominal_close"], price, delta=0.02 * price,
                                   msg=f"{symbol} {day}")
        xom = df[df["symbol"] == "XOM"]
        xom = xom[pd.to_datetime(xom["date"]) >= "2020-01-01"]
        raw = ds.load_dataset("Stocks-Daily-Price", ["XOM"], start="2020-01-01", adjust=False)
        np.testing.assert_allclose(xom["nominal_close"].to_numpy(), raw["close"].to_numpy())


if __name__ == "__main__":
    unittest.main()
