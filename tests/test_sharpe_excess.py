import sys
import types
import unittest
import warnings
from math import sqrt
from unittest import mock

import numpy as np
import pandas as pd

from pwb.performance import (
    build_short_rate,
    load_short_rate,
    daily_short_rate,
    sharpe_excess,
    sharpe_ratio,
)


def _nav(returns, start="2020-01-06", freq="B"):
    idx = pd.date_range(start, periods=len(returns) + 1, freq=freq)
    return pd.Series(np.cumprod(np.r_[1.0, 1 + np.asarray(returns)]), index=idx)


def _reference(nav, annual_rate, ppy=252, exposure=1.0):
    """The formula written out: x = r - exposure * rate / ppy on weekdays, population std."""
    r = nav.pct_change().dropna()
    rf = np.where(r.index.dayofweek < 5, annual_rate / ppy, 0.0)
    x = r.to_numpy() - exposure * rf
    return x.mean() / x.std() * sqrt(ppy)


class SharpeExcessTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.returns = rng.normal(0.0004, 0.01, 750)
        self.nav = _nav(self.returns)

    def test_zero_rate_is_the_catalogue_sharpe(self):
        self.assertAlmostEqual(sharpe_excess(self.nav, 0.0), sharpe_ratio(self.nav), places=12)

    def test_constant_rate_matches_the_formula(self):
        self.assertAlmostEqual(sharpe_excess(self.nav, 0.04), _reference(self.nav, 0.04),
                               places=12)
        # A constant rate on business days is the toolbox's constant-rate Sharpe.
        self.assertAlmostEqual(sharpe_excess(self.nav, 0.04),
                               sharpe_ratio(self.nav, risk_free_rate=0.04), places=12)

    def test_card_example_low_volatility_book(self):
        # 3.7 %/yr at 4.4 % volatility: about 0.84 without the rate, 0.22 above a 2.7 % bill.
        rng = np.random.default_rng(1)
        z = rng.standard_normal(252 * 30)
        r = 0.037 / 252 + (z - z.mean()) / z.std() * 0.044 / sqrt(252)
        nav = _nav(r)
        raw, excess = sharpe_ratio(nav), sharpe_excess(nav, 0.027)
        self.assertAlmostEqual(raw, 0.037 / 0.044, places=3)
        self.assertAlmostEqual(excess, 0.010 / 0.044, places=3)

    def test_exposure_scales_the_rate(self):
        self.assertAlmostEqual(sharpe_excess(self.nav, 0.05, exposure=0.0), sharpe_ratio(self.nav),
                               places=12)
        self.assertAlmostEqual(sharpe_excess(self.nav, 0.05, exposure=0.3),
                               _reference(self.nav, 0.05, exposure=0.3), places=12)

    def test_weekends_accrue_nothing(self):
        nav = _nav(self.returns[:400], freq="D")  # a seven-day crypto calendar
        rf = daily_short_rate(nav.index, 0.0365)
        weekend = nav.index.dayofweek >= 5
        self.assertTrue((rf[weekend] == 0).all())
        self.assertTrue(np.allclose(rf[~weekend], 0.0365 / 252))
        self.assertAlmostEqual(sharpe_excess(nav, 0.0365), _reference(nav, 0.0365), places=12)

    def test_time_varying_rate_is_carried_forward(self):
        rate = pd.Series([0.01, 0.05], index=pd.to_datetime(["2019-01-01", "2020-07-01"]))
        dates = pd.to_datetime(["2018-06-01", "2020-06-30", "2020-07-01", "2020-07-03",
                                "2021-01-04"])
        with self.assertWarns(UserWarning):  # 2018-06-01 is before the first value
            got = daily_short_rate(dates, rate)
        # Before its first value: the first value. After: carried forward.
        np.testing.assert_allclose(got * 252, [0.01, 0.01, 0.05, 0.05, 0.05])

    def test_degenerate_series(self):
        flat = pd.Series([1.0, 1.0, 1.0], index=pd.date_range("2020-01-06", periods=3))
        self.assertEqual(sharpe_excess(flat, 0.0), 0.0)
        one = flat.iloc[:1]
        self.assertEqual(sharpe_excess(one, 0.03), 0.0)
        with self.assertRaises(TypeError):
            sharpe_excess([1.0, 1.1, 1.2], 0.0)

    def test_nan_prices_keep_the_move_across_the_gap(self):
        nav = self.nav.copy()
        nav.iloc[10] = np.nan
        self.assertAlmostEqual(sharpe_excess(nav, 0.02), sharpe_excess(nav.dropna(), 0.02),
                               places=12)

    def test_non_positive_price_return_is_skipped(self):
        nav = self.nav.copy()
        nav.iloc[10] = 0.0  # the return out of a zero price is undefined
        r = nav.pct_change().iloc[1:]
        r = r[np.isfinite(r) & (nav.shift(1).iloc[1:] > 0)]
        x = r.to_numpy() - 0.02 / 252
        self.assertAlmostEqual(sharpe_excess(nav, 0.02), x.mean() / x.std() * sqrt(252),
                               places=12)

    def test_order_duplicates_and_index_type(self):
        shuffled = self.nav.sample(frac=1.0, random_state=3)
        self.assertAlmostEqual(sharpe_excess(shuffled, 0.02), sharpe_excess(self.nav, 0.02),
                               places=12)
        dup = pd.concat([self.nav, self.nav.iloc[[5]]])
        with self.assertRaises(ValueError):
            sharpe_excess(dup, 0.02)
        with self.assertRaises(TypeError):
            sharpe_excess(self.nav.reset_index(drop=True), 0.02)
        nat = self.nav.copy()
        nat.index = nat.index.where(np.arange(len(nat)) != 4, pd.NaT)
        with self.assertRaises(ValueError):
            sharpe_excess(nat, 0.02)

    def test_timezone_aware_index(self):
        tz = self.nav.copy()
        tz.index = tz.index.tz_localize("UTC")
        rate = pd.Series([0.03], index=pd.to_datetime(["2019-01-01"]))
        self.assertAlmostEqual(sharpe_excess(tz, rate), sharpe_excess(self.nav, rate), places=12)
        # A bar stamped midnight in Tokyo is that Tokyo day, not the previous UTC day.
        tokyo = self.nav.copy()
        tokyo.index = tokyo.index.tz_localize("Asia/Tokyo")
        self.assertAlmostEqual(sharpe_excess(tokyo, 0.05), sharpe_excess(self.nav, 0.05),
                               places=12)

    def test_monthly_data_accrues_every_month(self):
        rng = np.random.default_rng(2)
        mnav = _nav(rng.normal(0.006, 0.03, 120), start="2000-01-31", freq="ME")
        self.assertAlmostEqual(sharpe_excess(mnav, 0.05, periods_per_year=12),
                               sharpe_ratio(mnav, 0.05, 12), places=12)

    def test_constant_excess_return_is_zero(self):
        idx = pd.date_range("2020-01-06", periods=3001, freq="B")
        nav = pd.Series(np.cumprod(np.r_[100.0, np.full(3000, 1.000731)]), index=idx)
        r = nav.to_numpy()[1:] / nav.to_numpy()[:-1] - 1 - 0.03 / 252
        self.assertGreater(r.var(), 0.0)  # rounding noise: the tolerance is what is tested
        self.assertEqual(sharpe_excess(nav, 0.03), 0.0)

    def test_bad_inputs_warn_or_raise(self):
        with self.assertWarns(UserWarning):
            sharpe_excess(self.nav, 4.0)  # a percentage passed as a decimal
        with self.assertRaises(ValueError):
            sharpe_excess(self.nav, 0.02, exposure=float("nan"))


class BuildShortRateTest(unittest.TestCase):
    def test_sources_are_joined_without_extra_lag(self):
        # Row dated 1981-08-31 holds July's observation; row 1981-09-30 holds August's.
        monthly = pd.Series([15.0, 14.0, 13.0],
                            index=pd.to_datetime(["1981-07-31", "1981-08-31", "1981-09-30"]))
        daily = pd.Series([12.0, np.nan, 11.5],
                          index=pd.to_datetime(["1981-09-01", "1981-09-02", "1981-09-03"]))
        s = build_short_rate(daily, monthly)
        self.assertAlmostEqual(s[pd.Timestamp("1981-06-15")], 0.15)  # June = row of July
        self.assertAlmostEqual(s[pd.Timestamp("1981-07-15")], 0.14)  # July = row of August
        self.assertAlmostEqual(s[pd.Timestamp("1981-08-31")], 0.13)  # August = row of Sept.
        self.assertAlmostEqual(s[pd.Timestamp("1981-09-01")], 0.12)  # daily from 1981-09-01
        self.assertAlmostEqual(s[pd.Timestamp("1981-09-02")], 0.12)  # a missing quote: carried
        self.assertAlmostEqual(s[pd.Timestamp("1981-09-03")], 0.115)
        self.assertEqual(s.index[0], pd.Timestamp("1981-06-01"))

    def test_daily_quote_before_1981_09_01_is_not_used(self):
        monthly = pd.Series([14.0, 13.0], index=pd.to_datetime(["1981-08-31", "1981-09-30"]))
        daily = pd.Series([99.0, 12.0], index=pd.to_datetime(["1981-08-20", "1981-09-01"]))
        s = build_short_rate(daily, monthly)
        self.assertAlmostEqual(s[pd.Timestamp("1981-08-20")], 0.13)
        self.assertAlmostEqual(s[pd.Timestamp("1981-08-31")], 0.13)
        self.assertAlmostEqual(s[pd.Timestamp("1981-09-01")], 0.12)

    def test_a_gap_carries_the_last_rate_forward(self):
        # The monthly table stops at June 1981; the daily one starts 1981-09-01: July and
        # August take June's rate, not the September quote.
        monthly = pd.Series([10.0], index=pd.to_datetime(["1981-07-31"]))
        daily = pd.Series([12.0], index=pd.to_datetime(["1981-09-01"]))
        s = build_short_rate(daily, monthly)
        self.assertAlmostEqual(s[pd.Timestamp("1981-08-15")], 0.10)
        self.assertAlmostEqual(s[pd.Timestamp("1981-09-01")], 0.12)

    def test_load_short_rate_reads_both_tables(self):
        calls = []

        def fake_load_dataset(name, columns=None, **kwargs):
            calls.append((name, tuple(columns)))
            if name == "All-Daily-Rates":
                return pd.DataFrame({"date": ["1981-09-01", "1981-09-02"],
                                     "yield_3_month": [12.0, None]})
            return pd.DataFrame({"datetime": ["1981-08-31"], "tb3ms": [14.0]})

        fake = types.ModuleType("pwb.datasets")
        fake.load_dataset = fake_load_dataset
        import pwb
        with mock.patch.dict(sys.modules, {"pwb.datasets": fake}), \
                mock.patch.object(pwb, "datasets", fake, create=True):
            s = load_short_rate()
        self.assertEqual(calls, [("All-Daily-Rates", ("date", "yield_3_month")),
                                 ("All-Monthly-CoreEconomicData", ("datetime", "tb3ms"))])
        self.assertAlmostEqual(s[pd.Timestamp("1981-07-15")], 0.14)
        self.assertAlmostEqual(s[pd.Timestamp("1981-09-01")], 0.12)
        self.assertEqual(s.index[-1], pd.Timestamp("1981-09-01"))  # the empty quote is dropped

    def test_daily_only(self):
        daily = pd.Series([4.0, 4.2], index=pd.to_datetime(["2020-01-02", "2020-01-06"]))
        s = build_short_rate(daily, pd.Series(dtype=float))
        self.assertAlmostEqual(s[pd.Timestamp("2020-01-04")], 0.04)
        self.assertAlmostEqual(s[pd.Timestamp("2020-01-06")], 0.042)

    def test_empty_sources_raise(self):
        with self.assertRaises(ValueError):
            build_short_rate(pd.Series(dtype=float), pd.Series(dtype=float))


if __name__ == "__main__":
    unittest.main()
