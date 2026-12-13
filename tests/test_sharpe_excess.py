import unittest
from math import sqrt

import numpy as np
import pandas as pd

from pwb.performance import (
    build_short_rate,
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

    def test_nan_prices_are_skipped(self):
        nav = self.nav.copy()
        nav.iloc[10] = np.nan
        self.assertTrue(np.isfinite(sharpe_excess(nav, 0.02)))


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
