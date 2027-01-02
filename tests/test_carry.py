"""``pwb.datasets.carry``: the interest a spot or a bond price leaves out.

A backtest that holds ``Forex-Daily-Price`` books the spot change only; the
currency papers report the spot change plus the interest differential. On
``diversification_effect_of_naive_and_optimized_carry_trades`` the Sharpe goes
from -0.33 to +0.37 once the differential is credited (C52 triage, 2026-12-05).
These tests pin the arithmetic, the point-in-time rule and what happens to a
currency without a rate, on synthetic tables (no network).
"""

import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

import pwb.datasets as pwb_ds
from pwb.datasets import carry


def _rows(symbol, dates, values):
    return pd.DataFrame({"symbol": symbol, "date": pd.to_datetime(dates), "open": values,
                         "high": values, "low": values, "close": values, "volume": 0.0})


class FakeHub:
    """``load_dataset`` over two in-memory tables; records the calls."""

    def __init__(self, bonds, forex, monthly=None):
        self.tables = {"Bonds-Daily-Price": bonds, "Forex-Daily-Price": forex,
                       "All-Monthly-InterestRates": monthly}
        self.calls = []

    def __call__(self, path, symbols=None, start=None, end=None, rate_to_price=True, **kw):
        self.calls.append({"path": path, "symbols": symbols, "rate_to_price": rate_to_price})
        df = self.tables[path]
        if symbols is not None:
            df = df[df["symbol"].isin(symbols)]
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["date"] <= pd.Timestamp(end)]
        return df.copy()


def _hub(bonds, forex, monthly=None):
    return mock.patch.object(pwb_ds, "load_dataset", FakeHub(bonds, forex, monthly))


def _monthly(symbol, first, rates):
    """Rows of the monthly table as published: month-end dates as text, rates in percent."""
    dates = pd.period_range(first, periods=len(rates), freq="M").to_timestamp("M").normalize()
    return pd.DataFrame({"symbol": symbol, "date": dates, "rate": rates,
                         "known_at": pd.Timestamp("2026-12-29", tz="UTC"), "status": "A"})


MONTH_ENDS = ["2020-01-31", "2020-02-28", "2020-03-31", "2020-04-30"]


class CurrencyArithmetic(unittest.TestCase):
    def setUp(self):
        self.bonds = pd.concat([
            _rows("US3M", MONTH_ENDS, [2.0, 2.0, 2.0, 2.0]),     # percent, as stored
            _rows("AU1Y", MONTH_ENDS, [6.0, 6.0, 6.0, 6.0]),
        ])
        self.forex = _rows("AUDUSD", MONTH_ENDS, [0.70, 0.70, 0.77, 0.77])

    def test_flat_spot_earns_the_differential(self):
        with _hub(self.bonds, self.forex):
            out = pwb_ds.fx_carry_return("AUDUSD", frequency="M")
        first = out.iloc[0]
        tau = 28 / 365
        self.assertAlmostEqual(first["spot_return"], 0.0)
        self.assertAlmostEqual(first["carry"], (0.06 - 0.02) * tau, places=12)
        self.assertAlmostEqual(first["total_return"], first["carry"], places=12)
        self.assertEqual(first["days"], 28)

    def test_total_is_the_funded_deposit(self):
        with _hub(self.bonds, self.forex):
            out = pwb_ds.fx_carry_return("AUDUSD", frequency="M")
        row = out[out["date"] == pd.Timestamp("2020-03-31")].iloc[0]
        tau = 32 / 365
        expected = 1.1 * (1 + 0.06 * tau) - (1 + 0.02 * tau)
        self.assertAlmostEqual(row["spot_return"], 0.1, places=12)
        self.assertAlmostEqual(row["total_return"], expected, places=12)
        self.assertAlmostEqual(row["carry"], expected - 0.1, places=12)

    def test_usd_first_spelling_is_long_the_other_currency(self):
        forex = _rows("JPYUSD", MONTH_ENDS, [0.0090, 0.0090, 0.0099, 0.0099])
        bonds = pd.concat([_rows("US3M", MONTH_ENDS, [2.0] * 4), _rows("JP3M", MONTH_ENDS, [0.0] * 4)])
        with _hub(bonds, forex) as hub:
            out = pwb_ds.fx_carry_return("USDJPY", frequency="M")
        self.assertEqual(set(out["symbol"]), {"JPYUSD"})
        self.assertEqual(hub.calls[0]["symbols"], ["JPYUSD"])
        self.assertAlmostEqual(out["spot_return"].iloc[1], 0.1, places=12)
        self.assertLess(out["carry"].iloc[0], 0.0)  # long yen pays the dollar rate

    def test_rates_are_read_as_yields_not_prices(self):
        with _hub(self.bonds, self.forex) as hub:
            pwb_ds.fx_carry_return("AUDUSD", frequency="M")
        bond_calls = [c for c in hub.calls if c["path"] == "Bonds-Daily-Price"]
        self.assertTrue(bond_calls)
        self.assertTrue(all(c["rate_to_price"] is False for c in bond_calls))


class PointInTime(unittest.TestCase):
    def test_the_rate_of_t_pays_the_period_from_t(self):
        dates = pd.bdate_range("2021-01-04", periods=6)
        us = _rows("US3M", dates, [1.0] * 6)
        # the Australian rate jumps on the 4th date: only the period that STARTS there earns it
        au = _rows("AU1Y", dates, [1.0, 1.0, 1.0, 9.0, 9.0, 9.0])
        fx = _rows("AUDUSD", dates, [0.7] * 6)
        with _hub(pd.concat([us, au]), fx):
            out = pwb_ds.fx_carry_return("AUDUSD")
        carry = out.set_index("date")["carry"]
        self.assertAlmostEqual(carry[dates[3]], 0.0, places=15)   # period dates[2] -> dates[3]
        # the median of three adopts the jump one quote later
        self.assertAlmostEqual(carry[dates[4]], 0.0, places=15)
        self.assertGreater(carry[dates[5]], 0.0)

    def test_a_one_day_bad_print_is_ignored(self):
        dates = pd.bdate_range("2024-05-01", periods=7)
        br = _rows("BR3M", dates, [10.6, 10.6, 10.6, -5.01, 10.6, 10.6, 10.6])
        rates = None
        with _hub(br, _rows("BRLUSD", dates, [0.2] * 7)):
            rates = pwb_ds.short_rates("BRL")
        self.assertTrue(np.allclose(rates["BRL"].values, 0.106))

    def test_a_stale_rate_is_no_rate(self):
        dates = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-02-15", "2022-02-16"])
        us = _rows("US3M", dates, [1.0] * 4)
        au = _rows("AU1Y", dates[:2], [5.0, 5.0])  # stops quoting on 4 January
        fx = _rows("AUDUSD", dates, [0.7] * 4)
        with _hub(pd.concat([us, au]), fx):
            out = pwb_ds.fx_carry_return("AUDUSD", max_stale_days=10)
        # the period that starts on 4 January earns that day's quote, the one that
        # starts on 15 February has no quote younger than ten days
        self.assertTrue(np.isfinite(out["carry"].iloc[:2]).all())
        self.assertTrue(np.isnan(out["carry"].iloc[2]))

    def test_next_source_fills_where_the_first_has_no_quote(self):
        dates = pd.bdate_range("1993-01-04", periods=4)
        fr = _rows("FR3M", dates, [9.0] * 4)
        de = _rows("DE3M", dates[2:], [7.0, 7.0])
        with _hub(pd.concat([fr, de]), _rows("EURUSD", dates, [1.1] * 4)):
            rates, src = pwb_ds.short_rates("EUR", return_sources=True)
        self.assertEqual(list(src["EUR"]), ["FR3M", "FR3M", "DE3M", "DE3M"])
        self.assertEqual(list(rates["EUR"].round(4)), [0.09, 0.09, 0.07, 0.07])


class MissingRates(unittest.TestCase):
    def setUp(self):
        self.bonds = _rows("US3M", MONTH_ENDS, [2.0] * 4)
        self.forex = pd.concat([_rows("SGDUSD", MONTH_ENDS, [1.0, 1.01, 1.02, 1.03])])

    def test_raise_by_default_and_names_the_currency(self):
        with _hub(self.bonds, self.forex):
            with self.assertRaises(ValueError) as ctx:
                pwb_ds.fx_carry_return("USDSGD")
        self.assertIn("SGD", str(ctx.exception))

    def test_nan_leaves_the_total_empty(self):
        with _hub(self.bonds, self.forex):
            out = pwb_ds.fx_carry_return("USDSGD", frequency="M", missing="nan")
        self.assertTrue(out["carry"].isna().all())
        self.assertTrue(out["total_return"].isna().all())
        self.assertTrue(out["spot_return"].notna().all())

    def test_spot_gives_no_interest_and_warns(self):
        with _hub(self.bonds, self.forex):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = pwb_ds.fx_carry_return("USDSGD", frequency="M", missing="spot")
        self.assertTrue((out["carry"] == 0.0).all())
        np.testing.assert_allclose(out["total_return"], out["spot_return"])
        self.assertTrue(any(issubclass(w.category, carry.CarryRateWarning) for w in caught))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            pwb_ds.fx_carry_return("EURUSD", missing="zero")
        with self.assertRaises(ValueError):
            pwb_ds.fx_carry_return("EURGBP")
        with self.assertRaises(ValueError):
            pwb_ds.short_rates("SGD")


class MonthlyRates(unittest.TestCase):
    """CHF, SEK, NOK... read monthly averages, two calendar months after the month they measure."""

    NO_BONDS = _rows("US3M", MONTH_ENDS, [2.0] * 4).iloc[:0]
    NO_FOREX = _rows("SEKUSD", MONTH_ENDS, [0.1] * 4)

    def _rates(self, key, monthly, **kwargs):
        with _hub(self.NO_BONDS, self.NO_FOREX, monthly):
            return pwb_ds.short_rates(key, return_sources=True, **kwargs)

    def test_a_month_is_used_from_the_first_day_of_the_second_month_after(self):
        rates, _ = self._rates("SEK", _monthly("SWE_3_MONTH", "2020-01", [1.0, 2.0, 3.0]))
        sek = rates["SEK"]
        self.assertEqual(sek.index[0], pd.Timestamp("2020-03-02"))  # January, never before March
        self.assertAlmostEqual(sek["2020-03-31"], 0.01)
        self.assertAlmostEqual(sek["2020-04-01"], 0.02)
        self.assertAlmostEqual(sek["2020-04-30"], 0.02)
        self.assertAlmostEqual(sek["2020-05-01"], 0.03)

    def test_the_future_does_not_change_the_past(self):
        short = _monthly("SWE_3_MONTH", "2020-01", [1.0, 2.0, 3.0])
        long = _monthly("SWE_3_MONTH", "2020-01", [1.0, 2.0, 3.0, 99.0, 99.0])
        a, _ = self._rates("SEK", short, end="2020-05-29")
        b, _ = self._rates("SEK", long, end="2020-05-29")
        pd.testing.assert_frame_equal(a, b)

    def test_a_late_start_reads_the_same_rates(self):
        table = _monthly("SWE_3_MONTH", "2019-01", [float(i) for i in range(1, 25)])
        whole, _ = self._rates("SEK", table)
        late, _ = self._rates("SEK", table, start="2020-06-10")
        pd.testing.assert_frame_equal(late, whole["2020-06-10":])

    def test_the_last_month_expires(self):
        rates, _ = self._rates("SEK", _monthly("SWE_3_MONTH", "2020-01", [1.0]))
        # used from 1 March, replaced on 1 April, ten days of grace
        self.assertEqual(rates["SEK"].last_valid_index(), pd.Timestamp("2020-04-10"))

    def test_gaps_and_a_zero_average_read_the_next_series(self):
        three = _monthly("HUN_3_MONTH", "2021-04", [0.9, 0.9, 0.95, 0.0, 1.4, 1.6])
        night = _monthly("HUN_OVERNIGHT", "2021-04", [0.6, 0.6, 0.7, 0.8, 1.1, 1.3])
        rates, src = self._rates("HUF", pd.concat([three, night]))
        # July 2021 (zero) is due on 1 September: June stands ten more days, then the overnight
        self.assertEqual(src["HUF"]["2021-09-10"], "HUN_3_MONTH")
        self.assertEqual(src["HUF"]["2021-09-13"], "HUN_OVERNIGHT")
        self.assertAlmostEqual(rates["HUF"]["2021-09-13"], 0.008)
        self.assertEqual(src["HUF"]["2021-10-01"], "HUN_3_MONTH")

    def test_the_noisy_swiss_overnight_years_are_left_out(self):
        rates, _ = self._rates("CHF", _monthly("CHE_OVERNIGHT", "1988-11", [3.0, 4.0, 5.0]))
        self.assertEqual(rates.index[0], pd.Timestamp("1989-03-01"))
        self.assertAlmostEqual(rates["CHF"].iloc[0], 0.05)

    def test_carry_against_the_dollar_names_both_series(self):
        dates = pd.to_datetime(["2020-03-31", "2020-04-30", "2020-05-29"])
        bonds = _rows("US3M", dates, [2.0] * 3)
        forex = _rows("SEKUSD", dates, [0.1] * 3)
        with _hub(bonds, forex, _monthly("SWE_3_MONTH", "2020-01", [6.0, 8.0, 8.0])):
            out = pwb_ds.fx_carry_return("USDSEK", frequency="M")
        self.assertAlmostEqual(out["carry"].iloc[0], (0.06 - 0.02) * 30 / 365, places=12)
        self.assertAlmostEqual(out["carry"].iloc[1], (0.08 - 0.02) * 29 / 365, places=12)
        self.assertEqual(set(out["source_foreign"]), {"SWE_3_MONTH"})

    def test_the_other_currencies_never_read_the_monthly_table(self):
        bonds = pd.concat([_rows("US3M", MONTH_ENDS, [2.0] * 4), _rows("AU1Y", MONTH_ENDS, [6.0] * 4)])
        with _hub(bonds, _rows("AUDUSD", MONTH_ENDS, [0.7] * 4)) as hub:
            pwb_ds.fx_carry_return("AUDUSD", frequency="M")
            pwb_ds.short_rates(sorted(carry.CURRENCY_RATE_SOURCES))
        self.assertNotIn("All-Monthly-InterestRates", {c["path"] for c in hub.calls})
        self.assertFalse(set(carry.CURRENCY_RATE_SOURCES) & set(carry.MONTHLY_RATE_SOURCES))


class Bonds(unittest.TestCase):
    def test_constant_yield_earns_its_yield_over_cash(self):
        dates = MONTH_ENDS
        bonds = pd.concat([_rows("IT10Y", dates, [4.0] * 4), _rows("IT3M", dates, [1.0] * 4)])
        with _hub(bonds, _rows("EURUSD", dates, [1.1] * 4)):
            out = pwb_ds.bond_excess_return("IT10Y", frequency="M")
        row = out.iloc[0]
        tau = 28 / 365
        self.assertAlmostEqual(row["price_return"], 0.0, places=15)  # what the price series books
        self.assertAlmostEqual(row["rolled_return"], 1.04 ** tau - 1.0, places=12)
        self.assertAlmostEqual(row["cash"], 0.01 * tau, places=12)
        self.assertAlmostEqual(row["excess_return"], 1.04 ** tau - 1.0 - 0.01 * tau, places=12)
        self.assertAlmostEqual(row["carry"], row["excess_return"], places=15)

    def test_euro_member_without_its_own_bill_reads_the_euro_rate_after_adoption(self):
        dates = ["1998-11-30", "1998-12-31", "1999-01-29", "1999-02-26"]
        bonds = pd.concat([_rows("BE10Y", dates, [4.0] * 4), _rows("DE3M", dates, [3.0] * 4)])
        with _hub(bonds, _rows("EURUSD", dates, [1.1] * 4)):
            out = pwb_ds.bond_excess_return("BE10Y", frequency="M", missing="nan")
        rate = out.set_index("date")["rate_local"]
        self.assertTrue(np.isnan(rate[pd.Timestamp("1998-12-31")]))  # Belgian franc: no rate
        self.assertAlmostEqual(rate[pd.Timestamp("1999-02-26")], 0.03)

    def test_country_without_any_rate(self):
        dates = MONTH_ENDS
        bonds = _rows("SE10Y", dates, [2.0] * 4)
        with _hub(bonds, _rows("EURUSD", dates, [1.1] * 4)):
            with self.assertRaises(ValueError):
                pwb_ds.bond_excess_return("SE10Y")
            out = pwb_ds.bond_excess_return("SE10Y", frequency="M", missing="nan")
        self.assertTrue(out["excess_return"].isna().all())

    def test_real_yields_are_refused(self):
        with self.assertRaises(ValueError):
            pwb_ds.bond_excess_return("US10YT")


class TenorsAndResolutions(unittest.TestCase):
    def test_each_rate_names_its_series(self):
        bonds = pd.concat([_rows("US3M", MONTH_ENDS, [2.0] * 4), _rows("AU1Y", MONTH_ENDS, [6.0] * 4)])
        with _hub(bonds, _rows("AUDUSD", MONTH_ENDS, [0.7] * 4)):
            out = pwb_ds.fx_carry_return("AUDUSD", frequency="M")
        self.assertEqual(set(out["source_foreign"]), {"AU1Y"})  # a 1-year rate...
        self.assertEqual(set(out["source_usd"]), {"US3M"})      # ...against a 3-month bill

    def test_bond_rows_name_the_local_series(self):
        bonds = pd.concat([_rows("IT10Y", MONTH_ENDS, [4.0] * 4), _rows("IT3M", MONTH_ENDS, [1.0] * 4)])
        with _hub(bonds, _rows("EURUSD", MONTH_ENDS, [1.1] * 4)):
            out = pwb_ds.bond_excess_return("IT10Y", frequency="M")
        self.assertEqual(set(out["source_local"]), {"IT3M"})

    def test_asof_with_mixed_date_resolutions(self):
        series = pd.Series([0.01, 0.02],
                           index=pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-06"])
                                                  .astype("datetime64[s]")))
        dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-03", "2020-01-07"]).astype("datetime64[us]"))
        got = carry._asof(series, dates, 10)
        self.assertEqual(list(got.values), [0.01, 0.02])

    def test_tables_of_different_resolutions(self):
        bonds = pd.concat([_rows("US3M", MONTH_ENDS, [2.0] * 4), _rows("AU1Y", MONTH_ENDS, [6.0] * 4)])
        bonds["date"] = bonds["date"].astype("datetime64[s]")
        forex = _rows("AUDUSD", MONTH_ENDS, [0.7] * 4)
        forex["date"] = forex["date"].astype("datetime64[us]")
        with _hub(bonds, forex):
            out = pwb_ds.fx_carry_return("AUDUSD", frequency="M")
        self.assertAlmostEqual(out["carry"].iloc[0], 0.04 * 28 / 365, places=12)


if __name__ == "__main__":
    unittest.main()
