"""``attrs["pwb_routes"]`` names the columns of the panel, not every candidate read.

0.2.8 (sharpefix5b, mamf): ``HYG`` is a reused ticker; its dated name
``HYG_20040511`` routes to ``StructuredProducts-Daily-Price``. ``get_pricing``
kept the ETF's rows under ``HYG`` but left the rejected candidate in the routes,
and ``margin="auto"`` ran a 100 % ETF panel on the cash account.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import pwb.datasets as ds
from pwb.backtesting.backtest_engine import _margin_account
from pwb.datasets import pit_universe

ETF = "paperswithbacktest/ETFs-Daily-Price"
SP = "paperswithbacktest/StructuredProducts-Daily-Price"


def _bars(symbol, start, end, price):
    dates = pd.bdate_range(start, end)
    closes = np.full(len(dates), price)
    return pd.DataFrame({
        "symbol": symbol, "date": dates.strftime("%Y-%m-%d"), "open": closes,
        "high": closes, "low": closes, "close": closes, "volume": 1000,
    })


TABLES = {
    "ETFs-Daily-Price": pd.concat([
        _bars("HYG", "2007-04-11", "2026-10-30", 80.0),
        _bars("SPY", "2000-01-03", "2026-10-30", 100.0),
    ], ignore_index=True),
    "StructuredProducts-Daily-Price": _bars("HYG_20040511", "2001-01-02", "2004-05-11", 25.0),
    "Universe-Daily-Price": pd.DataFrame({
        "symbol": ["HYG", "SPY", "HYG_20040511"],
        "repo_id": [ETF, ETF, SP],
        "liquidity": 1.0,
        "max_pct_change": 0.1,
    }),
}


class _FakeHub:
    def __init__(self, tables):
        self.tables = tables

    def __call__(self, dataset_name, split, hf_token, symbols=None):
        df = self.tables[dataset_name].copy()
        if symbols is not None:
            df = df[df["symbol"].isin(symbols)]
        return df.reset_index(drop=True)


class RoutesInPanelTest(unittest.TestCase):
    def setUp(self):
        self.saved = dict(pit_universe._cache)
        pit_universe._cache.clear()

    def tearDown(self):
        pit_universe._cache.clear()
        pit_universe._cache.update(self.saved)

    def _pricing(self, symbols, start, end, **kwargs):
        with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "x"}), \
             mock.patch.object(ds, "_get_pwb_api_key", return_value=None), \
             mock.patch.object(ds, "_load_dataset_from_hf", _FakeHub(TABLES)), \
             contextlib.redirect_stdout(io.StringIO()):
            return ds.get_pricing(symbols, fields=["close"], start_date=start, end_date=end,
                                  **kwargs)

    def test_a_rejected_candidate_leaves_no_route(self):
        prices = self._pricing(["HYG", "SPY"], "2010-01-01", "2012-12-31")
        self.assertTrue((prices["HYG"]["close"].dropna() == 80.0).all())
        routes = dict(prices.attrs["pwb_routes"])
        self.assertEqual(set(routes), {"HYG", "SPY"})
        self.assertTrue(all("ETFs-" in r for r in routes.values()), routes)

    def test_auto_margin_reads_an_all_etf_panel_as_reg_t(self):
        prices = self._pricing(["HYG", "SPY"], "2010-01-01", "2012-12-31")
        self.assertEqual(_margin_account("auto", prices.attrs["pwb_routes"]), "reg_t")

    def test_the_period_read_prunes_the_same_way(self):
        prices = self._pricing(["HYG", "SPY"], "2010-01-01", "2012-12-31", period_years=1)
        self.assertEqual(set(prices.attrs["pwb_routes"]), {"HYG", "SPY"})

    def test_a_kept_dated_name_keeps_its_route(self):
        prices = self._pricing(["HYG_20040511"], "2002-01-01", "2003-12-31")
        self.assertEqual(dict(prices.attrs["pwb_routes"]), {"HYG_20040511": "StructuredProducts-Daily-Price"})


if __name__ == "__main__":
    unittest.main()
