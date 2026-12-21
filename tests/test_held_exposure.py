"""The funding audit reports how much of the NAV the book held (0.2.21).

``run_report["funding"]`` carries ``mean_long``, ``mean_short``, ``mean_gross`` and ``max_gross``:
the legs at each bar's close over that bar's NAV, averaged over every bar of the run. A book that
holds a tenth of its capital says so, whatever its target weights asked for.
"""

import unittest

from pwb.backtesting import backtest_engine as be

from test_exposure_rule import Weights, _prices, _run


def _funding(strategy):
    return strategy.funding_audit


class HeldExposureTest(unittest.TestCase):
    def test_small_book_reports_small_exposure(self):
        strategy = _run(_prices(), strategy_kwargs={"weights": {"A": 0.1}})
        funding = _funding(strategy)
        self.assertLess(funding["mean_gross"], 0.15)
        self.assertGreater(funding["mean_gross"], 0.05)
        self.assertEqual(funding["mean_short"], 0.0)

    def test_full_book_reports_full_exposure(self):
        strategy = _run(_prices(), strategy_kwargs={"weights": {"A": 0.5, "B": 0.4}})
        funding = _funding(strategy)
        self.assertGreater(funding["mean_gross"], 0.8)
        self.assertLess(funding["mean_gross"], 1.0)
        self.assertAlmostEqual(funding["mean_gross"], funding["mean_long"] + funding["mean_short"])

    def test_long_short_counts_both_legs(self):
        strategy = _run(
            _prices(), strategy_kwargs={"weights": {"A": 0.5, "B": -0.5}},
            book="long_short",
        )
        funding = _funding(strategy)
        self.assertGreater(funding["mean_short"], 0.4)
        self.assertGreater(funding["mean_long"], 0.4)
        self.assertGreater(funding["mean_gross"], 0.8)
        self.assertGreaterEqual(funding["max_gross"], funding["mean_gross"])

    def test_report_exports_the_figures(self):
        strategy = _run(_prices(), strategy_kwargs={"weights": {"A": 0.3}})
        for key in ("mean_long", "mean_short", "mean_gross", "max_gross"):
            self.assertIn(key, strategy.funding_audit)


if __name__ == "__main__":
    unittest.main()
