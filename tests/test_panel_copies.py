"""The harness writes the panel in place and hands the feeds views on it.

``run_strategy`` used to hold about 2.6 copies of the price panel on top of the
loaded one: a reindex, the blocks ``pivot_df[columns] = block`` split off, a
``pivot_df[symbol].copy()`` per feed, the Roll fallback's second read of the
whole history. The cells are the same either way, so the NAV must be the same
to the last bit: each run below is compared with the copying path, forced by
``_panel_values`` returning None (what a mixed-dtype panel gets).
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

import pwb.datasets as ds
from pwb.backtesting import backtest_engine as be
from pwb.backtesting import commission as cm

import test_period_loading as pl


def _panel(rows=40, names=("A", "B", "C"), fields=("close", "high", "low", "open", "volume")):
    index = pd.bdate_range("2020-01-01", periods=rows)
    columns = pd.MultiIndex.from_product([list(names), list(fields)])
    values = np.random.default_rng(7).random((rows, len(columns)))
    values[3:6, 1] = np.nan
    return pd.DataFrame(values, index=index, columns=columns)


class ReindexTest(unittest.TestCase):
    def test_same_frame_as_reindex(self):
        panel = _panel()
        for days in (
            panel.index[::2],  # a subset
            pd.bdate_range("2019-12-20", periods=60),  # rows the panel does not have
            panel.index,  # the same rows
        ):
            with self.subTest(days=len(days)):
                out = be._reindex_panel(panel.copy(), days)
                ref = panel.reindex(days)
                pd.testing.assert_frame_equal(out, ref)
                self.assertTrue(out.index.equals(days))
                self.assertTrue(be._panel_values(out).flags.f_contiguous)

    def test_same_rows_in_columns_is_not_copied(self):
        laid = be._reindex_panel(_panel(), _panel().index[1:])
        out = be._reindex_panel(laid, laid.index)
        self.assertTrue(np.shares_memory(be._panel_values(out), be._panel_values(laid)))

    def test_mixed_dtypes_fall_back(self):
        panel = _panel()
        panel[("A", "volume")] = panel[("A", "volume")].astype(np.float32)
        self.assertIsNone(be._panel_values(panel))
        days = panel.index[::3]
        pd.testing.assert_frame_equal(be._reindex_panel(panel, days), panel.reindex(days))


class InPlaceTest(unittest.TestCase):
    def test_set_columns_is_the_assignment(self):
        panel = _panel()
        ref = panel.copy()
        values = be._panel_values(panel)
        columns = [("C", "open"), ("A", "volume"), ("B", "close")]
        block = np.arange(len(panel) * 3, dtype=float).reshape(len(panel), 3)
        be._set_columns(panel, columns, block, values)
        ref[columns] = block
        pd.testing.assert_frame_equal(panel, ref)
        self.assertTrue(np.shares_memory(be._panel_values(panel), values))

    def test_feed_frame_is_a_read_only_view(self):
        panel = _panel()
        values = be._panel_values(panel)
        frame = be._feed_frame(panel, "B", values)
        pd.testing.assert_frame_equal(frame, panel["B"].copy())
        self.assertTrue(np.shares_memory(frame.to_numpy(), values))
        with self.assertRaises(ValueError):
            frame.iloc[0, 0] = 1.0
        self.assertEqual(panel.iloc[0, 5], values[0, 5])

    def test_feed_frame_copies_without_values(self):
        panel = _panel()
        frame = be._feed_frame(panel, "B", None)
        pd.testing.assert_frame_equal(frame, panel["B"])
        frame.iloc[0, 0] = -1.0  # a copy: the panel is untouched
        self.assertNotEqual(panel[("B", "close")].iloc[0], -1.0)


class SameNavTest(pl.SameNavTest):
    """The runs of ``test_period_loading``, against the copying path."""

    def _copying(self, symbols, years, **kw):
        with mock.patch.object(be, "_panel_values", return_value=None):
            return self._run(symbols, years, **kw)

    def test_same_nav(self):
        for years in (None, 1):
            with self.subTest(years=years):
                self.assertSameRun(self._copying(pl.TRADED, years), self._run(pl.TRADED, years))

    def test_same_nav_point_in_time(self):
        for pit_exit in ("hold", "liquidate"):
            for years in (None, 1):
                with self.subTest(pit_exit=pit_exit, years=years):
                    self.assertSameRun(
                        self._copying(["sp500", "SPY"], years, pit_exit=pit_exit),
                        self._run(["sp500", "SPY"], years, pit_exit=pit_exit),
                    )

    def test_same_nav_nominal(self):
        self.assertSameRun(
            self._copying(pl.TRADED, 2, nominal=True), self._run(pl.TRADED, 2, nominal=True)
        )

    def test_same_nav_back_filled(self):
        self.assertSameRun(
            self._copying(pl.TRADED, 1, leading_fill="bfill"),
            self._run(pl.TRADED, 1, leading_fill="bfill"),
        )

    def test_environment_and_zero(self):
        pass  # covered by test_period_loading

    def test_default_reads_once(self):
        pass  # covered by test_period_loading


class RollByPeriodTest(pl._Case):
    """The Roll fallback reads by period when the panel did, and prices the same."""

    def _run(self, years):
        seen = []
        real = ds.get_pricing

        def spy(*a, **k):
            seen.append(k.get("period_years"))
            return real(*a, **k)

        with self.hub.serving(), \
             mock.patch.object(ds, "get_pricing", side_effect=spy), \
             mock.patch.object(cm, "get_pricing", side_effect=spy), \
             mock.patch.object(cm, "load_cost_params", return_value={}):
            ds._READ_MEMO.clear()
            strategy = be.run_strategy(
                None, {}, pl.Rebalance, {}, ["AAA", "BBB", "LATE"], "2016-01-01", 1_000_000.0,
                load_period_years=years,
            )
        rates = {name: s.p.half_spread for name, s in strategy.cost_schemes.items()}
        return strategy, rates, seen

    def test_same_rates_and_nav(self):
        ref, ref_rates, ref_seen = self._run(None)
        out, rates, seen = self._run(1)
        self.assertEqual(ref_seen, [None, None])  # the panel, then the Roll fallback
        self.assertEqual(seen, [1, 1])
        self.assertEqual(rates, ref_rates)
        self.assertTrue(all(rate > 0 for rate in rates.values()))
        self.assertEqual([r["value"] for r in ref.log_data], [r["value"] for r in out.log_data])


if __name__ == "__main__":
    unittest.main()
