"""The exposure rule of ``run_strategy`` (0.2.15): a book is held to the leverage of its paper.

* the limits come from the declared book (``BOOK_LIMITS``) or the paper's figure;
* the orders of a bar that take the book above a limit are cut pro rata to their increase,
  orders that reduce a position are never touched;
* a book within its limits is the same run under "paper" and "legacy", bit for bit;
* ``exposure_rule="legacy"`` (or ``PWB_EXPOSURE_RULE=legacy``) checks nothing.
"""

import os
import unittest
from unittest import mock

import numpy as np

import pwb.engine as pwb_engine
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import offline, panel, walk


class _Harnessed(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True


class Weights(_Harnessed):
    """``weights[name]`` of the NAV, set on the first bar and every ``every`` bars."""

    params = (("weights", {}), ("every", 10), ("later", None), ("later_bar", 0))

    def next(self):
        super().next()
        n = len(self)
        weights = self.p.weights
        if self.p.later is not None and n >= self.p.later_bar:
            weights = self.p.later
        if n % self.p.every == 1 or (self.p.later is not None and n == self.p.later_bar):
            for d in self.datas:
                if d._name in weights:
                    self.order_target_percent(d, weights[d._name])


class BuyingPower(_Harnessed):
    """Buys by size on twice the cash (a Reg T buying power), never a target."""

    def next(self):
        super().next()
        if len(self) == 2:
            d = self.datas[0]
            self.buy(d, size=int(2 * self.broker.getcash() / d.close[0]))


def _prices(names=("A", "B", "C"), n=80, seed=7):
    rng = np.random.default_rng(seed)
    return panel({s: walk(rng, 100.0, 0.0003, 0.01, n) for s in names})


def _run(prices, strategy_cls=Weights, **kwargs):
    strategy_kwargs = kwargs.pop("strategy_kwargs", {})
    with offline(prices):
        return be.run_strategy(
            indicator_cls=None,
            indicator_kwargs={},
            strategy_cls=strategy_cls,
            strategy_kwargs=strategy_kwargs,
            symbols=list(prices.columns.levels[0]),
            start_date="2020-01-01",
            cash=100_000.0,
            broker_kwargs={"commission": 0.0},
            **kwargs,
        )


def _nav(strategy):
    return [row["value"] for row in strategy.log_data]


def _weights(strategy):
    value = strategy.broker.getvalue()
    return {
        d._name: strategy.getposition(d).size * d.close[0] / value for d in strategy.datas
    }


class LimitsTest(unittest.TestCase):
    def test_table(self):
        rule, limits = be._exposure_limits(None, None, None, None)
        self.assertEqual(rule, "paper")
        self.assertEqual((limits["long"], limits["short"], limits["gross"]), (1.0, 1.0, 2.0))
        _, limits = be._exposure_limits("paper", "long_only", None, None)
        self.assertEqual(limits["gross"], 1.0)
        self.assertEqual(limits["source"], "table")
        _, limits = be._exposure_limits("paper", "long_short", 1.6, 0.1)
        self.assertEqual((limits["long"], limits["short"], limits["gross"], limits["net"]),
                         (1.6, 1.6, 1.6, 0.1))
        self.assertEqual(limits["source"], "declared")
        _, limits = be._exposure_limits("paper", "overlay", 3.0, None)
        self.assertEqual((limits["long"], limits["short"], limits["gross"]), (None, None, 3.0))

    def test_overlay_needs_its_notional(self):
        with self.assertRaises(ValueError):
            be._exposure_limits("paper", "overlay", None, None)
        _, limits = be._exposure_limits("paper", "long_short", None, 0.0)  # dollar neutral
        self.assertEqual(limits["net"], 0.0)
        with self.assertRaises(ValueError):
            be._exposure_limits("paper", "long_short", True, None)
        # the archive's rule asks for nothing
        self.assertEqual(be._exposure_limits("legacy", "overlay", None, None), ("legacy", None))

    def test_bad_values(self):
        for args in (("paper", "levered", None, None), ("strict", None, None, None),
                     ("paper", None, 0.0, None), ("paper", None, None, -1.0)):
            with self.assertRaises(ValueError):
                be._exposure_limits(*args)

    def test_environment(self):
        with mock.patch.dict(os.environ, {"PWB_EXPOSURE_RULE": "legacy"}):
            self.assertEqual(be._exposure_limits(None, None, None, None), ("legacy", None))

    def test_margin_alias(self):
        stocks = {"AAPL": "paperswithbacktest/Stocks-Daily-Price"}
        expected = "reg_t" if pwb_engine.name() == "tradewind" else "cash"
        self.assertEqual(be._margin_account("regt", stocks), expected)


class ExposureRuleTest(unittest.TestCase):
    def test_a_book_within_its_limits_is_the_same_run(self):
        prices = _prices()
        kw = {"strategy_kwargs": {"weights": {"A": 0.3, "B": 0.3, "C": -0.3}}}
        paper = _run(prices, **kw)
        legacy = _run(prices, exposure_rule="legacy", **kw)
        self.assertEqual(_nav(paper), _nav(legacy))
        journal = paper.run_report["exposure_rule"]
        self.assertEqual(journal["bars_capped"], 0)
        self.assertGreater(journal["bars_checked"], 0)
        self.assertAlmostEqual(journal["max_requested"]["long"], 0.6, places=2)
        self.assertEqual(legacy.run_report["exposure_rule"], {"rule": "legacy"})
        # the funding re-runs' number is unchanged
        self.assertIsInstance(paper.run_report["exposure_cap"], float)

    def test_the_increase_is_cut_pro_rata(self):
        prices = _prices()
        kw = {"strategy_kwargs": {"weights": {"A": 0.6, "B": -0.6}}}
        st = _run(prices, book="long_only", deleverage=False, **kw)
        journal = st.run_report["exposure_rule"]
        self.assertEqual(journal["gross"], 1.0)
        self.assertGreater(journal["bars_capped"], 0)
        # the first bar: both legs at the same factor; later bars start at the limit, so the
        # top-ups the prices' drift asks for are cancelled
        self.assertGreaterEqual(journal["orders_reduced"], 2)
        self.assertEqual(journal["examples"][0]["date"], journal["first_capped"])
        self.assertAlmostEqual(journal["examples"][0]["factor_long"], 1 / 1.2, places=2)
        self.assertEqual(journal["examples"][0]["factor_short"], journal["examples"][0]["factor_long"])
        first = journal["examples"][0]
        self.assertAlmostEqual(first["sent_long"] + first["sent_short"], 1.0, places=6)
        self.assertAlmostEqual(journal["max_requested"]["gross"], 1.2, places=2)
        # never more than asked; above the limit only by the prices' drift, which is not sold
        series = st.exposure_series
        self.assertTrue(all(l + s <= rl + rs + 1e-9 for _, rl, rs, l, s in series))
        self.assertLess(journal["max_sent"]["gross"], 1.05)

    def test_buying_power_is_cut_to_the_nav(self):
        prices = _prices(names=("A",))
        st = _run(prices, strategy_cls=BuyingPower, margin="reg_t", margin_benchmark=0.0)
        journal = st.run_report["exposure_rule"]
        self.assertEqual(journal["bars_capped"], 1)
        self.assertEqual(journal["orders_reduced"], 1)
        self.assertAlmostEqual(journal["max_requested"]["long"], 2.0, delta=0.05)
        self.assertLessEqual(abs(_weights(st)["A"]), 1.05)  # the prices' drift only
        legacy = _run(prices, strategy_cls=BuyingPower, margin="reg_t", margin_benchmark=0.0,
                      exposure_rule="legacy")
        if pwb_engine.name() == "tradewind":
            self.assertGreater(abs(_weights(legacy)["A"]), 1.5)

    def test_a_sale_is_never_cut(self):
        prices = _prices()
        kw = {"strategy_kwargs": {"weights": {"A": 0.5, "B": 0.45},
                                  "later": {"A": 0.0, "B": 0.45, "C": 0.9}, "later_bar": 31,
                                  "every": 1000}}
        st = _run(prices, **kw)
        journal = st.run_report["exposure_rule"]
        # bar 31: A is sold whole, C is cut to what the sale of A and the limit leave
        self.assertEqual(st.getposition(st.getdatabyname("A")).size, 0)
        self.assertGreater(journal["bars_capped"], 0)
        self.assertLessEqual(journal["max_sent"]["long"], 1.0 + 1e-6)
        w = _weights(st)
        self.assertGreater(w["C"], 0.4)

    def test_cut_to_nothing_is_cancelled(self):
        prices = _prices()
        kw = {"strategy_kwargs": {"weights": {"A": 0.5, "B": 0.5},
                                  "later": {"C": 0.3}, "later_bar": 31, "every": 1000}}
        st = _run(prices, book="long_only", deleverage=False, **kw)
        journal = st.run_report["exposure_rule"]
        if journal["max_held_before"]["long"] >= 1.0:
            self.assertEqual(journal["orders_cancelled"], 1)
            self.assertEqual(st.getposition(st.getdatabyname("C")).size, 0)
        else:  # the prices fell: C gets what is left of the limit
            self.assertEqual(journal["orders_cancelled"], 0)
            self.assertLessEqual(journal["max_sent"]["long"], 1.0 + 1e-6)

    def test_net_limit(self):
        prices = _prices()
        kw = {"strategy_kwargs": {"weights": {"A": 0.6, "B": -0.2}}}
        st = _run(prices, book="long_short", net_exposure_cap=0.1, **kw)
        ex = st.run_report["exposure_rule"]["examples"][0]
        self.assertAlmostEqual(ex["sent_long"] - ex["sent_short"], 0.1, places=4)
        self.assertAlmostEqual(ex["factor_short"], 1.0)

    def test_a_rebalanced_full_book_is_not_cut_for_whole_shares(self):
        names = tuple(f"S{i}" for i in range(20))
        prices = _prices(names=names, n=120, seed=3)
        kw = {"strategy_kwargs": {"weights": {n: 0.05 for n in names}, "every": 10}}
        paper = _run(prices, book="long_only", deleverage=False, **kw)
        legacy = _run(prices, book="long_only", deleverage=False, exposure_rule="legacy", **kw)
        self.assertEqual(paper.run_report["exposure_rule"]["bars_capped"], 0)
        self.assertEqual(_nav(paper), _nav(legacy))

    def test_a_protective_stop_is_not_a_sale(self):
        class StopThenBuy(_Harnessed):
            def next(self):
                super().next()
                a, b = self.getdatabyname("A"), self.getdatabyname("B")
                if len(self) == 2:
                    self.order_target_percent(a, 0.9)
                if len(self) == 5:
                    pos = self.getposition(a).size
                    if pos:
                        self.sell(a, size=pos, exectype=be.bt.Order.Stop, price=0.5 * a.close[0])
                    self.order_target_percent(b, 0.9)

        st = _run(_prices(names=("A", "B")), strategy_cls=StopThenBuy, book="long_only",
                  deleverage=False)
        journal = st.run_report["exposure_rule"]
        self.assertGreater(journal["bars_capped"], 0)
        self.assertLess(_weights(st)["A"] + _weights(st)["B"], 1.1)

    def test_stop_and_limit_orders_on_the_same_name_are_not_cut(self):
        class EntryAndStop(_Harnessed):
            def next(self):
                super().next()
                a = self.getdatabyname("A")
                if len(self) == 3:
                    size = int(1.5 * self.broker.getvalue() / a.close[0])
                    self.buy(a, size=size)
                    self.sell(a, size=size, exectype=be.bt.Order.Stop, price=0.5 * a.close[0])

        st = _run(_prices(names=("A",)), strategy_cls=EntryAndStop, book="long_only",
                  deleverage=False, margin="reg_t", margin_benchmark=0.0)
        journal = st.run_report["exposure_rule"]
        self.assertGreater(journal["orders_reduced"], 0)  # the entry was cut, not the stop
        self.assertGreaterEqual(journal["orders_not_cut"], 1)
        if pwb_engine.name() == "tradewind":
            self.assertLess(_weights(st)["A"], 1.1)

    def test_margin_alias_is_case_insensitive(self):
        stocks = {"AAPL": "paperswithbacktest/Stocks-Daily-Price"}
        expected = "reg_t" if pwb_engine.name() == "tradewind" else "cash"
        self.assertEqual(be._margin_account("Reg_T", stocks), expected)

    def test_overlay_without_notional_raises(self):
        with self.assertRaises(ValueError):
            _run(_prices(), book="overlay")


if __name__ == "__main__":
    unittest.main()
