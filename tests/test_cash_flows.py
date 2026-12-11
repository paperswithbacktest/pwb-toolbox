"""``add_cash`` flows and the same-book gross NAV (0.2.11).

0.2.8 (sharpefix5b): ORB books its intraday P&L with ``broker.add_cash`` and
submits no order. The funding and margin blocks read "0 refusals" without having
seen the book, the same-book gross did not see the costs booked that way, and the
gross was the net NAV plus cumulative costs, not reinvested -- below the net on a
book that compounds a lot (btcseas), a Sharpe inflated on another (ordinfo).
"""

import contextlib
import io
import math
import unittest

import numpy as np

from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.backtesting import cash_flows

from _synthetic import offline, panel

N = 40
CASH = 100_000.0


def _prices():
    rng = np.random.default_rng(5)
    return panel({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))})


class _Base(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True


class BooksItsPnl(_Base):
    """The ORB pattern: P&L and a cost booked as cash, no order."""

    def next(self):
        super().next()
        self.broker.add_cash(100.0)
        self.broker.add_cash(-10.0, kind="cost")


class OldStyle(_Base):
    def next(self):
        super().next()
        self.broker.add_cash(5.0)


class BadKind(_Base):
    def next(self):
        super().next()
        self.broker.add_cash(-1.0, kind="fee")


class Trades(_Base):
    def next(self):
        super().next()
        i = len(self)
        if i % 4 == 1:
            self.order_target_percent(self.datas[0], 0.9)
        elif i % 4 == 3:
            self.order_target_percent(self.datas[0], 0.0)


def _run(cls, commission=0.0):
    out = io.StringIO()
    with offline(_prices()), contextlib.redirect_stdout(out):
        strategy = be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=cls, strategy_kwargs={},
            symbols=["A"], start_date="2020-01-01", cash=CASH,
            broker_kwargs={"commission": commission},
        )
    return strategy, out.getvalue()


class CashFlowsTest(unittest.TestCase):
    def test_flows_are_counted_and_the_checks_say_they_saw_nothing(self):
        s, printed = _run(BooksItsPnl)
        n = len(s.log_data)
        flows = s.run_report["cash_flows"]
        self.assertEqual(flows["flows"], 2 * n)
        self.assertEqual((flows["inflows"], flows["outflows"]), (n, n))
        self.assertAlmostEqual(flows["total"], 90.0 * n)
        self.assertEqual(flows["sign"], "positive")
        self.assertEqual(flows["costs"]["flows"], n)
        self.assertAlmostEqual(flows["costs"]["total"], 10.0 * n)
        # the last bar's flows never reach the NAV
        self.assertAlmostEqual(flows["pending_at_end"], 90.0)
        self.assertEqual(s.run_report["funding"]["submitted"], 0)
        self.assertEqual(s.run_report["funding"]["status"], "not_checked")
        self.assertEqual(s.run_report["margin"]["status"], "not_checked")
        self.assertIn("status 'not_checked'", printed)

    def test_a_flow_reaches_the_nav_on_the_next_bar(self):
        s, _ = _run(BooksItsPnl)
        values = [p["value"] for p in s.log_data]
        for k, v in enumerate(values):
            self.assertAlmostEqual(v, CASH + 90.0 * k, places=6)

    def test_the_same_book_gross_adds_back_the_costs_booked_as_cash(self):
        s, _ = _run(BooksItsPnl)
        n = len(s.log_data)
        book = s.run_report["same_book"]
        self.assertAlmostEqual(book["add_cash_costs"], 10.0 * (n - 1))
        legacy = [p["value"] for p in s.nav_gross_samebook]
        for k, v in enumerate(legacy):
            self.assertAlmostEqual(v, CASH + 100.0 * k, places=6)
        self.assertEqual(book["reference"], "nav_gross_samebook_reinvested")
        self.assertEqual(len(s.nav_gross_samebook_reinvested), n)

    def test_a_run_with_orders_is_checked(self):
        s, _ = _run(Trades)
        self.assertGreater(s.run_report["funding"]["submitted"], 0)
        self.assertEqual(s.run_report["funding"]["status"], "checked")
        self.assertEqual(s.run_report["cash_flows"]["flows"], 0)

    def test_kind_is_optional_and_checked(self):
        s, _ = _run(OldStyle)
        self.assertEqual(s.run_report["cash_flows"]["costs"]["flows"], 0)
        self.assertEqual(s.run_report["funding"]["status"], "not_checked")
        with self.assertRaises(ValueError):
            _run(BadKind)

    def test_commissions_are_marked_on_the_nav_they_reach(self):
        s, _ = _run(Trades, commission=0.002)
        paid = sum(float(o.executed.comm) for o in s.broker.orders if o.status == o.Completed)
        self.assertGreater(paid, 0)
        book = s.run_report["same_book"]
        self.assertAlmostEqual(book["commissions"], paid, places=6)
        self.assertAlmostEqual(s.nav_gross_samebook[-1]["value"], s.log_data[-1]["value"] + paid,
                               places=6)

    def test_reinvested_gross_adds_each_days_costs_to_its_return(self):
        net = [100.0, 99.0, 98.01]
        gross = [100.0, 100.0, 100.01]  # costs 0, 1, 2
        out = cash_flows.samebook_reinvested(net, gross)
        self.assertAlmostEqual(out[1], 100.0)
        self.assertAlmostEqual(out[2], 100.0 * (1 + (98.01 - 99.0 + 1.0) / 99.0))
        dated = cash_flows.samebook_reinvested([["d0", 100.0], ["d1", 99.0]], [["d0", 100.0], ["d1", 100.0]])
        self.assertEqual(dated, [["d0", 100.0], ["d1", 100.0]])

    def test_the_legacy_gross_is_biased_when_costs_are_large(self):
        # a book earning 5 % a day net and paying 1 % of its NAV a day in costs:
        # its gross earns 6 % a day; the legacy gross does not
        net, costs = [1000.0], [0.0]
        for _ in range(250):
            costs.append(costs[-1] + 0.01 * net[-1])
            net.append(net[-1] * 1.05)
        legacy = [n + c for n, c in zip(net, costs)]
        reinvested = cash_flows.samebook_reinvested(net, legacy)
        r = [b / a - 1 for a, b in zip(reinvested, reinvested[1:])]
        self.assertTrue(all(math.isclose(x, 0.06, rel_tol=1e-9) for x in r))
        r_legacy = [b / a - 1 for a, b in zip(legacy, legacy[1:])]
        self.assertLess(r_legacy[-1], 0.0505)


if __name__ == "__main__":
    unittest.main()
