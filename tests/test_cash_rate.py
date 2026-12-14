"""``run_strategy(cash_rate=...)``: interest on the cash, at the bill rate of ``sharpe_excess``.

Off (``cash_rate=None``, or ``PWB_CASH_RATE=none``, which ``conftest.py`` sets for the suite:
the default is on since 0.2.15, see ``test_cash_rate_default.py``) the run is the one of 0.2.12,
bit for bit. On, every bar is paid, before
the strategy's ``next``, for the cash held at the previous close: the free cash ``C - S``
at the rate (plus a spread when negative), the short proceeds ``S`` at ``rebate x rate``.
The books are hand-computed: a book wholly in cash, and one short a name that never moves.
"""

import contextlib
import io
import json
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import _long_short_book as lsb
import pwb.engine as pwb_engine
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.performance import sharpe_excess

from _synthetic import offline, panel, walk

RATE = 0.05


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _hex(values):
    return [float(v).hex() for v in values]


class _Harnessed(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True


class Idle(_Harnessed):
    """Never trades: the whole NAV is cash."""


N = 40
SHARES = 100
PRICE = 100.0
OPEN_BAR = 5  # orders placed on bar 4 fill at the open of bar 5


class ShortAndLong(_Harnessed):
    """Short 100 shares of a name that never moves; buy ``long_shares`` of a moving one."""

    params = (("long_shares", 100),)

    def next(self):
        super().next()
        if len(self) - 1 == OPEN_BAR - 1:
            self.sell(self.getdatabyname("S"), size=SHARES)
            self.buy(self.getdatabyname("L"), size=self.p.long_shares)


def _prices(index=None):
    rng = np.random.default_rng(2)
    p = panel({"S": np.full(N, PRICE), "L": walk(rng, PRICE, 0.0, 0.01, N)})
    if index is not None:
        p.index = index
    return p


def _run(strategy_cls, prices, **kwargs):
    strategy_kwargs = kwargs.pop("strategy_kwargs", {})
    with offline(prices):
        return _quiet(
            be.run_strategy,
            indicator_cls=None, indicator_kwargs={}, strategy_cls=strategy_cls,
            strategy_kwargs=strategy_kwargs, symbols=list(prices.columns.levels[0]),
            start_date="2020-01-01", cash=100_000.0, broker_kwargs={"commission": 0.0},
            **kwargs,
        )


def _nav(strategy):
    return [row["value"] for row in strategy.log_data]


class OffIsBitIdentical(unittest.TestCase):
    def test_default_none_and_zero_strings(self):
        base = _quiet(lsb.run_book, cash_rate=None)
        self.assertIsNone(base.run_report["cash_interest"])
        for off in (None, "none", "off", "0", False):
            other = _quiet(lsb.run_book, cash_rate=off)
            self.assertEqual(_hex(lsb.nav(other)), _hex(lsb.nav(base)), off)
            self.assertIsNone(other.run_report["cash_interest"])

    def test_environment_none_is_off_at_the_default(self):
        base = _quiet(lsb.run_book, cash_rate=None)
        with mock.patch.dict(os.environ, {"PWB_CASH_RATE": "none"}):
            other = _quiet(lsb.run_book)
        self.assertEqual(_hex(lsb.nav(other)), _hex(lsb.nav(base)))


class CashBook(unittest.TestCase):
    def test_a_book_in_cash_returns_the_rate_and_its_excess_sharpe_is_zero(self):
        prices = _prices()
        strategy = _run(Idle, prices, cash_rate=RATE)
        nav = np.array(_nav(strategy))
        self.assertEqual(nav[0], 100_000.0)  # nothing before the first close
        np.testing.assert_allclose(nav[1:] / nav[:-1] - 1, RATE / 252, rtol=1e-9, atol=0)
        series = pd.Series(nav, index=prices.index)
        self.assertEqual(sharpe_excess(series, short_rate=RATE), 0.0)
        report = strategy.run_report["cash_interest"]
        self.assertEqual(report["rate"], "constant")
        self.assertEqual(report["bars"], N - 1)
        self.assertAlmostEqual(report["total"], nav[-1] - 100_000.0, places=6)
        self.assertAlmostEqual(report["credit_cash"], report["total"], places=9)
        self.assertEqual(report["credit_short"], 0.0)
        self.assertEqual(report["debit"], 0.0)
        self.assertAlmostEqual(report["mean_annual_rate"], RATE, places=12)
        self.assertAlmostEqual(report["start_nav_share"], report["total"] / 100_000.0, places=15)

    def test_tbill_reads_the_short_rate_of_each_date(self):
        prices = _prices()
        mid = prices.index[N // 2]
        series = pd.Series([0.02, 0.06], index=[pd.Timestamp("2019-01-01"), mid])
        with mock.patch("pwb.performance.short_rate.load_short_rate", return_value=series):
            strategy = _run(Idle, prices, cash_rate="tbill")
        nav = np.array(_nav(strategy))
        ret = nav[1:] / nav[:-1] - 1
        expected = np.where(prices.index[1:] >= mid, 0.06, 0.02) / 252
        np.testing.assert_allclose(ret, expected, rtol=1e-9, atol=0)
        self.assertEqual(strategy.run_report["cash_interest"]["rate"], "tbill")
        self.assertEqual(
            sharpe_excess(pd.Series(nav, index=prices.index), short_rate=series), 0.0
        )

    def test_a_holiday_is_not_paid(self):
        # The harness has no bar on a weekday without a session; the bar after it is paid
        # one weekday of the rate, as sharpe_excess charges it (rate / 252 per return date).
        days = pd.bdate_range("2020-01-01", periods=N + 1)
        index = days.delete(10)
        strategy = _run(Idle, _prices(index), cash_rate=RATE)
        nav = np.array(_nav(strategy))
        np.testing.assert_allclose(nav[1:] / nav[:-1] - 1, RATE / 252, rtol=1e-9, atol=0)
        self.assertEqual(len(nav), N)

    def test_series_argument(self):
        prices = _prices()
        series = pd.Series([0.03], index=[pd.Timestamp("2000-01-01")])
        strategy = _run(Idle, prices, cash_rate=series)
        self.assertEqual(strategy.run_report["cash_interest"]["rate"], "series")
        self.assertAlmostEqual(strategy.run_report["cash_interest"]["mean_annual_rate"], 0.03)


def _hand(strategy, prices, rate, rebate, spread_bps, long_shares):
    """The interest of ``ShortAndLong``, bar by bar, from the cash right after the fills."""
    fill = float(prices[("L", "open")].iloc[OPEN_BAR])
    cash = 100_000.0
    totals = {"credit_cash": 0.0, "credit_short": 0.0, "debit": 0.0}
    rf = rate / 252
    spread = spread_bps / 1e4 / 252
    for i in range(1, N):
        held = i > OPEN_BAR  # the state at the close of bar i-1 holds the book
        shorts = SHARES * PRICE if held else 0.0
        free = cash - shorts
        c = free * rf if free > 0 else 0.0
        s = shorts * rebate * rf
        d = free * (rf + spread) if free < 0 else 0.0
        totals["credit_cash"] += c
        totals["credit_short"] += s
        totals["debit"] += d
        cash += c + s + d
        if i == OPEN_BAR:
            cash += SHARES * PRICE - long_shares * fill
    return totals


class ShortProceeds(unittest.TestCase):
    def _check(self, rebate, spread_bps=0.0, long_shares=SHARES):
        prices = _prices()
        strategy = _run(
            ShortAndLong, prices, cash_rate=RATE, cash_rate_short_rebate=rebate,
            cash_rate_debit_spread_bps=spread_bps, strategy_kwargs={"long_shares": long_shares},
            exposure_rule="legacy",  # 1 050 shares on purpose: above the NAV, funded by the short
        )
        self.assertEqual(strategy.getposition(strategy.getdatabyname("S")).size, -SHARES)
        self.assertEqual(strategy.getposition(strategy.getdatabyname("L")).size, long_shares)
        report = strategy.run_report["cash_interest"]
        expected = _hand(strategy, prices, RATE, rebate, spread_bps, long_shares)
        for key, value in expected.items():
            self.assertAlmostEqual(report[key], value, places=6, msg=key)
        self.assertAlmostEqual(report["total"], sum(expected.values()), places=6)
        return strategy, report

    def test_full_rebate(self):
        _, report = self._check(1.0)
        held = N - 1 - OPEN_BAR
        self.assertAlmostEqual(report["credit_short"], SHARES * PRICE * RATE / 252 * held, places=6)

    def test_no_rebate(self):
        _, report = self._check(0.0)
        self.assertEqual(report["credit_short"], 0.0)

    def test_half_rebate(self):
        self._check(0.5)

    def test_long_funded_by_the_short_proceeds_pays_the_rate_plus_the_spread(self):
        # 1 050 shares at ~100 cost more than the capital: the short proceeds fund the rest,
        # the free cash C - S is negative and pays the rate plus 100 bp
        strategy, report = self._check(1.0, spread_bps=100.0, long_shares=1050)
        self.assertLess(report["debit"], 0.0)
        self.assertEqual(report["debit_spread_bps"], 100.0)

    def test_by_year_adds_up(self):
        _, report = self._check(1.0)
        rows = report["by_year"].values()
        for key in ("credit_cash", "credit_short", "debit"):
            self.assertAlmostEqual(sum(r[key] for r in rows), report[key], places=9)


class FlowInNotifyOrder(_Harnessed):
    """Buys once; books a 1 000 cost with ``add_cash`` from ``notify_order`` on the fill."""

    def next(self):
        super().next()
        if len(self) == 3:
            self.buy(self.getdatabyname("L"), size=100)

    def notify_order(self, order):
        if order.status == order.Completed:
            self.broker.add_cash(-1000.0)


class StrategyFlowsKeepTheirTiming(unittest.TestCase):
    def test_pending_add_cash_is_not_landed_early(self):
        # The interest lands at once and alone: a flow the strategy queued in
        # notify_order reaches the NAV on the same bar with the option as without.
        prices = _prices()
        off = np.array(_nav(_run(FlowInNotifyOrder, prices)))
        on = np.array(_nav(_run(FlowInNotifyOrder, prices, cash_rate=1e-9)))
        self.assertLess(np.max(np.abs(on - off)), 1e-3)

    def test_cost_flows_marks_unchanged(self):
        prices = _prices()
        off = _run(FlowInNotifyOrder, prices)
        on = _run(FlowInNotifyOrder, prices, cash_rate=1e-9)
        self.assertEqual(off.run_report["cash_flows"]["flows"], on.run_report["cash_flows"]["flows"])


class Settings(unittest.TestCase):
    def test_environment(self):
        prices = _prices()
        with mock.patch.dict(os.environ, {
            "PWB_CASH_RATE": "0.05", "PWB_CASH_RATE_SHORT_REBATE": "0.5",
            "PWB_CASH_RATE_DEBIT_SPREAD_BPS": "25",
        }):
            env = _run(ShortAndLong, prices)
        explicit = _run(ShortAndLong, prices, cash_rate=0.05, cash_rate_short_rebate=0.5,
                        cash_rate_debit_spread_bps=25)
        self.assertEqual(_hex(_nav(env)), _hex(_nav(explicit)))
        self.assertEqual(env.run_report["cash_interest"]["short_rebate"], 0.5)

    def test_refused_values(self):
        for kwargs in ({"cash_rate": "libor"}, {"cash_rate": float("nan")},
                       {"cash_rate": [0.05]},
                       {"cash_rate": 0.05, "cash_rate_short_rebate": 1.5},
                       {"cash_rate": 0.05, "cash_rate_debit_spread_bps": -1}):
            with self.assertRaises((ValueError, TypeError), msg=str(kwargs)):
                be._cash_rate_setting(kwargs.get("cash_rate"),
                                      kwargs.get("cash_rate_short_rebate"),
                                      kwargs.get("cash_rate_debit_spread_bps"))

    def test_printed_line(self):
        prices = _prices()
        out = io.StringIO()
        with offline(prices), contextlib.redirect_stdout(out):
            be.run_strategy(
                indicator_cls=None, indicator_kwargs={}, strategy_cls=Idle, strategy_kwargs={},
                symbols=["S", "L"], start_date="2020-01-01", cash=100_000.0,
                broker_kwargs={"commission": 0.0}, cash_rate=RATE,
            )
        line = next(l for l in out.getvalue().splitlines() if l.startswith("Cash interest: "))
        payload = json.loads(line[len("Cash interest: "):])
        self.assertEqual(payload["rate"], "constant")
        self.assertGreater(payload["total"], 0)

    def test_futures_path_refuses_an_explicit_rate(self):
        with self.assertRaises(ValueError):
            be.run_strategy(
                indicator_cls=None, indicator_kwargs={}, strategy_cls=Idle, strategy_kwargs={},
                symbols=[], start_date="2020-01-01", cash=100_000.0, futures=["CL"],
                cash_rate="tbill",
            )


@unittest.skipIf(pwb_engine.name() != "tradewind", "the margin account is Tradewind's")
class RegT(unittest.TestCase):
    def test_the_margin_interest_is_not_charged_twice(self):
        # Long 150 % of the NAV, no short: the negative cash is the broker's margin loan,
        # charged by the margin account; the cash rate charges nothing on it.
        class Levered(_Harnessed):
            def next(self):
                super().next()
                if len(self) == 3:
                    self.order_target_percent(self.getdatabyname("L"), 1.4)

        strategy = _run(Levered, _prices(), margin="reg_t", margin_benchmark=0.05,
                        deleverage=False, cash_rate=RATE, exposure_rule="legacy")
        report = strategy.run_report["cash_interest"]
        self.assertEqual(report["account"], "reg_t")
        self.assertEqual(report["debit"], 0.0)
        self.assertGreater(strategy.run_report["margin"]["interest"], 0.0)


if __name__ == "__main__":
    unittest.main()
