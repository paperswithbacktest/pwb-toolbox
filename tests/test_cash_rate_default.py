"""``run_strategy(cash_rate=)`` is on by default (0.2.15): the 3-month bill is paid on the cash.

The default is ``"default"``: ``PWB_CASH_RATE`` in the environment, else ``"tbill"``. The way back
is ``cash_rate=None`` (or ``0``, ``"none"``, ``False``, or ``PWB_CASH_RATE=none``): the NAV of
0.2.14, bit for bit. The default steps aside for a strategy that credits the rate itself with
``add_cash`` (the cash would be paid twice). ``conftest.py`` sets
``PWB_CASH_RATE=none`` for the suite; each test here removes it and patches the bill series.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import pwb.engine as pwb_engine
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import offline, panel, walk

BILL = 0.05
N = 40


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class Idle(BaseStrategy):
    """Never trades: the whole NAV is cash."""

    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True


class SelfCrediting(Idle):
    """Credits the bill itself, as 59 published cards do (``broker.add_cash``)."""

    def next(self):
        super().next()
        self.broker.add_cash(self.broker.getcash() * BILL / 252)


class _Mixin:
    def credit(self):
        self.broker.add_cash(self.broker.getcash() * BILL / 252)


class SelfCreditingByMixin(_Mixin, Idle):
    def next(self):
        super().next()
        self.credit()


class DeclaredCosts(Idle):
    """Debits a fee and says so: ``kind="cost"``, by keyword and by position."""

    def next(self):
        super().next()
        self.broker.add_cash(-1.0, kind="cost")
        self.broker.add_cash(-1.0, "cost")


class UndeclaredDebit(Idle):
    def next(self):
        super().next()
        self.broker.add_cash(-1.0)


class CostAndCredit(DeclaredCosts):
    """Costs declared, plus its own interest: one undeclared call keeps the rate off."""

    def next(self):
        super().next()
        self.broker.add_cash(self.broker.getcash() * BILL / 252)


class CreditsThroughAnAlias(Idle):
    """As two published cards do: ``getattr(self.broker, "add_cash", None)``."""

    def next(self):
        super().next()
        add_cash = getattr(self.broker, "add_cash", None)
        add_cash(self.broker.getcash() * BILL / 252)


class CostThenAlias(Idle):
    def next(self):
        super().next()
        self.broker.add_cash(-1.0, kind="cost")
        getattr(self.broker, "add_cash")(1.0)


class MentionsItOnly(Idle):
    """Says ``add_cash`` in a docstring and a string, never calls it."""

    def next(self):
        super().next()
        self.note = "we do not call add_cash here"  # add_cash


def _prices():
    rng = np.random.default_rng(2)
    return panel({"S": np.full(N, 100.0), "L": walk(rng, 100.0, 0.0, 0.01, N)})


def _bill(prices):
    return pd.Series([BILL], index=[pd.Timestamp("2000-01-01")])


def _run(strategy_cls, **kwargs):
    prices = _prices()
    with offline(prices), mock.patch(
        "pwb.performance.short_rate.load_short_rate", return_value=_bill(prices)
    ):
        return _quiet(
            be.run_strategy,
            indicator_cls=None, indicator_kwargs={}, strategy_cls=strategy_cls, strategy_kwargs={},
            symbols=list(prices.columns.levels[0]), start_date="2020-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, **kwargs,
        )


def _nav(strategy):
    return np.array([row["value"] for row in strategy.log_data])


def _no_env():
    env = {k: v for k, v in os.environ.items() if k != "PWB_CASH_RATE"}
    return mock.patch.dict(os.environ, env, clear=True)


class TheDefaultIsOn(unittest.TestCase):
    def test_a_book_in_cash_earns_the_bill_without_being_asked(self):
        with _no_env():
            strategy = _run(Idle)
        nav = _nav(strategy)
        np.testing.assert_allclose(nav[1:] / nav[:-1] - 1, BILL / 252, rtol=1e-9, atol=0)
        setting = strategy.run_report["cash_rate"]
        self.assertEqual(setting["given"], "default")
        self.assertEqual(setting["source"], "default")
        self.assertEqual(setting["resolved"], "tbill")
        self.assertIsNone(setting["reason_off"])
        interest = strategy.run_report["cash_interest"]
        self.assertEqual(interest["rate"], "tbill")
        self.assertEqual(interest["setting"], setting)
        self.assertGreater(interest["total"], 0)

    def test_the_default_is_the_explicit_tbill_bit_for_bit(self):
        with _no_env():
            default = _run(Idle)
            explicit = _run(Idle, cash_rate="tbill")
        self.assertEqual(list(_nav(default)), list(_nav(explicit)))
        self.assertEqual(explicit.run_report["cash_rate"]["given"], "explicit")

    def test_the_default_string_is_the_default(self):
        with _no_env():
            a = _run(Idle)
            b = _run(Idle, cash_rate="default")
        self.assertEqual(list(_nav(a)), list(_nav(b)))


class TheWayBack(unittest.TestCase):
    def test_none_is_the_nav_of_0_2_14(self):
        with _no_env():
            for off in (None, 0, "none", "off", False):
                strategy = _run(Idle, cash_rate=off)
                self.assertTrue(np.all(_nav(strategy) == 100_000.0), off)
                self.assertIsNone(strategy.run_report["cash_interest"])
                setting = strategy.run_report["cash_rate"]
                self.assertEqual(setting["given"], "explicit")
                self.assertIsNone(setting["resolved"])
                self.assertEqual(setting["reason_off"], "cash_rate passed as off")

    def test_the_environment_turns_the_default_off(self):
        with _no_env(), mock.patch.dict(os.environ, {"PWB_CASH_RATE": "none"}):
            strategy = _run(Idle)
        self.assertTrue(np.all(_nav(strategy) == 100_000.0))
        setting = strategy.run_report["cash_rate"]
        self.assertEqual(setting["source"], "environment")
        self.assertEqual(setting["reason_off"], "PWB_CASH_RATE says off")

    def test_the_environment_sets_a_constant_rate_at_the_default(self):
        with _no_env(), mock.patch.dict(os.environ, {"PWB_CASH_RATE": "0.03"}):
            strategy = _run(Idle)
        nav = _nav(strategy)
        np.testing.assert_allclose(nav[1:] / nav[:-1] - 1, 0.03 / 252, rtol=1e-9, atol=0)
        self.assertEqual(strategy.run_report["cash_rate"]["source"], "environment")

    def test_an_explicit_none_ignores_the_environment(self):
        with _no_env(), mock.patch.dict(os.environ, {"PWB_CASH_RATE": "0.03"}):
            strategy = _run(Idle, cash_rate=None)
        self.assertTrue(np.all(_nav(strategy) == 100_000.0))
        self.assertIsNone(strategy.run_report["cash_interest"])

    def test_an_explicit_value_beats_the_environment(self):
        with _no_env(), mock.patch.dict(os.environ, {"PWB_CASH_RATE": "none"}):
            strategy = _run(Idle, cash_rate="tbill")
        self.assertEqual(strategy.run_report["cash_interest"]["rate"], "tbill")
        self.assertEqual(strategy.run_report["cash_rate"]["source"], "argument")

    def test_a_bad_value_still_raises(self):
        with _no_env(), self.assertRaises(ValueError):
            _run(Idle, cash_rate="nonsense")


class TheRateIsNotCountedTwice(unittest.TestCase):
    def test_a_strategy_that_credits_the_bill_itself_is_left_alone_at_the_default(self):
        with _no_env():
            default = _run(SelfCrediting)
            off = _run(SelfCrediting, cash_rate=None)
        self.assertEqual(list(_nav(default)), list(_nav(off)))
        self.assertGreater(_nav(default)[-1], 100_000.0)  # the strategy's own credit is in
        setting = default.run_report["cash_rate"]
        self.assertIsNone(setting["resolved"])
        self.assertIn("add_cash", setting["reason_off"])
        self.assertIsNone(default.run_report["cash_interest"])

    def test_the_rate_is_paid_once_not_twice(self):
        # the strategy's credit alone grows the NAV by ~ the bill; asked explicitly, the
        # harness adds a second one: roughly double the interest.
        with _no_env():
            own = _nav(_run(SelfCrediting))[-1] - 100_000.0
            both = _nav(_run(SelfCrediting, cash_rate="tbill"))[-1] - 100_000.0
            default = _nav(_run(SelfCrediting))[-1] - 100_000.0
        self.assertEqual(default, own)
        self.assertGreater(both, 1.9 * own)
        self.assertLess(both, 2.2 * own)

    def test_the_credit_in_a_base_class_is_found(self):
        with _no_env():
            strategy = _run(SelfCreditingByMixin)
        self.assertIsNone(strategy.run_report["cash_rate"]["resolved"])

    def test_a_mention_of_add_cash_is_not_a_call(self):
        with _no_env():
            strategy = _run(MentionsItOnly)
        self.assertEqual(strategy.run_report["cash_rate"]["resolved"], "tbill")

    def test_the_detector(self):
        self.assertTrue(be._credits_cash_itself(SelfCrediting))
        self.assertTrue(be._credits_cash_itself(SelfCreditingByMixin))
        self.assertFalse(be._credits_cash_itself(Idle))
        self.assertFalse(be._credits_cash_itself(MentionsItOnly))
        self.assertFalse(be._credits_cash_itself(BaseStrategy))


class DeclaredCostsKeepTheRate(unittest.TestCase):
    def test_a_book_that_only_pays_declared_costs_earns_the_bill(self):
        with _no_env():
            paid = _run(DeclaredCosts)
            off = _run(DeclaredCosts, cash_rate=None)
        self.assertEqual(paid.run_report["cash_rate"]["resolved"], "tbill")
        interest = paid.run_report["cash_interest"]["total"]
        self.assertGreater(interest, 0)
        self.assertAlmostEqual(_nav(paid)[-1] - _nav(off)[-1], interest, delta=0.01 * interest)

    def test_anything_else_keeps_the_rate_off(self):
        for cls in (UndeclaredDebit, CostAndCredit, CreditsThroughAnAlias, CostThenAlias):
            with self.subTest(cls.__name__):
                self.assertTrue(be._credits_cash_itself(cls))
        self.assertFalse(be._credits_cash_itself(DeclaredCosts))

    def test_a_credit_through_an_alias_is_not_paid_twice(self):
        with _no_env():
            default = _run(CreditsThroughAnAlias)
            off = _run(CreditsThroughAnAlias, cash_rate=None)
        self.assertEqual(list(_nav(default)), list(_nav(off)))

    def test_a_source_that_cannot_be_read_keeps_the_rate_off(self):
        with mock.patch.object(be.inspect, "getsource", side_effect=OSError):
            self.assertTrue(be._credits_cash_itself(DeclaredCosts))


class DepositsOnBar20(Idle):
    """Books 1,000 on the 20th bar, nothing before."""

    def next(self):
        super().next()
        if len(self) == 20:
            self.broker.add_cash(1_000.0)


class FromTheFirstMove(unittest.TestCase):
    def test_flat_before_the_first_move_then_paid(self):
        with _no_env():
            start = _nav(_run(DepositsOnBar20, cash_rate="tbill"))
            moved = _nav(_run(DepositsOnBar20, cash_rate="tbill", cash_rate_from="first_move"))
            off = _nav(_run(DepositsOnBar20, cash_rate=None))
        first = int(np.argmax(off != off[0]))
        self.assertTrue((moved[:first] == 100_000.0).all())
        self.assertGreater(start[first - 1], 100_000.0)
        self.assertTrue((np.diff(moved[first:]) > 0).all())
        np.testing.assert_allclose(  # then the same growth as an account paid all along
            moved[first + 1:] / moved[first], start[first + 1:] / start[first], rtol=1e-9)

    def test_an_account_that_never_moves_earns_nothing(self):
        with _no_env():
            nav = _nav(_run(Idle, cash_rate="tbill", cash_rate_from="first_move"))
        self.assertTrue((nav == 100_000.0).all())

    def test_an_unknown_value_is_refused(self):
        with _no_env(), self.assertRaises(ValueError):
            _run(Idle, cash_rate_from="later")


class TheFuturesPath(unittest.TestCase):
    """The rate reaches the futures path since 0.2.25 (``test_futures_run.py`` checks the amounts)."""

    def _asked(self, **kwargs):
        class Fake:
            run_report = {}

        with _no_env(), mock.patch(
            "pwb.backtesting.futures_run.run_futures_strategy", return_value=Fake()
        ) as run:
            strategy = _quiet(
                be.run_strategy, indicator_cls=None, indicator_kwargs={}, strategy_cls=Idle,
                strategy_kwargs={}, symbols=[], start_date="2020-01-01", cash=100_000.0,
                futures=["CL"], **kwargs,
            )
        return run.call_args.kwargs.get("cash_rate"), strategy.run_report["cash_rate"]

    def test_the_default_is_paid_there(self):
        given, setting = self._asked()
        self.assertEqual((given, setting["resolved"]), ("tbill", "tbill"))

    def test_an_explicit_value_is_obeyed(self):
        self.assertEqual(self._asked(cash_rate=0.03)[0], 0.03)
        self.assertIsNone(self._asked(cash_rate=None)[0])


if __name__ == "__main__":
    unittest.main()
