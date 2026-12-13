"""``run_strategy(ruin_stop=...)``: the account is closed on the first bar its NAV is <= 0.

Up to 0.2.12 both engines kept trading an account whose NAV was zero or below, and every
later return was a ratio of two numbers near or below zero (44 published catalogue NAVs
through zero on 13 Dec 2026). The book of ``_ruin_book`` is short a name that triples
overnight; the long-short book of ``_long_short_book`` never comes near zero and must not
move by a bit. Run on the default engine and, in CI, on ``PWB_ENGINE=backtrader``;
``CrossEngine`` runs the ruined book on both in subprocesses and compares them.
"""

import importlib.util
import io
import json
import os
import subprocess
import sys
import unittest

import numpy as np
from contextlib import redirect_stdout
from unittest import mock

import _long_short_book as lsb
import _ruin_book as rb
import pwb.engine as pwb_engine
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.backtesting import checks

from _synthetic import offline, panel


def _quiet(fn, *args, **kwargs):
    with redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _item(strategy, check_id):
    return next(i for i in strategy.checks["items"] if i["id"] == check_id)


class RuinedBook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = io.StringIO()
        original = be._with_exposure_cap

        def recording(*args, **kwargs):
            capped = original(*args, **kwargs)

            class Recording(capped):
                def _pwb_ruin_check(self):
                    super()._pwb_ruin_check()
                    if self._pwb_ruin is not None and not hasattr(self, "_pwb_test_sizes"):
                        self._pwb_test_sizes = {
                            d._name: self.getposition(d).size for d in self.datas
                        }

            return Recording

        with redirect_stdout(out), mock.patch.object(be, "_with_exposure_cap", recording):
            cls.stopped = rb.run()
        with redirect_stdout(out):
            cls.going = rb.run(ruin_stop=False)
        cls.printed = out.getvalue()

    def test_ruin_is_the_gap_bar(self):
        ruin = self.stopped.run_report["ruin"]
        day = rb.prices().index[rb.JUMP].date().isoformat()
        self.assertEqual(ruin["date"], day)
        nav = rb.nav(self.stopped)
        i = [row["date"] for row in self.stopped.log_data].index(day)
        self.assertLess(nav[i], 0)
        self.assertGreater(nav[i - 1], 0)
        self.assertEqual(ruin["nav"], nav[i])
        self.assertEqual(ruin["nav_before"], nav[i - 1])
        self.assertTrue(ruin["negative"])
        self.assertTrue(ruin["stopped"])
        self.assertEqual(ruin["reason"], "nav_at_or_below_zero")
        self.assertEqual(ruin["positions"], 2)

    def test_nav_is_frozen_after_the_ruin_one_point_per_bar(self):
        nav = rb.nav(self.stopped)
        self.assertEqual(len(nav), rb.N)
        ruin = self.stopped.run_report["ruin"]
        i = [row["date"] for row in self.stopped.log_data].index(ruin["date"])
        self.assertEqual(set(nav[i:]), {ruin["frozen_nav"]})
        self.assertEqual(ruin["bars_frozen"], rb.N - 1 - i)
        dates = [row["date"] for row in self.stopped.log_data]
        self.assertEqual(dates, [d.date().isoformat() for d in rb.prices().index])

    def test_same_path_as_before_up_to_the_ruin_bar(self):
        ruin = self.stopped.run_report["ruin"]
        i = [row["date"] for row in self.stopped.log_data].index(ruin["date"])
        self.assertEqual(rb.nav(self.stopped)[: i + 1], rb.nav(self.going)[: i + 1])

    def test_open_orders_cancelled_and_no_strategy_after(self):
        ruin = self.stopped.run_report["ruin"]
        self.assertGreaterEqual(ruin["cancelled_orders"], 1)
        i = [row["date"] for row in self.stopped.log_data].index(ruin["date"])
        # next() ran up to the ruin bar and never after it
        self.assertEqual(self.stopped.sent, 2 * (i + 1 - 4))
        self.assertGreater(self.going.sent, self.stopped.sent)

    def test_nothing_fills_after_the_ruin_bar(self):
        # the orders sent on the ruin bar (still waiting for their batch check) and the
        # accepted ones are cancelled: the book holds what it held at the ruin bar's close
        self.assertEqual(
            {d._name: self.stopped.getposition(d).size for d in self.stopped.datas},
            self.stopped._pwb_test_sizes,
        )

    def test_orders_refused_after_the_ruin(self):
        refused = self.stopped._pwb_ruin["refused_orders"]
        self.assertIsNone(self.stopped.buy(self.stopped.datas[0], size=1))
        self.assertIsNone(self.stopped.sell(self.stopped.datas[0], size=1))
        self.assertIsNone(self.stopped.order_target_percent(self.stopped.datas[0], 0.5))
        self.assertEqual(self.stopped._pwb_ruin["refused_orders"], refused + 3)

    def test_latest_positions_are_closed(self):
        self.assertEqual(self.stopped.get_latest_positions(), {"A": 0, "B": 0})

    def test_without_the_stop_the_run_goes_on_and_is_still_flagged(self):
        ruin = self.going.run_report["ruin"]
        self.assertFalse(ruin["stopped"])
        self.assertEqual(ruin["date"], self.stopped.run_report["ruin"]["date"])
        nav = rb.nav(self.going)
        i = [row["date"] for row in self.going.log_data].index(ruin["date"])
        self.assertGreater(len(set(nav[i:])), 1)  # still trading through zero
        self.assertEqual(_item(self.going, "solvency")["status"], "fail")
        self.assertIn("ruin_stop=False", _item(self.going, "solvency")["summary"])

    def test_solvency_check_fails_with_the_date(self):
        item = _item(self.stopped, "solvency")
        self.assertEqual(item["status"], "fail")
        self.assertIn(self.stopped.run_report["ruin"]["date"], item["summary"])
        self.assertIn("account closed", item["summary"])
        self.assertIn("more than its capital", item["summary"])
        self.assertEqual(item["detail"]["date"], self.stopped.run_report["ruin"]["date"])

    def test_printed_line(self):
        self.assertIn("Ruin: {", self.printed)
        self.assertIn("account closed at that bar", self.printed)

    def test_audits_keep_the_ruin_bar(self):
        funding = self.stopped.run_report["funding"]
        self.assertEqual(funding["min_value"], self.stopped.run_report["ruin"]["nav"])

    def test_strategy_attribute(self):
        self.assertEqual(self.stopped.ruin, self.stopped.run_report["ruin"])
        self.assertTrue(self.stopped.run_report["ruin_stop"])

    def test_deleveraging_rerun_still_stops(self):
        # The default re-runs an underfunded book at lower exposure; every attempt is
        # ruined by a x3 gap, and the run returned is still closed at the ruin.
        strategy = _quiet(rb.run, deleverage=True)
        ruin = strategy.run_report["ruin"]
        self.assertIsNotNone(ruin)
        self.assertTrue(ruin["stopped"])
        i = [row["date"] for row in strategy.log_data].index(ruin["date"])
        self.assertEqual(set(rb.nav(strategy)[i:]), {ruin["frozen_nav"]})


class RevertingGap(rb.ShortTheGap):
    """Short ``B`` at 90 % and 90 000 of ``A`` in dollars: ruined as published, not once scaled."""

    def next(self):
        BaseStrategy.next(self)
        if len(self) < 5:
            return
        self.order_target_percent(self.getdatabyname("B"), -0.9)
        self.order_target_value(self.getdatabyname("A"), 90_000.0)


def _reverting_prices():
    a = 50.0 * np.cumprod(np.full(rb.N, 1.001))
    b = 100.0 * np.cumprod(np.full(rb.N, 1.0005))
    b[rb.JUMP:] *= 2.15  # gap up, then part of it reverts
    b[rb.JUMP + 5:] /= 1.8
    return panel({"A": a, "B": b})


class DeleveragingSearchUnchanged(unittest.TestCase):
    """The de-leveraging attempts run without the stop: a run whose returned attempt is
    solvent is the run of 0.2.12, even when its first attempt was ruined."""

    def _run(self, **kwargs):
        with offline(_reverting_prices()):
            return _quiet(
                be.run_strategy, indicator_cls=None, indicator_kwargs={},
                strategy_cls=RevertingGap, strategy_kwargs={}, symbols=["A", "B"],
                start_date="2020-01-01", cash=100_000.0,
                broker_kwargs={"commission": 0.0005}, **kwargs,
            )

    def test_same_nav_and_scale_with_and_without_the_stop(self):
        on, off = self._run(), self._run(ruin_stop=False)
        self.assertGreater(on.run_report["attempts"], 1)
        self.assertIsNone(on.run_report["ruin"])
        self.assertEqual([v.hex() for v in rb.nav(on)], [v.hex() for v in rb.nav(off)])
        for key in ("exposure_cap", "requested_long", "requested_gross", "attempts"):
            self.assertEqual(on.run_report[key], off.run_report[key], key)


@unittest.skipIf(pwb_engine.name() != "tradewind", "the Reg T account is Tradewind's")
class RegTMarginCallsStop(unittest.TestCase):
    def test_no_fill_after_the_ruin_on_a_margin_account(self):
        strategy = _quiet(rb.run, margin="reg_t", margin_benchmark=0.0)
        ruin = strategy.run_report["ruin"]
        self.assertTrue(ruin["stopped"])
        late = [
            o for o in strategy.run_report.get("margin", {}).get("refusals", {}).values()
        ]
        self.assertTrue(all(not n for n in late))
        i = [row["date"] for row in strategy.log_data].index(ruin["date"])
        self.assertEqual(set(rb.nav(strategy)[i:]), {ruin["frozen_nav"]})
        self.assertIsNone(strategy.broker.margin_call_model)
        funding = strategy.run_report["funding"]
        self.assertEqual(funding["margin"], 0)


class EnvironmentSwitch(unittest.TestCase):
    def test_environment_switches_it_off(self):
        with mock.patch.dict(os.environ, {"PWB_RUIN_STOP": "0"}):
            strategy = _quiet(rb.run)
        self.assertFalse(strategy.run_report["ruin_stop"])
        self.assertFalse(strategy.run_report["ruin"]["stopped"])

    def test_argument_wins_over_the_environment(self):
        with mock.patch.dict(os.environ, {"PWB_RUIN_STOP": "0"}):
            strategy = _quiet(rb.run, ruin_stop=True)
        self.assertTrue(strategy.run_report["ruin"]["stopped"])


class SolventBookIsBitIdentical(unittest.TestCase):
    """A book that stays above zero: the stop changes nothing, bit for bit."""

    def test_long_short_book_on_and_off(self):
        on = _quiet(lsb.run_book)
        off = _quiet(lsb.run_book, ruin_stop=False)
        self.assertEqual([v.hex() for v in lsb.nav(on)], [v.hex() for v in lsb.nav(off)])
        self.assertIsNone(on.run_report["ruin"])
        self.assertIsNone(off.run_report["ruin"])
        self.assertEqual(_item(on, "solvency")["status"], "pass")

    # The pinned NAVs of tests/test_short_borrow.py (written before the borrow charge
    # existed) run on the default, ruin_stop on: they pin this book too.


class SolvencyCheckUnit(unittest.TestCase):
    def test_pass_without_ruin(self):
        item = checks.check_solvency(None)
        self.assertEqual(item["status"], "pass")

    def test_zero_is_a_ruin_not_negative(self):
        item = checks.check_solvency({
            "date": "2020-01-02", "nav": 0.0, "nav_before": 10.0, "negative": False,
            "stopped": True, "cancelled_orders": 0, "refused_orders": 0, "bars_frozen": 3,
        })
        self.assertEqual(item["status"], "fail")
        self.assertNotIn("more than its capital", item["summary"])

    def test_missing_ruin_is_a_warning_not_a_pass(self):
        item = next(i for i in checks.compute({})["items"] if i["id"] == "solvency")
        self.assertEqual(item["status"], "warn")

    def test_check_ids(self):
        self.assertEqual(checks.CHECK_IDS[-1], "solvency")


SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import io
from contextlib import redirect_stdout
import _ruin_book as rb
with redirect_stdout(io.StringIO()):
    s = rb.run()
print(json.dumps({"nav": [v.hex() for v in rb.nav(s)], "ruin": s.run_report["ruin"]}))
"""


@unittest.skipUnless(
    importlib.util.find_spec("backtrader") and importlib.util.find_spec("tradewind"),
    "needs both engines",
)
class CrossEngine(unittest.TestCase):
    def test_same_ruin_and_nav_on_both_engines(self):
        here = os.path.dirname(os.path.abspath(__file__))
        out = {}
        for engine in ("tradewind", "backtrader"):
            env = dict(os.environ, PWB_ENGINE=engine, TQDM_DISABLE="1")
            env.pop("PWB_BACKTEST_ENGINE", None)
            done = subprocess.run(
                [sys.executable, "-c", SCRIPT, here], env=env, capture_output=True, text=True,
                timeout=600,
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out[engine] = json.loads(done.stdout.strip().splitlines()[-1])
        tw, bk = out["tradewind"], out["backtrader"]
        # the marks may land one ulp apart (tradewind spec/02): the parity tolerance
        close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))  # noqa: E731
        for key in ("nav", "nav_before", "frozen_nav"):
            self.assertTrue(close(tw["ruin"].pop(key), bk["ruin"].pop(key)), key)
        self.assertEqual(tw["ruin"], bk["ruin"])
        a = [float.fromhex(v) for v in tw["nav"]]
        b = [float.fromhex(v) for v in bk["nav"]]
        self.assertEqual(len(a), len(b))
        self.assertTrue(all(close(x, y) for x, y in zip(a, b)))


if __name__ == "__main__":
    unittest.main()
