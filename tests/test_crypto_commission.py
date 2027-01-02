"""``run_strategy(crypto_commission_bps=...)``: what a crypto platform bills on top of the spread.

Crypto names only, added to the measured half-spread, 18 bp a side by default; 0 is the run
of the releases without it. A commission the strategy or the caller sets is never added to it.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

import pwb.backtesting as pwb_bt
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.backtesting.commission import Cost

from _synthetic import offline, panel

SPREAD = 0.0002  # 2 bp half-spread on every name
VALUE = 1_000.0  # one fill of ten units at 100


def _strategy(**setcommission):
    class Probe(BaseStrategy):
        params = (("indicator_cls", None), ("indicator_kwargs", {}))

        def __init__(self):
            super().__init__()
            self.pbar.disable = True
            self.fees = {}
            if setcommission:
                self.broker.setcommission(**setcommission)

        def notify_order(self, order):
            if order.status == order.Completed:
                self.fees.setdefault(order.data._name, []).append(order.executed.comm / VALUE * 1e4)

        def next(self):
            super().next()
            for data in self.datas:
                if len(data) == 2:
                    self.buy(data=data, size=10)
                elif len(data) == 5:
                    self.close(data=data)

    return Probe


def _run(strategy_cls=None, **kwargs):
    names = ("BTC", "SPY")
    prices = panel({n: [100.0] * 12 for n in names})
    summary = {n: Cost(n, SPREAD, "measured", 2020) for n in names}
    schedules = {n: {2020: SPREAD} for n in names}
    classes = ({"SPY"}, {"BTC": "Cryptocurrencies-Daily-Price"})
    out = io.StringIO()
    with offline(prices), mock.patch.object(
        pwb_bt, "get_cost_schedules", lambda *a, **k: (schedules, summary)
    ), mock.patch.object(pwb_bt, "cost_classes", lambda s: classes), contextlib.redirect_stdout(out):
        strategy = be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=strategy_cls or _strategy(),
            strategy_kwargs={}, symbols=["BTC.CRP", "SPY"], start_date="2020-01-01", cash=100_000.0,
            **kwargs,
        )
    strategy.printed = out.getvalue()
    return strategy


class CryptoCommission(unittest.TestCase):
    def assertBps(self, strategy, btc, spy):
        for name, expected in (("BTC", btc), ("SPY", spy)):
            self.assertEqual(len(strategy.fees[name]), 2)  # both sides
            for paid in strategy.fees[name]:
                self.assertAlmostEqual(paid, expected, places=6)

    def test_default_on_crypto_only(self):
        run = _run()
        self.assertBps(run, 2 + 18, 2)
        self.assertEqual(run.run_report["crypto_commission"],
                         {"bps": 18.0, "source": "default", "symbols": 1})
        self.assertIn("plus a 18 bp platform commission on 1 crypto", run.printed)

    def test_the_way_back(self):
        run = _run(crypto_commission_bps=0)
        self.assertBps(run, 2, 2)
        self.assertEqual(run.run_report["crypto_commission"]["symbols"], 0)
        self.assertNotIn("platform commission", run.printed)
        with mock.patch.dict(os.environ, {"PWB_CRYPTO_COMMISSION_BPS": "0"}):
            env = _run()
            self.assertEqual(env.run_report["crypto_commission"]["source"], "environment")
            self.assertBps(_run(crypto_commission_bps=10), 2 + 10, 2)  # the argument wins
        self.assertEqual([p["value"].hex() for p in env.log_data],
                         [p["value"].hex() for p in run.log_data])

    def test_a_strategy_commission_is_compared_never_added(self):
        self.assertBps(_run(_strategy(commission=0.005)), 50, 50)
        self.assertBps(_run(_strategy(commission=0.001)), 20, 10)  # 2 + 18 is dearer on BTC
        self.assertBps(_run(_strategy(commission=0.0)), 20, 2)
        # the paper's 10 bp alone: the platform commission off
        self.assertBps(_run(_strategy(commission=0.001), crypto_commission_bps=0), 10, 10)

    def test_raised_symbols_counts_the_platform_commission(self):
        policy = _run(_strategy(commission=0.001)).run_report["commission_policy"]
        self.assertEqual(policy["raised_symbols"], 1)  # SPY

    def test_a_commission_of_the_caller_is_charged_as_is(self):
        run = _run(broker_kwargs={"commission": 0.001})
        self.assertBps(run, 10, 10)
        self.assertEqual(run.run_report["crypto_commission"]["symbols"], 0)

    def test_the_cost_reaches_the_nav(self):
        on, off = _run(), _run(crypto_commission_bps=0)
        gap = off.log_data[-1]["value"] - on.log_data[-1]["value"]
        self.assertAlmostEqual(gap, 2 * VALUE * 0.0018, places=6)  # in and out

    def test_refused_values(self):
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _run(crypto_commission_bps=bad)


if __name__ == "__main__":
    unittest.main()
