"""``run_strategy(whole_units=True)``: orders that name a fractional size fill in whole units, crypto aside.

A strategy that sizes itself (``order_target_size(d, nav * w / price)``, ``buy(d, size=...)``)
hands the engine a fractional size and the engine fills it: 98.6 shares of SPY. With the switch on, the
*position the order leads to* is truncated toward zero, on both engines. Off by default (it is a change of
measurement); ``PWB_WHOLE_UNITS=1`` turns it on for a campaign.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np

from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import offline, panel, walk

N = 80


def _prices():
    rng = np.random.default_rng(3)
    return panel({
        "SPY": walk(rng, 331.17, 0.0004, 0.01, N),
        "IEF": walk(rng, 112.3, 0.0, 0.003, N),
        "BTC.CRP": walk(rng, 30000.0, 0.001, 0.03, N),
    })


class _Base(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True


class BySize(_Base):
    def next(self):
        super().next()
        if len(self) % 5 == 1:
            for d in self.datas:
                self.order_target_size(d, target=self.broker.getvalue() * 0.3 / d.close[0])


class ByPercent(_Base):
    def next(self):
        super().next()
        if len(self) % 5 == 1:
            for d in self.datas:
                self.order_target_percent(d, target=0.3)


class BuyThenShrink(_Base):
    """Buys 149.84 shares, then asks for 0.3: the position must go flat, not keep one share."""

    def next(self):
        super().next()
        d = self.datas[0]
        if len(self) == 3:
            self.order_target_size(d, target=149.84)
        elif len(self) == 8:
            self.order_target_size(d, target=0.3)


def _run(strategy_cls, **kwargs):
    prices = _prices()
    with offline(prices), contextlib.redirect_stdout(io.StringIO()):
        return be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=strategy_cls, strategy_kwargs={},
            symbols=list(prices.columns.levels[0]), start_date="2020-01-01", cash=100_000.0,
            broker_kwargs={"commission": 0.0}, cash_rate=None, **kwargs,
        )


def _env_without_switch():
    env = {k: v for k, v in os.environ.items() if k != "PWB_WHOLE_UNITS"}
    return mock.patch.dict(os.environ, env, clear=True)


class WholeUnitsTest(unittest.TestCase):
    def test_off_by_default_the_engine_keeps_the_fraction(self):
        with _env_without_switch():
            held = _run(BySize).get_latest_positions()
        self.assertNotEqual(held["SPY"], int(held["SPY"]))

    def test_on_a_share_is_whole_and_crypto_keeps_its_decimals(self):
        strategy = _run(BySize, whole_units=True)
        held = strategy.get_latest_positions()
        self.assertEqual(held["SPY"], int(held["SPY"]))
        self.assertEqual(held["IEF"], int(held["IEF"]))
        self.assertGreater(held["SPY"], 0)
        self.assertNotEqual(held["BTC.CRP"], int(held["BTC.CRP"]))
        report = strategy.run_report["whole_units"]
        self.assertTrue(report["on"])
        self.assertGreater(report["orders_changed"], 0)
        self.assertEqual(report["symbols"], 2)  # SPY and IEF, never the crypto

    def test_the_environment_switch_turns_it_on(self):
        with _env_without_switch(), mock.patch.dict(os.environ, {"PWB_WHOLE_UNITS": "1"}):
            held = _run(BySize).get_latest_positions()
        self.assertEqual(held["SPY"], int(held["SPY"]))

    def test_an_order_that_already_names_whole_units_is_the_same_run_bit_for_bit(self):
        off = _run(ByPercent, whole_units=False)
        on = _run(ByPercent, whole_units=True)
        self.assertEqual([r["value"] for r in off.log_data], [r["value"] for r in on.log_data])
        self.assertEqual(off.get_latest_positions(), on.get_latest_positions())

    def test_a_target_below_one_share_closes_the_position_instead_of_leaving_one(self):
        held = _run(BuyThenShrink, whole_units=True).get_latest_positions()
        self.assertEqual(held["SPY"], 0)

    def test_a_small_account_drops_what_is_under_one_share(self):
        prices = _prices()
        with offline(prices), contextlib.redirect_stdout(io.StringIO()):
            strategy = be.run_strategy(
                indicator_cls=None, indicator_kwargs={}, strategy_cls=BySize, strategy_kwargs={},
                symbols=["SPY", "IEF"], start_date="2020-01-01", cash=500.0,
                broker_kwargs={"commission": 0.0}, cash_rate=None, whole_units=True,
            )
        held = strategy.get_latest_positions()
        self.assertEqual(held["SPY"], int(held["SPY"]))
        self.assertGreater(strategy.run_report["whole_units"]["orders_cancelled"], 0)


if __name__ == "__main__":
    unittest.main()
