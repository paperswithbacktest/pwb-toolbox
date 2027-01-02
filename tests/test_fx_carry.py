"""``run_strategy(fx_carry=True)``: the interest a spot currency position earns or owes.

The published currency strategies credit it themselves, with a mixin that calls
``broker.add_cash`` (``CardInterest`` below is that code, reduced to what it computes). These
tests hold the option to it: the same amounts on the same bars, and the same NAV once the
mixin's last payment has landed (``add_cash`` from ``next`` lands one bar late).
"""

import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import pwb.datasets as pwb_ds
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.datasets import fx_carry_return

from _synthetic import panel

N = 60
CASH = 100_000.0
DAYS = pd.bdate_range("2020-01-01", periods=N)
AUD = 0.70 * np.cumprod(1 + 0.004 * np.sin(np.arange(N)))
JPY = 0.009 * np.cumprod(1 + 0.003 * np.cos(np.arange(N)))


def _table(symbol, closes):
    closes = np.broadcast_to(np.asarray(closes, dtype=float), (N,))
    return pd.DataFrame({"symbol": symbol, "date": DAYS, "open": closes, "high": closes,
                         "low": closes, "close": closes, "volume": 0.0})


BONDS = pd.concat([
    _table("US3M", np.linspace(1.0, 3.0, N)),
    _table("AU1Y", np.linspace(6.0, 5.0, N)),
    _table("JP3M", -0.1),
])
FOREX = pd.concat([_table("AUDUSD", AUD), _table("JPYUSD", JPY), _table("SGDUSD", 0.75)])


def _load(path, symbols=None, start=None, end=None, **kwargs):
    frame = {"Bonds-Daily-Price": BONDS, "Forex-Daily-Price": FOREX}[path]
    if symbols is not None:
        frame = frame[frame["symbol"].isin(symbols)]
    if start is not None:
        frame = frame[frame["date"] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame["date"] <= pd.Timestamp(end)]
    return frame.copy()


class Book(BaseStrategy):
    """Long AUD, short JPY from the third bar; half the AUD sold on the 30th."""

    params = (("indicator_cls", None), ("indicator_kwargs", {}))
    SIZES = {2: {"AUDUSD": 100_000, "JPYUSD": -5_000_000}, 30: {"AUDUSD": -50_000}}

    def __init__(self):
        super().__init__()
        self.pbar.disable = True

    def next(self):
        super().next()
        for name, size in self.SIZES.get(len(self) - 1, {}).items():
            data = self.getdatabyname(name)
            (self.buy if size > 0 else self.sell)(data=data, size=abs(size))


class CardInterest(Book):
    """The code the published currency strategies carry today."""

    FULL = False  # the whole differential instead of the foreign side only

    def __init__(self):
        super().__init__()
        d = fx_carry_return(["AUDUSD", "USDJPY"], missing="nan").dropna(subset=["carry"])
        foreign = d["carry"] if self.FULL else d["carry"] + d["rate_usd"] * d["days"] / 365.0
        days = pd.to_datetime(d["date"]).dt.date
        self._foreign = dict(zip(zip(d["symbol"], days), foreign))
        self._held = {}
        self.paid = []

    def next(self):
        day = self.datas[0].datetime.date(0)
        owed = sum(v * self._foreign.get((name, day), 0.0) for name, v in self._held.items())
        if owed:
            self.broker.add_cash(owed)
        self.paid.append(owed)
        self._held = {
            d._name: self.getposition(d).size * float(d.close[0])
            for d in self.datas if self.getposition(d).size
        }
        super().next()


class CardDifferential(CardInterest):
    FULL = True


def _run(cls, closes=None, **kwargs):
    closes = closes or {"AUDUSD": AUD, "JPYUSD": JPY}
    prices = panel(closes)
    prices.attrs["pwb_routes"] = {s: "Forex-Daily-Price" for s in closes}
    out = io.StringIO()
    with mock.patch.object(pwb_ds, "get_pricing", lambda *a, **k: prices.copy()), \
            mock.patch.object(pwb_ds, "load_dataset", _load), contextlib.redirect_stdout(out):
        strategy = be.run_strategy(
            indicator_cls=None, indicator_kwargs={}, strategy_cls=cls, strategy_kwargs={},
            symbols=list(closes), start_date="2020-01-01", cash=CASH,
            broker_kwargs={"commission": 0.0}, **kwargs,
        )
    strategy.printed = out.getvalue()
    return strategy


def _nav(strategy):
    return np.array([p["value"] for p in strategy.log_data])


class SameAsTheCards(unittest.TestCase):
    def _compare(self, card_cls, cash_rate):
        card = _run(card_cls, cash_rate=cash_rate)
        auto = _run(Book, cash_rate=cash_rate, fx_carry=True)
        paid = np.array(card.paid)
        self.assertGreater(np.abs(paid).sum(), 10.0)
        self.assertAlmostEqual(auto.run_report["fx_carry"]["total"], paid.sum(), places=6)
        # the card's payment of a bar lands on the next one
        np.testing.assert_allclose(_nav(auto), _nav(card) + paid, rtol=1e-12, atol=0)
        return card, auto

    def test_with_interest_on_the_cash_only_the_foreign_side_is_added(self):
        _, auto = self._compare(CardInterest, 0.02)
        report = auto.run_report["fx_carry"]
        self.assertEqual(report["dollar_side"], "cash_rate")
        self.assertEqual(report["dollar"], 0.0)
        self.assertEqual(report["sources"], {"AUDUSD": ["AU1Y"], "JPYUSD": ["JP3M"]})
        self.assertEqual(auto.run_report["cash_flows"]["flows"], 0)

    def test_without_it_the_whole_differential_is_paid(self):
        _, auto = self._compare(CardDifferential, None)
        report = auto.run_report["fx_carry"]
        self.assertEqual(report["dollar_side"], "fx_carry")
        self.assertNotEqual(report["dollar"], 0.0)
        self.assertAlmostEqual(report["total"], report["foreign"] + report["dollar"], places=9)


class NoDoubleCount(unittest.TestCase):
    def test_a_fully_invested_flat_currency_earns_its_own_rate(self):
        """Cash all in AUD at a flat spot: the account earns the AUD rate, not AUD plus USD."""

        class AllIn(Book):
            SIZES = {0: {"AUDUSD": 200_000}}

        flat = {"AUDUSD": np.full(N, 0.5)}
        rate = lambda s: (_nav(s)[-1] / _nav(s)[1] - 1) / ((DAYS[-1] - DAYS[1]).days / 365)
        # from the second bar, where it is bought
        paid = _run(AllIn, flat, cash_rate=0.02, fx_carry=True)
        aud = np.linspace(0.06, 0.05, N)  # read one quote late (median of three): +2 bp
        self.assertAlmostEqual(rate(paid), aud.mean(), delta=6e-4)
        unpaid = _run(AllIn, flat, cash_rate=None, fx_carry=True)
        usd = np.linspace(0.01, 0.03, N)
        self.assertAlmostEqual(rate(unpaid), (aud - usd).mean(), delta=6e-4)


class Settings(unittest.TestCase):
    def test_off_by_default_bit_for_bit(self):
        base = _run(Book)
        self.assertIsNone(base.run_report["fx_carry"])
        self.assertNotIn("FX carry", base.printed)
        off = _run(Book, fx_carry=False)
        self.assertEqual([v.hex() for v in _nav(base)], [v.hex() for v in _nav(off)])
        # nothing but the price change
        on = _run(Book, fx_carry=True)
        self.assertNotEqual(_nav(on)[-1], _nav(base)[-1])

    def test_environment(self):
        with mock.patch.dict(os.environ, {"PWB_FX_CARRY": "1"}):
            self.assertIsNotNone(_run(Book).run_report["fx_carry"])
            self.assertIsNone(_run(Book, fx_carry=False).run_report["fx_carry"])
            # a strategy that credits cash itself is left alone...
            self.assertIsNone(_run(CardInterest).run_report["fx_carry"])
        # ...unless asked for by name, with a warning
        both = _run(CardInterest, fx_carry=True)
        self.assertIsNotNone(both.run_report["fx_carry"])
        self.assertIn("counted twice", both.printed)

    def test_a_currency_without_a_rate_is_paid_nothing_and_named(self):
        class Two(Book):
            SIZES = {2: {"AUDUSD": 10_000, "SGDUSD": 10_000}}

        run = _run(Two, {"AUDUSD": AUD, "SGDUSD": np.full(N, 0.75)}, fx_carry=True)
        report = run.run_report["fx_carry"]
        self.assertEqual(report["uncovered"], ["SGDUSD"])
        self.assertEqual(list(report["by_symbol"]), ["AUDUSD"])
        self.assertGreater(report["unpaid_bars"]["SGDUSD"], 50)

    def test_the_weekend_is_paid_on_monday(self):
        class Buy(Book):
            SIZES = {0: {"AUDUSD": 10_000}}

        nav = _nav(_run(Buy, {"AUDUSD": np.full(N, 0.5)}, fx_carry=True))
        gains = np.diff(nav)
        monday = next(i for i in range(5, N) if DAYS[i].dayofweek == 0)
        self.assertAlmostEqual(gains[monday - 1] / gains[monday], 3.0, delta=0.05)

    def test_refused_values(self):
        with self.assertRaises(ValueError):
            _run(Book, fx_carry="maybe")
        with self.assertRaises(TypeError):
            _run(Book, fx_carry=0.03)
        with self.assertRaises(ValueError):
            _run(Book, fx_carry=True, futures={"ES": {}})


if __name__ == "__main__":
    unittest.main()
