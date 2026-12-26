"""Interest on the cash of a futures account.

A futures position costs no money: the account keeps its cash, posts margin out of it, and that
collateral earns the short rate. ``run_strategy(futures=...)`` pays it at the default
``cash_rate``. A strategy that builds its own engine pays it in one line a bar::

    from pwb.backtesting import CashInterest

    def __init__(self):
        self.interest = CashInterest()

    def next(self):
        self.interest.step(self)   # first: the bill earned since the last close
        ...
"""

from __future__ import annotations

import datetime as dt
import math

import pandas as pd


class CashInterest:
    """Pays, each bar, the short rate on the cash held at the previous close.

    ``rate``: ``None`` or ``"tbill"`` for the 3-month Treasury bill (``load_short_rate``), a constant
    annual rate in decimal, or a dated series in decimal. Accrual as in ``daily_short_rate``: the
    annual rate / 252 on a weekday bar, nothing on a Saturday or a Sunday.

    The cash is the account value less the value of the positions that are bought with money
    (stocks, ETFs); futures are settled daily and hold no money. Short sale proceeds are in it, and
    a negative cash pays the rate.

    Nothing is paid until the account's value has left its starting cash, that is until the
    strategy has traded: the NAV stays flat before, and years without data are not measured as
    years in cash.
    """

    def __init__(self, rate=None):
        from ..performance.short_rate import daily_short_rate, load_short_rate

        if rate is None or isinstance(rate, str):
            if isinstance(rate, str) and rate.strip().lower() != "tbill":
                raise ValueError(f"rate={rate!r}: 'tbill', an annual rate in decimal or a dated series")
            rate = load_short_rate()
        if isinstance(rate, pd.Series):
            # carried forward to every calendar day, from the first rate known
            first = pd.Timestamp(rate.index.min()).normalize()
            days = pd.date_range(first, pd.Timestamp(dt.date.today()) + pd.Timedelta(days=1))
            self._rates = dict(zip((d.date() for d in days), map(float, daily_short_rate(days, rate))))
            self._constant = 0.0
        else:
            self._rates = None
            self._constant = float(rate) / 252
            if not math.isfinite(self._constant):
                raise ValueError(f"rate={rate!r}: a finite annual rate")
        self.total = 0.0
        self.bars = 0
        self.first = self.last = None
        self._state = None
        self._start = None      # the account's value at the first bar, until it moves
        self._moved = False

    def rate_on(self, day) -> float:
        """The rate accrued on ``day``."""
        if self._rates is None:
            return self._constant if day.weekday() < 5 else 0.0
        return self._rates.get(day, 0.0)

    def cash_of(self, strategy) -> float:
        """The money of the account: its value less what its bought positions are worth."""
        from .backtest_engine import _pending_cash

        broker = strategy.broker
        cash = float(broker.getvalue())
        seen = set()
        for data in strategy.datas:
            if getattr(data, "_tw_future", None) is not None or id(data) in seen:
                continue
            if getattr(data, "_pwb_future_root", None) is not None:
                continue  # the signal series of a futures root: its contracts hold no money
            seen.add(id(data))
            size = broker.getposition(data).size
            if size:
                worth = float(broker.getvalue([data]))
                if math.isfinite(worth):
                    cash -= worth
        return cash + _pending_cash(broker)

    @staticmethod
    def _day(strategy):
        """The session being closed. The broker's clock first: the first feed of a futures book
        may be a contract that has expired, whose date no longer moves."""
        from . import bt

        stamp = getattr(strategy.broker, "_dtnum", None)
        if stamp:
            return bt.num2date(stamp).date()
        if not strategy.datas or not len(strategy.datas[0]):
            return None
        return strategy.datas[0].datetime.date(0)

    def step(self, strategy) -> float:
        """Call first in ``next`` (and ``prenext``): pays the interval since the last close."""
        from .backtest_engine import _land_alone

        day = self._day(strategy)
        if day is None:
            return 0.0
        if not self._moved:
            value = float(strategy.broker.getvalue())
            if self._start is None:
                self._start = value
            self._moved = value != self._start
            if not self._moved:
                return 0.0
        paid = 0.0
        if self._state is not None:
            previous, cash = self._state
            if day == previous:
                return 0.0
            paid = cash * self.rate_on(day)
            if not math.isfinite(paid):
                paid = 0.0
            self.bars += 1
            self.total += paid
            self.first = self.first or day.isoformat()
            self.last = day.isoformat()
            if paid:
                _land_alone(strategy.broker, paid)
        self._state = (day, self.cash_of(strategy))
        return paid
