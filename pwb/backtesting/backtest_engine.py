import ast
import bisect
import copy
import inspect
from collections import deque
import json
import os
import re
import itertools
import sys
import time
import textwrap
import traceback
import pandas as pd
import numpy as np
import pwb.backtesting as pwb_bt
import pwb.datasets as pwb_ds

from ..datasets import session_lag as _session_lag
from ..engine import check as _check_engine
from ..engine import load as _load_engine

bt = _load_engine()  # Tradewind by default, backtrader on request; see pwb.engine
from . import cash_flows as _cash_flows
from . import checks as _checks
from . import decision_time as _decision_time
from . import lookahead as _lookahead
from ..datasets import revisions as _revisions
from .feeds import ArrayPandasData, NominalPandasData, require_feed_lines


def _apply_broker_kwargs(broker: bt.BrokerBase, kwargs: dict) -> None:
    """Translate `broker_kwargs` into the correct broker setters."""
    if not kwargs:  # nothing to do
        return

    commission_fields = {}
    # -- per-side commission rate ---------------------------------------
    comm = kwargs.pop("commission", None)
    if isinstance(comm, dict):  # user gave full dict
        commission_fields.update(comm)
    elif comm is not None:  # just the rate
        commission_fields["commission"] = comm
    # -- cash-rate / interest -------------------------------------------
    interest = kwargs.pop("interest", None)
    if interest is not None:
        commission_fields["interest"] = interest
    # -- finally push the scheme into the broker ------------------------
    if commission_fields:
        broker.setcommission(**commission_fields)  # <<< only call we need
    # -- slippage (still a direct broker method) ------------------------
    slippage = kwargs.pop("slippage_perc", None)
    if slippage is not None:
        broker.set_slippage_perc(slippage)
    if kwargs:
        raise ValueError(f"Unknown broker kwarg(s): {', '.join(kwargs)}")


def _apply_per_symbol_commissions(
    broker, symbols, start_date, enable_impact=False, feeds=None, end_date=None,
    active_years=None, period_years=None, extend=True, crypto_fee=0.0,
) -> None:
    """Charge each symbol its own spread, for the years actually being traded.

    Three things the previous versions got wrong, each measured:

    * **It averaged.** Every data feed is added under its own name, so
      backtrader can price them separately -- and a basket of mega caps was
      paying the average of a universe that included micro caps. Measured on
      the cost dataset, the spread runs from 12 bp on high-priced names to
      175 bp on low-priced ones, so the mean is wrong in both directions at
      once. (``np.mean(list(get_commissions(symbols).values()))``.)

    * **It ignored ``start_date``.** The argument was available here and never
      passed, so costs were always estimated from 2020 onward -- including for
      a backtest starting in 1990, across the 2001 decimalisation that moved
      spreads by an order of magnitude.

    * **Then it froze the start year.** Passing ``start_date`` fixed the
      staleness and introduced a worse failure: **5 802 published strategies
      start at ``1990-01-01``**, thirteen years before the table begins, so the
      lookup missed, every symbol fell through to Roll, and the measured
      dataset was never read at all. A 32-strategy validation came back with
      zero measured spreads. The rate now follows the **year of the bar** --
      ``feeds`` carries the data objects the scheme reads the date from.

    The source of every rate is printed, because a break-even that rests on a
    measurement, on an extrapolated vintage and on an estimate are not the same
    claim.

    ``active_years`` (``{symbol: {year, ...}}`` with a bar) stops a vintage from
    being bridged across a hole in the prices -- see ``get_cost_schedules``. A
    year without a bar is charged the floor, and how many symbols that touches
    is printed with the rest.

    ``crypto_fee`` -- the platform's commission on the crypto names, a share of the
    notional added to their half-spread (``CRYPTO_COMMISSION_BPS``).
    """
    priced = list(feeds) if feeds else list(symbols)
    # Resolved from ``symbols``, not ``priced``: the suffix that says which
    # asset a name refers to only exists on the caller's list, and it is the
    # only thing separating the crypto BTC from the US-listed ETF of the same
    # ticker that sits in the cost table at 119.6 bp. But resolved from the
    # list *expanded* the way ``get_pricing`` expanded it: judged as written,
    # ``["sp500"]`` gave ``{"sp500"}`` and every member was charged the floor.
    measurable, currencies = pwb_bt.cost_classes(symbols)
    schedules, summary = pwb_bt.get_cost_schedules(
        priced,
        start_date=start_date,
        end_date=end_date,
        measurable=measurable,
        active_years=active_years,
        currencies=currencies,
        # Only when the panel was read by period: the Roll fallback's prices
        # are then read the same way (see ``commission._roll_for``).
        **({"period_years": period_years} if period_years else {}),
        **({} if extend else {"extend": False}),
    )
    lambdas = pwb_bt.load_lambda_params() if enable_impact else {}
    year = int(str(start_date)[:4])
    end_year = int(str(end_date)[:4]) if end_date is not None else year
    span_years = range(min(year, end_year), max(year, end_year) + 1)
    absent = sum(
        1
        for symbol in summary
        if active_years and symbol in active_years
        and any(y not in active_years[symbol] for y in span_years)
    )

    crypto = {s for s in summary if currencies.get(s) == "Cryptocurrencies-Daily-Price"}
    schemes = {}
    for symbol, cost in summary.items():
        schedule = schedules.get(symbol)
        paired = (
            {
                y: (hs, lambdas.get((symbol, y), 0.0) if enable_impact else 0.0)
                for y, hs in schedule.items()
            }
            if schedule
            else None
        )
        scheme = pwb_bt.SpreadImpactCommission(
            half_spread=cost.half_spread,
            lambda_bps=lambdas.get((symbol, cost.year or year), 0.0),
            schedule=paired,
            data=(feeds or {}).get(symbol),
            platform_fee=crypto_fee if symbol in crypto else 0.0,
        )
        # Where the rate came from (measured, extrapolated, roll, default):
        # what the ``costs`` check reads.
        scheme.pwb_cost = cost
        broker.addcommissioninfo(scheme, name=symbol)
        schemes[symbol] = scheme

    rates = [c.half_spread for c in summary.values()]
    sources: dict[str, int] = {}
    for cost in summary.values():
        sources[cost.source] = sources.get(cost.source, 0) + 1
    detail = ", ".join(f"{n} {k}" for k, n in sorted(sources.items()))
    if absent:
        detail += f"; {absent} with years without a bar, charged the floor there"
    span = f"{year}" if end_date is None else f"{year}-{str(end_date)[:4]}"
    print(
        f"Commissions: {len(rates)} symbols, {span}, "
        f"{np.median(rates) * 1e4:.1f} bp median at {year}, "
        f"{min(rates) * 1e4:.1f}-{max(rates) * 1e4:.1f} bp range ({detail})"
        + (
            f"; plus a {crypto_fee * 1e4:g} bp platform commission on {len(crypto)} crypto"
            if crypto and crypto_fee else ""
        )
    )
    return schemes


def _crypto_commission_setting(bps) -> dict:
    """``{"bps", "source"}`` for ``run_strategy(crypto_commission_bps=...)``, checked."""
    source = "argument"
    if bps is None:
        bps = os.getenv("PWB_CRYPTO_COMMISSION_BPS", "")
        source = "environment" if bps else "default"
        bps = bps or CRYPTO_COMMISSION_BPS
    bps = float(bps)
    if not np.isfinite(bps) or bps < 0:
        raise ValueError(
            f"crypto_commission_bps={bps!r}: basis points of the traded value per side, 0 or more"
        )
    return {"bps": bps, "source": source}


# ``broker.setcommission``'s positional order, the same on both engines.
_SETCOMMISSION_ARGS = (
    "commission", "margin", "mult", "commtype", "percabs", "stocklike",
    "interest", "interest_long", "leverage", "automargin", "name",
)


def _strategy_commission_floor(broker, schemes: dict) -> dict:
    """Let a strategy's own ``broker.setcommission`` raise its fees, never lower them.

    The measured per-symbol schemes are registered by name before the strategy
    exists, and a named scheme always wins over the default one, so a
    strategy's ``self.broker.setcommission(commission=0.001)`` used to set a
    scheme nothing ever consulted: a 1 bp name was charged 0.10 on a 1 000
    fill where the strategy asked for 1.00. 67 published strategies call it.

    The rule (decided 2026-11-03): **a strategy pays the higher of the two.**

    * A percentage scheme (``commtype`` ``COMM_PERC``, or ``None`` with no
      ``margin``) becomes a floor on the rate: each name pays
      ``max(measured half-spread of the year, requested rate)`` on every fill.
      On crypto the half-spread comes with the platform's commission
      (``CRYPTO_COMMISSION_BPS``): the request is compared with their sum, so a
      commission is never counted twice.
      A request of 0, or below the measured spread, changes nothing.
    * A per-unit scheme (``COMM_FIXED``, or ``None`` with a ``margin``) is
      compared fill by fill: the fill pays ``max(spread cost, fee x |size|)``.
      Nothing else of that scheme is taken -- ``margin``, ``mult``,
      ``stocklike``, ``interest`` and ``leverage`` would turn a stock into a
      future and move the NAV through position accounting rather than through
      costs. They are listed under ``ignored`` instead.
    * ``name=None`` applies to every measured name, ``name=<symbol>`` to that
      one only; a name the harness did not price falls through to the engine.
      Each call replaces the previous one, as ``setcommission`` itself does.

    Returns the policy dict that ``run_report["commission_policy"]`` exports.
    """
    perc = getattr(bt.CommInfoBase, "COMM_PERC", 0)
    policy = {"mode": "measured", "calls": [], "floor_perc": 0.0, "floor_fixed": 0.0,
              "raised_symbols": 0, "symbols": len(schemes)}
    original = broker.setcommission

    def setcommission(*args, **kwargs):
        call = dict(zip(_SETCOMMISSION_ARGS, args))
        call.update(kwargs)
        name = call.get("name")
        targets = [schemes[name]] if name in schemes else (
            list(schemes.values()) if name is None else []
        )
        if name is None or not targets:
            # The default scheme, as the engine would set it: consulted only
            # by a feed the harness did not price.
            original(*args, **kwargs)
        if not targets:
            return
        commission = float(call.get("commission", 0.0) or 0.0)
        commtype = call.get("commtype")
        margin = call.get("margin")
        is_perc = commtype == perc if commtype is not None else margin is None
        if is_perc:
            rate = commission if call.get("percabs", True) else commission / 100.0
            kind, value = "perc", max(rate, 0.0)
        else:
            kind, value = "fixed", max(commission, 0.0)
        for scheme in targets:
            scheme.floor_perc = value if kind == "perc" else 0.0
            scheme.floor_fixed = value if kind == "fixed" else 0.0
        defaults = {"mult": 1.0, "stocklike": False, "interest": 0.0,
                    "interest_long": False, "leverage": 1.0, "automargin": False}
        ignored = sorted(
            k for k, v in call.items()
            if (k == "margin" and v is not None) or (k in defaults and v != defaults[k])
        )
        raised = sum(
            1 for sc in schemes.values()
            if (sc.floor_perc > 0 and sc.floor_perc > min(sc.measured_rates()))
            or sc.floor_fixed > 0
        )
        policy["calls"].append({"name": name, "kind": kind, "value": value,
                                "symbols": len(targets), "ignored": ignored})
        policy["floor_perc"] = max((sc.floor_perc for sc in schemes.values()), default=0.0)
        policy["floor_fixed"] = max((sc.floor_fixed for sc in schemes.values()), default=0.0)
        policy["raised_symbols"] = raised
        policy["mode"] = "higher_of_measured_and_strategy"

    broker.setcommission = setcommission
    return policy


# What a fundable book is allowed to ask for: its long exposure as a share of
# the NAV. The missing 1 % is the commission: a book at exactly 100 % has no
# cash left to pay for the trade that got it there, so backtrader refuses the
# order and the NAV stops moving. Short legs are not counted -- their sale
# credits the cash that funds them, so a dollar-neutral book at gross 2 is
# fundable as it stands, and capping the gross halved it (0.1.31-0.1.42).
MAX_LEVERAGE = 0.99
# The name it had in 0.1.31-0.1.42, when it bounded the gross.
TARGET_GROSS = MAX_LEVERAGE

# Fallback step, applied when scaling the over-exposed bars was not enough,
# and the number of times it may be applied before the run is given up on.
# Two causes used to trigger it that no step cures and that are no longer
# counted (0.1.53): buys checked before the sells that fund them -- the batch
# is now checked sells first, see ``_check_sells_first`` -- and an order
# accepted at the close it was sized on and refused at the next open because
# the price gapped up (``FundingAudit.margin_fill``). A book at 99 % lost 10 %
# of its exposure per step for that; such a run is now re-run once with the
# cash its largest gap needed (``gap_cushion``), never deeper than one step.
DELEVERAGE_STEP = 0.90
DELEVERAGE_MAX_STEPS = 5

# Share of orders a run may fail to fund before it counts as underfunded. An
# isolated rejection is noise; a systematic one freezes the NAV. Only the
# refusals of the broker's check -- the orders of a bar priced at the close
# they were sized on, after that bar's sales -- are counted against it: they
# are the book asking for more than the account holds.
MARGIN_TOLERANCE = 0.02
# Debit a run may show, as a share of the NAV of the same bar, before it
# counts as underfunded. A debit of a dollar used to re-run the whole backtest.
DEBIT_TOLERANCE = 0.01
# How targets above MAX_LEVERAGE are brought back under it: on the bars that
# ask for it ("bar"), or over the whole run by the peak ("uniform", which keeps
# the shape of a book whose leverage is the strategy -- managed volatility,
# betting-against-beta -- and divides its returns instead).
SCALINGS = ("bar", "uniform")
# Full calendar years of missing bars that split one ticker into two instruments.
ERA_GAP_YEARS = 3

# Refuse orders on a symbol before its first real bar, instead of letting the
# back-fill (``leading_fill="bfill"``) sell a flat line.
# ``PWB_REFUSE_BEFORE_LISTING=0`` switches it off, under the back-fill only.
REFUSE_BEFORE_LISTING = True

# What a feed reads before its symbol's first real bar; see ``run_strategy``.
# "nan": nothing -- the bars exist (every feed shares the calendar) but carry no
# price. "bfill" (every release up to 0.2.2): the first real bar copied
# backwards, a price from the future. ``PWB_LEADING_FILL`` in the environment
# overrides the default for a whole campaign.
LEADING_FILLS = ("nan", "bfill")
LEADING_FILL = "nan"

# What happens to a name that leaves a point-in-time universe ("sp500",
# "liquid1000"); see ``run_strategy``. ``PWB_PIT_EXIT`` in the environment
# overrides the default for a whole campaign.
PIT_EXITS = ("hold", "liquidate", "freeze")
PIT_EXIT = "hold"

# The account a run trades in; see ``run_strategy``. "auto" (default): a Reg T
# margin account (Tradewind's ``set_margin("reg_t")``) when every column of the
# panel comes from the US stocks or ETF datasets, the cash account otherwise.
# ``PWB_MARGIN`` in the environment overrides the default for a whole campaign.
MARGIN_ACCOUNTS = ("auto", "reg_t", "cash")
MARGIN = "auto"
# ``margin`` is read case-insensitively; "regt", "reg-t" and "Reg T" name "reg_t".

# The exposure rule of the catalogue (13 Dec 2026, 0.2.15): every run is held to
# the leverage of the paper it reproduces. "paper" (default): the orders of a bar
# that would take a leg, the gross or the net of the book above its limit are cut
# pro rata (``_with_exposure_cap``, ``run_report["exposure_rule"]``). "legacy":
# no limit, the run of 0.2.14 bit for bit (to replay an archived measure).
# ``PWB_EXPOSURE_RULE`` in the environment overrides the default for a campaign.
EXPOSURE_RULES = ("paper", "legacy")
EXPOSURE_RULE = "paper"
# What each kind of book may hold, as a share of the NAV, when the paper gives no
# figure: ``(long leg, short leg, gross)``; ``None`` is no limit of its own. An
# overlay has no default: its notional is the strategy's to declare
# (``gross_exposure_cap``). A book that declares nothing gets ``None``'s row:
# each leg at most the NAV, so neither a long-only nor a dollar-neutral book is
# cut, and a book levered through its buying power is.
BOOK_LIMITS = {
    "long_only": (1.0, None, 1.0),
    "long_short": (1.0, 1.0, 2.0),
    "market_timing": (1.0, 1.0, 1.0),
    "overlay": (None, None, None),
    None: (1.0, 1.0, 2.0),
}
BOOKS = tuple(k for k in BOOK_LIMITS if k is not None)
# Relative slack before a bar counts as over its limit: a book at exactly its
# limit, re-marked to the bar's close, must not be cut for a rounding.
EXPOSURE_SLACK = 1e-6
# Examples of capped bars kept in the journal.
EXPOSURE_EXAMPLES = 5
# The reference rate of each account currency, read from ``All-Daily-Rates``:
# Interactive Brokers' benchmark for a USD margin loan is the effective federal
# funds rate, for EUR the euro short-term rate (EUR STR; the ECB's deposit
# facility rate before EUR STR's first fixing, October 2019).
MARGIN_RATES_DATASET = "All-Daily-Rates"
MARGIN_BENCHMARK_COLUMNS = {"USD": "effective_fed_funds_rate", "EUR": "ea_estr"}
_margin_benchmarks_cache = {}

# What a crypto platform bills on each fill, in basis points of the traded value, on top
# of the half-spread; see ``run_strategy``. 18 bp is the first tier of Interactive Brokers'
# crypto schedule (0.18 % up to USD 100,000 a month; its USD 1.75 minimum per order is not
# modelled). Kraken Pro's first tier was 40 bp maker and 80 bp taker on 2 January 2027, and
# reached 22/38 bp at USD 10,000 a month; the papers often take 10 bp. 0 is every release up
# to 0.2.26. ``PWB_CRYPTO_COMMISSION_BPS`` in the environment overrides the default for a
# whole campaign.
CRYPTO_COMMISSION_BPS = 18.0

# Annual cost of borrowing the shares a book is short, in basis points of
# their value; see ``run_strategy``. 0 charges nothing, as every release before
# this one did. ``PWB_SHORT_BORROW_BPS`` in the environment overrides the
# default for a whole campaign.
SHORT_BORROW_BPS = 0.0
# Day count of the charge: calendar days between two bars over 365, the
# convention of a stock loan, and of backtrader's own ``interest``. A Monday
# pays for the weekend, a holiday is paid by the bar after it, and a calendar
# with more or fewer sessions a year (forex, a foreign exchange) pays the same
# rate per year.
SHORT_BORROW_DAYS_PER_YEAR = 365.0

# Interest on the cash; see ``run_strategy``. "tbill" (the default since 0.2.15): the
# 3-month Treasury bill of ``sharpe_excess`` (``pwb.performance.load_short_rate``) is
# paid on the cash. ``None``: the cash earns nothing, as in every release up to 0.2.14
# (the way back, to replay an archive). ``PWB_CASH_RATE`` in the environment overrides
# the default for a whole campaign (``PWB_CASH_RATE=none`` is the way back).
# Whole units (0.2.21): an order that names a fractional size is filled in whole units,
# truncated toward zero on the position it leads to, except on crypto (see ``_whole_units``).
# Off by default: it is a change of measurement (NAV, Sharpe, costs). ``PWB_WHOLE_UNITS=1``
# in the environment turns it on for a whole campaign; ``run_strategy(whole_units=True)``
# for one run.
WHOLE_UNITS = False
CASH_RATE = "tbill"
# What ``run_strategy(cash_rate=...)`` holds when nothing is passed: read the default
# above (or the environment), and step aside for a strategy that credits the rate itself.
CASH_RATE_DEFAULT = "default"
# Share of the bill rate the proceeds of a short sale earn (the rebate): 1.0,
# the bill rate, the convention of a long-short return in the papers (long
# minus short, each leg above the bill); 0.0 for a retail account that pays
# nothing on them. The borrow fee is ``short_borrow_bps``, charged apart.
CASH_RATE_SHORT_REBATE = 1.0
# Spread above the bill rate a negative cash balance pays, in basis points a year.
CASH_RATE_DEBIT_SPREAD_BPS = 0.0
# Interest on spot currency positions; see ``run_strategy``. Off by default: a position
# in ``Forex-Daily-Price`` earns its price change only, as in every release before.
# ``PWB_FX_CARRY=1`` in the environment turns it on for a whole campaign.
FX_CARRY = False
# Stop a run whose account is ruined: the first bar whose NAV (the point the
# strategy logs, ``broker.getvalue()`` at that bar's close) is zero or less
# closes the account there; see ``run_strategy``. ``PWB_RUIN_STOP=0`` in the
# environment switches it off for a whole campaign (every release up to 0.2.12
# kept trading the account through zero).
RUIN_STOP = True


def _era_cuts(closes: pd.DataFrame, gap_years: int) -> dict:
    """``{symbol: (first bar kept, first bar on disk, earlier eras)}``.

    A hole is ``gap_years`` full calendar years with no bar, bars on both
    sides. Only symbols with at least one hole are returned, cut at the last
    one.

    One pass over the whole panel instead of one per column (8.8 s on a
    2 136-name ``sp500`` panel of 6 022 bars, measured on 0.1.49). A gap counts
    as a hole when ``gap.days >= 365 * gap_years + 1``; ``Timedelta.days`` is
    the floor of the gap in days, so for a non-negative gap that is the same
    as ``gap >= that many days``, compared here in nanoseconds.
    """
    cuts = {}
    if closes.shape[1] == 0 or len(closes.index) < 2:
        return cuts
    if not isinstance(closes.index, pd.DatetimeIndex) or closes.index.hasnans:
        return _era_cuts_by_column(closes, gap_years)
    # Nanoseconds whatever the index's resolution; UTC instants if it has a zone.
    stamps = closes.index.values.astype("datetime64[ns]").view("i8")
    threshold = (365 * gap_years + 1) * 86_400 * 10**9
    rows = np.arange(len(stamps))
    columns = list(closes.columns)
    # Column blocks keep the temporaries to a few tens of MB on a wide panel.
    for lo in range(0, len(columns), 256):
        block = closes.iloc[:, lo:lo + 256].notna().to_numpy()
        # Row of the previous bar of the same column, -1 before the first.
        last = np.where(block, rows[:, None], -1)
        last = np.maximum.accumulate(last, axis=0)
        prev = np.vstack([np.full((1, block.shape[1]), -1), last[:-1]])
        valid_prev = block & (prev >= 0)
        gap = np.where(valid_prev, stamps[:, None] - stamps[np.maximum(prev, 0)], 0)
        hole = valid_prev & (gap >= threshold)
        counts = hole.sum(axis=0)
        for j in np.flatnonzero(counts):
            last_hole = len(rows) - 1 - int(np.argmax(hole[::-1, j]))
            first = int(np.argmax(block[:, j]))
            cuts[columns[lo + j]] = (closes.index[last_hole], closes.index[first], int(counts[j]))
    return cuts


def _era_cuts_by_column(closes: pd.DataFrame, gap_years: int) -> dict:
    """The per-column definition, for an index the vector pass does not take."""
    cuts = {}
    for symbol in closes.columns:
        dates = closes.index[closes[symbol].notna()]
        if len(dates) < 2:
            continue
        gaps = dates[1:] - dates[:-1]
        holes = [i for i, gap in enumerate(gaps) if gap.days >= 365 * gap_years + 1]
        if holes:
            cuts[symbol] = (dates[holes[-1] + 1], dates[0], len(holes))
    return cuts


def _close_broker(broker, ruin) -> None:
    """After a ruin: every order submitted to ``broker`` is rejected, and its margin calls stop.

    Tradewind's Reg T account submits its own margin-call orders to the broker,
    past the strategy; they would still be filled. ``ruin["refused_orders"]``
    counts every order refused, the strategy's and the broker's.
    """
    original = broker.submit

    def submit(order, check=True):
        ruin["refused_orders"] += 1
        order.reject(broker)
        broker.notify(order)
        return order

    broker.submit = submit
    if getattr(broker, "margin_call_model", None) is not None:
        broker.margin_call_model = None
    broker._pwb_submit_before_ruin = original


def _ruin_frozen(strategy) -> bool:
    """Whether ``strategy``'s account was closed for ruin on an earlier bar (``run_strategy``)."""
    ruin = getattr(strategy, "_pwb_ruin", None)
    return bool(ruin and ruin.get("stopped") and ruin.get("bars_frozen"))


class FillAudit(bt.Analyzer):
    """Count the bars a position is held in a year where the symbol has no bar.

    ``run_strategy`` forward- and back-fills the price panel so every feed is
    aligned, which is right for holidays and wrong for a hole of several years:
    a ticker that changed hands (``BTC``: a micro cap to 2013, a listing in
    2021, an ETF since 2024) is then held on a flat series through 2014-2020
    and charged a spread at every rebalance. The cost side is handled by
    ``active_years``; this analyzer is the measurement of the other half -- how
    much of the book sat in an instrument that did not exist. It changes
    nothing; it says whether the fill should.

    ``inactive`` -- ``{symbol: {year, ...}}`` without a single bar.
    """

    params = (("inactive", None),)

    def start(self):
        self.held = {}
        self._years_of = {}

    def next(self):
        # One date conversion per distinct bar stamp, not one per feed: every
        # feed of a run_strategy panel shares the calendar, and on a 2 136-name
        # ``sp500`` run the per-feed ``num2date`` was ~10.6 M calls, 15-19 s
        # (measured on 0.1.49). The key is what ``date(0)`` reads -- the raw
        # stamp and the line's time zone -- so the year is the one it returns.
        if _ruin_frozen(self.strategy):
            return  # the account was closed: nothing is held any more
        inactive = self.p.inactive or {}
        years_of = self._years_of
        for data in self.datas:
            years = inactive.get(data._name)
            if not years:
                continue
            line = data.datetime
            try:
                key = (line[0], getattr(line, "_tz", None))
                year = years_of.get(key)
            except TypeError:  # an unhashable time zone: no cache for it
                key, year = None, None
            if year is None:
                year = line.date(0).year
                if key is not None:
                    if len(years_of) > 4096:
                        years_of.clear()
                    years_of[key] = year
            if year not in years:
                continue
            if self.strategy.getposition(data).size:
                entry = self.held.setdefault(data._name, {"bars": 0, "years": set()})
                entry["bars"] += 1
                entry["years"].add(year)

    def get_analysis(self):
        return {
            symbol: {"bars": entry["bars"], "years": sorted(entry["years"])}
            for symbol, entry in sorted(self.held.items())
        }


class FundingAudit(bt.Analyzer):
    """Record every way a run outgrew the account it was given.

    Three symptoms of one cause -- the book asks for more than the account
    holds -- and all three are cured by asking for less:

    * ``margin``   -- orders backtrader refused outright, because funding them
      would have taken cash that the position being opened had just consumed.
      This is the one that freezes a NAV and publishes as a Sharpe of zero.
      It is split in two: ``margin_check``, refused by the broker's check of
      the bar's orders at the close they were sized on (the book asks for more
      than the account holds -- what ``_underfunded`` counts, as
      ``funding_reject_rate``), and ``margin_fill``, accepted there and
      refused at the fill because the price moved overnight (a book at 99 %
      on a day its asset opens 2 % higher). Those are not counted as
      underfunding; above the tolerance they buy one re-run with the cash the
      largest gap needed (``max_fill_gap``, ``run_strategy``).
    * ``min_cash``  -- the low-water mark of the balance where the broker funds
      the order anyway and lets the account run a debit.
    * ``min_cash_ratio`` -- the same low-water mark as a share of that bar's
      NAV, which is what ``DEBIT_TOLERANCE`` is read against.
    * ``min_value`` -- the low-water mark of the NAV itself. A geared book that
      loses enough does not merely draw down, it goes through zero.
    """

    def start(self):
        self.margin = 0
        self.margin_fill = 0
        self.fill_gaps = []  # fill price over sizing price, per buy refused at the fill
        self.submitted = 0
        self._accepted = set()  # refs the broker's check let through
        self.min_cash = None
        self.min_cash_ratio = None
        self.min_value = None
        # How much of the NAV the book held, bar by bar (0.2.21): the long and the
        # short legs at the bar's close, over the NAV of the same bar. A run that
        # trades a tenth of its capital reports a tenth, whatever its target said.
        self._bars = 0
        self._long_sum = 0.0
        self._short_sum = 0.0
        self._gross_max = 0.0

    def notify_order(self, order):
        if _ruin_frozen(self.strategy) or (
            getattr(self.strategy, "_pwb_ruin", None) or {}
        ).get("stopped") and order.status in (order.Canceled, order.Rejected):
            return  # the account was closed: its orders are not funding refusals
        if order.status == order.Submitted:
            self.submitted += 1
        elif order.status == order.Accepted:
            self._accepted.add(order.ref)
        elif order.status == order.Margin:
            self.margin += 1
            if order.ref in self._accepted:
                self.margin_fill += 1
                gap = _fill_gap(order, _cheat_on_close(self.strategy.broker))
                if gap is not None:
                    self.fill_gaps.append(gap)

    def next(self):
        if _ruin_frozen(self.strategy):
            return  # the account was closed: its low-water marks stay those of the ruin bar
        broker = self.strategy.broker
        cash = broker.get_cash()
        marked = float(getattr(self.strategy, "_pwb_ms_marked", 0.0) or 0.0)
        if getattr(self.strategy, "_pwb_ms_added", False) or getattr(
            self.strategy, "_pwb_borrow_added", False
        ):
            # pit_exit="hold": the cash the harness books to mark a non-member
            # to its real close is value, not money -- a held name that fell
            # after its exit would read as a debit -- and a settlement booked
            # this bar is money the broker has not applied yet. All of it is
            # counted once everything asked for has landed -- also on a bar
            # where no mark is left but the reversal of the last one has not.
            # A short-borrow charge booked this bar is money too, pending in
            # the same queue (``short_borrow_bps``).
            cash = cash + _pending_cash(broker) - marked
        if self.min_cash is None or cash < self.min_cash:
            self.min_cash = cash
        value = self.strategy.broker.getvalue()
        if self.min_value is None or value < self.min_value:
            self.min_value = value
        if value > 0:
            ratio = cash / value
            if self.min_cash_ratio is None or ratio < self.min_cash_ratio:
                self.min_cash_ratio = ratio
            long_value = short_value = 0.0
            for data in self.strategy.datas:
                size = self.strategy.getposition(data).size
                if not size:
                    continue
                price = float(data.close[0])
                if not (price > 0.0 and price < float("inf")):
                    continue  # no real close on this bar: nothing to mark
                if size > 0:
                    long_value += size * price
                else:
                    short_value += -size * price
            self._bars += 1
            self._long_sum += long_value / value
            self._short_sum += short_value / value
            gross = (long_value + short_value) / value
            if gross > self._gross_max:
                self._gross_max = gross

    def get_analysis(self):
        submitted = max(self.submitted, 1)
        margin_check = self.margin - self.margin_fill
        return {
            "margin": self.margin,
            "margin_check": margin_check,
            "margin_fill": self.margin_fill,
            "submitted": self.submitted,
            "reject_rate": self.margin / submitted,
            "funding_reject_rate": margin_check / submitted,
            "fill_reject_rate": self.margin_fill / submitted,
            "max_fill_gap": max(self.fill_gaps) if self.fill_gaps else None,
            "min_cash": self.min_cash,
            "min_cash_ratio": self.min_cash_ratio,
            "min_value": self.min_value,
            # Held exposure, as a share of the NAV, averaged over every bar of the
            # run (the bars before the first order count, as the NAV they sit in).
            "mean_long": self._long_sum / self._bars if self._bars else None,
            "mean_short": self._short_sum / self._bars if self._bars else None,
            "mean_gross": (self._long_sum + self._short_sum) / self._bars if self._bars else None,
            "max_gross": self._gross_max if self._bars else None,
        }


def _fill_gap(order, coc: bool = False):
    """The price a buy refused at the fill was to pay, over the close it was sized on.

    Read when the refusal is notified, on the bar of the fill: a market order
    fills at that bar's open (at the close it was placed on under
    cheat-on-close, where there is no gap). None for a sale or an unknown price.
    """
    try:
        if not order.isbuy():
            return None
        sized = float(order.created.price)
        if order.exectype == order.Market and not coc:
            paid = float(order.data.open[0])
        else:
            paid = float(order.created.price if order.price is None else order.price)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    if not (sized > 0 and np.isfinite(paid) and paid > 0):
        return None
    return paid / sized


def _underfunded(audit: dict, tolerance: float, debit_tolerance: float = DEBIT_TOLERANCE) -> bool:
    """True when the run outgrew the account: refused, in debit, or wiped out.

    The margin check itself stays in force -- this only decides whether the
    same strategy is worth re-running smaller. A debit counts only beyond
    ``debit_tolerance`` of the NAV: one day a dollar short used to re-run the
    whole backtest at a fraction of its exposure. Refusals count only when the
    broker's check made them (``funding_reject_rate``): an order refused at
    the fill was fundable at the price it was sized on, and the overnight move
    that refused it is not cured by a smaller book (0.1.31-0.1.52 re-ran the
    whole run at 90 % for it, up to five times). An audit without the split
    is read as before.
    """
    rate = audit.get("funding_reject_rate")
    if rate is None:
        rate = audit["reject_rate"]
    if rate > tolerance:
        return True
    ratio = audit.get("min_cash_ratio")
    if ratio is None and audit.get("min_cash") is not None:
        ratio = -float("inf") if audit["min_cash"] < 0 else 0.0  # an audit without the ratio
    if ratio is not None and ratio < -debit_tolerance:
        return True
    return audit["min_value"] is not None and audit["min_value"] <= 0


def _refuse_before_listing(broker, first_bar: dict, audit: "dict | None" = None) -> dict:
    """Make ``broker`` reject any order dated before its symbol's first real bar.

    Every feed of ``run_strategy`` starts on the same day. Before 0.2.3 the
    bars in front of a symbol's first real bar were back-filled with that bar
    (``leading_fill="bfill"``); they are now empty (``"nan"``), and an order
    there has no price to fill at. Under the back-fill, for a symbol listed
    years after ``start_date``, they were a flat line the strategy could buy: ``FillAudit`` found the crypto books holding
    XRP for 2 711 bars of 2014-2024 -- an ETF listed in 2024, read from
    ``Stocks-Daily-Price`` and extended backwards at a constant price. The
    position earns nothing, pays the floor spread at every rebalance, and
    dilutes the book: a 1/N allocation over ten ETFs of which four did not
    exist yet is a 60 % invested book reported as 100 %.

    The guard sits on the broker rather than in the strategy because the
    strategy is the published ``strategy.py``: orders reach the broker by
    ``buy``, ``sell``, ``order_target_*`` or ``close``, and this is the one
    place they all pass. A refused order is notified as ``Rejected``, which is
    what a real broker answers for an instrument that does not trade yet.
    After the first bar the guard does nothing: the flat tail after a symbol's
    last bar, and the holes between, are a different matter -- an instrument
    that stopped printing may still be held or sold. For a name a
    point-in-time universe brought in, the bars outside its membership are
    guarded by ``_refuse_outside_universe``.

    Returns the audit, filled as the run goes: ``{symbol: {"orders": n,
    "first": date, "last": date}}`` of the refusals. ``audit`` -- a dict to
    fill instead of a new one (``run_strategy`` shares it with the targets the
    strategy wrapper drops for want of a price, see ``_with_exposure_cap``).
    """
    audit = {} if audit is None else audit
    original = broker.submit

    def submit(order, check=True):
        data = order.data
        listed = first_bar.get(getattr(data, "_name", None))
        if listed is not None:
            today = data.datetime.date(0)
            if today < listed.date():
                entry = audit.setdefault(
                    data._name, {"orders": 0, "first": today, "last": today}
                )
                entry["orders"] += 1
                entry["last"] = today
                order.reject(broker)
                broker.notify(order)
                return order
        return original(order, check=check)

    broker.submit = submit
    return audit


def _whole_units(broker, crypto, audit: "dict | None" = None) -> dict:
    """Make ``broker`` fill whole units everywhere but on crypto.

    A strategy that sizes by itself (``order_target_size(d, nav * w / price)``,
    ``buy(d, size=cash * w / price)``) hands the engine a fractional size, and the
    engine fills it: a book of ETFs then holds 149.84 shares of SPY, which no
    broker lets an account do on a share and which the catalogue showed as such.
    ``order_target_percent`` and ``order_target_value`` already size to whole
    units (``getsize`` truncates), so only the orders that name their size are
    changed.

    The *position the order leads to* is truncated toward zero, not the order:
    from 149 shares, a target of 0.3 sells 149 (the position goes flat), where
    truncating the order alone (-148.7 -> -148) would leave one share behind for
    ever. An order that leads to the position already held is cancelled. A name in
    ``crypto`` keeps its decimals. Same guard on both engines, on ``broker.submit``
    where every order passes.

    Returns the audit, filled as the run goes: ``{symbol: {"orders": n,
    "units": units cut off, "cancelled": n}}``.
    """
    audit = {} if audit is None else audit
    original = broker.submit

    def submit(order, check=True):
        name = getattr(order.data, "_name", None)
        size = float(order.size)
        if name not in crypto and size != int(size):
            held = float(broker.getposition(order.data).size)
            target = held + size
            whole = float(int(target))  # toward zero
            new = whole - held
            if new != size:
                entry = audit.setdefault(name, {"orders": 0, "units": 0.0, "cancelled": 0})
                entry["orders"] += 1
                entry["units"] += abs(size) - abs(new)
                if new == 0 or (new > 0) != (size > 0):
                    entry["cancelled"] += 1
                    order.cancel()
                    broker.notify(order)
                    return order
                order.size = new
                for part in (order.created, order.executed):
                    if hasattr(part, "remsize"):
                        part.remsize = new
                order.created.size = new
        return original(order, check=check)

    broker.submit = submit
    return audit


def _value_held_positions_only(broker) -> None:
    """Make backtrader's NAV skip the flat positions, whose feed may have no price.

    backtrader's ``BackBroker._get_value`` values every position it has ever
    created -- ``getposition`` creates one, flat -- at ``data.close[0]``, and
    ``0 x NaN`` is NaN: one look at a feed before its first real bar
    (``leading_fill="nan"``) turned the NAV into NaN for good. A flat position
    is worth nothing whatever the price, so the sum is taken over the held ones
    only, which is what Tradewind does. A call naming its feeds is unchanged.
    """
    original = getattr(broker, "_get_value", None)
    every = getattr(broker, "positions", None)
    if original is None or not hasattr(every, "items"):
        return

    def _get_value(datas=None, lever=False):
        if datas is not None:
            return original(datas=datas, lever=lever)
        full = broker.positions
        held = full.copy()
        for data in [d for d, position in full.items() if not position.size]:
            del held[data]
        broker.positions = held
        try:
            return original(datas=None, lever=lever)
        finally:
            broker.positions = full

    broker._get_value = _get_value


class _Membership:
    """The bars on which a point-in-time name is outside its universe.

    ``out`` -- ``{symbol: bool array over the trading days}``, only for the
    names that have at least one such bar, and only after their first real
    bar: before it ``_refuse_before_listing`` is the guard, as it always was.
    ``exits`` -- ``[(date, symbol)]`` sorted, the first bar of each absence.
    """

    def __init__(self, days: pd.DatetimeIndex, out: pd.DataFrame):
        self.day_index = {day.date(): i for i, day in enumerate(days)}
        self.names = set(out.columns)  # every name the universe brought in
        self.out = {}
        exits = []
        for symbol in out.columns:
            flags = out[symbol].to_numpy(dtype=bool)
            if not flags.any():
                continue
            self.out[symbol] = flags
            starts = np.flatnonzero(flags & ~np.r_[False, flags[:-1]])
            exits.extend((days[i].date(), symbol) for i in starts)
        self.exits = sorted(exits)

    def is_out(self, symbol, day) -> bool:
        flags = self.out.get(symbol)
        if flags is None:
            return False
        i = self.day_index.get(day)
        return i is not None and bool(flags[i])


def _pit_membership(symbols, present: pd.DataFrame, trading_days, cut: bool = True) -> "_Membership | None":
    """Where each name a point-in-time universe brought in sits outside it.

    ``present`` is the panel's row mask before any fill. A bar is outside when
    the name was not a member on that session *and* has no price row: the rows
    ``apply_pit_membership`` keeps (its as-of tolerance, a member's real bar)
    stay tradable, and so does a hole in a member's prices -- that one is a
    data gap, not an exit. Names the caller listed itself (``["sp500", "SPY"]``)
    are never cut, as in ``get_pricing``.

    ``cut=False`` is for a panel loaded with ``get_pricing(..., pit_cut=False)``,
    which kept every row: the rows the cut would have kept are then rebuilt from
    the membership with the same as-of tolerance, so the bars outside are the
    same as on a cut panel.
    """
    if isinstance(symbols, str):
        symbols = [symbols]
    _, spec, added, explicit = pwb_ds._resolve_universe(list(symbols))
    if spec is None:
        return None
    names = [s for s in present.columns if s in added and s not in explicit]
    if not names:
        return None
    from pwb.datasets.pit_universe import _ASOF_TOLERANCE, membership_mask

    member = membership_mask(trading_days, names, *spec).to_numpy()
    rows = present[names].reindex(trading_days, fill_value=False).to_numpy(dtype=bool)
    listed = np.maximum.accumulate(rows, axis=0)  # from the first real bar on
    if not cut:
        kept = membership_mask(trading_days, names, *spec, tolerance=_ASOF_TOLERANCE)
        rows = rows & kept.to_numpy()
    out = ~member & ~rows & listed
    return _Membership(trading_days, pd.DataFrame(out, index=trading_days, columns=names))


def _release_free_memory() -> None:
    """Hand the pages the allocators hold free back to the system.

    The load and the steps above free far more than they keep -- the yearly
    reads of a 1 422-stock panel peak at 2.2 GB for a 0.6 GB panel -- and
    neither macOS's allocator nor Arrow's pool return those pages on their own:
    they stay in the process's resident memory, unused, while the engine then
    allocates its own state (one more copy of the panel, in Tradewind) in new
    pages. Measured on that empty run (8 Dec 2026): -545 MB of RSS before
    ``cerebro.run``, peak 3.25 -> 2.87 GB. Nothing is moved or freed that is
    still referenced, so no value changes; on a platform without the call it
    does nothing.
    """
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes

        if sys.platform == "darwin":
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.malloc_zone_pressure_relief.restype = ctypes.c_size_t
            libc.malloc_zone_pressure_relief(None, 0)  # every zone, as much as it can
        elif sys.platform.startswith("linux"):
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim(0)
    except Exception:  # noqa: BLE001 -- another libc: nothing to release
        pass


def _panel_values(pivot_df: pd.DataFrame) -> "np.ndarray | None":
    """The ``(sessions x columns)`` float array the panel's cells live in, or None.

    A view, written in place by the steps below instead of ``pivot_df[columns]
    = block``: that assignment moves the columns it is given into a new block
    and leaves the old one split around them, and on a wide panel the pieces
    are a second copy. Measured on an empty run of 1 422 stocks over 1990-2026
    (8 Dec 2026): +380 MB for the four fields of ``_flatten_filled_bars``
    alone. None when the panel is not one writable float64 block sharing its
    memory with this array (mixed dtypes, a test frame, copy-on-write pandas):
    the caller then assigns as before. The values written are the same either
    way.
    """
    if not len(pivot_df.columns) or not len(pivot_df.index):
        return None
    try:
        if not all(dtype == np.float64 for dtype in pivot_df.dtypes):
            return None
        values = pivot_df.to_numpy(copy=False)
        if (
            values.dtype != np.float64
            or not values.flags.writeable
            or values.shape != pivot_df.shape
            or not np.shares_memory(values, pivot_df.iloc[:, -1].to_numpy(copy=False))
            or not np.shares_memory(values, pivot_df.iloc[:, 0].to_numpy(copy=False))
        ):
            return None
    except Exception:  # noqa: BLE001 -- any doubt: the assignment path
        return None
    return values


def _set_columns(pivot_df: pd.DataFrame, columns: list, block: np.ndarray, values=None) -> None:
    """``pivot_df[columns] = block``, in place in ``values`` (``_panel_values``) when given."""
    if values is not None:
        positions = pivot_df.columns.get_indexer(columns)
        if (positions >= 0).all() and len(set(positions.tolist())) == len(columns):
            values[:, positions] = block
            return
    pivot_df[columns] = block


def _reindex_panel(pivot_df: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """``pivot_df.reindex(trading_days)``, its cells laid out one column after another.

    The feeds are views on the panel's columns (``_feed_frame``), and an engine
    that needs a contiguous column (Tradewind's ``np.ascontiguousarray``) would
    copy every one of them if the rows were interleaved. The reindex copies the
    panel anyway; this copy is the one laid out in columns. Rows missing from
    ``pivot_df`` are NaN, as ``reindex`` makes them.
    """
    values = _panel_values(pivot_df)
    if values is None or not trading_days.is_unique or not pivot_df.index.is_unique:
        return pivot_df.reindex(trading_days)
    if values.flags.f_contiguous and pivot_df.index.equals(trading_days):
        # Every row is a session already (the period read lays its panel out
        # in columns): the same cells, without the copy. ``run_strategy`` owns
        # the frame ``get_pricing`` returned -- the era cut writes into it.
        return pd.DataFrame(values, index=trading_days, columns=pivot_df.columns, copy=False)
    rows = pivot_df.index.get_indexer(trading_days)
    missing = rows < 0
    take = np.where(missing, 0, rows)
    out = np.empty((len(trading_days), values.shape[1]), dtype=np.float64, order="F")
    # Column blocks keep the temporary to a few tens of MB on a wide panel.
    for lo in range(0, values.shape[1], 256):
        part = values[take, lo:lo + 256]
        if missing.any():
            part[missing] = np.nan
        out[:, lo:lo + 256] = part
    return pd.DataFrame(out, index=trading_days, columns=pivot_df.columns, copy=False)


def _feed_frame(pivot_df: pd.DataFrame, symbol, values=None) -> pd.DataFrame:
    """The frame of one feed: ``pivot_df[symbol]``, a read-only view on ``values``.

    Until 0.2.4 each feed got ``pivot_df[symbol].copy()``, a second copy of the
    whole panel held for the run (+420 MB on 1 422 stocks over 1990-2026). The
    engines only read the frame -- Tradewind pulls its columns into arrays at
    ``_start`` and gathers them into its own state, backtrader's
    ``ArrayPandasData`` reads them in order -- so the view carries the same
    cells. Read-only, so nothing reading a feed can write through it into the
    panel the next attempt builds its feeds from. A copy, as before, when the
    panel is not one array (``values`` None) or the symbol's columns are not
    adjacent.
    """
    if values is not None:
        where = pivot_df.columns.get_loc(symbol)
        if isinstance(where, slice) and where.step in (None, 1):
            view = values[:, where]
            view.flags.writeable = False
            frame = pd.DataFrame(
                view,
                index=pivot_df.index,
                columns=pivot_df.columns[where].get_level_values(1),
                copy=False,
            )
            if np.shares_memory(frame.to_numpy(copy=False), values):
                return frame
    return pivot_df[symbol].copy()


def _flatten_out_bars(pivot_df: pd.DataFrame, membership: "_Membership") -> None:
    """Make every bar outside the universe a flat bar at the last member close.

    The forward fill copies the whole last bar, its open included, so an order
    filled on the first bar outside would trade at a price already a day old.
    A flat bar at the last close is the price the liquidation gets, and it
    earns nothing while the name is away.
    """
    have = set(pivot_df.columns.get_level_values(0))
    names = [s for s in membership.out if s in have]
    if not names:
        return
    mask = np.column_stack([membership.out[s] for s in names])
    close = pivot_df[[(s, "close") for s in names]].to_numpy()
    values = _panel_values(pivot_df)
    for field in ("open", "high", "low"):
        columns = [(s, field) for s in names]
        if any(c not in pivot_df.columns for c in columns):
            continue
        block = pivot_df[columns].to_numpy(copy=True)
        block[mask] = close[mask]
        _set_columns(pivot_df, columns, block, values)
    # Nothing trades while the name is away: volume zero, as on a filled bar.
    have = set(pivot_df.columns)
    kept = [i for i, s in enumerate(names) if (s, "volume") in have]
    if kept:
        columns = [(names[i], "volume") for i in kept]
        block = pivot_df[columns].to_numpy(dtype=float, copy=True)
        block[mask[:, kept]] = 0.0
        _set_columns(pivot_df, columns, block, values)


def _session_days(index: pd.DatetimeIndex, sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The weekdays of the panel's span on which at least one symbol traded.

    ``bdate_range`` alone made every weekday a bar, holidays included, and the
    forward fill copied the last bar into them, its open with it. backtrader
    fills an order at the open of the next bar, so an order sent at the close
    of the session before a holiday (New Year's Eve, the eve of Thanksgiving,
    any daily rebalance) filled at the open of the bar it was computed on: a
    price older than the signal. A day without a single real bar in the panel
    is not a session and is not a bar. Weekends stay out, as before, crypto
    included.
    """
    days = pd.bdate_range(index.min(), index.max())
    kept = days[days.isin(sessions)]
    return kept if len(kept) else days


def _flatten_filled_bars(pivot_df: pd.DataFrame, filled: pd.DataFrame) -> None:
    """Make every forward-filled bar flat at the previous close, volume zero.

    ``filled`` is the close mask (sessions x symbols) of the cells that had no
    price before the forward fill. Those that remain after the session filter
    are holes, or sessions of another market in a mixed panel (a US name on a
    day only London traded). The fill copies the whole last bar, so an order
    filled there traded at the open of the day before -- a price older than
    the close the order was computed on. A flat bar at the last close is the
    only price that existed. The leading gap before a first bar is not a
    hole: it stays empty (``leading_fill="nan"``) or is the back-fill's.
    """
    names = list(filled.columns[filled.to_numpy(dtype=bool).any(axis=0)])
    if not names:
        return
    close = pivot_df[[(s, "close") for s in names]].to_numpy(dtype=float)
    mask = filled[names].to_numpy(dtype=bool) & ~np.isnan(close)
    if not mask.any():
        return
    have = set(pivot_df.columns)
    values = _panel_values(pivot_df)
    for field in ("open", "high", "low", "volume"):
        # Per symbol: a name without the column (a mixed panel, a test frame)
        # must not stop the others from being flattened.
        kept = [i for i, s in enumerate(names) if (s, field) in have]
        if not kept:
            continue
        columns = [(names[i], field) for i in kept]
        sub = mask[:, kept]
        block = pivot_df[columns].to_numpy(dtype=float, copy=True)
        block[sub] = 0.0 if field == "volume" else close[:, kept][sub]
        _set_columns(pivot_df, columns, block, values)


def _real_outside_prices(pivot_df: pd.DataFrame, membership: "_Membership") -> dict:
    """``{symbol: (open, close)}`` -- the real prices, holes forward-filled, of
    every name that has bars outside its universe, read before they are blanked."""
    out = {}
    for symbol in membership.out:
        raw = pivot_df[symbol]
        close = raw["close"].ffill()
        # On a bar without a print -- after a delisting, in a hole -- the
        # price a sale gets is the last close, not the last open.
        opens = raw["open"].where(raw["close"].notna(), close).ffill()
        out[symbol] = (opens.to_numpy(dtype=float), close.to_numpy(dtype=float))
    return out


def _blank_out_bars(pivot_df: pd.DataFrame, membership: "_Membership") -> None:
    """Empty the bars outside the universe, so the fill makes them the cut panel's flat line."""
    names = list(membership.out)
    if not names:
        return
    mask = np.column_stack([membership.out[s] for s in names])
    values = _panel_values(pivot_df)
    for field in ("open", "high", "low", "close", "nominal_close", "volume"):
        columns = [(s, field) for s in names]
        if any(c not in pivot_df.columns for c in columns):
            continue
        block = pivot_df[columns].to_numpy(copy=True)
        block[mask] = np.nan
        _set_columns(pivot_df, columns, block, values)


def _refuse_outside_universe(
    broker, membership: "_Membership", state: dict, policy: str = "liquidate"
) -> dict:
    """Make ``broker`` reject any order on a name outside its point-in-time universe.

    The bars outside are a flat line (``_flatten_out_bars``), with a volatility,
    a beta and a correlation of zero: a low-volatility or a minimum-variance
    sort picks them first. Accepting the order would hold a position that
    earns nothing while the name is away and then takes, in one bar, the whole
    move it made in the meantime (CIT on 2009-12-10, 0.7 to 29 dollars). A
    real broker answers ``Rejected`` for an instrument the account may not
    trade, and the strategy is notified the same way. The liquidation the
    harness itself places at the exit passes (``state["liquidating"]``).

    With ``policy="hold"`` a position may still be open on the bars outside
    (it is held to the strategy's next rebalance): an order that only
    *reduces* it -- a sale of part or all of a long, a cover of a short --
    passes, and is settled at the real price by the strategy wrapper; only an
    order that opens, adds to or flips a position is refused.

    Returns the audit, filled as the run goes: ``{symbol: {"orders": n,
    "first": date, "last": date}}``.
    """
    audit = {}
    original = broker.submit
    hold = policy == "hold"

    def submit(order, check=True):
        if not state.get("liquidating"):
            data = order.data
            symbol = getattr(data, "_name", None)
            today = data.datetime.date(0)
            if membership.is_out(symbol, today) and not (
                hold and _reduces(broker.getposition(data).size, _signed(order))
            ):
                entry = audit.setdefault(symbol, {"orders": 0, "first": today, "last": today})
                entry["orders"] += 1
                entry["last"] = today
                order.reject(broker)
                broker.notify(order)
                return order
        return original(order, check=check)

    broker.submit = submit
    return audit


def _linked(broker, order) -> bool:
    """Whether ``order`` belongs to a bracket or an OCO group, whose order is the engine's."""
    if getattr(order, "parent", None) is not None or not getattr(order, "transmit", True):
        return True
    if getattr(order, "_tw_bracket", None) is not None:
        return True
    # backtrader files every order under ``_ocos`` as the head of its own
    # group; it is linked when the group has another member.
    ocos = getattr(broker, "_ocos", None) or {}
    head = ocos.get(order.ref)
    if head is None:
        return False
    return head != order.ref or len((getattr(broker, "_ocol", None) or {}).get(head, ())) > 1


def _batch_refuses(broker, orders) -> bool:
    """Whether the broker's own check of ``orders``, in that order, would refuse one.

    The same pre-execution both engines run on a bar's batch: a running cash,
    each order priced at the close it was sized on, every order's cash flow
    carried to the next one (a refused buy's included -- which is why a single
    buy ahead of its sales can refuse every buy behind it).
    """
    if hasattr(broker, "check_submitted"):  # backtrader
        cash = broker.cash
        positions = {}
        for order in orders:
            position = positions.get(order.data)
            if position is None:
                position = positions[order.data] = broker.positions[order.data].clone()
            cash = broker._execute(order, cash=cash, position=position)
            if cash < 0.0:
                return True
        return False
    from tradewind.models import BatchState, CompatCashBuyingPower  # Tradewind: ``acceptance``

    state = BatchState(broker.cash, {}, broker._now)
    for order in orders:
        security = order.data.security
        model = security.models.buying_power
        # The cash account's check, also under a margin account: the batch is
        # put sales first exactly when it was before, so a run the cash never
        # refused is filled in the same order (a margin account would finance
        # the buy queued ahead of its sale, at a loan's cost).
        check_order = (
            CompatCashBuyingPower.check_order.__get__(model)
            if isinstance(model, CompatCashBuyingPower) else model.check_order
        )
        check = check_order(security, order, broker._check_price(order, order.data), state)
        state.running_cash -= check.cash_consumed
        if not check.accepted:
            return True
    return False


def _check_sells_first(broker) -> dict:
    """Make the broker check a bar's sales before its purchases when the order placed would refuse one.

    Both engines check the orders a bar submitted as one batch, in submission
    order, against a running cash; a strategy that rebalances name by name
    -- ``for d in self.datas: self.order_target_percent(d, w[d])`` -- sends a
    buy before the sale that funds it, the buy is refused (``Margin``), and
    the cash it would have used is carried negative, so every buy behind it
    is refused too. ``the_law_of_small_numbers…``: 64 of its 67 refusals were
    buys queued ahead of the bar's sales, and the run was then re-run at 90 %,
    three times, for a book that never asked for more than it held.

    The batch is put in the order a trader places it -- every sale (reductions
    of a long, new shorts: both bring cash in), then every purchase, each group
    in the order the strategy sent it -- and only when the batch as sent would
    have a refusal: a batch the account funds as it stands is left alone, so a
    run that was never refused is the same run to the last bit. It sits on the
    broker, so it covers every way an order is placed (``order_target_*``,
    ``buy``/``sell`` by size, ``close``, an order sent from ``notify_order``);
    what it changes for a strategy that places its own orders by quantity is
    the order of their checks and fills within the bar, at the same prices --
    never which orders are sent nor their size. Brackets and OCO groups are left
    in the engine's order. The orders are still checked: a batch over the
    account after its sales is refused as before.

    Returns the audit: ``{"batches": n, "orders": moved, "first": date, "last": date}``.
    """
    audit = {"batches": 0, "orders": 0, "first": None, "last": None}
    name = "check_submitted" if hasattr(broker, "check_submitted") else "acceptance"
    original = getattr(broker, name, None)
    if original is None or not hasattr(broker, "submitted"):
        return audit

    def check(*args, **kwargs):
        queue = getattr(broker, "submitted", None)
        if queue is not None and len(queue) > 1:
            orders = list(queue)
            buys = [o for o in orders if o.isbuy()]
            sells = [o for o in orders if not o.isbuy()]
            first_buy = next((i for i, o in enumerate(orders) if o.isbuy()), None)
            if (
                buys and sells and first_buy is not None
                and any(not o.isbuy() for o in orders[first_buy + 1:])
                and not any(_linked(broker, o) for o in orders)
                and _batch_refuses(broker, orders)
            ):
                queue.clear()
                queue.extend(sells + buys)
                moved = sum(1 for a, b in zip(orders, sells + buys) if a is not b)
                audit["batches"] += 1
                audit["orders"] += moved
                try:
                    day = orders[0].data.datetime.date(0)
                except (IndexError, ValueError):
                    day = None
                if audit["first"] is None:
                    audit["first"] = day
                audit["last"] = day
        return original(*args, **kwargs)

    setattr(broker, name, check)
    return audit


def _signed(order) -> float:
    size = abs(order.size)
    return size if order.isbuy() else -size


def _strategy_class_sources(strategy_cls) -> list:
    """``[(name, source)]`` of the strategy's own classes, not the harness's bases."""
    import inspect

    out = []
    for klass in getattr(strategy_cls, "__mro__", ()):
        module = getattr(klass, "__module__", "") or ""
        if module.split(".")[0] in ("pwb", "pwb_toolbox", "backtrader", "tradewind", "builtins"):
            continue
        try:
            out.append((klass.__qualname__, inspect.getsource(klass)))
        except (OSError, TypeError):
            continue
    return out


_LOADER_CALL = re.compile(r"\b(?:load_dataset|get_pricing)\s*\(")


def _loads_daily_data(sources) -> bool:
    """Whether the strategy's code calls ``load_dataset`` or ``get_pricing`` itself.

    ``sources`` is every piece of the strategy's code the harness could read:
    the whole script that called ``run_strategy`` (module level, functions
    and classes, ``lookahead.strategy_source``) and the files of its classes,
    so that a loader outside the strategy's class -- a module-level series,
    a function whose result reaches the strategy through ``strategy_kwargs``
    -- is seen too.
    """
    for _, code in sources or ():
        if _LOADER_CALL.search(_code_only(str(code))):
            return True
    return False


def _code_only(source: str) -> str:
    """``source`` without its comments and string literals (docstrings that name a loader)."""
    import io
    import tokenize

    try:
        tokens = [
            tok.string for tok in tokenize.generate_tokens(io.StringIO(source).readline)
            if tok.type not in (tokenize.COMMENT, tokenize.STRING)
            and not tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1)
        ]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return source
    return " ".join(tokens)


def _cheat_on_close(broker) -> bool:
    """Whether market orders fill at the close of the bar they were placed on.

    backtrader keeps the flag in ``broker.p.coc``; Tradewind's ``set_coc``
    sets ``broker._coc`` and leaves the parameter as it was.
    """
    flag = getattr(broker, "_coc", None)
    if flag is None:
        flag = getattr(getattr(broker, "p", None), "coc", False)
    return bool(flag)


def _pending_cash(broker) -> float:
    """What ``add_cash`` has been asked for and not yet applied to the broker's cash.

    It lands at the end of the next broker cycle, or earlier when a position
    value is asked for one feed (the oracle's ``add_cash_timing``) -- a timing
    a strategy's ``order_target_value`` moves. backtrader queues the amounts in
    a deque, Tradewind sums them in a float, under the same name.
    """
    pending = getattr(broker, "_cash_addition", None)
    if not pending:
        return 0.0
    try:
        return float(sum(pending))
    except TypeError:
        return float(pending)


def _reduces(position: float, size: float) -> bool:
    """Whether an order of ``size`` brings ``position`` closer to flat without flipping it."""
    after = position + size
    return bool(position) and abs(after) < abs(position) and after * position >= 0


#: Examples kept in ``same_bar_orders`` (``run_report["same_bar_orders"]``).
SAME_BAR_EXAMPLES = 5


def _same_bar_record() -> dict:
    return {"orders": 0, "targets": 0, "first": None, "examples": [],
            "_names": set(), "_bars": set()}


def _same_bar_report(record: dict) -> dict:
    """``same_bar_orders`` without its working sets: what the run report carries."""
    return {
        "orders": int(record["orders"]),
        "targets": int(record["targets"]),
        "symbols": len(record["_names"]),
        "bars": len(record["_bars"]),
        "first": record["first"],
        "examples": list(record["examples"]),
    }


def _with_exposure_cap(
    strategy_cls, cap: float = 1.0, schedule=None, membership=None, guard=None,
    pit_exit="liquidate", real_prices=None, short_borrow_bps=0.0,
    first_bar=None, unlisted=None, cash_interest=None, ruin_stop=False,
    limits=None, exposure_log=None, fx_interest=None,
):
    """Subclass ``strategy_cls`` to scale, and record, every target it asks for.

    Acts on the order, not on a ``leverage`` parameter, because declaring one
    does not mean honouring it: both strategies that went flat on the margin
    cliff declare ``leverage`` and then call ``order_target_percent`` with a
    literal 1.0, and 1 803 of the 5 831 published strategies declare no such
    parameter at all. Scaling the request is the only lever that always exists.

    A target of ``order_target_percent`` or ``order_target_value`` is sent at
    ``target x cap x schedule(bar)``; ``schedule`` is ``(days, scales)``, read
    as of the bar's date, and comes from a first run of the same strategy (see
    ``run_strategy``). Orders by size, ``buy``/``sell`` and ``close`` are not
    scaled -- there is no target in them to scale.

    What the book asked for is recorded at the end of each bar that set a
    target: the targets of that bar, plus what every other name holds once its
    open orders are filled, at the weight the strategy asked for (a holding
    sent at a scale below 1 is divided by it, so a scaled run measures the
    same book). ``requested_long`` and ``requested_gross`` are the peaks of
    that record; what the bar holds as sent, scaled targets included, is
    ``_pwb_cap_funded``. 0.1.31-0.1.42 kept a target per name that only
    another target could reset, so a name exited by ``close()``, by size or
    through a refused order stayed in the sum for good: 4.9 for a book that
    never held more than 0.98 (``tests/test_exposure_cap.py``).

    With ``membership``, a position in a name that leaves its point-in-time
    universe is closed on the first bar outside (filled at the last member
    close, see ``_flatten_out_bars``); ``guard`` is the flag that lets that one
    order past ``_refuse_outside_universe``. With ``pit_exit="hold"`` the
    position is kept until the strategy's next rebalancing bar, and closed
    then if the strategy did not close it itself (a rebalancing bar is one on
    which the strategy placed an order or called an ``order_target_*`` on a
    name the universe brought in, even one that left its book unchanged; an
    order on a hedge or benchmark the caller listed itself does not count).
    The harness's close goes first in the broker's queue, so the purchases it
    funds pass the margin check. The feed stays flat outside, so the
    position is marked to its real close through the cash, on the bar
    itself, before the strategy's ``next`` (``_pwb_accrue``; one bar late
    before 0.1.54), and every sale filled there is settled at the real
    price: the broker fills it at the flat price and the difference with
    ``real_prices`` is added to the cash (``membership_settled``). The mark
    is not money: ``FundingAudit`` reads the cash without it
    (``_pwb_ms_marked``), and the exposure records value such a holding at
    its real close.
    ``is_tradable`` and ``is_member`` answer ``False`` for the name while it is
    outside, so a screen written with them never selects it.

    The wrapper's own state lives under ``_pwb_*`` names. It used to be
    ``self._targets``, ``self._record`` and ``self._scaling``, set *after* the
    strategy's ``__init__`` had run: a strategy keeping its target book in
    ``self._targets`` found it replaced by an empty dict, one defining its own
    ``_record(...)`` had it called with the wrapper's two arguments, and 21 of
    the published strategies use one of those names. A subclass that is not
    the strategy's author must not pick the names its author would.

    With ``short_borrow_bps`` above 0, every short position held over a night
    pays ``|shares| x close x short_borrow_bps / 1e4 x calendar days / 365``,
    measured at the close of the bar before (the real close for a non-member
    held under "hold", as the exposure records value it) and taken from the
    cash with ``add_cash`` at the end of the bar that ends the interval
    (``_pwb_borrow``): it reaches the NAV one bar later, and the charge of the last bar never does. It is real money, so
    ``FundingAudit`` counts it while it is pending (``_pwb_borrow_added``).
    At 0 nothing is called and the run is the one of the releases without it,
    bit for bit; which names were ever short is recorded either way
    (``_pwb_short_seen``), for the ``costs`` check.

    ``first_bar`` -- ``{symbol: Timestamp}`` of each symbol's first real bar.
    ``is_listed(data)`` answers whether the bar is at or after it, and a
    non-zero ``order_target_percent``/``order_target_value`` on a feed without
    a price on the bar (before that first bar, under ``leading_fill="nan"``)
    is dropped instead of sized on NaN: the order could not fill, and the
    listing guard would refuse it anyway. It returns ``None`` and is counted in
    ``unlisted`` (the listing audit, same format).

    ``cash_interest`` -- ``None`` (nothing is credited, bit for bit the run
    without it), or ``{"rates": {date: rf}, "spreads": {date: s}, "rebate":
    q, "reg_t": bool}``, the rate of each bar's date already divided into one
    bar (``daily_short_rate``). At the start of each bar, before the
    strategy's ``next``, the cash held over the interval from the previous
    bar's close is paid: with ``C`` the broker's cash at that close (money:
    the "hold" marks out, the pending ``add_cash`` in) and ``S`` the value of
    the shorts there, the free cash ``F = C - S`` earns ``rf`` when positive
    and pays ``rf + s`` when negative, and the short proceeds earn ``q x rf``
    (``_pwb_interest``). Under a Reg T account the broker already charges a
    negative ``C`` its margin interest, so only the part of the debit the
    short proceeds funded (``max(0, -F) - max(0, -C)``) is charged here. The
    amount is booked with ``add_cash`` and landed at once (``_get_value``, as
    ``_pwb_accrue``), so the NAV the bar logs carries it.

    ``fx_interest`` -- ``None`` (nothing is credited, bit for bit the run
    without it), or what ``_fx_interest_plan`` returns: the short rates known at
    each bar's close, per currency feed. At the start of each bar, after the
    interest on the cash, each currency position held at the previous close is
    paid the foreign rate of that close over the calendar days since
    (``_pwb_fx_pay``), and charged the dollar rate when the cash is not
    (``fx_interest["dollar"]``). Landed at once, as the interest on the cash.

    **Ruin.** After the strategy's ``next`` (or ``prenext``) and the harness's
    own end-of-bar work, the NAV point the bar logged (``log_data[-1]``, else
    ``broker.getvalue()``) is read; the first one at or below zero is the ruin
    (``_pwb_ruin``). With ``ruin_stop`` the account is closed there: every open
    order is cancelled -- those the strategy sent on that bar included --, each
    position counts at that bar's close, as the NAV already does (one without a
    price there counts zero), no order is accepted afterwards (``buy``/``sell``
    return ``None`` and are counted), the strategy's ``next``/``prenext`` and
    its order and trade notifications are no longer called, and each later bar
    logs the ruin bar's NAV again (``log_data`` stays one point per bar,
    frozen). Without ``ruin_stop`` the ruin is only recorded
    (``stopped: False``) and the run goes on as before 0.2.13.

    **Exposure limits** (0.2.15). ``limits`` -- ``None`` (nothing is checked,
    the run of 0.2.14 bit for bit), or ``{"long", "short", "gross", "net"}``,
    each a share of the NAV or ``None`` (see ``_exposure_limits``). At the end
    of each bar on which the strategy sent an order, after the harness's own
    closes, every name is projected once its open orders fill, at the bar's
    close (the real one for a non-member held under "hold"); a stop or limit
    order does not count as filled, and one whole share per name (at most 1 % of
    the NAV) is tolerated over a limit, the rounding of a rebalancing. Bracket
    legs, ``next_open`` orders under ``cheat_on_open`` and end-of-session timers
    are not seen. When a leg, the
    gross or the absolute net would end above its limit, the orders of that
    bar that *increase* the exposure of their name are cut pro rata -- one
    factor per leg, the largest that brings the book to its limit -- and
    nothing else: a sale of a long, a cover of a short, an order of an earlier
    bar, a bracket leg, an order the harness sent are never touched, and a
    position the prices carried above the limit is not sold. A cut order keeps
    its sign and, when its size was a whole number of units, a whole number
    (rounded towards zero); one cut to nothing is cancelled. ``exposure_log``
    (``run_report["exposure_rule"]``) counts the bars checked and capped, the
    orders reduced and cancelled, the smallest factor, the peaks of what the
    book asked for, sent and held before each bar's orders, and the first
    ``EXPOSURE_EXAMPLES`` capped bars; ``strategy.exposure_series`` holds
    ``(date, long, short, long sent, short sent)`` of each checked bar.
    """
    days, scales = schedule if schedule else ((), ())
    first_bar = first_bar or {}
    unlisted = unlisted if unlisted is not None else {}
    borrow_rate = float(short_borrow_bps or 0.0) / 1e4
    guard = guard if guard is not None else {}
    hold = membership is not None and pit_exit == "hold"

    class _Capped(strategy_cls):
        exposure_cap = cap

        def __init__(self, *args, **kwargs):
            self._pwb_cap_scaling = False
            self._pwb_cap_day = None
            self._pwb_cap_req = {}  # name -> (data, weight) asked on the current bar
            self._pwb_cap_live = {}  # name -> data that may hold a position or an open order
            self._pwb_cap_orders = {}  # name -> orders not yet known to be dead
            self._pwb_cap_records = []  # (day, long, short) at the end of each bar with targets
            self._pwb_cap_applied = {}  # day -> scale below 1 sent with that bar's targets
            self._pwb_cap_sent = {}  # name -> scale sent with its latest order
            self._pwb_cap_funded = []  # (day, long) as sent: the bar's scaled targets + holdings
            self._pwb_ms_next = 0
            self._pwb_ms_watch = set()
            self._pwb_ms_filled = set()
            self._pwb_ms_orders = {}
            self._pwb_ms_feeds = None
            self._pwb_acted = None  # last bar on which the strategy placed or targeted anything
            self._pwb_ms_bar = None  # (len, date) of the bar is_member last looked at
            self.requested_gross = 0.0
            self.requested_long = 0.0
            self.membership_liquidations = {}
            self.membership_settled = {}  # name -> {"fills": n, "cash": added}
            self._pwb_ms_accrued = {}  # name -> cash booked to mark it to its real close
            self._pwb_ms_marked = 0.0  # their sum: in the broker's cash, not money (FundingAudit)
            self._pwb_ms_settled_now = False  # a settlement queued since the last landing
            self._pwb_ms_added = False  # the harness has called add_cash (FundingAudit)
            self._pwb_shorts = {}  # name -> data whose position is short
            self._pwb_short_seen = set()  # every name that was ever short
            self._pwb_borrow_day = None  # date of the last bar seen
            self._pwb_borrow_value = 0.0  # value of the shorts at that bar's close
            self._pwb_borrow_added = False  # a borrow charge was booked (FundingAudit)
            self._pwb_borrow_last = 0.0  # the latest charge (pending at the end of the run)
            try:  # the margin interest reads the marks through the broker (``run_strategy``)
                self.broker._pwb_strategy = self
            except AttributeError:
                pass
            # the strategy's own ``add_cash`` flows and the same-book cost marks
            try:
                _cash_flows.install(self)
            except AttributeError:  # no broker bound yet: nothing to record
                pass
            self.borrow_cost = 0.0  # every charge booked, in cash
            self.borrow_bars = 0  # bars that paid a charge
            self._pwb_targeting = 0  # inside an order_target_* call
            self._pwb_bar_orders = (None, {})  # (bar, {name: [orders the strategy sent on it]})
            self._pwb_same_bar_rec = _same_bar_record()
            self._pwb_ci_state = None  # (date, money cash, shorts' value) at the last close
            # ``cash_rate_from="first_move"``: nothing is paid before the account moves
            self._pwb_ci_waits = cash_interest is not None and cash_interest["wait_for"] is not None
            self.cash_interest = _interest_ledger() if cash_interest is not None else None
            self._pwb_fx_state = None  # (date, [(name, data, size, close)]) at the last close
            self.fx_interest = _fx_ledger() if fx_interest is not None else None
            self._pwb_ruin = None  # the ruin record, once the NAV is at or below zero
            self._pwb_ruin_seen = 0  # NAV points of log_data already read
            self._pwb_ruin_last = None  # the NAV read on the previous bar
            self._pwb_xl_bar = []  # orders the strategy sent since the last exposure check
            self.exposure_series = [] if limits is not None else None
            super().__init__(*args, **kwargs)

        # -- targets ----------------------------------------------------------
        def _pwb_feed(self, data):
            if data is None:
                return self.datas[0]
            if isinstance(data, str):
                return self.getdatabyname(data)
            return data

        def _pwb_cap_request(self, data, weight) -> float:
            try:
                day = data.datetime.date(0)
            except (IndexError, ValueError):  # an order placed before the first bar
                day = None
            if day != self._pwb_cap_day:
                self._pwb_cap_close_bar()
                self._pwb_cap_day = day
            name = getattr(data, "_name", None) or id(data)
            self._pwb_cap_req[name] = (data, float(weight))
            scale = cap
            if days and day is not None:
                i = bisect.bisect_right(days, day) - 1
                if i >= 0:
                    scale *= scales[i]
            self._pwb_cap_sent[name] = scale
            if scale < 1.0 and weight and day is not None:
                self._pwb_cap_applied[day] = min(scale, self._pwb_cap_applied.get(day, 1.0))
            return scale

        def _pwb_act(self, data=None):
            """Mark this bar as a rebalance when the order is on a name the universe brought in.

            An order on a name the caller listed itself -- a hedge, a
            benchmark, a cash proxy traded every day -- does not rebalance
            the book of members.
            """
            if not hold or not self.datas or guard.get("liquidating"):
                return
            try:
                data = self._pwb_feed(data)
            except (KeyError, IndexError):
                data = None
            if data is not None and getattr(data, "_name", None) not in membership.names:
                return
            try:
                self._pwb_acted = self.datas[0].datetime.date(0)
            except (IndexError, ValueError):
                pass

        def order_target_size(self, data=None, target=0, **kwargs):
            self._pwb_act(data)
            self._pwb_targeting += 1
            try:
                return super().order_target_size(data=data, target=target, **kwargs)
            finally:
                self._pwb_targeting -= 1

        def order_target_percent(self, data=None, target=0.0, **kwargs):
            if target and self._pwb_unpriced(data):
                return None
            self._pwb_targeting += 1
            try:
                return self._pwb_target_percent(data, target, **kwargs)
            finally:
                self._pwb_targeting -= 1

        def order_target_value(self, data=None, target=0.0, **kwargs):
            if target and kwargs.get("price") is None and self._pwb_unpriced(data):
                return None
            self._pwb_targeting += 1
            try:
                return self._pwb_target_value(data, target, **kwargs)
            finally:
                self._pwb_targeting -= 1

        # -- listing ---------------------------------------------------------------
        def is_listed(self, data) -> bool:
            """Whether ``data`` has had its first real bar by this bar.

            Before it the feed carries no price (``leading_fill="nan"``) or
            the first real price copied backwards (``"bfill"``); either way
            nothing can be read or traded there.
            """
            data = self._pwb_feed(data)
            listed = first_bar.get(getattr(data, "_name", None))
            if listed is None:
                parent = getattr(super(), "is_listed", None)
                if parent is not None:
                    return parent(data)
                return bool(np.isfinite(float(data.close[0])))
            return data.datetime.date(0) >= listed.date()

        def _pwb_unpriced(self, data) -> bool:
            """No price on this bar: count the target as refused before listing."""
            if self._pwb_cap_scaling:
                return False
            feed = self._pwb_feed(data)
            try:
                price = float(feed.close[0])
            except (IndexError, TypeError, ValueError):
                return False
            if np.isfinite(price):
                return False
            if self.getposition(feed).size:
                return False  # a holding without a price: let the engine answer
            self._pwb_act(feed)  # still a rebalancing bar, as under the back-fill
            today = feed.datetime.date(0)
            entry = unlisted.setdefault(
                getattr(feed, "_name", None), {"orders": 0, "first": today, "last": today}
            )
            entry["orders"] += 1
            entry["last"] = today
            return True

        def _pwb_target_percent(self, data, target, **kwargs):
            self._pwb_act(data)
            # backtrader's own order_target_percent multiplies by the NAV and
            # calls order_target_value, which lands back here. Without the
            # guard the cap is applied twice -- 0.495 became 0.245 -- and the
            # recorded request is overwritten by the already-scaled figure.
            if self._pwb_cap_scaling:
                return super().order_target_percent(data=data, target=target, **kwargs)
            scale = self._pwb_cap_request(self._pwb_feed(data), target)
            self._pwb_cap_scaling = True
            try:
                return super().order_target_percent(data=data, target=target * scale, **kwargs)
            finally:
                self._pwb_cap_scaling = False

        def _pwb_target_value(self, data, target, **kwargs):
            self._pwb_act(data)
            if self._pwb_cap_scaling:
                return super().order_target_value(data=data, target=target, **kwargs)
            value = self.broker.getvalue()
            scale = self._pwb_cap_request(
                self._pwb_feed(data), target / value if value else 0.0
            )
            self._pwb_cap_scaling = True
            try:
                return super().order_target_value(data=data, target=target * scale, **kwargs)
            finally:
                self._pwb_cap_scaling = False

        # -- every order, whatever sent it ----------------------------------------
        def buy(self, *args, **kwargs):
            if self._pwb_ruin_refuses():
                return None
            self._pwb_act(kwargs.get("data", args[0] if args else None))
            return self._pwb_track(super().buy(*args, **kwargs))

        def sell(self, *args, **kwargs):
            if self._pwb_ruin_refuses():
                return None
            self._pwb_act(kwargs.get("data", args[0] if args else None))
            return self._pwb_track(super().sell(*args, **kwargs))

        def _pwb_track(self, order):
            if order is not None and not guard.get("liquidating"):
                self._pwb_same_bar(order)
            if order is not None and limits is not None and not guard.get("liquidating"):
                self._pwb_xl_bar.append(order)
            if order is not None:
                name = getattr(order.data, "_name", None) or id(order.data)
                self._pwb_cap_live[name] = order.data
                if not self._pwb_cap_scaling:  # by size or close(): nothing was scaled
                    self._pwb_cap_sent[name] = 1.0
                orders = [o for o in self._pwb_cap_orders.get(name, ()) if o.alive()]
                orders.append(order)
                self._pwb_cap_orders[name] = orders
            return order

        def _pwb_same_bar(self, order):
            """Count an order sent on a name that already has an open order of the same bar.

            backtrader sizes ``order_target_*`` on the position as it stands,
            blind to the orders not yet filled: a second target on the same
            name in the same bar -- ``close()`` then ``order_target_size(0)``,
            two cohorts that each retarget the name -- is computed as if the
            first did not exist, and both fill. ``lazy_prices`` doubled or
            flipped its book every month that way, ``profitable_mean_reversion``
            doubled its sizes every day until the NAV went through zero. The
            orders still go through (the behaviour does not change); they are
            counted in ``same_bar_orders`` and reported. Bracket and OCO legs,
            and the harness's own closes, are not counted.
            """
            if _linked(self.broker, order):
                return
            bar = len(self)
            seen_bar, sent = self._pwb_bar_orders
            if seen_bar != bar:
                sent = {}
                self._pwb_bar_orders = (bar, sent)
            name = getattr(order.data, "_name", None) or id(order.data)
            earlier = [o for o in sent.get(name, ()) if o.alive()]
            if earlier:
                rec = self._pwb_same_bar_rec
                rec["orders"] += 1
                if self._pwb_targeting:
                    rec["targets"] += 1
                rec["_names"].add(name)
                rec["_bars"].add(bar)
                try:
                    day = order.data.datetime.date(0).isoformat()
                except (IndexError, ValueError):
                    day = None
                if rec["first"] is None:
                    rec["first"] = day
                if len(rec["examples"]) < SAME_BAR_EXAMPLES:
                    rec["examples"].append({
                        "date": day,
                        "symbol": str(name),
                        "earlier": sum(_signed(o) for o in earlier),
                        "size": _signed(order),
                        "position": float(self.getposition(order.data).size),
                        "target": bool(self._pwb_targeting),
                    })
            sent.setdefault(name, []).append(order)

        def _pwb_cap_held(self, name, data):
            """Shares held once the open orders fill, or None when nothing is left."""
            orders = [o for o in self._pwb_cap_orders.get(name, ()) if o.alive()]
            self._pwb_cap_orders[name] = orders
            size = self.getposition(data).size
            if not size and not orders:
                return None
            return size + sum(_signed(o) for o in orders)

        def _pwb_cap_close_bar(self):
            """Record what the bar's targets and every other holding add up to."""
            if not self._pwb_cap_req:
                return
            req, self._pwb_cap_req = self._pwb_cap_req, {}
            long = sum(w for _, w in req.values() if w > 0)
            short = -sum(w for _, w in req.values() if w < 0)
            sent = self._pwb_cap_sent
            funded = sum(w * sent.get(name, 1.0) for name, (_, w) in req.items() if w > 0)
            value = self.broker.getvalue()
            for name, data in list(self._pwb_cap_live.items()):
                held = self._pwb_cap_held(name, data)
                if held is None:
                    del self._pwb_cap_live[name]
                    self._pwb_cap_orders.pop(name, None)
                    continue
                if name in req or value <= 0:
                    continue
                weight = held * self._pwb_mark_price(name, data) / value
                if weight > 0:
                    funded += weight
                # In what the strategy asked for, not in what the cap let
                # through, so that a scaled run measures the same book.
                weight /= sent.get(name, 1.0)
                if weight > 0:
                    long += weight
                else:
                    short -= weight
            self._pwb_cap_records.append((self._pwb_cap_day, long, short))
            self._pwb_cap_funded.append((self._pwb_cap_day, funded))
            self.requested_long = max(self.requested_long, long)
            self.requested_gross = max(self.requested_gross, long + short)

        def _pwb_mark_price(self, name, data) -> float:
            """The close a holding is worth: the real one for a non-member held under "hold"."""
            price = float(data.close[0])
            if real_prices is not None and name in real_prices:
                i = membership.day_index.get(data.datetime.date(0))
                if i is not None and membership.out[name][i]:
                    real = real_prices[name][1][i]
                    if np.isfinite(real):
                        price = float(real)
            return price

        # -- names leaving the universe -----------------------------------------
        def _pwb_ms_step(self):
            day = self.datas[0].datetime.date(0)
            exits = membership.exits
            while self._pwb_ms_next < len(exits) and exits[self._pwb_ms_next][0] <= day:
                self._pwb_ms_watch.add(exits[self._pwb_ms_next][1])
                self._pwb_ms_next += 1
            if self._pwb_ms_filled:
                self._pwb_ms_watch |= self._pwb_ms_filled
                self._pwb_ms_filled = set()
            if not self._pwb_ms_watch:
                return
            if self._pwb_ms_feeds is None:
                self._pwb_ms_feeds = {getattr(d, "_name", None): d for d in self.datas}
            for name in sorted(self._pwb_ms_watch):
                data = self._pwb_ms_feeds.get(name)
                if data is None or not membership.is_out(name, day):
                    self._pwb_ms_watch.discard(name)
                    continue
                pending = self._pwb_ms_orders.get(name)
                if pending is not None and pending.alive():
                    continue
                if not self.getposition(data).size:
                    self._pwb_ms_watch.discard(name)
                    continue
                remaining = None
                if hold:
                    # Held at its real prices until the strategy rebalances.
                    if self._pwb_acted != day:
                        continue
                    # Net of what the strategy itself sent this bar (a sale
                    # outside passes the guard): close only what is left.
                    alive = [o for o in self._pwb_cap_orders.get(name, ()) if o.alive()]
                    remaining = self.getposition(data).size + sum(_signed(o) for o in alive)
                    if not remaining:
                        continue  # the strategy is closing it itself
                guard["liquidating"] = True
                try:
                    if remaining is None:
                        order = self.close(data)
                    elif remaining > 0:
                        order = self.sell(data, size=remaining)
                    else:
                        order = self.buy(data, size=-remaining)
                finally:
                    guard["liquidating"] = False
                if hold and order is not None:
                    # Placed after the strategy's own orders of the bar; put
                    # first, so that the margin check of the purchases it
                    # funds counts its proceeds (both engines check the
                    # submitted orders in turn, and the cash with them).
                    queue = getattr(self.broker, "submitted", None)
                    if queue is not None and queue and queue[-1] is order:
                        queue.pop()
                        queue.appendleft(order)
                self._pwb_ms_orders[name] = order
                entry = self.membership_liquidations.setdefault(
                    name, {"orders": 0, "first": day, "prices": []}
                )
                entry["orders"] += 1

        def _pwb_settle(self, order, name):
            """Pay a fill outside the universe at the real price instead of the flat one."""
            day = order.data.datetime.date(0)
            i = membership.day_index.get(day)
            if i is None:
                return
            opens, closes = real_prices[name]
            if order.exectype == order.Market and i > 0 and _cheat_on_close(self.broker):
                # cheat-on-close: filled at the close of the bar it was placed on
                i -= 1
                real = closes[i]
            elif order.exectype == order.Close:
                real = closes[i]
            else:
                real = opens[i]
            if not membership.out[name][i]:
                return  # the price it filled at was a real one
            size = float(order.executed.size)
            if not size or not np.isfinite(real):
                return
            cash = -size * (float(real) - float(order.executed.price))
            if cash:
                _cash_flows.harness_add_cash(self.broker, cash)
                self._pwb_ms_added = True
                self._pwb_ms_settled_now = True  # landed by _pwb_accrue, before next
            entry = self.membership_settled.setdefault(name, {"fills": 0, "cash": 0.0})
            entry["fills"] += 1
            entry["cash"] += cash

        def notify_order(self, order):
            _cash_flows.on_order(self, order)
            if self._pwb_ruin is not None and self._pwb_ruin["stopped"]:
                return None  # the account is closed: the strategy no longer hears from it
            if order.status in (order.Completed, order.Partial):
                # Which names are short: read, never charged, at 0 bps.
                name = getattr(order.data, "_name", None) or id(order.data)
                if self.getposition(order.data).size < 0:
                    self._pwb_shorts[name] = order.data
                    self._pwb_short_seen.add(name)
                else:
                    self._pwb_shorts.pop(name, None)
            if membership is not None and order.status == order.Completed:
                name = getattr(order.data, "_name", None)
                if real_prices is not None and name in real_prices:
                    self._pwb_settle(order, name)
                if name in membership.out:
                    self._pwb_ms_filled.add(name)
                    mine = self._pwb_ms_orders.get(name)
                    if mine is not None and mine.ref == order.ref:
                        self.membership_liquidations[name]["prices"].append(
                            order.executed.price
                        )
            return super().notify_order(order)

        # -- what the strategy may select ---------------------------------------------
        def _pwb_is_out(self, data) -> bool:
            if membership is None or not self.datas:
                return False
            name = data if isinstance(data, str) else getattr(data, "_name", None)
            if name not in membership.out:
                return False
            bar = len(self)
            if self._pwb_ms_bar is None or self._pwb_ms_bar[0] != bar:
                # one date conversion per bar, not one per name a screen asks about
                self._pwb_ms_bar = (bar, self.datas[0].datetime.date(0))
            return membership.is_out(name, self._pwb_ms_bar[1])

        def is_member(self, data) -> bool:
            if self._pwb_is_out(data):
                return False
            parent = getattr(super(), "is_member", None)
            return parent(data) if parent is not None else True

        if hold:

            def is_tradable(self, data, *args, **kwargs):
                if self._pwb_is_out(data):
                    return False
                return super().is_tradable(data, *args, **kwargs)

        # -- start of each bar ------------------------------------------------------
        def _pwb_accrue(self):
            """Mark what is held outside the universe to this bar's real close, through the cash.

            The feed is flat there, so the broker values the position at its
            last member close. The difference with the real close is booked as
            cash and landed at once (``broker._get_value()``, which both
            engines expose: the queued additions land and the portfolio is
            marked again), *before* the strategy's ``next`` -- so the NAV the
            bar records, the ``getvalue()`` the strategy sizes its orders on
            and the analyzers all carry the real close of the bar itself.
            Before 0.1.54 the mark was booked after ``next`` and landed one bar
            late: a name held through its exit moved the NAV a day after it
            moved in the market (QUBT, held short by ``predicting_anomalies``
            in June 2025, read 7.85 on the feed while it traded 14-21). The
            mark is reversed on the bar the name comes back, when the feed
            itself carries the real price. A sale is settled on its own in
            ``_pwb_settle`` (``notify_order``, which runs before ``next``: it
            lands here too). ``_pwb_ms_marked`` is the sum of these marks
            (``FundingAudit``).
            """
            day = self.datas[0].datetime.date(0)
            i = membership.day_index.get(day)
            if i is None:
                return
            if self._pwb_ms_feeds is None:
                self._pwb_ms_feeds = {getattr(d, "_name", None): d for d in self.datas}
            exits = membership.exits
            while self._pwb_ms_next < len(exits) and exits[self._pwb_ms_next][0] <= day:
                self._pwb_ms_watch.add(exits[self._pwb_ms_next][1])
                self._pwb_ms_next += 1
            if self._pwb_ms_filled:
                self._pwb_ms_watch |= self._pwb_ms_filled
                self._pwb_ms_filled = set()
            booked_now = self._pwb_ms_settled_now
            self._pwb_ms_settled_now = False
            for name in set(self._pwb_ms_accrued) | self._pwb_ms_watch:
                data = self._pwb_ms_feeds.get(name)
                if data is None or name not in real_prices:
                    continue
                target = 0.0
                if membership.out[name][i]:
                    size = self.getposition(data).size
                    real = real_prices[name][1][i]
                    if size and np.isfinite(real):
                        target = size * (float(real) - float(data.close[0]))
                booked = self._pwb_ms_accrued.get(name, 0.0)
                if target != booked:
                    _cash_flows.harness_add_cash(self.broker, target - booked)
                    self._pwb_ms_added = True
                    booked_now = True
                if target:
                    self._pwb_ms_accrued[name] = target
                else:
                    self._pwb_ms_accrued.pop(name, None)
            self._pwb_ms_marked = float(sum(self._pwb_ms_accrued.values()))
            if booked_now:
                land = getattr(self.broker, "_get_value", None)
                if land is not None:
                    land()

        # -- short borrow ---------------------------------------------------------
        def _pwb_borrow(self):
            """Charge the shorts held since the previous bar's close (``short_borrow_bps``)."""
            day = self.datas[0].datetime.date(0)
            prev, value = self._pwb_borrow_day, self._pwb_borrow_value
            if day == prev:
                return
            if prev is not None and value > 0:
                charge = value * borrow_rate * (day - prev).days / SHORT_BORROW_DAYS_PER_YEAR
                if charge:
                    _cash_flows.harness_add_cash(self.broker, -charge, borrow=True)
                    self._pwb_borrow_added = True
                    self._pwb_borrow_last = charge
                    self.borrow_cost += charge
                    self.borrow_bars += 1
            self._pwb_borrow_day = day
            self._pwb_borrow_value = 0.0
            for name, data in list(self._pwb_shorts.items()):
                size = self.getposition(data).size
                if size < 0:
                    self._pwb_borrow_value -= size * self._pwb_mark_price(name, data)
                else:
                    del self._pwb_shorts[name]

        # -- interest on the cash ----------------------------------------------------
        def _pwb_interest(self):
            """Pay the interval since the last close on the cash held there (``cash_interest``)."""
            state = self._pwb_ci_state
            if state is None:
                return
            day = self.datas[0].datetime.date(0)
            prev, cash, shorts = state
            if day == prev:
                return
            rf = cash_interest["rates"].get(day, 0.0)
            spread = cash_interest["spreads"].get(day, 0.0)
            free = cash - shorts
            credit_cash = free * rf if free > 0 else 0.0
            credit_short = shorts * cash_interest["rebate"] * rf
            owed = -free if free < 0 else 0.0
            if cash_interest["reg_t"]:
                # the broker's margin interest already charges a negative cash
                owed -= -cash if cash < 0 else 0.0
            debit = -owed * (rf + spread) if owed > 0 else 0.0
            total = credit_cash + credit_short + debit
            _interest_book(self.cash_interest, day, rf, credit_cash, credit_short, debit)
            if total:
                _land_alone(self.broker, total)

        def _pwb_interest_state(self):
            """Record the money cash and the shorts' value at this bar's close."""
            if self._pwb_ci_waits:
                if float(self.broker.getvalue()) == cash_interest["wait_for"]:
                    return  # nothing traded or booked yet: the interest has not started
                self._pwb_ci_waits = False
            cash = float(self.broker.getcash()) + _pending_cash(self.broker)
            cash -= float(self._pwb_ms_marked or 0.0)  # the "hold" marks are value, not money
            shorts = 0.0
            for name, data in list(self._pwb_shorts.items()):
                size = self.getposition(data).size
                if size < 0:
                    shorts -= size * self._pwb_mark_price(name, data)
            self._pwb_ci_state = (self.datas[0].datetime.date(0), cash, shorts)

        # -- interest on currency positions ------------------------------------------
        def _pwb_fx_pay(self):
            """Pay the interval since the last close on the currencies held there (``fx_interest``)."""
            if self._pwb_fx_state is None:
                return
            day = self.datas[0].datetime.date(0)
            prev, held = self._pwb_fx_state
            if day == prev:
                return
            tau = (day - prev).days / fx_interest["days_per_year"]
            total = 0.0
            for name, data, size, close in held:
                foreign, usd = fx_interest["rates"].get(name, {}).get(prev, (None, None))
                now = float(data.close[0])
                if foreign is None or not np.isfinite(now):
                    self.fx_interest["unpaid"][name] = self.fx_interest["unpaid"].get(name, 0) + 1
                    continue
                # a deposit in the currency: its interest is worth the spot of the day it is paid
                earned = size * now * foreign * tau
                owed = -size * close * usd * tau if fx_interest["dollar"] else 0.0
                _fx_book(self.fx_interest, name, day, earned, owed)
                total += earned + owed
            if total:
                _land_alone(self.broker, total)

        def _pwb_fx_record(self):
            """Record the currency positions at this bar's close."""
            held = []
            for data in self.datas:
                name = getattr(data, "_name", None)
                if name not in fx_interest["names"]:
                    continue
                size = self.getposition(data).size
                close = float(data.close[0])
                if size and np.isfinite(close):
                    held.append((name, data, size, close))
            self._pwb_fx_state = (self.datas[0].datetime.date(0), held)

        def _pwb_before_bar(self):
            if real_prices is not None and self.datas:
                self._pwb_accrue()
            if cash_interest is not None and self.datas:
                self._pwb_interest()
            if fx_interest is not None and self.datas:
                self._pwb_fx_pay()

        def _pwb_after_bar(self):
            self._pwb_cap_close_bar()
            if membership is not None and self.datas:
                self._pwb_ms_step()
            if limits is not None and self._pwb_xl_bar:
                self._pwb_xl_enforce()
            if borrow_rate and self.datas:
                self._pwb_borrow()
            if cash_interest is not None and self.datas:
                self._pwb_interest_state()
            if fx_interest is not None and self.datas:
                self._pwb_fx_record()

        # -- exposure limits ------------------------------------------------------
        def _pwb_xl_enforce(self):
            """Cut this bar's increasing orders pro rata to bring the book within ``limits``."""
            sent, self._pwb_xl_bar = self._pwb_xl_bar, []
            value = float(self.broker.getvalue())
            if not (np.isfinite(value) and value > 0):
                return
            cuttable = {}  # name -> (data, [orders of this bar that may be cut])
            for order in sent:
                if not order.alive() or _linked(self.broker, order):
                    continue
                executed = getattr(order.executed, "size", 0) or 0
                if executed:
                    continue  # partly filled already: not ours to resize
                name = getattr(order.data, "_name", None) or id(order.data)
                cuttable.setdefault(name, (order.data, []))[1].append(order)
            names = dict((name, data) for name, data in self._pwb_cap_live.items())
            for name, (data, _) in cuttable.items():
                names.setdefault(name, data)
            rows = []  # (name, price, committed shares, base, incr, orders)
            base_long = base_short = incr_long = incr_short = 0.0
            held_long = held_short = 0.0
            for name, data in names.items():
                try:
                    price = self._pwb_mark_price(name, data)
                except (IndexError, TypeError, ValueError):
                    continue
                if not (np.isfinite(price) and price > 0):
                    continue
                position = float(self.getposition(data).size)
                mine = cuttable.get(name, (None, []))[1]
                ids = {id(o) for o in mine}
                # market orders of earlier bars only: a stop, a limit or a bracket leg may never fill
                older = sum(
                    _signed(o) for o in self._pwb_cap_orders.get(name, ())
                    if o.alive() and id(o) not in ids and not _linked(self.broker, o)
                    and getattr(o, "exectype", o.Market) == o.Market
                )
                held = position * price / value
                held_long += max(held, 0.0)
                held_short += max(-held, 0.0)
                c = (position + older) * price / value
                # a stop or limit sent this bar may never fill: not counted as a sale (nor a buy)
                f = c + sum(
                    _signed(o) for o in mine if getattr(o, "exectype", o.Market) == o.Market
                ) * price / value
                if f * c >= 0 and abs(f) <= abs(c):
                    base, incr = f, 0.0
                elif f * c >= 0:
                    base, incr = c, f - c
                else:  # through zero: the close of the old side is never cut
                    base, incr = 0.0, f
                if not mine:
                    base, incr = f, 0.0  # nothing of this bar to cut on it
                base_long += max(base, 0.0)
                base_short += max(-base, 0.0)
                incr_long += max(incr, 0.0)
                incr_short += max(-incr, 0.0)
                if incr:
                    rows.append((name, price, position + older, base, incr, mine))
            log = exposure_log
            req_long, req_short = base_long + incr_long, base_short + incr_short
            log["bars_checked"] += 1
            peaks = log["max_requested"]
            peaks["long"] = max(peaks["long"], req_long)
            peaks["short"] = max(peaks["short"], req_short)
            peaks["gross"] = max(peaks["gross"], req_long + req_short)
            peaks["net_abs"] = max(peaks["net_abs"], abs(req_long - req_short))
            before = log["max_held_before"]
            before["long"] = max(before["long"], held_long)
            before["short"] = max(before["short"], held_short)
            before["gross"] = max(before["gross"], held_long + held_short)

            # whole shares: a sale leaves up to one share per name over the target, so a book
            # at its limit and rebalanced is not cut for that (never more than 1 % of the NAV)
            unit = min(0.01, sum(r[1] for r in rows) / value) if rows else 0.0

            def factor(limit, base, incr):
                if limit is None or incr <= 0 or base + incr <= limit * (1 + EXPOSURE_SLACK) + unit:
                    return 1.0
                return max(0.0, (limit - base) / incr)

            k_long = factor(limits["long"], base_long, incr_long)
            k_short = factor(limits["short"], base_short, incr_short)
            gross = limits["gross"]
            if gross is not None:
                inc = k_long * incr_long + k_short * incr_short
                if inc > 0 and base_long + base_short + inc > gross * (1 + EXPOSURE_SLACK) + unit:
                    m = max(0.0, (gross - base_long - base_short) / inc)
                    k_long, k_short = k_long * m, k_short * m
            net = limits["net"]
            if net is not None:
                long_now = base_long + k_long * incr_long
                short_now = base_short + k_short * incr_short
                if long_now - short_now > net * (1 + EXPOSURE_SLACK) + unit and incr_long > 0:
                    k_long = max(0.0, (net + short_now - base_long) / incr_long)
                elif short_now - long_now > net * (1 + EXPOSURE_SLACK) + unit and incr_short > 0:
                    k_short = max(0.0, (net + long_now - base_short) / incr_short)
            sent_long = base_long + k_long * incr_long
            sent_short = base_short + k_short * incr_short
            day = self.datas[0].datetime.date(0)
            self.exposure_series.append((day, req_long, req_short, sent_long, sent_short))
            out = log["max_sent"]
            out["long"] = max(out["long"], sent_long)
            out["short"] = max(out["short"], sent_short)
            out["gross"] = max(out["gross"], sent_long + sent_short)
            if k_long >= 1.0 and k_short >= 1.0:
                return
            log["bars_capped"] += 1
            log["min_factor"] = min(log["min_factor"], k_long, k_short)
            stamp = day.isoformat()
            if log["first_capped"] is None:
                log["first_capped"] = stamp
            log["last_capped"] = stamp
            if len(log["examples"]) < EXPOSURE_EXAMPLES:
                log["examples"].append({
                    "date": stamp, "requested_long": round(req_long, 6),
                    "requested_short": round(req_short, 6), "factor_long": round(k_long, 6),
                    "factor_short": round(k_short, 6), "sent_long": round(sent_long, 6),
                    "sent_short": round(sent_short, 6),
                })
            for name, price, committed, base, incr, mine in rows:
                k = k_long if incr > 0 else k_short
                if k >= 1.0:
                    continue
                final = base + k * incr  # weight the name ends at
                needed = final * value / price - committed  # shares this bar's orders must add
                direction = 1.0 if incr > 0 else -1.0
                # only market orders enter the projection (see ``f``), so only they are cut
                market = [o for o in mine if getattr(o, "exectype", o.Market) == o.Market]
                log["orders_not_cut"] += len(mine) - len(market)
                same = [o for o in market if _signed(o) * direction > 0]
                other = sum(_signed(o) for o in market if _signed(o) * direction <= 0)
                total = sum(abs(_signed(o)) for o in same)
                if not total:
                    log["orders_not_cut"] += len(market)
                    continue
                ratio = min(1.0, max(0.0, (needed - other) * direction / total))
                for order in same:
                    size = float(order.size)
                    new = size * ratio
                    if float(size).is_integer():
                        new = float(np.trunc(new))
                    if abs(new) >= abs(size):
                        continue
                    if isinstance(order.size, (int, np.integer)):
                        new = int(new)
                    if _shrink_order(self.broker, order, new):
                        log["orders_cancelled"] += 1
                    else:
                        log["orders_reduced"] += 1

        # -- ruin --------------------------------------------------------------------
        def _pwb_ruin_refuses(self) -> bool:
            ruin = self._pwb_ruin
            if ruin is None or not ruin["stopped"]:
                return False
            ruin["refused_orders"] += 1
            return True

        def _pwb_unpriced_value(self) -> tuple:
            """The NAV with every position without a finite close counted at zero."""
            value = float(self.broker.getcash())
            unpriced = 0
            for data in self.datas:
                position = self.getposition(data)
                if not position.size:
                    continue
                price = float(data.close[0])
                if not np.isfinite(price):
                    unpriced += 1
                    continue
                value += float(self.broker.getcommissioninfo(data).getvalue(position, price))
            return value, unpriced

        def _pwb_ruin_check(self):
            """Read the NAV point of the bar; the first one at or below zero is the ruin."""
            log = getattr(self, "log_data", None)
            if isinstance(log, list) and len(log) > self._pwb_ruin_seen:
                points = log[self._pwb_ruin_seen:]
                before = log[self._pwb_ruin_seen - 1] if self._pwb_ruin_seen else None
                self._pwb_ruin_seen = len(log)
                point = points[-1] if isinstance(points[-1], dict) else {}
                value, day = point.get("value"), point.get("date")
                if len(points) > 1 and isinstance(points[-2], dict):
                    before = points[-2]
                nav_before = before.get("value") if isinstance(before, dict) else None
            else:
                # nothing logged on this bar (a strategy that logs less often, or
                # never): the broker's value at the close, a plain read on both engines
                value, day = self.broker.getvalue(), None
                nav_before = self._pwb_ruin_last
            self._pwb_ruin_last = value
            if day is None and self.datas:
                day = self.datas[0].datetime.date(0).isoformat()
            try:
                value = float(value)
            except (TypeError, ValueError):
                return
            unpriced = 0
            reason = "nav_at_or_below_zero"
            if not np.isfinite(value):
                # A held feed without a price makes the NAV NaN: count it at zero.
                value, unpriced = self._pwb_unpriced_value()
                if not unpriced or not np.isfinite(value):
                    return
                reason = "nav_at_or_below_zero_unpriced_at_zero"
            if value > 0:
                return
            positions = [d for d in self.datas if self.getposition(d).size]
            self._pwb_ruin = {
                "date": str(day),
                "nav": value,
                "nav_before": None if nav_before is None else float(nav_before),
                "frozen_nav": value,
                "negative": bool(value < 0),
                "reason": reason,
                "stopped": bool(ruin_stop),
                "positions": len(positions),
                "unpriced_positions": int(unpriced),
                "cancelled_orders": 0,
                "refused_orders": 0,
                "bars_frozen": 0,
            }
            if not ruin_stop:
                return
            # Closed at this bar: what was sent on it never fills. The broker's open
            # orders, and every order sent through buy/sell (those of this bar are
            # still in the submission queue, which get_orders_open does not list).
            try:
                open_orders = list(self.broker.get_orders_open())
            except Exception:  # noqa: BLE001 -- an engine without the call
                open_orders = []
            open_orders += [o for orders in self._pwb_cap_orders.values() for o in orders]
            # Both engines' ``cancel`` leaves an order still waiting for its batch
            # check (sent on this bar) to be accepted and filled at the next open:
            # it is taken out of that queue here and cancelled, as ``cancel`` does
            # for an accepted one.
            queue = getattr(self.broker, "submitted", None)
            if queue is not None:
                open_orders += list(queue)  # the broker's own (a margin call) too
            seen = set()
            for order in open_orders:
                if id(order) in seen or not order.alive():
                    continue
                seen.add(id(order))
                at = None if queue is None else next(
                    (i for i, o in enumerate(queue) if o is order), None
                )
                if at is not None:
                    del queue[at]
                    order.cancel()
                    self.broker.notify(order)
                    done = True
                else:
                    done = self.broker.cancel(order)
                if done:
                    self._pwb_ruin["cancelled_orders"] += 1
            _close_broker(self.broker, self._pwb_ruin)

        def _pwb_ruined_bar(self):
            """A bar after the ruin: no strategy, no order, the ruin bar's NAV logged again."""
            ruin = self._pwb_ruin
            ruin["bars_frozen"] += 1
            pbar = getattr(self, "pbar", None)
            if pbar is not None:
                try:
                    pbar.update(1)
                except Exception:  # noqa: BLE001 -- a progress bar never stops a run
                    pass
            log = getattr(self, "log_data", None)
            if isinstance(log, list) and log:  # a strategy that logs nothing gets nothing
                log.append({
                    "date": self.datas[0].datetime.date(0).isoformat(),
                    "value": ruin["frozen_nav"],
                })
                self._pwb_ruin_seen = len(log)
                book = getattr(self, "_pwb_ledger", None)
                if book is not None and book.marks and len(book.marks) == len(log) - 1:
                    # the costs stop with the NAV: the ruin bar's mark, carried
                    _, comm, borrow, cost = book.marks[-1]
                    book.marks.append((log[-1]["date"], comm, borrow, cost))
                else:
                    _cash_flows.mark(self)

        def notify_trade(self, trade):
            if self._pwb_ruin is not None and self._pwb_ruin["stopped"]:
                return None
            return super().notify_trade(trade)

        def get_latest_positions(self):
            if self._pwb_ruin is not None and self._pwb_ruin["stopped"]:
                # closed at the ruin bar: nothing is held
                return {data._name: 0 for data in self.datas}
            return super().get_latest_positions()

        def prenext(self):
            if self._pwb_ruin is not None and self._pwb_ruin["stopped"]:
                return self._pwb_ruined_bar()
            self._pwb_before_bar()
            super().prenext()
            _cash_flows.mark(self)
            self._pwb_after_bar()
            if self._pwb_ruin is None:
                self._pwb_ruin_check()

        def next(self):
            if self._pwb_ruin is not None and self._pwb_ruin["stopped"]:
                return self._pwb_ruined_bar()
            self._pwb_before_bar()
            super().next()
            _cash_flows.mark(self)
            self._pwb_after_bar()
            if self._pwb_ruin is None:
                self._pwb_ruin_check()

        def stop(self):
            self._pwb_cap_close_bar()
            return super().stop()

    _Capped.__name__ = f"{strategy_cls.__name__}Capped{round(cap * 100)}"
    _Capped.__qualname__ = _Capped.__name__
    return _Capped


def _land_alone(broker, amount) -> None:
    """Put ``amount`` in the broker's cash now, and nothing else.

    ``broker._get_value()`` lands every queued ``add_cash``: the strategy's own
    flows queued earlier on this bar (from ``notify_order``, ``prenext``) would
    reach the NAV one bar early. They are set aside, the interest alone is
    queued and landed, and they are put back in the queue in their order. The
    interest bypasses the ``add_cash`` ledger (``cash_flows``): it lands at once,
    so the ledger's count of what has landed is unchanged.
    """
    raw = getattr(broker, "_pwb_add_cash_raw", None) or broker.add_cash
    land = getattr(broker, "_get_value", None)
    pending = getattr(broker, "_cash_addition", None)
    if land is None or not isinstance(pending, (list, deque)):
        return _cash_flows.harness_add_cash(broker, amount)
    saved = list(pending)
    pending.clear()
    raw(amount)
    land()
    queue = broker._cash_addition  # an engine may rebind it when it lands
    for item in saved:
        queue.append(item)


def _fx_carry_setting(fx_carry, strategy_cls, futures):
    """``(on, journal)`` for ``run_strategy(fx_carry=...)``: what was asked, what runs and why not."""
    given = fx_carry is not None
    if not given:
        fx_carry = os.getenv("PWB_FX_CARRY", "") or FX_CARRY
    if isinstance(fx_carry, str):
        key = fx_carry.strip().lower()
        if key not in ("1", "true", "yes", "on", "0", "false", "no", "off", "none"):
            raise ValueError(f"fx_carry={fx_carry!r}: True or False")
        fx_carry = key in ("1", "true", "yes", "on")
    elif not isinstance(fx_carry, (bool, np.bool_)):
        raise TypeError(f"fx_carry={fx_carry!r}: True or False")
    on, reason = bool(fx_carry), None
    if on and futures:
        if given:
            raise ValueError(
                "fx_carry applies to spot currencies, not to futures: the price of a currency "
                "future already holds the interest differential"
            )
        on, reason = False, "futures path"
    if on and _credits_cash_itself(strategy_cls):
        if given:
            print(
                "Warning: fx_carry=True and the strategy moves cash itself with add_cash: if that "
                "is interest on its currencies, it is now counted twice"
            )
        else:
            on, reason = False, "the strategy credits cash itself with add_cash"
            print(f"FX carry: not paid by the harness, {reason} (pass fx_carry=True to pay it anyway)")
    return on, {"given": "argument" if given else "default", "on": on, "reason_off": reason}


def _fx_interest_plan(names, trading_days, dollar) -> dict:
    """The rates ``_pwb_fx_pay`` reads: ``{feed: {date: (foreign, dollar)}}``, both known at
    that date's close. ``names``: the currency feeds. One without a rate series, or not quoted
    in dollars (``EURGBP``), is listed under ``uncovered`` and is paid nothing."""
    from ..datasets import carry as _carry

    names = sorted(names)
    currency = {
        name: name[:3].upper() for name in names
        if len(name) == 6 and name[3:].upper() == "USD" and name[:3].upper() in _carry.COVERED_CURRENCIES
    }
    days = pd.DatetimeIndex(trading_days)
    table = _carry.rates_on(["USD"] + sorted(set(currency.values())), days) if currency else {}
    dates = [d.date() for d in days]
    rates, sources = {}, {}
    for name, ccy in currency.items():
        foreign, source = table[ccy]
        rates[name] = {
            day: (float(f), float(u))
            for day, f, u in zip(dates, foreign.to_numpy(), table["USD"][0].to_numpy())
            # the dollar rate is needed only when the dollar side is charged here
            if np.isfinite(f) and (np.isfinite(u) or not dollar)
        }
        sources[name] = sorted(set(source.dropna()))
    return {
        "names": frozenset(names), "rates": rates, "dollar": bool(dollar), "sources": sources,
        "uncovered": [n for n in names if n not in currency],
        "days_per_year": _carry.DAYS_PER_YEAR,
    }


def _fx_ledger() -> dict:
    return {"total": 0.0, "foreign": 0.0, "dollar": 0.0, "first": None, "last": None,
            "by_symbol": {}, "unpaid": {}}


def _fx_book(ledger, name, day, earned, owed) -> None:
    """Add one position's interest to the ledger (``run_report["fx_carry"]``)."""
    ledger["foreign"] += earned
    ledger["dollar"] += owed
    ledger["total"] += earned + owed
    ledger["by_symbol"][name] = ledger["by_symbol"].get(name, 0.0) + earned + owed
    ledger["first"] = ledger["first"] or day.isoformat()
    ledger["last"] = day.isoformat()


def _interest_ledger() -> dict:
    return {
        "total": 0.0, "credit_cash": 0.0, "credit_short": 0.0, "debit": 0.0,
        "bars": 0, "rate_sum": 0.0, "first": None, "last": None, "by_year": {},
    }


def _interest_book(ledger, day, rf, credit_cash, credit_short, debit) -> None:
    """Add one bar's interest to the ledger (``run_report["cash_interest"]``)."""
    ledger["bars"] += 1
    ledger["rate_sum"] += rf
    ledger["credit_cash"] += credit_cash
    ledger["credit_short"] += credit_short
    ledger["debit"] += debit
    ledger["total"] += credit_cash + credit_short + debit
    stamp = day.isoformat()
    if ledger["first"] is None:
        ledger["first"] = stamp
    ledger["last"] = stamp
    year = ledger["by_year"].setdefault(
        str(day.year), {"credit_cash": 0.0, "credit_short": 0.0, "debit": 0.0}
    )
    year["credit_cash"] += credit_cash
    year["credit_short"] += credit_short
    year["debit"] += debit


def _credits_cash_itself(strategy_cls):
    """True when the strategy's own code may credit interest with ``add_cash``.

    A strategy that credits the bill with ``add_cash`` (a published card does it with
    ``broker.add_cash(interest)``) already carries the rate in its NAV: the harness must not
    pay it a second time. The test reads the names the code of the strategy's classes and
    functions refers to (the bytecode, not the text: a comment or a string does not count),
    leaving the classes of the engines and of this package aside. An ``add_cash`` reached
    through ``getattr(broker, "add_cash")`` counts too.

    The one case where the rate is still paid: every reference is a direct call declared as a
    cost, ``add_cash(x, kind="cost")``. Anything else (no ``kind``, ``kind="pnl"``, an alias,
    a source that cannot be read) leaves the rate off. It is a static test: a strategy that
    uses ``add_cash`` for something else (a monthly deposit) is also left without the default
    rate; pass ``cash_rate="tbill"`` to pay it anyway. A financing charge on borrowed cash is
    interest, not a cost: declared ``kind="cost"`` it would be charged twice.
    """
    import types

    def refers(code):
        found = "add_cash" in code.co_names or "add_cash" in code.co_consts
        return found or any(
            refers(const) for const in code.co_consts if isinstance(const, types.CodeType)
        )

    seen = set()
    for cls in getattr(strategy_cls, "__mro__", ()):
        module = getattr(cls, "__module__", "") or ""
        if module.split(".")[0] in ("backtrader", "tradewind", "pwb", "builtins"):
            continue
        for value in vars(cls).values():
            func = getattr(value, "__func__", value)
            code = getattr(func, "__code__", None)
            if code is None or id(code) in seen:
                continue
            seen.add(id(code))
            if refers(code) and not _only_declared_costs(func):
                return True
    return False


def _only_declared_costs(func) -> bool:
    """True when every ``add_cash`` in ``func``'s source is a call with ``kind="cost"``."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return False
    declared = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kinds = node.args[1:2] + [k.value for k in node.keywords if k.arg == "kind"]
            if any(isinstance(k, ast.Constant) and k.value == "cost" for k in kinds):
                declared.add(node.func)
    references = [
        node for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr == "add_cash")
        or (isinstance(node, ast.Name) and node.id == "add_cash")
        or (isinstance(node, ast.Constant) and node.value == "add_cash")
    ]
    return bool(references) and all(node in declared for node in references)


def _cash_rate_setting(cash_rate, short_rebate, debit_spread_bps):
    """The three settings, read from the environment when not given, and checked."""
    if isinstance(cash_rate, str) and cash_rate.strip().lower() == CASH_RATE_DEFAULT:
        cash_rate = os.getenv("PWB_CASH_RATE", "") or CASH_RATE
    if isinstance(cash_rate, pd.Series):
        pass
    elif isinstance(cash_rate, str):
        key = cash_rate.strip().lower()
        if key in ("", "none", "off", "0", "false", "no"):
            cash_rate = None
        elif key == "tbill":
            cash_rate = "tbill"
        else:
            try:
                cash_rate = float(key)
            except ValueError:
                raise ValueError(
                    f"cash_rate={cash_rate!r}: 'tbill', an annual rate in decimal, a dated "
                    f"series, or None"
                ) from None
    elif isinstance(cash_rate, (bool, np.bool_)):
        cash_rate = "tbill" if cash_rate else None
    if isinstance(cash_rate, (int, float, np.integer, np.floating)) and not isinstance(
        cash_rate, (bool, np.bool_)
    ):
        cash_rate = float(cash_rate)
        if not np.isfinite(cash_rate):
            raise ValueError(f"cash_rate={cash_rate!r}: a finite annual rate")
        if cash_rate == 0.0:
            cash_rate = None  # 0, like "0" in the environment, is off
    elif cash_rate is not None and not isinstance(cash_rate, (str, pd.Series)):
        raise TypeError(
            f"cash_rate={cash_rate!r}: 'tbill', an annual rate in decimal, a dated series, or None"
        )
    if short_rebate is None:
        short_rebate = os.getenv("PWB_CASH_RATE_SHORT_REBATE", "") or CASH_RATE_SHORT_REBATE
    short_rebate = float(short_rebate)
    if not np.isfinite(short_rebate) or not 0.0 <= short_rebate <= 1.0:
        raise ValueError(
            f"cash_rate_short_rebate={short_rebate!r}: the share of the rate the short "
            f"proceeds earn, between 0 and 1"
        )
    if debit_spread_bps is None:
        debit_spread_bps = (
            os.getenv("PWB_CASH_RATE_DEBIT_SPREAD_BPS", "") or CASH_RATE_DEBIT_SPREAD_BPS
        )
    debit_spread_bps = float(debit_spread_bps)
    if not np.isfinite(debit_spread_bps) or debit_spread_bps < 0:
        raise ValueError(
            f"cash_rate_debit_spread_bps={debit_spread_bps!r}: basis points a year, 0 or more"
        )
    return cash_rate, short_rebate, debit_spread_bps


def _bar_schedule(records, max_leverage: float):
    """``(days, scales)``: each bar's targets brought under ``max_leverage``.

    ``records`` is ``(day, long, short)`` per bar that set a target, from a run
    of the strategy as published. A bar that asked for more long exposure than
    the account funds is scaled to fit; every other bar is left at 1. 0.1.31-
    0.1.42 divided every bar by the peak of the whole run instead: a book
    levered to 200 % for a few weeks ran at a quarter of its targets for the
    other twenty years.
    """
    asked = {}
    for day, long, _ in records:
        asked[day] = max(asked.get(day, 0.0), long)
    days = sorted(asked)
    scales = [
        max_leverage / asked[d] if asked[d] > max_leverage else 1.0 for d in days
    ]
    return days, scales


def margin_benchmarks(dataset: str = MARGIN_RATES_DATASET) -> dict:
    """``{currency: tradewind.margin.RateSeries}`` -- the daily reference rate of a margin
    loan, as Interactive Brokers sets it: USD the effective federal funds rate (since
    1954-07-01), EUR the euro short-term rate (since 2019-10-01, the ECB deposit facility
    rate before). A day before a series starts reads its first value. Loaded once.
    ``PWB_MARGIN_BENCHMARK`` in the environment (an annual rate, ``0.04``) replaces the
    series by that constant for every currency -- offline runs and tests.
    """
    fixed = os.getenv("PWB_MARGIN_BENCHMARK")
    if fixed:
        return {currency: float(fixed) for currency in MARGIN_BENCHMARK_COLUMNS}
    generation = _revisions.generation()
    if generation != _margin_benchmarks_cache.get("__generation__"):  # the pins changed
        _margin_benchmarks_cache.clear()
        _margin_benchmarks_cache["__generation__"] = generation
    if dataset in _margin_benchmarks_cache:
        _revisions.touch(dataset)
        return _margin_benchmarks_cache[dataset]
    from tradewind.margin import RateSeries

    frame = pwb_ds.load_dataset(dataset)
    frame = frame.assign(date=pd.to_datetime(frame["date"])).set_index("date").sort_index()
    out = {}
    for currency, column in MARGIN_BENCHMARK_COLUMNS.items():
        if column not in frame:
            continue
        series = frame[column]
        if currency == "EUR" and "ea_deposit_facility_rate" in frame:
            first = series.first_valid_index()
            before = frame["ea_deposit_facility_rate"]
            if first is not None:
                before = before[before.index < first]
            series = pd.concat([before, series.loc[first:] if first is not None else series])
        series = series.dropna()
        if len(series):
            out[currency] = RateSeries(series, percent=True, name=f"{dataset}:{column}")
    _margin_benchmarks_cache[dataset] = out
    return out


def _margin_account(margin, routes) -> str:
    """The account a run trades in: ``margin`` resolved ("auto" by the panel's datasets)."""
    if margin is None:
        margin = os.getenv("PWB_MARGIN", MARGIN) or MARGIN
    if isinstance(margin, str):
        key = margin.strip().lower().replace("-", "_").replace(" ", "_")
        margin = "reg_t" if key == "regt" else (key if key in MARGIN_ACCOUNTS else margin)
    if margin not in MARGIN_ACCOUNTS:
        raise ValueError(f"margin must be one of {MARGIN_ACCOUNTS}, got {margin!r}")
    if bt.__name__ == "backtrader":
        if margin == "reg_t":
            print("Margin: margin='reg_t' needs the Tradewind engine -- running on the cash account")
        return "cash"
    if margin != "auto":
        return margin
    repos = [str(repo) for repo in (routes or {}).values()]
    if repos and all(("Stocks-" in repo or "ETFs-" in repo) for repo in repos):
        return "reg_t"
    return "cash"


def _exposure_limits(rule, book, gross_exposure_cap, net_exposure_cap):
    """``(rule, limits)``: the exposure rule in force and what the book may hold.

    ``limits`` is ``None`` under "legacy", else ``{"book", "long", "short",
    "gross", "net", "source"}``, each a share of the NAV or ``None`` for no
    limit; ``source`` says where the gross came from ("declared" or "table").
    """
    if rule is None:
        rule = os.getenv("PWB_EXPOSURE_RULE", EXPOSURE_RULE) or EXPOSURE_RULE
    if rule not in EXPOSURE_RULES:
        raise ValueError(f"exposure_rule={rule!r}: one of {EXPOSURE_RULES}")
    if book is not None and book not in BOOKS:
        raise ValueError(f"book={book!r}: one of {BOOKS} (or None, undeclared)")
    for label, value in (("gross_exposure_cap", gross_exposure_cap),
                         ("net_exposure_cap", net_exposure_cap)):
        if value is None:
            continue
        floor_ok = label == "net_exposure_cap"  # 0 is a dollar-neutral paper's net
        if isinstance(value, bool) or not np.isfinite(float(value)) or not (
                float(value) >= 0 if floor_ok else float(value) > 0):
            raise ValueError(
                f"{label}={value!r}: a {'non-negative' if floor_ok else 'positive'} share of the NAV"
            )
    if rule == "legacy":
        return rule, None
    if book == "overlay" and gross_exposure_cap is None:
        raise ValueError(
            "book='overlay' has no default limit: declare the notional the paper "
            "holds with gross_exposure_cap= (1.0 for futures at 100 % of the capital)"
        )
    long, short, gross = BOOK_LIMITS[book]
    source = "table"
    if gross_exposure_cap is not None:
        gross = float(gross_exposure_cap)
        source = "declared"
        # the paper's figure replaces the table's: a leg may then hold all of it
        long = None if long is None else gross
        short = None if short is None else gross
    return rule, {
        "book": book, "long": long, "short": short, "gross": gross,
        "net": None if net_exposure_cap is None else float(net_exposure_cap),
        "source": source,
    }


def _exposure_journal(limits) -> dict:
    return {
        "rule": "paper", **{k: limits[k] for k in ("book", "long", "short", "gross", "net", "source")},
        "bars_checked": 0, "bars_capped": 0, "orders_reduced": 0, "orders_cancelled": 0,
        "orders_not_cut": 0, "min_factor": 1.0,
        "max_requested": {"long": 0.0, "short": 0.0, "gross": 0.0, "net_abs": 0.0},
        "max_sent": {"long": 0.0, "short": 0.0, "gross": 0.0},
        "max_held_before": {"long": 0.0, "short": 0.0, "gross": 0.0},
        "first_capped": None, "last_capped": None, "examples": [],
    }


def _shrink_order(broker, order, size) -> bool:
    """Set a submitted, unfilled order to ``size`` (same sign, smaller); 0 cancels it.

    The engines check a bar's orders at the next bar, from ``created.size`` and
    ``executed.remsize`` (Tradewind rescales them the same way for a split), and
    neither cancels an order that has not been accepted yet: an order cut to
    nothing is taken out of the broker's queue and notified ``Canceled``.
    Returns ``True`` when it was cancelled.
    """
    if size == 0:
        for queue in ("submitted", "pending"):
            q = getattr(broker, queue, None)
            if q is not None and order in q:
                q.remove(order)
        order.cancel()
        broker.notify(order)
        return True
    order.size = size
    for part in (order.created, order.executed):
        if hasattr(part, "remsize"):
            part.remsize = size
    order.created.size = size
    return False


def _with_dataset_pins(fn):
    """``run_strategy(..., dataset_revisions={...})``: pin the datasets for the run.

    A wrapper rather than a ``try`` around the 800 lines of the function; its
    frame is a ``pwb`` frame, which the automatic checks skip when they look
    for the caller's source.
    """
    import functools
    import inspect

    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        try:
            with _revisions.pinned(bound.arguments.get("dataset_revisions")):
                return fn(*args, **kwargs)
        except BaseException:
            _revisions.clear_log()  # a run that failed must not leave its reads to the next
            raise

    return wrapper


@_with_dataset_pins
def run_strategy(
    indicator_cls,
    indicator_kwargs,
    strategy_cls,
    strategy_kwargs,
    symbols,
    start_date,
    cash,
    cerebro_kwargs=None,
    broker_kwargs=None,
    enable_impact=False,
    deleverage=True,
    margin_tolerance=MARGIN_TOLERANCE,
    era_gap_years=None,
    refuse_before_listing=None,
    max_leverage=MAX_LEVERAGE,
    scaling="bar",
    debit_tolerance=DEBIT_TOLERANCE,
    pit_exit=None,
    short_borrow_bps=None,
    engine=None,
    futures=None,
    futures_options=None,
    nominal=False,
    leading_fill=None,
    decision_time=None,
    decision_max_staleness=None,
    load_period_years=None,
    margin=None,
    margin_schedules=None,
    margin_benchmark=None,
    dataset_revisions=None,
    extend=True,
    cash_rate=CASH_RATE_DEFAULT,
    cash_rate_short_rebate=None,
    cash_rate_debit_spread_bps=None,
    cash_rate_from=None,
    ruin_stop=None,
    book=None,
    gross_exposure_cap=None,
    net_exposure_cap=None,
    exposure_rule=None,
    whole_units=None,
    fx_carry=None,
    crypto_commission_bps=None,
):
    """Run a tactical asset allocation strategy with Backtrader (or Tradewind).

    **Exposure rule** (0.2.15; the convention of the catalogue decided on
    13 Dec 2026). A run is held to the leverage of the paper it reproduces.
    ``book`` declares the kind of book -- "long_only", "long_short" (dollar
    neutral), "market_timing", "overlay" -- or ``None`` (undeclared), and
    ``BOOK_LIMITS`` gives what each may hold when the paper gives no figure,
    as a share of the NAV: long only 1.0 gross; long-short 1.0 a leg, 2.0
    gross; market timing 1.0 gross; undeclared 1.0 a leg, 2.0 gross. An
    overlay has no default: ``gross_exposure_cap`` (its notional) is required.
    ``gross_exposure_cap`` replaces the table's gross with the paper's figure
    (each leg may then hold all of it); ``net_exposure_cap`` bounds
    |long - short| when the paper does. At the end of each bar the orders that
    would take the book above a limit -- once filled, at the bar's close --
    are cut pro rata to their increase; orders that reduce a position are
    never touched, and the drift of the prices between two rebalancings is
    not sold (see ``_with_exposure_cap``). The limit binds whatever the
    strategy sized its orders on, the buying power of a Reg T account
    included. ``run_report["exposure_rule"]`` is the journal (``rule``,
    ``book``, the limits and their ``source``, ``bars_checked``,
    ``bars_capped``, ``orders_reduced``, ``orders_cancelled``,
    ``orders_not_cut`` (orders the rule could not resize), ``min_factor``,
    ``max_requested``, ``max_sent``, ``max_held_before``,
    ``first_capped``, ``last_capped``, ``examples``), printed on one
    ``Exposure rule:`` line when a bar was capped. ``exposure_rule``
    (default ``EXPOSURE_RULE``, "paper"; ``PWB_EXPOSURE_RULE`` in the
    environment): "legacy" checks nothing -- the run of 0.2.14 bit for bit,
    to replay an archived measure -- and the journal is ``{"rule":
    "legacy"}``. A book that never goes above its limits is the same run
    under both, bit for bit. ``run_report["exposure_cap"]`` is unchanged: the
    smallest scale of the funding re-runs below, a number, as since 0.1.31.
    Not applied on the futures path (``futures=``), whose contracts post their
    own margins; there the journal says ``"not_applied": "futures"``.

    **Margin.** ``margin`` (default ``MARGIN``, "auto"; ``PWB_MARGIN`` in the
    environment) is the account: "reg_t" a Reg T margin account, "cash" a cash
    account (Tradewind's ``set_margin("cash")``: a purchase beyond the cash is
    refused alone, whole, the same open's sales counted first; the releases up
    to 0.2.6 also refused every purchase behind it). "auto" is "reg_t" when every
    column of the panel comes from the US stocks or ETF datasets, "cash"
    otherwise (crypto, forex, commodities, indices, a mixed panel), and always
    "cash" on backtrader. Under "reg_t" (Tradewind's ``set_margin``) an order
    the cash cannot fund -- a buy queued ahead of the sale that funds it at the
    same open, a fill whose price opened above the close it was sized on, a
    book above 100 % long -- is financed by a margin loan while the account
    stays within Reg T (equity / 50 % of buying power, a short needing 150 %),
    and refused beyond it (cause ``reg_t_limit``); a book under 25 % of its long
    value plus 30 % of its short value is cut. A debit pays interest each
    calendar day at the reference rate of the day (``margin_benchmark``,
    default ``margin_benchmarks()``: the effective federal funds rate for USD)
    plus the spread of ``margin_schedules`` (default
    ``tradewind.margin.IBKR_PRO``: IBKR Pro, +1.5 % to 100 000 USD, +1 % to
    1 000 000, +0.75 % to 50 000 000, +0.5 % above), ACT/360, floor 0.75 %.
    A debit is then a loan, not an underfunded run: only the Reg T refusals
    count against ``margin_tolerance``. A run the cash account never refuses
    and never leaves in debit is the same run under "reg_t", bit for bit.
    ``run_report["margin"]``: ``account``, ``max_debit``, ``interest``,
    ``days_in_margin``, ``financed_orders``, ``refusals``
    (``{"reg_t_limit": n}``), ``margin_calls``; printed on one ``Margin:``
    line when the run borrowed or was refused.

    ``nominal`` -- give every feed a ``nominal`` line: ``data.nominal[0]`` is the
    price the stock traded at on the bar (``nominal_close`` of
    ``get_pricing(..., nominal=True)``), where ``data.close`` is the close
    back-adjusted for later splits and dividends. A filter or a sort on a price
    *level* (``>= 5`` dollars, penny stocks, the share price) must read it: on
    the adjusted close, AAPL on 2020-08-28 is 121, for a share that traded at
    499. NaN for a name outside ``Stocks-Daily-Price`` (ETFs, indices...). Orders,
    fills and the NAV still use the adjusted prices: the option changes nothing
    a strategy does not read. On Tradewind it needs a release with feed lines
    (``pwb.backtesting.feeds.FEED_EXTRA_LINES``). ``False`` (default): the run
    of the releases before it.

    ``data.volume`` (since 0.2.4) -- the volume of the bar as the price
    dataset gives it: shares for ``Stocks-Daily-Price`` (back-adjusted for
    later splits, like the close), NaN for a symbol whose dataset has none,
    0 for a forex pair (``Forex-Daily-Price`` stores 0), zero on a forward-filled bar and on a bar
    outside a point-in-time universe. Up to 0.2.3 the panel was loaded
    without it and every feed read NaN. It is only read by the strategy: the
    fills (next bar open, no volume cap on either engine's default broker)
    and the costs (half-spread of the symbol and year) do not use it.

    ``extend`` -- ``True`` (default, every release before 0.2.11): the panel is
    read with ``get_pricing(..., extend=True)``, so an instrument the catalogue
    extends with a proxy series (an ETF before its listing, read on the index
    or fund it tracks) has bars before its first real trade. ``False``: observed
    prices only, as ``get_pricing(..., extend=False)`` -- the feed starts at the
    listing, and the bars before it are the leading gap (``leading_fill``).
    Passed to every price read of the harness: the panel, the Roll fallback of
    the cost schedule and, on the futures path, the other symbols. It replaces
    the strategies that patched ``pwb.datasets.get_pricing`` to get it.

    ``load_period_years`` -- read the price panel that many calendar years at
    a time (``get_pricing(..., period_years=N)``) instead of the whole window
    in one read. The read of a wide universe peaks at several copies of the
    whole history (the long rows, the shard memo, the sort, the pivot); read
    by period, it holds the panel being built plus one period of rows.
    Measured on an empty run of 1 422 stocks over 1990-2026 (a 0.6 GB panel,
    8 Dec 2026): 6.1 GB peak RSS read at once, 3.4 to 4.3 GB by year -- the
    rest is the harness's own copies of the panel (fills, feeds), which this
    option does not touch. The panel -- and so
    every bar, fill and NAV -- is the same, cell for cell; only the stocks and
    ETFs whose rows are independent of one another are cut (see
    ``pwb.datasets._pricing_by_period``). The feeds still hold the whole
    history, as both engines need it from the first bar. ``None`` (default):
    ``PWB_LOAD_PERIOD_YEARS`` in the environment, else one read, as before;
    ``0`` is one read too.

    ``futures`` -- futures roots (``["GC", "BZ"]``) the strategy trades as real
    contracts of ``Futures-Daily-Price``, on Tradewind only. Each root is one feed
    named after it, the ratio-adjusted series of the contract held (signals);
    orders on that feed become whole contracts held by a
    ``tradewind.futures.Roller`` (rolled on volume through the root's liquid
    cycle, each roll two orders paying the front-month half-spread of the year).
    A root named ``{"root": "CL", "ranks": (1, 2)}`` is held in each rank at
    once (feeds ``"CL"`` and ``"CL_2"``): calendar spreads, gradual rolls.
    ``futures_options`` tunes it (``roll``, ``days_before``, ``cycle``,
    ``ranks``, ``adjust``, ``at_expiry``, ``margins``, ``margin_rate``,
    ``maintenance_ratio``, ``end``). Each contract posts an initial margin of 10 %
    of its notional by default (since 0.2.11; ``margins=0`` for none). That path skips
    the funding re-runs and the point-in-time guards below; see
    ``pwb.backtesting.futures_run``.

    ``engine`` -- ``"backtrader"`` or ``"tradewind"``: the engine this run must be
    on. The package binds to one engine when it is imported
    (``pwb.engine``: ``PWB_ENGINE``, ``engine.use()``, or
    ``python -m pwb.engine --engine NAME script.py``), so a run cannot
    switch; naming the other one raises ``RuntimeError`` instead of returning a
    NAV from the wrong engine. ``None`` (default) runs on the engine in force.

    ``era_gap_years`` -- a symbol whose price series has a hole of at least
    that many full calendar years keeps only what follows its **last** such
    hole. Default ``ERA_GAP_YEARS`` (3); ``0`` keeps every bar on disk. A
    ticker is the only identity the price panel has and tickers get reused:
    ``BTC`` is a 2003-2013 micro cap, a 2021 listing and the Grayscale ETF
    since July 2024, and the forward-fill below stitches them
    into one series with a +1 000 % day and a −90 % day at the seams. The
    instrument the strategy names is the one trading today, so the earlier
    eras are dropped (they become the leading gap: empty, or under
    ``leading_fill="bfill"`` a flat line, which the cost schedule charges at
    the floor and ``FillAudit`` reports). It is
    the default since 0.1.36: measured on/off on the 80 published strategies
    most exposed to ticker reuse, 10 received a cut, 7 of them moved by less
    than the sampling noise of a Sharpe, 2 gained and the 1 that lost had
    earned its Sharpe on another instrument's bars. ``PWB_ERA_GAP_YEARS`` in
    the environment overrides it for a whole campaign without touching the
    strategies (``PWB_ERA_GAP_YEARS=0`` switches it off).

    ``refuse_before_listing`` -- the broker rejects any order on a symbol dated
    before that symbol's first real bar (default ``REFUSE_BEFORE_LISTING``,
    ``PWB_REFUSE_BEFORE_LISTING=0`` in the environment switches it off). The
    panel is back-filled so every feed starts on the same day, which paints a
    flat line in front of a symbol listed after ``start_date``; a strategy
    that buys it holds a position earning nothing, pays the floor spread at
    each rebalance and reports a 1/N book as fully invested when part of it
    did not exist. See ``_refuse_before_listing``; the refusals are on the
    returned strategy as ``listing_audit``. Under ``leading_fill="nan"`` the
    guard is always on: there is no price to fill at.

    ``leading_fill`` -- what a feed carries before its symbol's first real
    bar (default ``LEADING_FILL``, ``PWB_LEADING_FILL`` in the environment).
    Every feed shares the calendar, so those bars exist.

    * ``"nan"`` (since 0.2.3) -- open, high, low, close and volume are NaN.
      Holes *after* the first bar are still forward-filled (a flat bar at the
      last close), which only ever copies the past.
    * ``"bfill"`` (every release up to 0.2.2) -- the first real bar is copied
      backwards. That is a price from the future: a strategy reading a level
      (a yield, a rate, a spread, a price relative) before the series exists
      reads its first value, which it could not have known. Kept for the
      transition, to reproduce a past measure.

    ``is_listed(data)`` on the strategy answers whether the bar is at or after
    the first real bar, in both modes; ``is_tradable`` answers ``False`` on a
    bar without a price. A non-zero ``order_target_percent`` or
    ``order_target_value`` on such a bar is dropped (``None``) and counted in
    ``listing_audit`` rather than sized on NaN.

    A strategy written around the back-fill can raise on the empty bars (it
    sizes on the price itself, ``int(value / close[0])``). Under ``"nan"`` an
    exception from the run is therefore printed and the run is started again,
    once, from scratch, on the back-filled panel: ``run_report["leading_fill"]``
    stays ``"nan"`` (what was asked), ``run_report["leading_fill_used"]`` is
    ``"bfill"`` and ``run_report["leading_fill_error"]`` holds the exception.
    If the back-filled run raises too, that exception propagates. Fix such a
    strategy with ``is_listed(d)`` rather than relying on the fallback.

    Indicators on a late feed start on its first real bar. A window indicator
    (``SMA``, a rolling max) is valid once it has seen ``period`` real bars. A
    recursive one (``EMA``, ``MACD``, ``RSI``, ``ATR``) is too on tradewind >=
    0.0.5 and pwb-backtrader >= 1.9.78.126, whose exponential smoothing waits
    for the series' first value: NaN before it, then the indicator of the
    series that starts on that bar. On earlier engines (and the original
    ``backtrader`` 1.9.78.123) it is seeded on the leading NaN and stays NaN
    for the whole run: build it on a feed that starts with the panel, or
    compute it in ``next`` from the bars where ``is_listed``.

    **Point-in-time universes** (``"sp500"``, ``"liquid1000"``). ``pit_exit``
    (default ``PIT_EXIT``, ``PWB_PIT_EXIT`` in the environment) says what
    happens to a name that leaves the universe:

    * ``"hold"`` (the default) -- what the papers do: a book formed among the
      members is held to the next rebalance and earns the names' **real**
      returns, whether they stay in the universe or not. An order that opens,
      adds to or flips a position in a non-member is refused, a sale passes;
      whatever the strategy still holds in a non-member on its next
      rebalancing bar (any bar on which it calls an order method on a name
      the universe brought in -- not on a hedge it listed itself) is closed
      by the harness, its order checked before the strategy's own. The feed is the same flat line as with ``"liquidate"``
      -- screens that skip flat lines keep working --; a non-member still held
      is marked to its real close through the cash, landed before the
      strategy's ``next`` so the NAV of the bar carries that bar's real close
      (before 0.1.54 it lagged one bar), and a sale filled outside is settled
      at the real price. The feed and ``position.size * data.close`` still
      read the flat line; ``broker.getvalue()`` is the marked value. The funding audit reads the cash
      without those marks. ``is_tradable`` and ``is_member`` answer ``False``
      for a non-member. The panel is loaded uncut
      (``get_pricing(pit_cut=False)``) and blanked here, so the era cut reads
      the real holes: a name out of the universe for three years keeps its
      earlier membership (on the cut panel that hole looked like a reused
      ticker, and everything before it was dropped).
    * ``"liquidate"`` (0.1.43) -- the panel is cut to the membership, the bars
      outside are flat at the last member close, a position is closed on the
      first of them at that price, and any other order on the name is refused
      (``Rejected``) until it is a member again.
    * ``"freeze"`` (0.1.42 and before) -- cut panel, forward fill, nothing
      sold or refused: a non-member is a flat line that can be bought and held,
      and the move it made while away lands in one bar at its return. Kept to
      reproduce a past measure.

    A hole in the prices of a *member* is forward-filled in every mode. The
    refusals and closes are on the returned strategy as ``membership_audit``.

    **Funding.** A bar's orders are checked sales first whenever the order the
    strategy sent them in would see one refused (``_check_sells_first``), and
    only the refusals of that check count below. Orders refused at the fill
    because the price gapped overnight (``margin_fill``) are not underfunding,
    but they are the purchases of the days the asset rallies: above
    ``margin_tolerance`` the run is made once more with every target scaled by
    the sizing close over the highest such open (``gap_cushion``, at least
    ``DELEVERAGE_STEP``), and returned whatever that run's gaps. The run is first made as published. If it outgrew the account
    -- more than ``margin_tolerance`` of its orders refused for margin, a debit
    beyond ``debit_tolerance`` of the NAV, or the NAV through zero -- and
    ``deleverage`` is on, it is run again with each target of
    ``order_target_percent``/``order_target_value`` scaled on the bars that
    asked for more long exposure than ``max_leverage`` (default 0.99: a 100 %
    book plus its commission is refused by backtrader, at 99 % it trades).
    Short legs do not count, their proceeds fund them. With
    ``scaling="uniform"`` the whole run is divided by its peak instead, which
    keeps the shape of a book whose time-varying leverage *is* the strategy
    (returns, volatility and drawdowns shrink by that factor, the Sharpe ratio
    does not). Orders by size, ``buy``/``sell`` and ``close`` are never scaled,
    so a book without a target is not re-run at all. If the scaled run is still
    underfunded, the targets are stepped down by ``DELEVERAGE_STEP`` up to
    ``DELEVERAGE_MAX_STEPS`` times; if nothing works the run as published is
    returned. A bar schedule that one step did not fund, and whose run held
    more than ``max_leverage`` on over ``margin_tolerance`` of its bars with
    positions an earlier bar had sized, is replaced by one scale for the whole
    run (0.99 over the peak, ``run_report["scaling_used"] == "uniform"``): a
    book that keeps positions across bars without re-targeting them -- daily
    cohorts held two days -- carries each one at the scale of the bar that
    sent it, which no schedule of the next bars can correct. At one scale, a
    step goes straight to 0.99 over the peak that run measured when it is
    lower than the step. ``max_leverage`` cannot exceed 1: backtrader refuses at execution
    any buy the cash does not cover, ``checksubmit`` or not, so leverage above
    the account is not something the harness can fund.

    The returned strategy carries ``exposure_cap`` (the smallest scale sent
    with any target, 1.0 when none was scaled), ``requested_long`` and
    ``requested_gross`` (the peaks of what the book asked for, as published),
    ``funding_audit`` and ``run_report`` (all of it, plus the number of runs
    and of scaled bars); the same summary is printed on one ``Exposure:`` line.
    A run that stays underfunded is returned with ``run_report["underfunded"]``
    set, so the caller can refuse it rather than record a number.

    **Short borrow.** ``short_borrow_bps`` (default ``SHORT_BORROW_BPS``, 0.0;
    ``PWB_SHORT_BORROW_BPS`` in the environment) is the annual cost of
    borrowing the shares the book is short, in basis points of their value.
    Each bar, the shorts held at the previous close pay
    ``|value| x short_borrow_bps / 1e4 x calendar days / 365`` out of the cash
    (ACT/365: a Monday pays for the weekend, and a forex or foreign calendar
    pays the same rate per year as a US one). The charge is booked with
    ``add_cash`` at the end of the bar and reaches the NAV one bar later; the last bar's charge is booked but never
    reaches the NAV (``run_report["borrow"]["pending_at_end"]``). A non-member
    held short under "hold" pays on its real close. backtrader's own
    ``interest`` (``setcommission(interest=...)``) is not applied: the
    measured per-symbol schemes replace a strategy's scheme. The total is
    ``strategy.borrow_cost`` and ``run_report["borrow"]`` (``total``,
    ``short_borrow_bps``, ``start_nav_share``, ``bars``, ``short_names``),
    printed on one ``Short borrow:`` line whenever the book was short; the
    ``costs`` check warns when it was short and charged nothing. At 0 the run
    is the one of the releases before the parameter, bit for bit. A
    long-short template: ``docs/backtesting.md``, "Long-short by quantiles"
    (``python -m pwb.docs backtesting``).

    **Several orders on one name in one bar.** backtrader sizes
    ``order_target_*`` on the position as it stands, blind to the orders not
    yet filled, so a second order on a name that already has one open on the
    same bar -- ``close()`` then ``order_target_size(d, 0)``, two cohorts that
    each retarget the name -- is computed as if the first did not exist, and
    both are executed: the position doubles or flips. The harness does not
    change that (since 0.1.54 it reports it): ``strategy.same_bar_orders`` and
    ``run_report["same_bar_orders"]`` count those orders (``orders``, of which
    ``targets`` by ``order_target_*``, ``symbols``, ``bars``, ``first``,
    ``examples``), a ``Warning: same-bar orders`` line is printed, and the
    ``execution`` check warns when a target was among them. Bracket and OCO
    legs and the harness's own closes are not counted. The fix is in the
    strategy: one order, or one target, per name and bar.

    ``decision_time`` -- ``"HH:MM"`` (New York) to cut every daily bar at that
    time from ``Stocks-1Min-Price`` and fill the market orders sent on it at
    the cut, for a rule set by a close that the next open would lose (see
    ``pwb.backtesting.decision_time``). The bar's high, low and close are those
    of the regular-session minutes before the time, its open the day's; an
    order sent in ``next()`` fills at that close (cheat-on-close on a bar that
    holds nothing later than the time), and the NAV is marked there. US stocks
    and ETFs only, from January 2010; the bars before the first cut are
    dropped. A cut whose last trade is older than ``decision_max_staleness``
    minutes (default 30), a day without minute bars, or a day whose adjustment
    factor is rejected has no cut: the feed repeats the previous cut and every
    order sent on that bar is refused, never filled at a stale price. Early
    closes (no trade at or after 13:00) move the cut as far before 13:00 as it
    is before 16:00. ``run_report["decision_time"]`` counts all of it. Daily
    data the strategy loads itself (``load_dataset``, ``get_pricing``) is not
    cut: during the run it is handed to the strategy one session earlier
    (``pwb.datasets.session_lag``; ``run_report["decision_time"]
    ["strategy_reads"]`` counts the reads), the ``execution`` check warns when
    the strategy's code loads data and fails when the script read daily data
    before the run, where the lag does not reach (run the script inside
    ``pwb.datasets.lagged_daily_data()``). ``None`` (default): the daily bar
    and the next open, as before.

    **Interest on the cash** (0.2.13; on by default since 0.2.15). ``cash_rate`` (``"default"``,
    the default: ``PWB_CASH_RATE`` in the environment, else ``"tbill"``) -- off (``None``,
    ``0``, ``"none"``, ``False``, or ``PWB_CASH_RATE=none`` with the default): the cash earns
    nothing and pays nothing, the run of 0.2.14 bit for bit, to replay an archive. At the
    default only, a strategy that credits interest itself with ``add_cash`` (about 90 published
    ones do) is left without the harness's rate (detected in the bytecode of its classes;
    ``run_report["cash_rate"]`` says so), so the rate is not counted twice; a strategy whose
    calls all say ``kind="cost"`` is paid. Passing
    ``cash_rate="tbill"`` pays it anyway, which counts it twice. On the futures path the
    rate is paid since 0.2.25 on the account's cash, margins included: a contract costs no money
    (``pwb.backtesting.CashInterest``, for a strategy that builds its own engine).
    ``run_report["cash_rate"]`` journals what was asked (``given``, ``source``), what ran
    (``resolved``) and why not (``reason_off``). ``"tbill"``: the
    3-month Treasury bill of ``sharpe_excess`` (``load_short_rate``: the
    3-month constant-maturity yield from 1981-09, the FRED-MD bill rate before),
    a constant annual rate in decimal (``0.04``), or a dated series in decimal.
    Each bar, before the strategy's ``next``, the interval since the previous
    close is paid at the rate of the bar's own date, ``daily_short_rate``'s
    accrual (annual / 252 on a weekday bar, nothing on a Saturday or Sunday
    bar) -- so a book wholly in cash returns exactly the bill on each bar, and
    its ``sharpe_excess`` is zero. On the cash held at that close, ``C`` (the
    broker's, short proceeds included, the point-in-time "hold" marks out,
    ``add_cash`` still pending in), and the value of the shorts ``S``: the
    free cash ``C - S`` earns the rate when positive and pays the rate plus
    ``cash_rate_debit_spread_bps`` (default 0; ``PWB_CASH_RATE_DEBIT_SPREAD_BPS``)
    when negative; the short proceeds ``S`` earn ``cash_rate_short_rebate``
    times the rate (default 1.0, the papers' long-minus-short convention: the
    borrow fee is ``short_borrow_bps``, charged apart; 0.0 for an account that
    pays nothing on them; ``PWB_CASH_RATE_SHORT_REBATE``). At the defaults that
    is the rate on ``C`` itself. Under a Reg T margin account the broker's
    margin interest already charges a negative ``C`` (``run_report["margin"]``),
    so only the debit the short proceeds funded is charged here. The interest
    is booked with ``add_cash`` and lands at once: the NAV of the bar carries it.
    It is neither a cost nor a flow of the strategy (``cash_flows``), so the
    same-book gross keeps it. ``run_report["cash_interest"]`` is ``None`` when
    off, else ``rate`` (``"tbill"``, ``"constant"`` or ``"series"``),
    ``short_rebate``, ``debit_spread_bps``, ``account``, ``total``,
    ``credit_cash``, ``credit_short``, ``debit``, ``start_nav_share``,
    ``bars``, ``first``, ``last``, ``mean_annual_rate`` and ``by_year``;
    printed on one ``Cash interest:`` line. ``cash_rate_from`` (0.2.25): ``"start"``
    (the default) pays from the first bar; ``"first_move"`` pays from the first
    close at which the account's value has left its starting cash, that is once
    the strategy has traded or booked something. The NAV then stays flat before,
    and years without data are not measured as years in cash. The futures path
    always pays from the first move. The accrual is per session bar, as ``sharpe_excess`` charges
    the bill: a year of US sessions (about 252) earns the annual rate, a
    calendar with every weekday (about 261) about 3.6 % more, a sparse one less
    -- the excess return over the bill stays zero either way.
    **Interest on currency positions.** ``fx_carry`` (default ``FX_CARRY``, off;
    ``PWB_FX_CARRY=1`` in the environment): a spot pair of ``Forex-Daily-Price`` earns its
    price change only, when a holder of the currency also earns its short rate and pays the
    dollar's. With ``fx_carry=True`` each bar, before the strategy's ``next``, pays every
    currency position held at the previous close the foreign short rate known at that close
    (``pwb.datasets.carry``), over the calendar days since (ACT/365), at the spot of the bar;
    a short position owes it. The dollar side is not counted twice: with ``cash_rate`` on,
    the cash spent on a long position (or raised by a short one) already stops earning (or
    earns) the bill, so only the foreign side is added; with it off, the dollar short rate is
    charged here, and the position gets the ``carry`` of ``fx_carry_return``. It lands at once
    and is neither a cost nor a flow of the strategy. A pair without a rate on a bar is paid
    nothing. ``run_report["fx_carry"]`` is ``None`` when off, else ``total``, ``foreign``,
    ``dollar``, ``dollar_side`` ("cash_rate" or "fx_carry"), ``by_symbol``, ``sources``,
    ``uncovered``, ``unpaid_bars``, ``first``, ``last``, ``start_nav_share``, ``setting``;
    printed on one ``FX carry:`` line. A strategy that already credits its currencies with
    ``add_cash`` must not turn it on: a warning says so, and the environment variable leaves
    such a strategy alone. Refused with ``futures=``, whose prices hold the differential.
    **Commission on crypto.** ``crypto_commission_bps`` (default ``CRYPTO_COMMISSION_BPS``,
    18; ``PWB_CRYPTO_COMMISSION_BPS`` in the environment): what the platform bills on every
    fill of a name of ``Cryptocurrencies-Daily-Price``, each side, in basis points of the
    traded value, added to the measured half-spread. ``0`` charges the half-spread alone, the
    run of 0.2.26 bit for bit. Not added to a commission the caller sets
    (``broker_kwargs={"commission": x}``, charged as is); a commission the strategy sets
    with ``broker.setcommission`` is compared with half-spread + platform commission and the
    higher of the two is paid, never their sum. ``run_report["crypto_commission"]`` holds
    ``bps``, ``source`` ("argument", "environment" or "default") and ``symbols``, the number
    of names it was added to.
    **Ruin** (0.2.13). ``ruin_stop`` (default ``RUIN_STOP``, on;
    ``PWB_RUIN_STOP=0`` in the environment switches it off) closes the account
    on the first bar whose NAV -- the point the strategy logs, the broker's
    value at that bar's close -- is zero or less. Up to 0.2.12 both engines
    kept trading such an account, and every later return was a ratio of two
    numbers near or below zero (catalogue NAVs at -89 711 % or +187 757 % in a
    day, 44 published series through zero on 13 Dec 2026). From that bar on:
    every open order is cancelled (those sent on the ruin bar included), each
    position counts at the ruin bar's close as the NAV already does (one
    without a price there counts zero), no order is accepted (``buy``/``sell``
    return ``None``), the strategy's ``next`` and notifications are no longer
    called, and ``log_data`` carries the ruin bar's NAV on every later bar: the
    series keeps one point per bar and stops moving. That frozen NAV is the
    real value of the account, zero or below; below zero (the book lost more
    than its capital) ``negative`` says so. ``run_report["ruin"]`` is ``None``
    for a run that stayed above zero, else ``{date, nav, nav_before,
    frozen_nav, negative, reason, stopped, positions, unpriced_positions,
    cancelled_orders, refused_orders, bars_frozen}``, printed on one ``Ruin:``
    line, and the ``solvency`` check fails. A run that never reaches zero is
    the run of 0.2.12, bit for bit. With ``ruin_stop=False`` the ruin is
    recorded (``stopped: False``), the check still fails, and the run goes on
    as before. The broker itself is no longer read after the ruin bar: the
    positions stay in it, unmarked, and ``get_latest_positions`` answers zero;
    every order submitted to it is rejected, its own included (Tradewind's
    Reg T margin calls are switched off). The de-leveraging attempts below run
    without the stop, so their search is the one of 0.2.12; the run returned,
    if ruined, is made once more with the stop. The futures path
    (``futures=``) does not stop.

    **Dataset revisions.** A Hub dataset is republished from time to time, and
    a card archived last month no longer replays to the cent when a table it
    reads was revised. ``run_report["input_revisions"]`` is the journal:
    ``{dataset: commit sha}`` of every Hub dataset read since the process
    started or the previous run ended -- prices, fundamentals, cost tables, the
    universe -- and it is printed as ``Input revisions: {...}``. A card stores
    it with its NAV. ``dataset_revisions={"Stocks-Quarterly-IncomeStatement":
    "6feec987"}`` (a commit hash, or a prefix of seven digits or more) replays
    the run on that commit, and so does the environment variable
    ``PWB_DATASET_REVISIONS="Name=sha,Name=sha"``, which also covers the
    ``load_dataset`` / ``get_pricing`` calls a strategy makes itself, without
    editing it; the argument wins over the variable for the same dataset. A
    dataset that is not listed is read at its latest commit. A revision found
    neither in the Hub cache nor on the Hub, or a prefix that names two
    commits, raises ``DatasetRevisionError``; nothing falls back to the latest
    commit. ``run_report["dataset_pins"]`` lists the pins and those no load
    used (``unused``: a mistyped name) -- a warning is printed for them.
    """
    _check_engine(engine)
    exposure_rule, exposure_limits = _exposure_limits(
        exposure_rule, book, gross_exposure_cap, net_exposure_cap
    )
    # ``cash_rate`` left at its default: the rate of the environment or of ``CASH_RATE``, and
    # the harness steps aside where it would be wrong (a strategy that credits the rate
    # itself). Passed explicitly, the value is obeyed.
    cash_rate_defaulted = isinstance(cash_rate, str) and cash_rate.strip().lower() == CASH_RATE_DEFAULT
    cash_rate_asked = not cash_rate_defaulted
    cash_rate, cash_rate_short_rebate, cash_rate_debit_spread_bps = _cash_rate_setting(
        cash_rate, cash_rate_short_rebate, cash_rate_debit_spread_bps
    )
    cash_rate_setting = {
        "given": "default" if cash_rate_defaulted else "explicit",
        "source": (
            "environment" if cash_rate_defaulted and os.getenv("PWB_CASH_RATE", "")
            else "default" if cash_rate_defaulted else "argument"
        ),
        "resolved": (
            None if cash_rate is None
            else "series" if isinstance(cash_rate, pd.Series)
            else cash_rate
        ),
        "reason_off": (
            None if cash_rate is not None
            else "cash_rate passed as off" if cash_rate_asked
            else "PWB_CASH_RATE says off" if os.getenv("PWB_CASH_RATE", "")
            else "the default is off"
        ),
    }
    if cash_rate is not None and cash_rate_defaulted and _credits_cash_itself(strategy_cls):
        cash_rate = None
        cash_rate_setting["resolved"] = None
        cash_rate_setting["reason_off"] = "the strategy credits cash itself with add_cash"
        print(
            "Cash rate: not paid by the harness, the strategy credits cash itself "
            "with add_cash (pass cash_rate=\"tbill\" to pay it anyway)"
        )
    fx_carry, fx_carry_setting = _fx_carry_setting(fx_carry, strategy_cls, futures)
    if decision_time is not None:
        decision_time = _decision_time.parse_decision_time(decision_time)
        decision_max_staleness = _decision_time.parse_max_staleness(
            _decision_time.MAX_STALENESS if decision_max_staleness is None else decision_max_staleness
        )
        if futures:
            raise ValueError("decision_time applies to stocks and ETFs, not to futures")
    if cash_rate_from not in (None, "start", "first_move"):
        raise ValueError(f"cash_rate_from={cash_rate_from!r}: 'start' or 'first_move'")
    cash_rate_setting["from"] = "first_move" if futures else (cash_rate_from or "start")
    crypto_commission = _crypto_commission_setting(crypto_commission_bps)
    if futures:
        from .futures_run import run_futures_strategy

        strategy = run_futures_strategy(
            indicator_cls, indicator_kwargs, strategy_cls, strategy_kwargs, symbols, start_date,
            cash, futures, futures_options=futures_options, cerebro_kwargs=cerebro_kwargs,
            enable_impact=enable_impact, **({} if extend else {"extend": False}),
            **({} if cash_rate is None else {"cash_rate": cash_rate}),
            crypto_fee=crypto_commission["bps"] / 1e4,
        )
        # the contracts post their own margins; the exposure rule is not applied here
        journal = {"rule": exposure_rule}
        if exposure_limits is not None:
            journal.update(
                {k: exposure_limits[k] for k in ("book", "long", "short", "gross", "net", "source")},
                not_applied="futures",
            )
        strategy.exposure_rule = journal
        report = getattr(strategy, "run_report", None)
        if isinstance(report, dict):
            report["exposure_rule"] = journal
            report["cash_rate"] = cash_rate_setting
            report["crypto_commission"] = {
                **crypto_commission, "symbols": getattr(strategy, "crypto_fee_symbols", 0)
            }
        return strategy
    if not 0 < max_leverage <= 1:
        raise ValueError(
            f"max_leverage={max_leverage}: it must be in (0, 1]. backtrader refuses "
            "at execution any buy the cash does not cover, so a book levered "
            "above its account cannot be funded; use scaling='uniform' to keep "
            "the shape of a levered book at a fundable level."
        )
    if scaling not in SCALINGS:
        raise ValueError(f"scaling={scaling!r}: one of {SCALINGS}")
    if pit_exit is None:
        pit_exit = os.getenv("PWB_PIT_EXIT", PIT_EXIT) or PIT_EXIT
    if pit_exit not in PIT_EXITS:
        raise ValueError(f"pit_exit={pit_exit!r}: one of {PIT_EXITS}")
    if short_borrow_bps is None:
        short_borrow_bps = float(
            os.getenv("PWB_SHORT_BORROW_BPS", SHORT_BORROW_BPS) or SHORT_BORROW_BPS
        )
    short_borrow_bps = float(short_borrow_bps)
    if not np.isfinite(short_borrow_bps) or short_borrow_bps < 0:
        raise ValueError(
            f"short_borrow_bps={short_borrow_bps!r}: an annual cost in basis points, 0 or more"
        )
    # The automatic checks (``checks.py``): the strategy's code is read now,
    # while the frames that hold it -- a file, a notebook cell, the caller of
    # ``exec`` -- are still on the stack. Nothing here may stop the run.
    checking = _checks.enabled()
    check_context = {}
    # The daily data the strategy's code has loaded outside any engine loop
    # (a module-level series, one computed before this call; for every run of
    # the script that made the read, see ``reads_before_the_loop``): it was
    # read without the decision_time lag, which the ``execution`` check
    # reports. ``reads_mark``: where this run's own reads start.
    reads_mark = _session_lag.journal_mark()
    check_seconds = 0.0
    if ruin_stop is None:
        ruin_stop = os.getenv("PWB_RUIN_STOP", "1" if RUIN_STOP else "0").strip().lower() not in (
            "0", "false", "no", "off"
        )
    ruin_stop = bool(ruin_stop)
    if checking:
        started = time.perf_counter()
        try:
            check_context["sources"] = _lookahead.strategy_source(
                strategy_cls, indicator_cls, sys._getframe(1)
            )
        except Exception as exc:  # noqa: BLE001
            check_context["sources_error"] = f"{type(exc).__name__}: {exc}"
        check_seconds += time.perf_counter() - started
    reads_before = _session_lag.reads_before_the_loop(
        {origin for origin, _ in check_context.get("sources") or ()}
    )
    _session_lag.set_run_mark(reads_mark)
    # The default observers (Broker, BuySell, Trades) exist for plotting and
    # cost about a tenth of the engine loop; nothing in the harness or in the
    # published strategies reads them, and the dozen strategies that build
    # their own Cerebro already pass ``stdstats=False``. A caller who plots
    # passes ``cerebro_kwargs={"stdstats": True}``.
    cerebro_kwargs = {"stdstats": False, **(cerebro_kwargs or {})}
    broker_kwargs = broker_kwargs or {}
    # Load the data from https://paperswithbacktest.com/datasets -- once, and
    # reused across attempts, because a re-run must not re-download anything.
    if nominal:
        require_feed_lines()  # before the download, not at the first feed
    pricing_kwargs = {"nominal": True} if nominal else {}
    if load_period_years is None:
        load_period_years = os.getenv("PWB_LOAD_PERIOD_YEARS") or 0
    if int(load_period_years):
        # Passed only when asked for, so a loader replaced in a test keeps the
        # signature it has always had.
        pricing_kwargs["period_years"] = int(load_period_years)
    pivot_df = pwb_ds.get_pricing(
        symbol_list=symbols,
        # "volume" since 0.2.4: before, every feed read ``data.volume`` as
        # NaN, and a strategy computing a size, a turnover or an Amihud ratio
        # from it computed on NaN. It is only read: no fill model of the
        # default engines looks at it. A symbol whose dataset has no volume
        # comes back without the column (``get_pricing`` drops an all-NaN
        # one) and its feed reads NaN; Forex-Daily-Price stores 0.
        fields=["open", "high", "low", "close", "volume"],
        start_date=start_date,
        # Extend the dataset with proxy data, unless the caller asked for
        # observed prices only (``extend=False``).
        extend=bool(extend),
        # "hold" values a position carried through an exit at its real
        # prices, so it needs the rows the membership cut would drop.
        pit_cut=pit_exit != "hold",
        **pricing_kwargs,
    )
    # Which feed each column came from (``get_pricing``), popped so pandas
    # does not carry it through every operation below.
    routes = dict(pivot_df.attrs.pop("pwb_routes", None) or {})
    account = _margin_account(margin, routes)
    if account == "reg_t":
        benchmarks = margin_benchmark if margin_benchmark is not None else margin_benchmarks()
        if not isinstance(benchmarks, dict):
            benchmarks = {"USD": benchmarks}
        benchmark_name = ", ".join(
            f"{ccy}: {getattr(b, 'name', '') or type(b).__name__}" for ccy, b in benchmarks.items()
        )
    decision_info = None
    decision_uncut = {}
    decision_refused = {}
    if decision_time is not None:
        # Before anything reads the panel: sessions, era cuts, listings and
        # fills all see the cut bars, never a price after the decision time.
        pivot_df, decision_info, decision_uncut = _decision_time.apply(
            pivot_df, routes, decision_time, decision_max_staleness
        )
        print(
            f"Decision time: bars cut at {decision_time} from {decision_info['first_bar']}, "
            f"{decision_info['cut_bars']} of {decision_info['daily_bars']} daily bars "
            f"({decision_info['bars_without_cut']} without a cut: {decision_info['stale']} stale, "
            f"{decision_info['no_minute_bar']} without a minute bar, "
            f"{decision_info['factor_rejected']} with a rejected factor; orders there are refused)"
        )
        if decision_info.get("names_without_cut"):
            names = decision_info["names_without_cut"]
            print(
                f"Decision time: {len(names)} name(s) without a single cut left the panel "
                f"(no minute bar): {', '.join(names[:10])}{'...' if len(names) > 10 else ''}"
            )
    # Which years each symbol actually has a bar in, read before the fill
    # below erases the holes. The cost schedule charges the floor in a year
    # without a bar instead of bridging a vintage across it, and ``FillAudit``
    # counts what the strategy holds there. Both exist because a ticker is the
    # only identity the price panel has, and tickers get reused.
    closes = (
        pivot_df.xs("close", axis=1, level=1)
        if isinstance(pivot_df.columns, pd.MultiIndex)
        else pivot_df
    )
    # The sessions: the dates on which at least one symbol of the panel has a
    # real close, read before the era cut and the fills. A weekday on which
    # nothing traded (a US holiday on a US panel) is not a bar; see
    # ``_session_days``.
    sessions = closes.index[closes.notna().any(axis=1).to_numpy()]
    if era_gap_years is None:
        era_gap_years = int(os.getenv("PWB_ERA_GAP_YEARS", ERA_GAP_YEARS))
    if era_gap_years:
        cuts = _era_cuts(closes, era_gap_years)
        for symbol, (cut, dropped_from, eras) in cuts.items():
            pivot_df.loc[pivot_df.index < cut, symbol] = np.nan
            closes.loc[closes.index < cut, symbol] = np.nan
            print(
                f"Era cut: {symbol} keeps bars from {cut.date()}, dropped "
                f"{dropped_from.date()} to the last hole ({eras} earlier instrument"
                f"{'s' if eras > 1 else ''} under the ticker)"
            )
    present = closes.notna()
    # A copy of the close columns (1/6 of the panel), not needed past this
    # point; the run would otherwise hold it to the end.
    del closes
    if checking:
        started = time.perf_counter()
        try:
            check_context["facts"] = _checks.universe_facts(symbols, present, routes)
            _, _, added, explicit = pwb_ds._resolve_universe(
                [symbols] if isinstance(symbols, str) else list(symbols)
            )
            check_context["members"] = frozenset(added) - frozenset(explicit)
        except Exception as exc:  # noqa: BLE001
            check_context["facts_error"] = f"{type(exc).__name__}: {exc}"
        check_context["routes"] = routes
        check_seconds += time.perf_counter() - started
    active_years = {
        symbol: set(present.index[present[symbol]].year) for symbol in present.columns
    }
    # The first real bar of each symbol, read before the fills below; what
    # ``_refuse_before_listing`` guards and ``is_listed`` answers.
    first_bar = {
        symbol: present.index[present[symbol]].min()
        for symbol in present.columns
        if present[symbol].any()
    }
    if whole_units is None:
        whole_units = os.getenv("PWB_WHOLE_UNITS", "1" if WHOLE_UNITS else "0") != "0"
    if refuse_before_listing is None:
        refuse_before_listing = os.getenv(
            "PWB_REFUSE_BEFORE_LISTING", "1" if REFUSE_BEFORE_LISTING else "0"
        ) != "0"
    if leading_fill is None:
        leading_fill = os.getenv("PWB_LEADING_FILL", LEADING_FILL)
    leading_fill = str(leading_fill).strip().lower()
    if leading_fill not in LEADING_FILLS:
        raise ValueError(f"leading_fill must be one of {LEADING_FILLS}, not {leading_fill!r}")
    if leading_fill == "nan":
        refuse_before_listing = True  # nothing to fill an order at
    # Create trading-day index (optional but keeps Cerebro happy)
    trading_days = _session_days(pivot_df.index, sessions)
    membership = _pit_membership(symbols, present, trading_days, cut=pit_exit != "hold")
    pivot_df = _reindex_panel(pivot_df, trading_days)
    real_prices = None
    if pit_exit == "hold" and membership is not None:
        # The feed the strategy reads is the one "liquidate" builds -- flat
        # outside the universe, so a screen that skips flat lines (439 of the
        # published "sp500" strategies) still never sees a non-member move.
        # The real prices of those bars are kept aside to settle the sales.
        real_prices = _real_outside_prices(pivot_df, membership)
        _blank_out_bars(pivot_df, membership)
        # A name whose rows all lie outside its membership has no column on
        # the cut panel; blanked, it would be a feed of NaN.
        empty = [
            s for s in membership.out
            if s in pivot_df.columns.get_level_values(0) and pivot_df[(s, "close")].isna().all()
        ]
        if empty:
            pivot_df = pivot_df.drop(columns=empty, level=0)
            pivot_df.columns = pivot_df.columns.remove_unused_levels()
    # The cells the forward fill is about to make: a hole in a series, a
    # session of another market (a US name on a London-only day), a bar
    # outside a point-in-time universe.
    filled = (
        pivot_df.xs("close", axis=1, level=1).isna()
        if isinstance(pivot_df.columns, pd.MultiIndex)
        else None
    )
    # The volume is not forward-filled: a real bar keeps the volume of its
    # row (NaN when the source has none), a filled bar gets zero below.
    volume_columns = [c for c in pivot_df.columns if isinstance(c, tuple) and c[1] == "volume"]
    raw_volume = pivot_df[volume_columns].to_numpy(dtype=float, copy=True)
    pivot_df.ffill(inplace=True)  # forward-fill holes
    if volume_columns:
        _set_columns(pivot_df, volume_columns, raw_volume, _panel_values(pivot_df))
    del raw_volume
    if filled is not None:
        _flatten_filled_bars(pivot_df, filled)
    if leading_fill == "bfill":
        # 0.2.2 and before: the first real bar copied backwards -- a price
        # from the future for every bar before it. Kept for the transition.
        # Its volume is not copied: nothing traded there.
        leading = (
            pivot_df[[(s, "close") for s, _ in volume_columns]].isna().to_numpy()
            if volume_columns
            else None
        )
        pivot_df.bfill(inplace=True)
        if leading is not None and leading.any():
            block = pivot_df[volume_columns].to_numpy(dtype=float, copy=True)
            block[leading] = 0.0
            _set_columns(pivot_df, volume_columns, block, _panel_values(pivot_df))
    # "nan": the bars before a symbol's first real bar stay empty. The forward
    # fill above cannot reach them, and only ever copies the past.
    all_years = set(trading_days.year)
    inactive = {
        symbol: all_years - years for symbol, years in active_years.items()
        if all_years - years
    }
    if pit_exit in ("liquidate", "hold") and membership is not None:
        _flatten_out_bars(pivot_df, membership)
    # "freeze" is 0.1.42: the bars outside are the forward fill, nothing is
    # sold or refused. Kept to reproduce a past measure, not to publish one.
    acting = membership if pit_exit != "freeze" else None
    cash_interest = None
    if cash_rate is not None:
        # Read once, before the attempts: the rate of each bar's date, one bar's accrual.
        from ..performance.short_rate import daily_short_rate, load_short_rate

        rate_series = load_short_rate() if isinstance(cash_rate, str) else cash_rate
        bar_rates = daily_short_rate(trading_days, rate_series)
        weekday = np.asarray(trading_days.dayofweek < 5)
        bar_spreads = np.where(weekday, cash_rate_debit_spread_bps / 1e4 / 252, 0.0)
        bar_days = [d.date() for d in trading_days]
        cash_interest = {
            "rates": dict(zip(bar_days, map(float, bar_rates))),
            "spreads": dict(zip(bar_days, map(float, bar_spreads))),
            "rebate": cash_rate_short_rebate,
            "reg_t": account == "reg_t",
            "wait_for": float(cash) if cash_rate_from == "first_move" else None,
        }
    fx_interest = None
    if fx_carry:
        # Read once, before the attempts. The dollar side is charged here only when the cash
        # earns nothing: otherwise the cash a position spends already stops earning the bill.
        fx_interest = _fx_interest_plan(
            [
                name for name in first_bar
                if _checks.asset_class(name, routes, members=frozenset()) == "forex"
            ],
            trading_days,
            dollar=cash_interest is None,
        )
        if account == "reg_t" and cash_interest is None:
            print(
                "Warning: fx_carry charges the dollar rate on the whole position and the Reg T "
                "account charges the debit that funds it: pass cash_rate=\"tbill\" to count it once"
            )

    def attempt(cap, schedule, stop=False):
        # Engine configuration
        cerebro = bt.Cerebro(**cerebro_kwargs)
        exposure_log = _exposure_journal(exposure_limits) if exposure_limits else None
        # Keyed by feed name, because that is what ``addcommissioninfo(name=...)``
        # matches on, and what the scheme reads the bar date from.
        feeds = {}
        feed_cls = NominalPandasData if nominal else ArrayPandasData
        # Read once per attempt: the fallback to "bfill" below fills the panel
        # in place between two attempts.
        values = _panel_values(pivot_df)
        for symbol in pivot_df.columns.levels[0]:
            data = feed_cls(dataname=_feed_frame(pivot_df, symbol, values))
            cerebro.adddata(data, name=symbol)
            feeds[symbol] = data
        guard = {"liquidating": False}
        # Refusals before the first bar: the broker's, and the targets the
        # wrapper drops for want of a price.
        listing_audit = {}
        # Strategy
        cerebro.addstrategy(
            _with_exposure_cap(
                strategy_cls, cap, schedule=schedule, membership=acting, guard=guard,
                pit_exit=pit_exit, real_prices=real_prices,
                short_borrow_bps=short_borrow_bps,
                first_bar=first_bar, unlisted=listing_audit, cash_interest=cash_interest,
                ruin_stop=stop, limits=exposure_limits, exposure_log=exposure_log,
                fx_interest=fx_interest,
            ),
            total_days=len(trading_days),
            indicator_cls=indicator_cls,
            indicator_kwargs=indicator_kwargs,
            **strategy_kwargs,
        )
        cerebro.addanalyzer(FundingAudit, _name="funding")
        cerebro.addanalyzer(FillAudit, _name="fill", inactive=inactive)
        created = {}
        if checking:
            cerebro.addanalyzer(_checks.OrderJournal, _name="pwb_journal", created=created)
        # Broker. ``_apply_broker_kwargs`` pops what it consumes, so each
        # attempt gets its own copy -- otherwise the second run of a
        # de-leveraging sequence would silently lose the caller's commission
        # and fall back to the measured per-symbol scheme.
        run_broker_kwargs = copy.deepcopy(broker_kwargs)
        cerebro.broker.set_cash(cash)
        if decision_time is not None:
            # The bar ends at the decision time: its close is the cut, so a
            # market order sent on it fills at a price the strategy has seen
            # and nothing later.
            cerebro.broker.set_coc(True)
            decision_refused.clear()
            _decision_time.refuse_uncut(cerebro.broker, decision_uncut, audit=decision_refused)
        if "commission" not in run_broker_kwargs:
            schemes = _apply_per_symbol_commissions(
                cerebro.broker,
                symbols,
                start_date,
                enable_impact=enable_impact,
                feeds=feeds,
                end_date=pivot_df.index.max(),
                active_years=active_years,
                period_years=pricing_kwargs.get("period_years"),
                **({} if extend else {"extend": False}),
                crypto_fee=crypto_commission["bps"] / 1e4,
            )
        else:
            schemes = None
        _apply_broker_kwargs(cerebro.broker, run_broker_kwargs)
        if account == "reg_t":
            broker = cerebro.broker

            def _not_money():
                # the harness's marks of non-members (pit_exit="hold") sit in
                # the cash but are value, not money: no interest on them
                owner = getattr(broker, "_pwb_strategy", None)
                return -float(getattr(owner, "_pwb_ms_marked", 0.0) or 0.0)

            broker.set_margin(
                "reg_t", benchmarks=benchmarks, schedules=margin_schedules,
                cash_adjustment=_not_money, benchmark_name=benchmark_name,
            )
        elif hasattr(cerebro.broker, "set_margin"):
            # Tradewind's cash account: a purchase beyond the cash is refused
            # alone, whole (as at Interactive Brokers), the same open's sales
            # counted first; the engine's default (backtrader's) also refuses
            # every purchase behind it at that open. A run the cash never
            # refuses is the same run, bit for bit.
            cerebro.broker.set_margin("cash")
        # A bar's sales are checked before its purchases when the batch as
        # sent would see one refused; see ``_check_sells_first``.
        sells_first = _check_sells_first(cerebro.broker)
        # After the caller's kwargs, so only the strategy's own calls are seen.
        commission_policy = (
            _strategy_commission_floor(cerebro.broker, schemes)
            if schemes
            else {"mode": "caller", "commission": broker_kwargs.get("commission")}
        )
        if checking:
            # Innermost: it sees the orders the guards below let through.
            _checks.record_submissions(cerebro.broker, created)
        # Inner guard first: an order dated before the listing is refused by
        # the listing guard and counted there, as before the membership one.
        refused_outside = (
            _refuse_outside_universe(cerebro.broker, acting, guard, pit_exit)
            if acting is not None
            else {}
        )
        if refuse_before_listing:
            _refuse_before_listing(cerebro.broker, first_bar, audit=listing_audit)
        whole_units_audit = None
        if whole_units:
            crypto = {
                name for name in first_bar
                if _checks.asset_class(name, routes, members=frozenset()) == "crypto"
            }
            whole_units_audit = _whole_units(cerebro.broker, crypto)
        if fill_used == "nan" and bt.__name__ == "backtrader":
            _value_held_positions_only(cerebro.broker)
        # Run the strategy
        _release_free_memory()
        # Under decision_time the daily data the strategy loads itself during
        # the run comes one session earlier (``pwb.datasets.session_lag``).
        with pwb_ds.lagged_daily_data(decision_time), _session_lag.engine_loop():
            strategy = cerebro.run()[0]
        strategy_reads = (
            _session_lag.summarize(reads_before + _session_lag.journal_since(reads_mark))
            if decision_time is not None else None
        )
        strategy._pwb_strategy_reads = strategy_reads
        strategy.margin_account = account
        report_margin = getattr(cerebro.broker, "margin_report", None)
        strategy.margin_ledger = report_margin() if callable(report_margin) else None
        strategy.commission_policy = commission_policy
        strategy.cost_schemes = schemes
        if checking:
            try:
                strategy.order_journal = strategy.analyzers.pwb_journal.get_analysis()
                strategy.broker_flags = _checks.broker_flags(cerebro.broker)
                strategy.broker_flags["decision_time"] = decision_time
                strategy.broker_flags["loads_daily_data"] = _loads_daily_data(
                    list(check_context.get("sources") or []) + _strategy_class_sources(strategy_cls)
                )
                strategy.broker_flags["strategy_reads"] = strategy_reads
            except Exception as exc:  # noqa: BLE001
                strategy.order_journal = None
                strategy.order_journal_error = f"{type(exc).__name__}: {exc}"
        strategy.listing_audit = listing_audit
        strategy.whole_units_audit = whole_units_audit
        strategy.exposure_rule = exposure_log if exposure_log is not None else {"rule": exposure_rule}
        strategy.sells_first_audit = sells_first
        if listing_audit:
            worst = max(listing_audit.items(), key=lambda kv: kv[1]["orders"])
            refused = sum(entry["orders"] for entry in listing_audit.values())
            print(
                f"Refused before listing: {refused} orders on {len(listing_audit)} "
                f"symbols, e.g. {worst[0]} {worst[1]['first']} to {worst[1]['last']} "
                f"(first bar {first_bar[worst[0]].date()})"
            )
        strategy.pit_exit = pit_exit
        strategy.leading_fill = leading_fill
        strategy.leading_fill_used = fill_used
        strategy.pit_membership = membership
        strategy.membership_audit = {
            "refused": refused_outside,
            "liquidated": strategy.membership_liquidations,
            "settled": strategy.membership_settled,
        }
        if refused_outside or strategy.membership_liquidations:
            refused = sum(entry["orders"] for entry in refused_outside.values())
            print(
                f"Out of universe: {refused} orders refused on {len(refused_outside)} "
                f"symbols, {len(strategy.membership_liquidations)} positions closed "
                + (
                    "at the next rebalance" if pit_exit == "hold"
                    else "at their last member price"
                )
            )
        audit = strategy.analyzers.funding.get_analysis()
        audit["requested_gross"] = strategy.requested_gross
        audit["requested_long"] = strategy.requested_long
        strategy.funding_audit = audit
        strategy.fill_audit = strategy.analyzers.fill.get_analysis()
        if strategy.fill_audit:
            worst = max(strategy.fill_audit.items(), key=lambda kv: kv[1]["bars"])
            print(
                f"Held while absent: {len(strategy.fill_audit)} symbols with a position "
                f"in a year without a bar, e.g. {worst[0]} {worst[1]['years'][0]}-"
                f"{worst[1]['years'][-1]} ({worst[1]['bars']} bars)"
            )
        return strategy

    def deliver(strategy, as_published, attempts, cap, underfunded, run_cap, run_schedule):
        # The attempts run without the stop, so the de-leveraging search (scales,
        # peaks, refusals) is the one of 0.2.12; the run returned, if ruined, is
        # made once more with the account closed at its ruin bar -- the same path
        # up to that bar.
        if ruin_stop and strategy._pwb_ruin is not None:
            stopped = attempt(run_cap, run_schedule, stop=True)
            stopped._pwb_cap_applied = strategy._pwb_cap_applied
            stopped._pwb_cap_records = strategy._pwb_cap_records
            strategy = stopped
        return finish(strategy, as_published, attempts, cap, underfunded)

    def finish(strategy, as_published, attempts, cap, underfunded):
        applied = list(strategy._pwb_cap_applied.values())
        scaled = [s for s in applied if s < 1.0]
        report = {
            "attempts": attempts,
            "scaling": scaling,
            "leading_fill": leading_fill,
            "leading_fill_used": fill_used,
            "leading_fill_error": fill_error,
            "scaling_used": "uniform" if fallback else scaling,
            "max_leverage": max_leverage,
            "exposure_cap": min([cap] + applied),
            "step_cap": cap,
            "requested_long": as_published.requested_long,
            "requested_gross": as_published.requested_gross,
            "target_bars": len({r[0] for r in strategy._pwb_cap_records}),
            "scaled_bars": len(scaled),
            "median_scale": float(np.median(scaled)) if scaled else 1.0,
            "underfunded": bool(underfunded),
            "deleverage_steps": steps,
            "gap_cushion": cushion,
            "sells_first": dict(strategy.sells_first_audit),
            "funding": dict(strategy.funding_audit),
            "funding_as_published": (
                dict(as_published.funding_audit) if as_published is not strategy else None
            ),
            "commission_policy": getattr(strategy, "commission_policy", None),
            "crypto_commission": {
                **crypto_commission,
                "symbols": sum(
                    1 for scheme in (strategy.cost_schemes or {}).values() if scheme.p.platform_fee
                ),
            },
            "membership": {
                "pit_exit": pit_exit,
                "refused_orders": sum(
                    e["orders"] for e in strategy.membership_audit["refused"].values()
                ),
                "refused_symbols": len(strategy.membership_audit["refused"]),
                "liquidated_symbols": len(strategy.membership_audit["liquidated"]),
                "settled_fills": sum(
                    e["fills"] for e in strategy.membership_audit["settled"].values()
                ),
                "settled_cash": float(sum(
                    e["cash"] for e in strategy.membership_audit["settled"].values()
                )),
            },
        }
        short_names = sorted(map(str, strategy._pwb_short_seen))
        report["borrow"] = {
            "short_borrow_bps": short_borrow_bps,
            "total": float(strategy.borrow_cost),
            "start_nav_share": float(strategy.borrow_cost) / cash if cash else None,
            "bars": int(strategy.borrow_bars),
            "pending_at_end": float(strategy._pwb_borrow_last) if strategy.borrow_bars else 0.0,
            "short_names": len(short_names),
            "day_count": "ACT/365",
        }
        report["cash_rate"] = cash_rate_setting
        if cash_interest is None:
            report["cash_interest"] = None
        else:
            book = strategy.cash_interest
            report["cash_interest"] = {
                "rate": (
                    "series" if isinstance(cash_rate, pd.Series)
                    else "tbill" if isinstance(cash_rate, str) else "constant"
                ),
                "constant_rate": cash_rate if isinstance(cash_rate, float) else None,
                "setting": cash_rate_setting,
                "short_rebate": cash_rate_short_rebate,
                "debit_spread_bps": cash_rate_debit_spread_bps,
                "account": account,
                "accrual": "annual rate / 252 per weekday bar, the rate of the bar's date",
                "total": float(book["total"]),
                "credit_cash": float(book["credit_cash"]),
                "credit_short": float(book["credit_short"]),
                "debit": float(book["debit"]),
                "start_nav_share": float(book["total"]) / cash if cash else None,
                "bars": int(book["bars"]),
                "first": book["first"],
                "last": book["last"],
                "mean_annual_rate": (
                    float(book["rate_sum"]) / book["bars"] * 252 if book["bars"] else None
                ),
                "by_year": {
                    year: {k: float(v) for k, v in row.items()}
                    for year, row in book["by_year"].items()
                },
            }
        report["fx_carry"] = None
        if fx_interest is not None:
            book = strategy.fx_interest
            report["fx_carry"] = {
                "total": float(book["total"]),
                "foreign": float(book["foreign"]),
                "dollar": float(book["dollar"]),
                "dollar_side": "fx_carry" if fx_interest["dollar"] else "cash_rate",
                "start_nav_share": float(book["total"]) / cash if cash else None,
                "by_symbol": {k: float(v) for k, v in sorted(book["by_symbol"].items())},
                "sources": fx_interest["sources"],
                "uncovered": fx_interest["uncovered"],
                "unpaid_bars": dict(sorted(book["unpaid"].items())),
                "first": book["first"],
                "last": book["last"],
                "day_count": "ACT/365",
                "setting": fx_carry_setting,
            }
        ledger = getattr(strategy, "margin_ledger", None)
        report["margin"] = (
            {"account": "reg_t", **ledger} if ledger is not None
            else {"account": getattr(strategy, "margin_account", "cash")}
        )
        # What the strategy moved with ``add_cash``, and whether the broker's
        # checks saw its book at all: with no order submitted and cash flows,
        # "0 refusals" is a check that never ran (``cash_flows``).
        report["cash_flows"], report["same_book"] = _cash_flows.finish(strategy)
        status = _cash_flows.checked_status(
            int(report["funding"].get("submitted", 0) or 0), report["cash_flows"]
        )
        report["funding"]["status"] = status
        report["margin"]["status"] = status
        report["extend"] = bool(extend)
        report["same_bar_orders"] = _same_bar_report(strategy._pwb_same_bar_rec)
        report["ruin_stop"] = ruin_stop
        report["exposure_rule"] = strategy.exposure_rule
        if getattr(strategy, "whole_units_audit", None) is not None:
            audit = strategy.whole_units_audit
            report["whole_units"] = {
                "on": True,
                "orders_changed": sum(e["orders"] for e in audit.values()),
                "orders_cancelled": sum(e["cancelled"] for e in audit.values()),
                "symbols": len(audit),
            }
        report["ruin"] = dict(strategy._pwb_ruin) if strategy._pwb_ruin is not None else None
        strategy.ruin = report["ruin"]
        report["decision_time"] = None if decision_info is None else dict(
            decision_info,
            strategy_reads=getattr(strategy, "_pwb_strategy_reads", None),
            refused_orders={
                k: {**v, "first": str(v["first"]), "last": str(v["last"])}
                for k, v in decision_refused.items()
            },
        )
        strategy.same_bar_orders = report["same_bar_orders"]
        strategy.exposure_cap = report["exposure_cap"]
        strategy.requested_long = as_published.requested_long
        strategy.requested_gross = as_published.requested_gross
        if checking:
            started = time.perf_counter()
            context = dict(check_context)
            context.update(
                membership=membership,
                journal=getattr(strategy, "order_journal", None),
                flags=getattr(strategy, "broker_flags", None),
                schemes=getattr(strategy, "cost_schemes", None),
                policy=report["commission_policy"],
                caller_commission=broker_kwargs.get("commission"),
                borrow=report["borrow"],
                same_bar_orders=report["same_bar_orders"],
                ruin=report["ruin"],
            )
            if getattr(strategy, "order_journal_error", None):
                context["journal_error"] = strategy.order_journal_error
            try:
                report["checks"] = _checks.compute(context)
            except Exception as exc:  # noqa: BLE001 -- compute() should not raise
                report["checks"] = _checks.unavailable(f"{type(exc).__name__}: {exc}")
            strategy.checks = report["checks"]
            print(_checks.summary_line(
                report["checks"], check_seconds + time.perf_counter() - started
            ))
        report["input_revisions"] = _revisions.read_log()
        report["dataset_pins"] = _revisions.pin_report()
        _revisions.clear_log()
        strategy.run_report = report
        ruin = report["ruin"]
        if ruin is not None:
            print("Ruin: " + json.dumps({
                "date": ruin["date"],
                "nav": ruin["nav"],
                "nav_before": ruin["nav_before"],
                "negative": ruin["negative"],
                "stopped": ruin["stopped"],
                "cancelled_orders": ruin["cancelled_orders"],
                "refused_orders": ruin["refused_orders"],
                "bars_frozen": ruin["bars_frozen"],
            }) + (
                " -- account closed at that bar, NAV held there" if ruin["stopped"]
                else " -- ruin_stop=False: the run kept trading the account"
            ))
        rule_log = report["exposure_rule"]
        if rule_log.get("bars_capped"):
            print("Exposure rule: " + json.dumps({
                "book": rule_log["book"], "long": rule_log["long"], "short": rule_log["short"],
                "gross": rule_log["gross"], "net": rule_log["net"], "source": rule_log["source"],
                "bars_capped": rule_log["bars_capped"], "bars_checked": rule_log["bars_checked"],
                "orders_reduced": rule_log["orders_reduced"],
                "orders_cancelled": rule_log["orders_cancelled"],
                "min_factor": round(rule_log["min_factor"], 6),
                "max_requested_gross": round(rule_log["max_requested"]["gross"], 6),
                "first_capped": rule_log["first_capped"],
            }))
        stacked = report["same_bar_orders"]
        if stacked["orders"]:
            example = stacked["examples"][0] if stacked["examples"] else {}
            print(
                f"Warning: same-bar orders: {stacked['orders']} orders sent on a name that "
                f"already had an open order on that bar ({stacked['targets']} by "
                f"order_target_*, sized on the position before the first one fills), "
                f"{stacked['symbols']} symbols on {stacked['bars']} bars, first "
                f"{stacked['first']}"
                + (f", e.g. {example['symbol']} {example['date']}" if example else "")
                + ". Both orders are executed; send one order per name and bar."
            )
        policy = report["commission_policy"] or {}
        if policy.get("calls"):
            print("Commission policy: " + json.dumps({
                "mode": policy["mode"],
                "floor_perc": policy["floor_perc"],
                "floor_fixed": policy["floor_fixed"],
                "raised_symbols": policy["raised_symbols"],
                "symbols": policy["symbols"],
                "calls": len(policy["calls"]),
                "ignored": sorted({k for c in policy["calls"] for k in c["ignored"]}),
            }))
        borrow = report["borrow"]
        if borrow["short_names"] or borrow["total"]:
            print("Short borrow: " + json.dumps({
                "short_borrow_bps": borrow["short_borrow_bps"],
                "total": round(borrow["total"], 2),
                "start_nav_share": (
                    None if borrow["start_nav_share"] is None
                    else round(borrow["start_nav_share"], 6)
                ),
                "bars": borrow["bars"],
                "short_names": borrow["short_names"],
            }))
        interest = report["cash_interest"]
        if interest is not None:
            print("Cash interest: " + json.dumps({
                "rate": interest["rate"],
                "total": round(interest["total"], 2),
                "credit_cash": round(interest["credit_cash"], 2),
                "credit_short": round(interest["credit_short"], 2),
                "debit": round(interest["debit"], 2),
                "start_nav_share": (
                    None if interest["start_nav_share"] is None
                    else round(interest["start_nav_share"], 6)
                ),
                "mean_annual_rate": (
                    None if interest["mean_annual_rate"] is None
                    else round(interest["mean_annual_rate"], 6)
                ),
                "short_rebate": interest["short_rebate"],
                "debit_spread_bps": interest["debit_spread_bps"],
            }))
        fx = report["fx_carry"]
        if fx is not None:
            print("FX carry: " + json.dumps({
                "total": round(fx["total"], 2),
                "foreign": round(fx["foreign"], 2),
                "dollar": round(fx["dollar"], 2),
                "dollar_side": fx["dollar_side"],
                "symbols": len(fx["by_symbol"]),
                "uncovered": fx["uncovered"],
                "unpaid_bars": sum(fx["unpaid_bars"].values()),
            }))
        flows = report["cash_flows"] or {}
        if flows.get("flows"):
            print("Cash flows: " + json.dumps({
                "flows": flows["flows"],
                "total": round(flows["total"], 2),
                "costs": flows["costs"]["flows"],
                "cost_total": round(flows["costs"]["total"], 2),
                "orders_submitted": int(report["funding"].get("submitted", 0) or 0),
                "status": report["funding"]["status"],
            }))
            if report["funding"]["status"] == "not_checked":
                print(
                    "Warning: the strategy moved cash with add_cash and submitted no order: "
                    "no funding or margin check saw its book (status 'not_checked')"
                )
        margin_block = report["margin"]
        if margin_block["account"] == "reg_t" and (
            margin_block.get("max_debit") or margin_block.get("refusals", {}).get("reg_t_limit")
            or margin_block.get("margin_calls")
        ):
            print("Margin: " + json.dumps({
                "account": "reg_t",
                "max_debit": round(margin_block["max_debit"], 2),
                "interest": round(margin_block["interest"], 2),
                "days_in_margin": margin_block["days_in_margin"],
                "financed_orders": margin_block["financed_orders"],
                "reg_t_refusals": margin_block["refusals"]["reg_t_limit"],
                "margin_calls": margin_block["margin_calls"],
            }))
        print("Input revisions: " + json.dumps(report["input_revisions"]))
        pins = report["dataset_pins"]
        if pins["unused"] or pins["mismatched"]:
            print(
                "Warning: dataset pins not honoured: "
                + json.dumps({"unused": pins["unused"], "mismatched": pins["mismatched"]})
                + " (no load read the name, or read another commit)"
            )
        funding = strategy.funding_audit
        print("Exposure: " + json.dumps({
            "exposure_cap": round(report["exposure_cap"], 6),
            "scaled_bars": report["scaled_bars"],
            "target_bars": report["target_bars"],
            "median_scale": round(report["median_scale"], 6),
            "requested_long": round(report["requested_long"], 6),
            "requested_gross": round(report["requested_gross"], 6),
            "attempts": attempts,
            "scaling": scaling,
            "scaling_used": report["scaling_used"],
            "reject_rate": round(funding["reject_rate"], 6),
            "margin_check": funding["margin_check"],
            "margin_fill": funding["margin_fill"],
            "sells_first_batches": strategy.sells_first_audit["batches"],
            "step_cap": round(cap, 6),
            "deleverage_steps": steps,
            "gap_cushion": round(cushion, 6),
            "min_cash_ratio": (
                None if funding["min_cash_ratio"] is None
                else round(funding["min_cash_ratio"], 6)
            ),
            "underfunded": bool(underfunded),
        }))
        return strategy

    # The panel the attempts read: ``leading_fill`` unless the strategy raised
    # on the empty bars, see below.
    fill_used, fill_error = leading_fill, None
    cap, schedule, steps, attempts, as_published = 1.0, None, 0, 0, None
    fallback = False
    cushion = 1.0
    while True:
        try:
            strategy = attempt(cap, schedule)
        except Exception as exc:  # noqa: BLE001 -- re-raised unless "nan"
            if fill_used != "nan":
                raise
            # Written around the back-fill: it raised on a bar without a price
            # (``int(value / close[0])``). Once, from scratch, on the 0.2.2
            # panel -- the exception is printed and kept in the report.
            where = traceback.extract_tb(exc.__traceback__)[-1:]
            fill_error = f"{type(exc).__name__}: {exc}" + (
                f" ({os.path.basename(where[0].filename)}:{where[0].lineno})" if where else ""
            )
            print(
                f"Leading fill: the strategy raised under leading_fill='nan' ({fill_error}) "
                f"-- re-running it once with the first real bar back-filled "
                f"(leading_fill_used='bfill'); use is_listed(data) to read the empty bars"
            )
            pivot_df.bfill(inplace=True)
            fill_used = "bfill"
            cap, schedule, steps, attempts, as_published = 1.0, None, 0, 0, None
            fallback = False
            cushion = 1.0
            continue
        attempts += 1
        if as_published is None:
            as_published = strategy
        audit = strategy.funding_audit
        # Under a margin account a debit is a loan that pays interest, not a
        # run that outgrew its account: only the Reg T refusals count.
        underfunded = _underfunded(
            audit, margin_tolerance,
            debit_tolerance if account != "reg_t" else float("inf"),
        )
        if not underfunded and deleverage and cushion == 1.0:
            # Fundable at the closes it was sized on, refused at the opens: a
            # book at 99 % misses each purchase whose price opens higher, and
            # those are the days its asset rallies -- a bias, not noise
            # (``the_case_for_risk_managed_gold``: Sharpe 0.39 at 89.1 %, 0.29
            # at 99 % with six such misses). Once, the targets are sized with
            # the cash the largest of those gaps needed, never more than one
            # step: 99 % x 1/1.03 for a 3 % gap, not five steps of 10 %.
            gap = audit.get("max_fill_gap")
            if (
                audit.get("fill_reject_rate", 0.0) > margin_tolerance
                and gap is not None and gap > 1.0
                and strategy._pwb_cap_records
            ):
                cushion = max(DELEVERAGE_STEP, 1.0 / gap)
                cap *= cushion
                print(
                    f"Refused at the fill: {audit['margin_fill']}/{audit['submitted']} "
                    f"orders fundable at their sizing close, refused at an open up to "
                    f"{gap - 1:.2%} higher -- re-running every target at {cushion:.1%} "
                    f"of itself, once"
                )
                continue
        if not underfunded or not deleverage:
            return deliver(strategy, as_published, attempts, cap, underfunded, cap, schedule)

        why = (
            f"{audit['margin_check']}/{audit['submitted']} orders refused for margin"
            + (
                f" (and {audit['margin_fill']} at the fill, not counted)"
                if audit.get("margin_fill") else ""
            )
            + (
                f", min cash {audit['min_cash']:,.0f} ({audit['min_cash_ratio']:.2%} of NAV)"
                if audit["min_cash_ratio"] is not None
                and audit["min_cash_ratio"] < -debit_tolerance
                else ""
            )
            + (
                f", NAV through zero ({audit['min_value']:,.0f})"
                if audit["min_value"] is not None and audit["min_value"] <= 0
                else ""
            )
        )
        if attempts == 1:
            if not as_published._pwb_cap_records:
                # Nothing set a target, so there is nothing a re-run could
                # scale: 0.1.31-0.1.42 re-ran such a book five more times.
                print(f"Underfunded as published: {why} -- no target to scale, not re-run")
                return deliver(strategy, as_published, attempts, cap, underfunded, cap, schedule)
            peak = as_published.requested_long
            if peak > max_leverage:
                if scaling == "uniform":
                    cap = max_leverage / peak
                    print(
                        f"Underfunded as published: {why} -- re-running every target "
                        f"at {cap:.1%} (the book peaks at {peak:.0%} long)"
                    )
                else:
                    schedule = _bar_schedule(as_published._pwb_cap_records, max_leverage)
                    over = sum(1 for s in schedule[1] if s < 1.0)
                    print(
                        f"Underfunded as published: {why} -- re-running with the "
                        f"{over} of {len(schedule[0])} target bars above "
                        f"{max_leverage:.0%} long scaled to it (peak {peak:.0%})"
                    )
                continue
        if schedule is not None and steps:
            # Bar scaling sizes the targets of a bar against what that bar
            # asks for, and leaves every name it does not re-target at the
            # scale of the bar that sent it. A book that holds positions
            # across bars -- a cohort entered every day and held two, a
            # rotation of part of the book -- carries a position sized at
            # 99 % into a bar whose own targets are scaled for 200 %: the
            # account is over whatever that bar's scale, and stepping the
            # schedule down shrinks every bar without curing it (0.1.43:
            # five steps, 59 % of a schedule whose refusals then changed
            # the path). One scale for the whole run fits such a book.
            over = max_leverage + debit_tolerance
            funded = strategy._pwb_cap_funded
            carried = sum(1 for _, long in funded if long > over)
            if carried > margin_tolerance * max(len(funded), 1):
                peak = as_published.requested_long
                schedule, cap, fallback = None, max_leverage / peak, True
                print(
                    f"Underfunded: {why} -- {carried} bars above {over:.0%} long with "
                    f"positions sized on an earlier bar; re-running every target at "
                    f"{cap:.1%} (the book peaks at {peak:.0%} long)"
                )
                continue
        if steps >= DELEVERAGE_MAX_STEPS:
            print(
                f"Underfunded at {cap:.1%}: {why} -- no exposure makes it "
                f"fundable, returning it as published"
            )
            return deliver(as_published, as_published, attempts, 1.0, True, 1.0, None)
        step = cap * DELEVERAGE_STEP
        peak = max([0.0] + [long for _, long, _ in strategy._pwb_cap_records])
        if schedule is None and peak > max_leverage and max_leverage / peak < step:
            # Run at one scale, this run measured what the book asks for on
            # the path it takes funded -- more than the refusals as published
            # let through (a third cohort that was always refused).
            cap, steps = max_leverage / peak, steps + 1
            print(
                f"Underfunded: {why} -- stepping every target down to {cap:.1%} "
                f"(the book peaks at {peak:.0%} long once funded)"
            )
            continue
        cap, steps = step, steps + 1
        print(f"Underfunded: {why} -- stepping every target down to {cap:.1%}")


def _perturb_parameter(base_kwargs: dict, param_path: tuple[str, ...], new_value):
    kw = copy.deepcopy(base_kwargs)
    target = kw
    for key in param_path[:-1]:
        target = target[key]
    last_key = param_path[-1]
    target[last_key] = new_value
    return kw


def generate_sensitivity_results(
    base_kwargs: dict,
    run_strategy_once: callable,
    compute_perf_metric: callable,
    scale_factors=None,
):
    if scale_factors is None:
        scale_factors = [0.5, 0.8, 1.0, 1.2, 1.5]

    results = {}
    for key, value in base_kwargs.items():
        if isinstance(value, (int, float)):
            label = key
            base_val = float(value)
            vals, metrics = [], []
            for sf in scale_factors:
                new_val = base_val * sf
                nav = run_strategy_once(
                    _perturb_parameter(base_kwargs, (key,), new_val)
                )
                vals.append(new_val)
                metrics.append(compute_perf_metric(nav))
            results[label] = (vals, metrics)
        elif isinstance(value, list):
            for idx, elem in enumerate(value):
                if not isinstance(elem, (int, float)):
                    continue
                label = f"{key}[{idx}]"
                base_val = float(elem)
                vals, metrics = [], []
                for sf in scale_factors:
                    new_val = base_val * sf
                    nav = run_strategy_once(
                        _perturb_parameter(base_kwargs, (key, idx), new_val)
                    )
                    vals.append(new_val)
                    metrics.append(compute_perf_metric(nav))
                results[label] = (vals, metrics)
    return results
