"""``run_strategy(..., futures=[...])``: a strategy that trades futures roots, on Tradewind.

A card keeps its usual shape -- a ``BaseStrategy`` subclass, ``strategy = run_strategy(...)``
-- and names roots (``"GC"``, ``"CL"``, ``"ZC"``) in ``futures=``. For each root the harness

* loads the contracts of ``Futures-Daily-Price`` the first and second nearby ever are
  (``add_futures(..., ranks=(1, 2))``), one Tradewind feed each, hidden from the strategy;
* adds **one feed named after the root**: the ratio-adjusted continuous series of the
  contract the roll rule holds (``tradewind.futures.continuous``, same rule as the
  roller), for signals -- ``self.getdatabyname("GC")`` or ``self.datas`` like any feed;
* turns the orders the strategy sends to that feed (``order_target_percent``,
  ``order_target_value``, ``order_target_size``, ``buy``, ``sell``, ``close``) into a
  number of whole contracts (the notional ``price x multiplier`` of the contract held,
  nearest whole contract), held through a ``tradewind.futures.Roller``: every roll is two
  real orders, each paying its cost;
* charges every futures fill the front-month half-spread of the root and of the bar's
  year (``Futures-Yearly-FrontMonthCostParams``, nearest year; the floor when the root is
  not in it), rolls and forced closes included.

``self.getposition(root_feed)`` is the number of contracts held across the root's chain.

**Several months of one root at once.** A root may be named as ``{"root": "CL", "ranks":
(1, 2)}``: the strategy then holds a position in each rank, independently -- the second
month against the first (a calendar spread, a curve trade), or the book moved from one to
the other over several days (a gradual roll). The root keeps its feed ``"CL"`` for rank 1;
rank ``k`` gets a feed ``"CL_k"``, the continuous series of the contract the same rule holds
at that rank (``RollOnVolume(rank=k)``, Tradewind spec/09 § 11). Orders on each feed size
and hold that rank's contracts; one ``Roller`` with a leg per rank rolls them together,
netting the orders per contract. ``getposition`` of a rank's feed is the position in that
rank's contract. The contracts of ranks 1 to ``max(ranks) + 1`` are loaded, so a rank
always finds its contract around the front's roll.
Other ``symbols`` are loaded and charged as ``run_strategy`` does for them, from the first
futures session on: a futures book starts when its futures do (April 2017).

**Margins (since 0.2.11).** Every contract posts an initial margin from cash to open and
a maintenance margin to hold (Tradewind's ``FuturesMargin``): an opening order the cash
cannot margin is refused (status ``Margin``), and an equity below the maintenance margin
of the book is a margin call that cuts the positions pro rata (``on_margin_call``). The
dataset carries no exchange margins, so by default each contract's initial margin is
``margin_rate`` (``DEFAULT_MARGIN_RATE``, 10 %; 40 % for the bitcoin, ether and VIX
roots, ``DEFAULT_MARGIN_RATES``) of its notional on the day it enters the ranks the run
trades (its first settlement in the loaded window when no ranks are named) --
``price x multiplier``, read before the contract can be traded, so it looks at nothing
ahead; a contract is listed a year or more before it is the nearby, and its first
settlement can be 3x the price it trades at -- and its maintenance margin ``maintenance_ratio``
(``DEFAULT_MAINTENANCE_RATIO``, 90 %) of that. 10 % sits in the upper half of the CME's
initial margins for outright speculative positions (equity index minis 5-7 %, gold and
crude 7-12 %, Treasury futures 2-5 %, grains and softs 5-10 %): it caps a book near 10x
its equity in notional and does not bind a book at the 1-3x of the usual trend or carry
book. The margin is posted from cash only: stocks or ETFs held in the same account are
not collateral (Tradewind, spec/09 § 10.4). ``margins`` (a number per contract, or
``{root: number}``) replaces the default for the roots it names, ``margin_rate`` (a rate
for every root, or ``{root: rate}``) the rate; ``margins=0`` posts no
margin at all, the behaviour up to 0.2.10, which let a book hold any notional (a 20x
gold book ran at 16.9x its NAV with no refusal). ``margins=None`` with
``margin_rate=None`` refuses to run rather than run without margins.

0.2.10 and earlier posted no margin unless ``margins`` was given, and wrote no funding,
margin or borrow block: "no refusal" on this path was a check that could not refuse.
``run_report`` now carries ``funding`` (the ``FundingAudit`` of ``run_strategy``),
``margin`` (``account: "futures"``, the margin rule, the largest initial margin posted
and its share of the NAV, the refusals, the margin calls, the largest gross notional
over the NAV), ``borrow`` (zero: a futures position pays no borrow fee), and the
``cash_flows`` and ``same_book`` blocks of ``run_strategy`` (``pwb.backtesting.cash_flows``).

What is not done here: the funding re-runs of ``run_strategy`` (a futures position moves
no notional), the point-in-time universe guards, the era cut. The returned strategy
carries ``log_data`` as usual, ``rollers`` (by root), ``futures_fees``, ``roll_fees``,
``forced_closes`` and ``run_report["futures"]``. ``futures_signal_closes`` gives the closes of the root feeds
before the run, for signals computed outside the strategy.
"""
from __future__ import annotations

import datetime as _dt

import math
import warnings

import pandas as pd

from ..datasets import revisions as _revisions
from . import cash_flows as _cash_flows
from .commission import FALLBACK_HALF_SPREAD, _front_month_vintages

#: Initial margin of a contract, as a share of its notional the day it enters the traded ranks.
DEFAULT_MARGIN_RATE = 0.10
#: Roots whose exchange margin is far above 10 % of the notional (CME, 2024-2026: the
#: bitcoin and ether futures ask 35-50 %, the VIX futures 40-50 % of a contract worth about
#: 20 000 USD), and the rate used for them; every other root takes ``DEFAULT_MARGIN_RATE``.
DEFAULT_MARGIN_RATES = {"BTC": 0.40, "MBT": 0.40, "ETH": 0.40, "MET": 0.40, "VX": 0.40, "VXM": 0.40}
#: Maintenance margin, as a share of the initial margin.
DEFAULT_MAINTENANCE_RATIO = 0.90

DEFAULT_OPTIONS = {
    "roll": "volume",          # "volume" (RollOnVolume), "date" (RollOnDate), or a rule instance
    "days_before": None,       # the rule's default when None (volume 5, date 7)
    "cycle": None,             # None: the root's liquid cycle (tradewind.futures.LIQUID_CYCLES)
    "ranks": (1, 2),           # contracts loaded: those of these ranks of the rolled series
    "adjust": "ratio",         # the signal feed: "ratio", "difference" or "none"
    "at_expiry": "raise",      # a contract held past its last trading date stops the run
    "margins": None,           # initial margin per contract, number or {root: number}; 0: none
    "maintenance_margins": None,
    "margin_rate": DEFAULT_MARGIN_RATES,             # rate, or {root: rate} (others: 10 %)
    "maintenance_ratio": DEFAULT_MAINTENANCE_RATIO,  # maintenance / initial, under margin_rate
    "on_margin_call": "liquidate",
    "end": None,
    "dataset": None,           # alternate source for daily and continuous tables
}


def _tw():
    import tradewind as tw  # noqa: F401
    from tradewind import futures as twf

    return tw, twf


def _rule(options, rank: int = 1):
    _, twf = _tw()
    roll = options["roll"]
    if not isinstance(roll, str):
        if rank == 1:
            return roll
        import dataclasses

        return dataclasses.replace(roll, rank=rank)
    if rank != 1:
        kwargs = {"cycle": options["cycle"], "rank": rank}
        if options["days_before"] is not None:
            kwargs["days_before"] = int(options["days_before"])
        if roll == "volume":
            return twf.RollOnVolume(**kwargs)
        if roll == "date":
            return twf.RollOnDate(**kwargs)
        raise ValueError(f"futures roll={roll!r}: 'volume', 'date' or a rule instance")
    kwargs = {"cycle": options["cycle"]}
    if options["days_before"] is not None:
        kwargs["days_before"] = int(options["days_before"])
    if roll == "volume":
        return twf.RollOnVolume(**kwargs)
    if roll == "date":
        return twf.RollOnDate(**kwargs)
    raise ValueError(f"futures roll={roll!r}: 'volume', 'date' or a rule instance")


def _parse_futures(futures):
    """``futures=`` as ``[(root, held ranks or None)]``: a root name holds one contract (the
    rolled front), ``{"root": "CL", "ranks": (1, 2)}`` one per rank."""
    if isinstance(futures, (str, dict)):
        futures = [futures]
    out = []
    for entry in futures:
        if isinstance(entry, dict):
            unknown = set(entry) - {"root", "ranks"}
            if unknown or "root" not in entry:
                raise ValueError(f"futures entry {entry!r}: keys 'root' and 'ranks'")
            ranks = entry.get("ranks")
            ranks = (int(ranks),) if isinstance(ranks, int) else tuple(int(r) for r in (ranks or (1,)))
            if not ranks or len(set(ranks)) != len(ranks) or min(ranks) < 1:
                raise ValueError(f"futures entry {entry!r}: ranks are distinct whole numbers from 1")
            out.append((str(entry["root"]), tuple(sorted(ranks))))
        else:
            out.append((str(entry), None))
    names = [r for r, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"futures: a root named twice in {names}")
    return out


def leg_feed_name(root: str, rank: int) -> str:
    """The feed of ``root``'s rank ``rank``: the root's own name for rank 1, ``"CL_2"`` for
    rank 2 of ``CL``."""
    return root if rank == 1 else f"{root}_{rank}"


def _needs_ranks():
    _, twf = _tw()
    fields = getattr(twf.RollOnVolume, "__dataclass_fields__", {})
    if "rank" not in fields:
        raise RuntimeError("holding several ranks of a root needs tradewind with rank rules "
                           "(tradewind.futures.RollOnVolume(rank=...), spec/09 § 11)")


def half_spread_for(schedule, year: int) -> float:
    """The half-spread of ``year`` in ``{year: half_spread}``, else the nearest year (the
    later of two equally near), else the floor."""
    if not schedule:
        return FALLBACK_HALF_SPREAD
    if year in schedule:
        return schedule[year]
    return schedule[min(schedule, key=lambda y: (abs(y - year), -y))]


def futures_spread_commission():
    """The class of a per-contract scheme charging ``|size| x price x multiplier x
    half-spread`` of the bar's year (read on the contract's own feed)."""
    _, twf = _tw()

    class FuturesSpreadCommission(twf.FuturesCommission):
        params = (("mult", 1.0), ("schedule", None), ("data", None))

        def _rate(self):
            data = self.p.data
            year = None
            if data is not None and len(data):
                try:
                    year = _num_year(data.datetime[0])
                except (IndexError, AttributeError):
                    year = None
            if year is None:
                return half_spread_for(self.p.schedule, _dt.date.today().year)
            return half_spread_for(self.p.schedule, year)

        def _getcommission(self, size, price, pseudoexec):
            return abs(size) * abs(price) * float(self.p.mult) * self._rate()

    return FuturesSpreadCommission


def _num_year(stamp) -> int:
    tw, _ = _tw()
    return tw.num2date(stamp).year


class _FuturesLegs:
    """Mixed in front of the card's strategy class: hides the contract feeds, turns orders on
    a root's signal feed into contracts held by that root's ``Roller``."""

    _pwb_legs: dict = {}        # {root: {"chain", "spec", "feed", "rule"}}, set per run
    _pwb_cash_rate = None       # what ``run_strategy(cash_rate=)`` resolved to, set per run

    def _tw_before_init(self):
        super()._tw_before_init()
        # the strategy sees its own feeds and one feed per root, not the contracts
        visible = [d for d in self.datas if getattr(d, "_tw_future", None) is None]
        self._tw_bind(self.env, visible, self.broker)
        self._pwb_asks = {}
        self._pwb_contracts = {}
        self._pwb_rollers = None
        # the strategy's add_cash flows and the same-book cost marks (``cash_flows``)
        _cash_flows.install(self)
        # the bill on the account's cash (``cash_rate``), or None
        self._pwb_interest = None
        if self._pwb_cash_rate is not None:
            from .cash_interest import CashInterest

            self._pwb_interest = CashInterest(self._pwb_cash_rate)
        # the largest initial margin posted and gross notional, with the NAV of that bar
        self._pwb_exposure = {"max_margin": 0.0, "max_margin_to_nav": 0.0, "max_margin_date": None,
                              "max_notional": 0.0, "max_notional_to_nav": 0.0,
                              "max_notional_date": None}

    def notify_order(self, order):
        _cash_flows.on_order(self, order)
        return super().notify_order(order)

    def _pwb_record_exposure(self):
        """The initial margin of the open futures positions and their gross notional, at
        this bar's close, against the NAV."""
        broker = self.broker
        book = getattr(broker, "futures", None)
        if book is None or not book.reference:
            return
        margin = float(book.requirement(broker, "initial"))
        notional = 0.0
        pf = broker.portfolio
        for sid in book.reference:
            security = broker.securities[sid]
            q = float(pf.quantity[sid])
            price = float(security.feed.close[0])
            if not q or not math.isfinite(price):
                continue
            amount = abs(q * price) * security.properties.contract_multiplier
            if broker._foreign and security.properties.quote_currency != broker.cashbook.account_currency:
                amount *= float(broker.fx_rates([sid])[0])
            notional += amount
        nav = float(broker.getvalue())
        rec = self._pwb_exposure
        try:
            day = self.datas[0].datetime.date(0).isoformat()
        except (IndexError, ValueError):
            day = None
        if margin > rec["max_margin"]:
            rec["max_margin"], rec["max_margin_date"] = margin, day
        if nav > 0 and margin / nav > rec["max_margin_to_nav"]:
            rec["max_margin_to_nav"] = margin / nav
        if notional > rec["max_notional"]:
            rec["max_notional"] = notional
        if nav > 0 and notional / nav > rec["max_notional_to_nav"]:
            rec["max_notional_to_nav"], rec["max_notional_date"] = notional / nav, day

    # -- the root feeds ----------------------------------------------------------------------
    def _pwb_key(self, data):
        """The ask key of a root feed: the root, or ``(root, rank)`` for a rank's feed of a
        root held in several ranks; ``None`` for any other feed."""
        if data is None:
            data = self.datas[0] if self.datas else None
        elif isinstance(data, str):
            data = self.getdatabyname(data)
        root = getattr(data, "_pwb_future_root", None)
        if root is None:
            return None
        rank = getattr(data, "_pwb_future_rank", None)
        return root if rank is None else (root, rank)

    def order_target_percent(self, data=None, target=0.0, **kwargs):
        root = self._pwb_key(data)
        if root is None:
            return super().order_target_percent(data=data, target=target, **kwargs)
        self._pwb_asks[root] = ("value", float(target) * self.broker.getvalue())
        return None

    def order_target_value(self, data=None, target=0.0, price=None, **kwargs):
        root = self._pwb_key(data)
        if root is None:
            return super().order_target_value(data=data, target=target, price=price, **kwargs)
        self._pwb_asks[root] = ("value", float(target))
        return None

    def order_target_size(self, data=None, target=0, **kwargs):
        root = self._pwb_key(data)
        if root is None:
            return super().order_target_size(data=data, target=target, **kwargs)
        self._pwb_asks[root] = ("size", int(round(target)))
        return None

    def _pwb_delta(self, root, size):  # root: the ask key (root, or (root, rank))
        base = self._pwb_asks.get(root)
        held = self._pwb_contracts.get(root, 0) if base is None or base[0] != "size" else base[1]
        self._pwb_asks[root] = ("size", int(held + size))

    def buy(self, data=None, size=None, *args, **kwargs):
        root = self._pwb_key(data)
        if root is None:
            return super().buy(data, size, *args, **kwargs)
        self._pwb_delta(root, abs(size) if size is not None else 1)
        return None

    def sell(self, data=None, size=None, *args, **kwargs):
        root = self._pwb_key(data)
        if root is None:
            return super().sell(data, size, *args, **kwargs)
        self._pwb_delta(root, -(abs(size) if size is not None else 1))
        return None

    def close(self, data=None, size=None, **kwargs):
        root = self._pwb_key(data)
        if root is None:
            return super().close(data=data, size=size, **kwargs)
        self._pwb_asks[root] = ("size", 0)
        return None

    def getposition(self, data=None, broker=None):
        key = self._pwb_key(data) if data is not None or self.datas else None
        if key is None:
            return super().getposition(data, broker)
        from tradewind.position import Position

        if isinstance(key, tuple):
            # one rank of a root held in several: the position in that rank's contract
            root, rank = key
            roller = (self._pwb_rollers or {}).get(root)
            contract = roller.current_legs.get(rank) if roller is not None else None
            if contract is None:
                return Position(0, 0.0)
            pos = self.broker.getposition(self._pwb_legs[root]["chain"].feeds[contract.symbol])
            return Position(pos.size, pos.price)
        root = key
        chain = self._pwb_legs[root]["chain"]
        size, price = 0, 0.0
        for c in chain.contracts:
            pos = self.broker.getposition(chain.feeds[c.symbol])
            if pos.size:
                size += pos.size
                price = pos.price
        return Position(size, price)

    # -- each bar, after the card's own ``next`` ------------------------------------------------
    def next(self):
        if self._pwb_interest is not None:
            self._pwb_interest.step(self)
        self._pwb_record_exposure()
        super().next()
        _cash_flows.mark(self)
        self._pwb_futures_step()

    def prenext(self):
        if self._pwb_interest is not None:
            self._pwb_interest.step(self)
        super().prenext()
        _cash_flows.mark(self)

    def _pwb_futures_step(self):
        _, twf = _tw()
        if self._pwb_rollers is None:
            self._pwb_rollers = {
                root: (twf.Roller(self, leg["chain"], leg["rule"]) if leg.get("ranks") is None
                       else twf.Roller(self, leg["chain"], legs=leg["rules"]))
                for root, leg in self._pwb_legs.items()}
        for root, roller in self._pwb_rollers.items():
            if self._pwb_legs[root].get("ranks") is not None:
                self._pwb_ranks_step(root, roller)
                continue
            ask = self._pwb_asks.pop(root, None)
            if ask is not None:
                kind, x = ask
                if kind == "size":
                    n = int(x)
                else:
                    n = self._pwb_contracts.get(root, 0)
                    contract = roller.active()
                    feed = roller.chain.feeds.get(contract.symbol) if contract is not None else None
                    if feed is not None and len(feed):
                        price = float(feed.close[0])
                        mult = float(self._pwb_legs[root]["spec"].multiplier)
                        n = 0 if not price > 0 else int(round(x / (price * mult)))
                self._pwb_contracts[root] = n
            roller.target(self._pwb_contracts.get(root, 0))

    def _pwb_ranks_step(self, root, roller):
        """A root held in several ranks: each rank's ask sized on that rank's contract, all
        of them held through one ``Roller`` with a leg per rank."""
        leg = self._pwb_legs[root]
        mult = float(leg["spec"].multiplier)
        active = roller.active_legs()
        for rank in leg["ranks"]:
            ask = self._pwb_asks.pop((root, rank), None)
            if ask is None:
                continue
            kind, x = ask
            key = (root, rank)
            if kind == "size":
                n = int(x)
            else:
                n = self._pwb_contracts.get(key, 0)
                contract = active.get(rank)
                feed = roller.chain.feeds.get(contract.symbol) if contract is not None else None
                if feed is not None and len(feed):
                    price = float(feed.close[0])
                    n = 0 if not price > 0 else int(round(x / (price * mult)))
            self._pwb_contracts[key] = n
        roller.target({rank: self._pwb_contracts.get((root, rank), 0) for rank in leg["ranks"]})


def _options(futures_options):
    options = dict(DEFAULT_OPTIONS)
    unknown = set(futures_options or {}) - set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError(f"futures_options: unknown keys {sorted(unknown)}; known {sorted(DEFAULT_OPTIONS)}")
    options.update(futures_options or {})
    return options


def _futures_daily(roots, start, options, held=None):
    """The ``daily`` rows of the contracts a run loads, and the engine's table of them.
    ``held``: ``{root: ranks}`` of the roots held in several ranks, which load the
    contracts of ranks 1 to ``max(ranks) + 1`` as well (every listed contract of the root
    when that passes the deepest rank of the ``continuous`` table)."""
    from ..datasets import futures as fds

    window = {"start": start, "end": options["end"]}
    if options["dataset"] is not None:
        window["dataset"] = options["dataset"]
    daily = fds.load_futures(roots, kind="daily", **window)
    held = held or {}
    if options["ranks"] is not None or held:
        keep = set()
        entries = {}
        plain = [r for r in roots if r not in held]
        if plain and options["ranks"] is not None:
            found = fds.contract_entries(plain, options["ranks"], **window)
            keep |= set(found)
            entries.update(found)
        elif plain:
            keep |= set(daily.loc[daily["root"].isin(plain), "symbol"].astype(str))
        for root, ranks in held.items():
            # a held rank needs the contract it rolls into: the next rank's. Past the deepest
            # rank of the ``continuous`` table that contract has no rank there, so the root
            # keeps every listed contract instead (holding rank 6 asked for rank 7 and failed).
            if max(ranks) + 1 > fds.MAX_CONTINUOUS_RANK:
                keep |= set(daily.loc[daily["root"] == root, "symbol"].astype(str))
                continue
            load = set(options["ranks"] or ()) | set(range(1, max(ranks) + 2))
            found = fds.contract_entries([root], sorted(load), **window)
            keep |= set(found)
            entries.update(found)
        daily = daily[daily["symbol"].isin(keep)]
        # the day each contract first enters the ranks the run trades: its margin is priced then
        daily.attrs["pwb_entry_dates"] = entries
    missing = sorted(set(roots) - set(daily["root"].unique()))
    if missing:
        dataset = options["dataset"] or fds.FUTURES_DAILY_DATASET
        raise ValueError(f"{dataset} has no contract for roots {missing} in the window")
    return daily, fds.engine_table(daily)


def futures_signal_closes(roots, start_date=None, futures_options=None) -> pd.DataFrame:
    """The closes of the feed ``run_strategy(..., futures=roots)`` names after each root
    (date x root): the same contracts, roll rule and adjustment. For signals computed
    before the run (monthly sorts, regressions) that must read the series the run holds."""
    _, twf = _tw()
    options = _options(futures_options)
    parsed = _parse_futures(roots)
    held = {r: k for r, k in parsed if k is not None}
    if held:
        _needs_ranks()
    names = [r for r, _ in parsed]
    _, table = _futures_daily(names, start_date, options, held)
    out = {}
    for root, ranks in parsed:
        for rank in (ranks or (1,)):
            out[leg_feed_name(root, rank)] = twf.continuous(
                table[table["root"] == root], rule=_rule(options, rank), adjust=options["adjust"],
                root=root)["close"]
    return pd.DataFrame(out).sort_index()


def _on_sessions(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """``frame`` on every session of the run: a session without a bar repeats the last
    close (open, high and low at it, no volume), the sessions before the first bar take
    the first one -- as ``run_strategy`` fills its panel, so every feed the strategy sees
    has a bar on every session (``BaseStrategy`` dates its NAV on the first feed)."""
    out = frame.reindex(sessions)
    hole = out["close"].isna()
    out["close"] = out["close"].ffill().bfill()
    for col in ("open", "high", "low"):
        if col in out:
            out[col] = out[col].where(~hole, out["close"])
    if "volume" in out:
        out["volume"] = out["volume"].where(~hole, 0.0)
    return out


def _add_futures_legs(engine, roots, daily, table, sessions, options, held=None):
    """Contracts (hidden feeds, spread commission) and one signal feed per root."""
    from ..datasets import futures as fds

    _, twf = _tw()
    found = sorted(daily["root"].unique())
    explicit = {r: fds._per_root(options["margins"], r, "margins") for r in found}
    by_rate = [r for r in found if explicit[r] is None]
    rates = options["margin_rate"]
    if by_rate and rates is None:
        raise ValueError(
            f"futures roots {by_rate} have no margin: pass futures_options margins (per contract, "
            "or {root: number}; 0 for none) or a margin_rate (share of the notional)")
    specs = fds.futures_specs(daily, margins={r: m for r, m in explicit.items() if m is not None},
                              maintenance_margins=options["maintenance_margins"], warn_unmargined=False)
    chains = twf.add_futures(engine, table, specs, roots=found, on_margin_call=options["on_margin_call"],
                             at_expiry=options["at_expiry"])
    margin_rules = {}
    for root in found:
        if explicit[root] is None:
            rate = _root_rate(rates, root)
            margin_rules[root] = _margin_by_rate(chains[root], table, specs[root].multiplier,
                                                 float(rate), float(options["maintenance_ratio"]),
                                                 daily.attrs.get("pwb_entry_dates"))
        else:
            margin_rules[root] = {"rule": "fixed" if explicit[root] else "none",
                                  "initial": float(explicit[root] or 0.0)}
    spreads = _front_month_vintages()
    scheme = futures_spread_commission()
    rule = _rule(options)
    legs = {}
    for root in found:
        chain = chains[root]
        for symbol, feed in chain.feeds.items():
            engine.broker.addcommissioninfo(
                scheme(mult=specs[root].multiplier, schedule=spreads.get(root), data=feed), name=symbol)
        ranks = (held or {}).get(root)
        if ranks is None:
            cont = twf.continuous(table[table["root"] == root], rule=rule, adjust=options["adjust"], root=root)
            frame = _on_sessions(cont[["open", "high", "low", "close", "volume"]].astype(float), sessions)
            feed = twf.ContinuousData(dataname=frame)
            feed._pwb_future_root = root
            engine.adddata(feed, name=root)
            legs[root] = {"chain": chain, "spec": specs[root], "feed": feed, "rule": rule,
                          "contracts": len(chain), "cost_years": sorted(spreads.get(root, {})),
                          "margin": margin_rules[root]}
            continue
        rules, feeds = {}, {}
        for rank in ranks:
            rules[rank] = _rule(options, rank)
            cont = twf.continuous(table[table["root"] == root], rule=rules[rank], adjust=options["adjust"],
                                  root=root)
            frame = _on_sessions(cont[["open", "high", "low", "close", "volume"]].astype(float), sessions)
            feed = twf.ContinuousData(dataname=frame)
            feed._pwb_future_root = root
            feed._pwb_future_rank = rank
            engine.adddata(feed, name=leg_feed_name(root, rank))
            feeds[rank] = feed
        legs[root] = {"chain": chain, "spec": specs[root], "feed": feeds[ranks[0]], "feeds": feeds,
                      "rule": rules[ranks[0]], "rules": rules, "ranks": ranks,
                      "contracts": len(chain), "cost_years": sorted(spreads.get(root, {})),
                      "margin": margin_rules[root]}
    return legs


def _root_rate(rates, root) -> float:
    """The margin rate of ``root``: ``rates`` is one rate for every root, or a mapping that
    names some roots -- the others keep their default (``DEFAULT_MARGIN_RATES``, else
    ``DEFAULT_MARGIN_RATE``): ``{"GC": 0.05}`` leaves BTC, ETH and VX at 40 %."""
    if hasattr(rates, "get"):
        return float(rates.get(root, DEFAULT_MARGIN_RATES.get(root, DEFAULT_MARGIN_RATE)))
    return float(rates)


def _margin_by_rate(chain, table, multiplier: float, rate: float, maintenance_ratio: float,
                    entries=None) -> dict:
    """Give each contract of ``chain`` an initial margin of ``rate`` x its notional
    (``price x multiplier``) at the settlement of the day it enters the ranks the run
    trades (``entries``: ``{symbol: date}``, from the ``continuous`` table), or at its
    first settlement in ``table`` when the run has no such date (every listed contract of
    a root), and a maintenance margin of ``maintenance_ratio`` x that. A contract is
    listed a year or more before it is the nearby: its first settlement can be 3x the price
    it trades at, and a margin fixed there refuses orders no exchange would. The entry
    precedes any trade in the contract, so the margin reads nothing ahead. Tradewind fixes a contract's margins at its
    creation (``FutureContract``, frozen); they are set here, before the run."""
    if not 0 <= rate or not 0 < maintenance_ratio <= 1:
        raise ValueError(f"margin_rate {rate!r} >= 0 and maintenance_ratio {maintenance_ratio!r} in (0, 1]")
    rows = table[table["symbol"].isin([c.symbol for c in chain.contracts])]
    rows = rows.sort_values("date").dropna(subset=["close"])
    if entries:
        day = pd.to_datetime(rows["symbol"].map(lambda sym: entries.get(sym)))
        # from the entry day on; a contract with no entry date (or priced only before it) keeps
        # its first settlement
        late = rows[day.notna() & (rows["date"] >= day)]
        rows = pd.concat([late, rows[~rows["symbol"].isin(late["symbol"])]]).sort_values("date", kind="stable")
    first = rows.groupby("symbol", sort=False)["close"].first()
    unpriced, low, high = [], math.inf, 0.0
    for contract in chain.contracts:
        price = first.get(contract.symbol)
        if price is None or not math.isfinite(float(price)) or float(price) == 0:
            unpriced.append(contract.symbol)
            continue
        initial = rate * abs(float(price)) * float(multiplier)
        # FutureContract is a frozen dataclass: its own __post_init__ sets fields this way
        object.__setattr__(contract, "initial_margin", float(initial))
        object.__setattr__(contract, "maintenance_margin", float(initial * maintenance_ratio))
        low, high = min(low, initial), max(high, initial)
    return {"rule": "rate", "margin_rate": rate, "maintenance_ratio": maintenance_ratio,
            "initial_min": None if high == 0 else low, "initial_max": None if high == 0 else high,
            "unpriced_contracts": unpriced}


def _other_pivot(symbols, start, end, extend=True):
    import pwb.datasets as pwb_ds

    pivot = pwb_ds.get_pricing(symbol_list=symbols, fields=["open", "high", "low", "close", "volume"],
                               start_date=start.strftime("%Y-%m-%d"), extend=bool(extend))
    pivot.attrs.pop("pwb_routes", None)
    if end is not None:
        pivot = pivot[pivot.index <= pd.Timestamp(end)]
    return pivot[pivot.index >= start]


def _add_other_symbols(engine, symbols, pivot, sessions, start, enable_impact, extend=True,
                       crypto_fee=0.0):
    """The non-futures symbols, charged as ``run_strategy`` charges them."""
    from .backtest_engine import _apply_per_symbol_commissions
    from .feeds import ArrayPandasData

    closes = pivot.xs("close", axis=1, level=1)
    present = closes.notna()
    active_years = {s: set(present.index[present[s]].year) for s in present.columns}
    feeds = {}
    for symbol in pivot.columns.levels[0]:
        if symbol not in closes.columns:
            continue
        frame = _on_sessions(pivot[symbol].copy(), sessions)
        data = ArrayPandasData(dataname=frame)
        engine.adddata(data, name=symbol)
        feeds[symbol] = data
    schemes = _apply_per_symbol_commissions(
        engine.broker, symbols, start.strftime("%Y-%m-%d"), enable_impact=enable_impact, feeds=feeds,
        end_date=sessions.max(), active_years=active_years, **({} if extend else {"extend": False}),
        crypto_fee=crypto_fee,
    )
    return feeds, sum(1 for scheme in schemes.values() if scheme.p.platform_fee)


def run_futures_strategy(indicator_cls, indicator_kwargs, strategy_cls, strategy_kwargs, symbols, start_date,
                         cash, futures, futures_options=None, cerebro_kwargs=None, enable_impact=False,
                         extend=True, cash_rate=None, crypto_fee=0.0):
    """The futures path of ``run_strategy`` (see the module docstring)."""
    from ..engine import is_tradewind

    if not is_tradewind():
        raise RuntimeError(
            "futures= needs Tradewind (tradewind.futures, the default engine): unset PWB_ENGINE=backtrader "
            "or pwb.engine.select('tradewind') before importing pwb.backtesting")
    options = _options(futures_options)
    parsed = _parse_futures(futures)
    roots = [r for r, _ in parsed]
    held = {r: k for r, k in parsed if k is not None}
    if not roots:
        raise ValueError("futures: name at least one root")
    if held:
        _needs_ranks()
    symbols = [symbols] if isinstance(symbols, str) else list(symbols or [])
    clash = sorted(({leg_feed_name(r, k) for r, ks in held.items() for k in ks} | set(roots)) & set(symbols))
    if clash:
        raise ValueError(f"{clash} named in both symbols and futures: a root's feed is its futures signal series")
    tw, twf = _tw()
    engine = tw.Engine(**{"stdstats": False, **(cerebro_kwargs or {})})
    engine.broker.setcash(cash)
    daily, table = _futures_daily(roots, start_date, options, held)
    first = pd.Timestamp(daily["date"].min())
    start = max(pd.Timestamp(start_date), first)
    pivot = _other_pivot(symbols, start, options["end"], extend) if symbols else None
    sessions = pd.DatetimeIndex(sorted(set(pd.to_datetime(table["date"]))))
    if pivot is not None:
        # No session after the last futures price: past it a contract keeps a stale price, is never
        # rolled (no volume) and stops the run on its last trading date.
        last = sessions.max()
        late = pivot.index[pivot.index > last]
        if len(late):
            warnings.warn(f"futures prices end on {last.date()}: the run stops there, {len(late)} later "
                          f"session(s) of the other symbols are left out", stacklevel=2)
            pivot = pivot[pivot.index <= last]
        sessions = sessions.union(pivot.index)
    sessions = sessions[sessions >= start]
    legs = _add_futures_legs(engine, roots, daily, table, sessions, options, held)
    other, crypto_fee_symbols = (
        _add_other_symbols(engine, symbols, pivot, sessions, start, enable_impact, extend, crypto_fee)
        if symbols else ({}, 0)
    )
    cls = type(strategy_cls.__name__, (_FuturesLegs, strategy_cls),
               {"_pwb_legs": legs, "_pwb_cash_rate": cash_rate, "__module__": strategy_cls.__module__})
    engine.addstrategy(cls, total_days=len(sessions), indicator_cls=indicator_cls,
                       indicator_kwargs=indicator_kwargs, **(strategy_kwargs or {}))
    from .backtest_engine import FundingAudit

    engine.addanalyzer(FundingAudit, _name="funding")
    strategy = engine.run()[0]
    pbar = getattr(strategy, "pbar", None)
    if pbar is not None:
        # left open, BaseStrategy's bar is collected at interpreter exit on Tradewind, and
        # tqdm's __del__ there ends the process with a segmentation fault (Python 3.13)
        pbar.close()
    rollers = strategy._pwb_rollers or {}
    portfolio = engine.broker.portfolio
    fees = {root: float(sum(portfolio.total_fees[leg["chain"].feeds[c.symbol].security.id]
                            for c in leg["chain"].contracts)) for root, leg in legs.items()}
    roll_fees = {root: float(sum(o.executed.comm for r in roller.rolls for o in r.orders
                                 if o is not None and o.status == o.Completed))
                 for root, roller in rollers.items()}
    forced = [e for e in engine.broker.futures.expiries if e.forced]
    strategy.rollers = rollers
    strategy.futures_fees = sum(fees.values())
    strategy.roll_fees = sum(roll_fees.values())
    strategy.forced_closes = len(forced)
    report = {
        "roots": roots,
        "first_session": str(first.date()),
        "rule": repr(legs[roots[0]]["rule"]) if roots[0] in legs else None,
        "contracts": {r: leg["contracts"] for r, leg in legs.items()},
        "rolls": {r: len(x.rolls) for r, x in rollers.items()},
        "fees": fees,
        "roll_fees": roll_fees,
        "forced_closes": [str(engine.broker.securities[e.security].feed._name) for e in forced],
        "cost_years": {r: leg["cost_years"] for r, leg in legs.items()},
        "other_symbols": sorted(other),
    }
    if held:
        report["ranks"] = {r: list(k) for r, k in held.items()}
    funding = dict(strategy.analyzers.funding.get_analysis())
    strategy.funding_audit = funding
    cash_flows, same_book = _cash_flows.finish(strategy)
    status = _cash_flows.checked_status(int(funding.get("submitted", 0) or 0), cash_flows)
    funding["status"] = status
    exposure = strategy._pwb_exposure
    book = engine.broker.futures
    margin = {
        "account": "futures",
        "status": status,
        "rules": {r: leg["margin"] for r, leg in legs.items()},
        "max_initial_margin": exposure["max_margin"],
        "max_initial_margin_date": exposure["max_margin_date"],
        "max_initial_margin_to_nav": exposure["max_margin_to_nav"],
        "max_gross_notional": exposure["max_notional"],
        "max_gross_notional_to_nav": exposure["max_notional_to_nav"],
        "max_gross_notional_date": exposure["max_notional_date"],
        "refusals": {"initial_margin": int(funding.get("margin", 0) or 0)},
        "margin_calls": len(book.margin_calls),
        "on_margin_call": options["on_margin_call"],
    }
    borrow = {"short_borrow_bps": 0.0, "total": 0.0, "start_nav_share": 0.0, "bars": 0,
              "pending_at_end": 0.0, "short_names": 0, "day_count": "ACT/365",
              "note": "futures pay no borrow fee"}
    strategy.borrow_cost = 0.0
    strategy.crypto_fee_symbols = crypto_fee_symbols
    strategy.run_report = {"futures": report, "underfunded": False, "exposure_cap": 1.0, "attempts": 1,
                           "funding": funding, "margin": margin, "borrow": borrow,
                           "cash_flows": cash_flows, "same_book": same_book, "extend": bool(extend),
                           "input_revisions": _revisions.read_log(),
                           "dataset_pins": _revisions.pin_report()}
    _revisions.clear_log()
    paid = strategy._pwb_interest
    strategy.run_report["cash_interest"] = None if paid is None else {
        "rate": "series" if isinstance(cash_rate, pd.Series) else "tbill" if isinstance(cash_rate, str) else "constant",
        "account": "futures", "accrual": "annual rate / 252 per weekday bar, the rate of the bar's date",
        "total": float(paid.total), "start_nav_share": float(paid.total) / cash if cash else None,
        "bars": paid.bars, "first": paid.first, "last": paid.last,
    }
    if paid is not None:
        print(f"Cash interest: {paid.total:,.0f} on the account's cash, margins included")
    print("Futures: " + ", ".join(
        f"{r} {report['contracts'][r]} contracts, {report['rolls'].get(r, 0)} rolls, fees {fees[r]:,.0f}"
        f" (rolls {roll_fees.get(r, 0.0):,.0f})" for r in legs)
          + (f"; forced closes {report['forced_closes']}" if forced else ""))
    print("Futures margin: " + ", ".join(
        f"{k} {round(margin[k], 4) if isinstance(margin[k], float) else margin[k]}"
        for k in ("max_initial_margin_to_nav", "max_gross_notional_to_nav", "margin_calls"))
          + f", refusals {margin['refusals']['initial_margin']}/{funding.get('submitted', 0)} orders"
          + (", no margin posted on " + str([r for r, leg in legs.items() if leg["margin"]["rule"] == "none"])
             if any(leg["margin"]["rule"] == "none" for leg in legs.values()) else ""))
    if status == "not_checked":
        print("Warning: the strategy moved cash with add_cash and submitted no order: "
              "no margin check saw its book (status 'not_checked')")
    return strategy
