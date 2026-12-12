"""Cash a strategy moves with ``broker.add_cash``, and the same-book gross NAV.

**Why.** A strategy that books its P&L as cash (an intraday rule settled at the
close, a cost of switching charged by hand) submits no order: the broker's
checks -- the funding audit, the margin account -- see nothing, and their "0
refusals" is not a check that passed but a check that never ran. A cost booked
that way is not in the commissions either, so a gross NAV rebuilt from the
commissions misses it. 0.2.8 had no record of either (sharpefix5b, ORB).

**What is recorded.** ``run_strategy`` (both paths, futures included) wraps
``broker.add_cash`` on the run's broker. Every call the strategy makes is a
*flow*: counted, summed, split by sign, and -- with ``kind="cost"`` -- marked as
a cost::

    self.broker.add_cash(pnl)                       # a P&L flow, as before
    self.broker.add_cash(-fee, kind="cost")         # a cost: the gross adds it back

``kind`` is optional (``None`` and ``"pnl"`` are the same), so every strategy
written before it runs unchanged. The harness's own transfers (short borrow,
the point-in-time marks and settlements) bypass the wrapper and are not flows
of the strategy. ``run_report["cash_flows"]`` carries the counts.

**Timing.** An ``add_cash`` lands in the broker's cash at the end of the next
broker cycle, so a flow booked in ``next`` reaches the NAV on the *next* bar
(earlier only when the strategy asks the broker for a value of its feeds,
which lands the queue). The flow booked on the last bar never reaches the
NAV: ``pending_at_end``.

**Same-book gross.** Each NAV point of ``log_data`` gets a mark of the costs
that have reached it: commissions of the fills (``order.executed.comm``), the
short-borrow charges, and the ``kind="cost"`` flows, each counted only once it
has landed in the cash. Two gross NAVs follow from those marks:

* ``nav_gross_samebook`` -- net NAV + cumulative costs. The definition of the
  papers harness up to 0.2.10 (``same_book_costs.py``), kept so the archived
  figures can be reproduced. It adds the costs back *without reinvesting
  them*: once the costs are large against the NAV, the later returns are
  computed on a base that is too small (a gross below the net on a book that
  compounds a lot, a gross Sharpe inflated on one that does not).
* ``nav_gross_samebook_reinvested`` -- the reference: the costs of each day
  added back to that day's return, ``r_gross,t = r_net,t + (C_t - C_{t-1}) /
  NAV_net,t-1``, compounded from the first NAV. It is the NAV of the same
  orders, sized the same way, had the costs not been paid and the money been
  reinvested at the book's own return -- the economic gross. The formula is
  ``samebook_reinvested``, applicable to an archived pair of series.
"""
from __future__ import annotations

import math
from collections import deque

#: ``kind`` values ``add_cash`` accepts under ``run_strategy``.
FLOW_KINDS = (None, "pnl", "cost")

#: What a gross NAV is named after in the run report: the reference one.
SAMEBOOK_REFERENCE = "nav_gross_samebook_reinvested"


def _queue_length(broker) -> int:
    """How many ``add_cash`` requests are queued, not yet in the cash."""
    pending = getattr(broker, "_cash_addition", None)
    if isinstance(pending, (list, deque)):
        return len(pending)
    return 0


class _Ledger:
    """Every ``add_cash`` of a run in request order, and the fills' commissions."""

    __slots__ = (
        "flows", "total", "inflows", "inflow_total", "outflows", "outflow_total",
        "cost_flows", "cost_total", "requests", "cost_cum", "borrow_cum", "flow_cum",
        "commissions", "comm_refs", "marks", "landed", "last_flow_date",
    )

    def __init__(self):
        self.flows = 0            # the strategy's own add_cash calls
        self.total = 0.0
        self.inflows = 0
        self.inflow_total = 0.0
        self.outflows = 0
        self.outflow_total = 0.0
        self.cost_flows = 0
        self.cost_total = 0.0     # money paid as costs (a debit of 5 is a cost of 5)
        self.requests = 0         # every request queued, the harness's included
        self.cost_cum = [0.0]     # cost paid after n requests
        self.borrow_cum = [0.0]   # short borrow paid after n requests
        self.flow_cum = [0.0]     # the strategy's flows after n requests
        self.commissions = 0.0
        self.comm_refs = {}
        self.marks = []           # (date, commissions, borrow, add_cash costs) per NAV point
        self.landed = 0           # requests in the cash at the last NAV point
        self.last_flow_date = None

    def queued(self, cost: float = 0.0, borrow: float = 0.0, flow: float = 0.0) -> None:
        self.requests += 1
        self.cost_cum.append(self.cost_cum[-1] + cost)
        self.borrow_cum.append(self.borrow_cum[-1] + borrow)
        self.flow_cum.append(self.flow_cum[-1] + flow)


def install(strategy) -> None:
    """Start the ledger of ``strategy`` and wrap its broker's ``add_cash`` (once per broker)."""
    ledger = _Ledger()
    strategy._pwb_ledger = ledger
    broker = strategy.broker
    if getattr(broker, "_pwb_add_cash_raw", None) is not None:
        broker._pwb_ledger = ledger
        return
    raw = broker.add_cash
    broker._pwb_add_cash_raw = raw
    broker._pwb_ledger = ledger

    def add_cash(cash, kind=None):
        if kind not in FLOW_KINDS:
            raise ValueError(f"add_cash(kind={kind!r}): one of {FLOW_KINDS}")
        amount = float(cash)
        book = broker._pwb_ledger
        book.flows += 1
        book.total += amount
        if amount > 0:
            book.inflows += 1
            book.inflow_total += amount
        elif amount < 0:
            book.outflows += 1
            book.outflow_total += amount
        cost = 0.0
        if kind == "cost":
            book.cost_flows += 1
            cost = -amount
            book.cost_total += cost
        try:
            book.last_flow_date = strategy.datas[0].datetime.date(0).isoformat()
        except (IndexError, ValueError, AttributeError):
            pass
        book.queued(cost=cost, flow=amount)
        return raw(cash)

    broker.add_cash = add_cash


def harness_add_cash(broker, amount, borrow: bool = False):
    """``add_cash`` for the harness's own transfers: not a flow of the strategy.

    A short-borrow charge (``borrow=True``) is marked as a cost of the same book.
    """
    raw = getattr(broker, "_pwb_add_cash_raw", None)
    if raw is None:
        return broker.add_cash(amount)
    book = getattr(broker, "_pwb_ledger", None)
    if book is not None:
        book.queued(borrow=-float(amount) if borrow else 0.0)
    return raw(amount)


def on_order(strategy, order) -> None:
    """Record the commission an order has paid so far (a partial fill pays in steps)."""
    book = getattr(strategy, "_pwb_ledger", None)
    if book is None or order.status not in (order.Partial, order.Completed):
        return
    try:
        paid = float(order.executed.comm)
    except (TypeError, ValueError, AttributeError):
        return
    if not math.isfinite(paid):
        return
    before = book.comm_refs.get(order.ref, 0.0)
    if paid != before:
        book.commissions += paid - before
        book.comm_refs[order.ref] = paid


def mark(strategy) -> None:
    """After the strategy's ``next`` (or ``prenext``): one cost mark per NAV point it
    logged since the last mark."""
    book = getattr(strategy, "_pwb_ledger", None)
    log = getattr(strategy, "log_data", None)
    if book is None or not isinstance(log, list):
        return
    logged_before = len(book.marks)
    if len(log) <= logged_before:
        return
    landed = max(0, book.requests - _queue_length(strategy.broker))
    book.landed = landed
    cost = book.cost_cum[landed]
    borrow = book.borrow_cum[landed]
    for point in log[logged_before:]:
        book.marks.append((point.get("date"), book.commissions, borrow, cost))


def samebook_reinvested(net, gross_samebook) -> list:
    """The reinvested same-book gross from a net NAV and its not-reinvested gross.

    ``net`` and ``gross_samebook`` are the same dates' NAVs, as values or as
    ``[date, value]`` pairs (the archived ``<run>.json`` and
    ``<run>.samebook_gross.json``). The costs of day ``t`` are ``C_t = gross_t -
    net_t``; the gross starts at the first net NAV and compounds
    ``1 + (net_t - net_{t-1} + C_t - C_{t-1}) / net_{t-1}``. The result has the
    form of ``net``. A NAV at or below zero ends the series (NaN after it).
    """
    pairs = bool(net) and isinstance(net[0], (list, tuple))
    n = [float(x[1]) if pairs else float(x) for x in net]
    s = [float(x[1]) if isinstance(x, (list, tuple)) else float(x) for x in gross_samebook]
    if len(n) != len(s):
        raise ValueError(f"{len(n)} net NAVs for {len(s)} gross NAVs")
    if pairs:
        dates_net = [x[0] for x in net]
        dates_gross = [x[0] if isinstance(x, (list, tuple)) else None for x in gross_samebook]
        if any(g is not None and g != d for d, g in zip(dates_net, dates_gross)):
            raise ValueError("the net and gross series are not on the same dates")
    out = []
    g = math.nan
    for i, (value, gross) in enumerate(zip(n, s)):
        if i == 0:
            g = value
        else:
            prior = n[i - 1]
            if not prior > 0 or not math.isfinite(g):
                g = math.nan
            else:
                g *= 1.0 + (value - prior + (gross - value) - (s[i - 1] - prior)) / prior
        out.append(g)
    if pairs:
        return [[d, v] for d, v in zip(dates_net, out)]
    return out


def finish(strategy) -> dict:
    """``run_report["cash_flows"]``, and the two same-book gross NAVs on ``strategy``.

    Sets ``strategy.nav_gross_samebook`` and ``strategy.nav_gross_samebook_reinvested``
    (lists of ``{"date", "value"}``, like ``log_data``) and returns the report blocks
    ``(cash_flows, same_book)``.
    """
    book = getattr(strategy, "_pwb_ledger", None)
    if book is None:
        return None, None
    log = getattr(strategy, "log_data", None) or []
    cash_flows = {
        "flows": int(book.flows),
        "total": float(book.total),
        "inflows": int(book.inflows),
        "inflow_total": float(book.inflow_total),
        "outflows": int(book.outflows),
        "outflow_total": float(book.outflow_total),
        "sign": (
            "none" if not book.flows
            else "positive" if book.total > 0 else "negative" if book.total < 0 else "zero"
        ),
        "costs": {"flows": int(book.cost_flows), "total": float(book.cost_total)},
        "last_flow": book.last_flow_date,
        # booked after the last NAV point reached it: never in the NAV
        "pending_at_end": float(book.flow_cum[-1] - book.flow_cum[book.landed]),
        "costs_pending_at_end": float(book.cost_cum[-1] - book.cost_cum[book.landed]),
        "timing": "a flow booked in next() reaches the NAV on the next bar",
    }
    same_book = None
    if log and len(book.marks) == len(log):
        net = [float(p["value"]) for p in log]
        legacy = [v + c + b + k for v, (_, c, b, k) in zip(net, book.marks)]
        reinvested = samebook_reinvested(net, legacy)
        strategy.nav_gross_samebook = [
            {"date": p["date"], "value": v} for p, v in zip(log, legacy)
        ]
        strategy.nav_gross_samebook_reinvested = [
            {"date": p["date"], "value": v} for p, v in zip(log, reinvested)
        ]
        last = book.marks[-1]
        same_book = {
            "points": len(log),
            "commissions": float(last[1]),
            "borrow": float(last[2]),
            "add_cash_costs": float(last[3]),
            "total": float(last[1] + last[2] + last[3]),
            "reference": SAMEBOOK_REFERENCE,
            "legacy": "nav_gross_samebook (net + cumulative costs, not reinvested)",
            "final_net": net[-1],
            "final_gross_samebook": legacy[-1],
            "final_gross_samebook_reinvested": reinvested[-1],
        }
    else:
        # no NAV logged (a strategy that does not call BaseStrategy.next), or a log the
        # strategy rewrote: no gross rather than one on misaligned marks
        strategy.nav_gross_samebook = None
        strategy.nav_gross_samebook_reinvested = None
        same_book = {"points": len(log)}
        if log:
            same_book["error"] = f"{len(book.marks)} cost marks for {len(log)} NAV points"
    return cash_flows, same_book


def checked_status(submitted: int, cash_flows: dict | None) -> str:
    """Whether the broker's checks saw the book: ``"checked"`` when orders reached it,
    ``"not_checked"`` when none did and the strategy moved cash with ``add_cash`` (its
    P&L, its leverage, never went through a check), ``"no_orders"`` otherwise."""
    if submitted:
        return "checked"
    if cash_flows and cash_flows.get("flows"):
        return "not_checked"
    return "no_orders"
