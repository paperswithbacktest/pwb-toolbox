# Backtesting

This page ships with the package: `python -m pwb.docs backtesting` prints it.

## Choosing the engine

Every class in `pwb.backtesting` is built on one engine, bound when the package is imported: [Tradewind](https://github.com/paperswithbacktest/tradewind), the Apache 2.0 engine compatible with the backtrader API, by default since 0.1.56, or backtrader. Choose before the import, by precedence:

1. `pwb.engine.select("backtrader")` in code;
2. `PWB_ENGINE=backtrader` (or `tradewind`) in the environment, which switches a whole run without touching a strategy (`PWB_BACKTEST_ENGINE`, the name before 0.1.56, is read when `PWB_ENGINE` is not set);
3. the default, `tradewind`.

`PWB_ENGINE=backtrader` is the way back for one month after 0.1.56; backtrader stays installed with the package until then. The engine that was not chosen is never imported. On Tradewind, importing `pwb.backtesting` also makes the name `backtrader` resolve to Tradewind, so a strategy that does `import backtrader as bt` afterwards runs on the same engine; if backtrader was imported first, a warning says so (call `pwb.engine.use()` first, or set `PWB_ENGINE=backtrader`). A strategy that needs the engine module takes it from the package, `from pwb.backtesting import bt`, and runs on whichever was chosen; `pwb.backtesting.engine_name()` says which. Selecting after the import raises, rather than leaving half the classes on each engine.

## Example of trading strategy

`BaseStrategy`: Convenience strategy parent class that keeps a progress bar, records NAV history, exposes `is_tradable`, and returns the latest portfolio sizing.

`run_strategy`: High-level helper that pulls price data, wires a backesting engine, attaches the broker and strategy, and executes the backtest in one call.

```python
import numpy as np
import backtrader as bt
import pwb.backtesting as pwb_bt
import pwb.datasets as pwb_ds


# ────────────────────────────────────────────────────────────────
# 1.  SIGNAL
# ----------------------------------------------------------------
class DualMomentumSignal(bt.Indicator):
    """
    Per‑asset momentum signal (12‑month Rate‑of‑Change) plus a helper
    that the portfolio can call to obtain the whole allocation vector
    for the *current* bar.
    """

    lines = ("momentum",)
    params = (("period", 252),)  # ≈12 months of trading days

    def __init__(self):
        # Rate‑of‑Change over the period (use adjusted prices if your feed provides them)
        self.lines.momentum = bt.indicators.RateOfChange(
            self.data.close, period=self.p.period
        )

    # ----- helper ------------------------------------------------
    @staticmethod
    def build_weights(
        momentum_now: dict,
        asset_groups: list[list[str]],
        treasury_bill: str,
        momentum_threshold: float,
        leverage: float,
    ) -> dict[str, float]:
        """
        Returns dict {symbol: target weight}.  Weights sum to *leverage*.

        Implements *dual momentum* per Antonacci:
        pick the RS winner in each module *and* require its lookback return
        to exceed the T‑bill lookback return; otherwise allocate that module to T‑bills.
        """
        longs: list[str] = []
        tbill_slots = 0

        # dynamic absolute momentum hurdle = T‑bill momentum (fallback to provided threshold if NaN)
        tbill_mom = momentum_now.get(treasury_bill, np.nan)
        abs_hurdle = tbill_mom if not np.isnan(tbill_mom) else momentum_threshold

        # 1) Select the best performer in each group (relative momentum) with absolute check vs T‑bill
        for group in asset_groups:
            # Skip this group if any of its assets' momentum is still NaN
            if any(np.isnan(momentum_now.get(s, np.nan)) for s in group):
                continue

            perf_vals = [momentum_now[s] for s in group]
            max_perf = max(perf_vals)
            max_symb = group[perf_vals.index(max_perf)]

            if max_perf > abs_hurdle:
                longs.append(max_symb)
            else:
                tbill_slots += 1

        traded_slots = len(longs) + tbill_slots
        if traded_slots == 0:
            # Nothing to trade yet (e.g., early look‑back period)
            return {}

        # 2) Equal‑weight the *slots*; each module contributes exactly one slot
        slot_wt = leverage / traded_slots
        weights = {symb: slot_wt for symb in longs}

        if tbill_slots:
            weights[treasury_bill] = slot_wt * tbill_slots

        return weights


# ────────────────────────────────────────────────────────────────
# 2.  MONTHLY PORTFOLIO
# ----------------------------------------------------------------
class MonthlyDualMomentumPortfolio(pwb_bt.BaseStrategy):
    """
    Generic monthly rebalancing engine that asks the signal for a
    *dict of target weights* and then places the necessary orders.
    """

    params = (
        ("leverage", 0.9),
        ("period", 252),
        ("momentum_threshold", 0.0),
        ("asset_groups", None),  # list of lists (set below)
        ("treasury_bill", "BIL"),
        ("indicator_cls", None),
        ("indicator_kwargs", {}),  # kwargs forwarded to signal
    )

    def __init__(self):
        super().__init__()
        # build signals
        self.sig = {
            d._name: self.p.indicator_cls(d, period=self.p.period) for d in self.datas
        }
        self.last_month = -1

    # ----- helper ------------------------------------------------
    def _current_weights(self, use_prev_bar: bool = False) -> dict[str, float]:
        """
        Compute weight dict using momentum readings.
        If use_prev_bar=True, take momentum from [-1] (prior bar), which is what we want
        on the first bar of a new month to mimic 'month-end signal, trade next month'.
        """
        idx = -1 if use_prev_bar else 0
        momentum_now = {symb: self.sig[symb][idx] for symb in self.sig}
        return self.p.indicator_cls.build_weights(
            momentum_now=momentum_now,
            asset_groups=self.p.asset_groups,
            treasury_bill=self.p.treasury_bill,
            momentum_threshold=self.p.momentum_threshold,
            leverage=self.p.leverage,
        )

    # ----- main step --------------------------------------------
    def next(self):
        super().next()
        today = self.datas[0].datetime.date(0)
        if today.month == self.last_month:
            return  # only once per month
        self.last_month = today.month

        # Use prior bar's momentum when the month flips (month-end signal, trade next bar)
        tgt_wt = self._current_weights(use_prev_bar=True)

        # 1) Flatten anything that should now be zero.
        for d in self.datas:
            if d._name not in tgt_wt or tgt_wt[d._name] == 0:
                self.order_target_percent(d, target=0.0)

        # 2) Set targets for active assets
        for d in self.datas:
            wt = tgt_wt.get(d._name, 0.0)
            if wt != 0 and self.is_tradable(d):
                self.order_target_percent(d, target=wt)


def run_strategy():
    symbols = ["SPY", "EFA", "HYG", "LQD", "REM", "VNQ", "TLT", "GLD", "BIL"]

    strategy = pwb_bt.run_strategy(
        indicator_cls=DualMomentumSignal,  # per‑asset indicator
        indicator_kwargs={"period": 252},
        strategy_cls=MonthlyDualMomentumPortfolio,
        strategy_kwargs={
            "asset_groups": [
                ["SPY", "EFA"],  # equities: US vs EAFE+
                ["HYG", "LQD"],  # credit risk: high yield vs credit
                ["VNQ", "REM"],  # REITs: equity REIT vs mortgage REIT (per paper)
                ["TLT", "GLD"],  # economic stress: Treasuries vs gold
            ],
            "leverage": 0.9,
        },
        symbols=symbols,
        start_date="1990-01-01",
        cash=100_000.0,
    )
    return strategy


if __name__ == "__main__":
    strategy = run_strategy()
```

![Backtest result](../static/images/backtest-result.png)

### Funding, and names that leave a point-in-time universe

`run_strategy` first runs the strategy as written. If that run outgrew the account
(more than 2 % of its orders refused for margin, a debit beyond 1 % of the NAV, or
the NAV through zero), it runs it once more with the targets of
`order_target_percent` / `order_target_value` scaled down **on the bars that asked
for more long exposure than `max_leverage`** (default `0.99`: backtrader refuses a
100 % book plus its commission, a 99 % one trades). Short legs do not count, since
their sale funds them; orders by size, `buy`/`sell` and `close` are never scaled.

| Argument | Default | Meaning |
|---|---|---|
| `max_leverage` | `0.99` | Long exposure, as a share of NAV, above which a bar's targets are scaled. At most 1: backtrader refuses at execution any buy its cash does not cover. |
| `scaling` | `"bar"` | `"bar"` scales only the over-exposed bars. `"uniform"` divides the whole run by its peak, which keeps the shape of a book whose leverage is the strategy (managed volatility, betting-against-beta): returns shrink, the Sharpe ratio does not. |
| `debit_tolerance` | `0.01` | Debit, as a share of NAV, a run may show before it counts as underfunded. |
| `deleverage` | `True` | `False` keeps the run as published, refusals and all. |

What was applied is on the returned strategy: `strategy.exposure_cap` (smallest
scale sent with any target, `1.0` when untouched), `strategy.requested_long` and
`strategy.requested_gross` (peaks of what the book asked for), `strategy.funding_audit`
and `strategy.run_report`; the same summary is printed on one `Exposure: {...}` line.
Read `exposure_cap` before comparing returns across runs.

With `"sp500"` or `"liquid1000"` in `symbols`, `pit_exit` (default `"hold"`,
`PWB_PIT_EXIT` in the environment) says what happens to a name that leaves the
universe. With `"hold"`, the default, a position formed among the members is kept
until the strategy's next rebalancing bar and earns the name's **real** returns
meanwhile (marked through the cash to the real close of each bar, before the
strategy's `next`, so `broker.getvalue()` and the NAV carry it on that bar; the feed
and `position.size * data.close` still read the flat line); whatever the strategy still holds
in a non-member then is closed by the harness, and an order that opens, adds to or
flips a position in a non-member is refused (a sale passes). With `"liquidate"`
(0.1.43) the position is closed on the first bar outside, at the last member close,
and any other order on the name is refused (`order.Rejected`) until it is a member
again. `strategy.membership_audit` lists the refusals and closes. In both modes the
bars outside are flat in the feed and `is_member` / `BaseStrategy.is_tradable` answer
`False` on them, so screen on members to keep the book invested.

### Short borrow

Shorting a stock costs a borrow fee; by default the harness charges none.
`run_strategy(..., short_borrow_bps=50)` charges every short position held over a
night `|value| x 50 / 10 000 x calendar days / 365` (ACT/365, a Monday pays for the
weekend), out of the cash, at the end of each bar. `PWB_SHORT_BORROW_BPS` in the
environment sets the default for a whole campaign; `0` (the default) leaves the NAV
exactly as before the parameter existed. A charge reaches the NAV one bar after it is
booked. The total is `strategy.borrow_cost` and
`strategy.run_report["borrow"]` (`total`, `short_borrow_bps`, `start_nav_share`,
`bars`, `pending_at_end`, `short_names`), printed on one line whenever the book was short:

```
Short borrow: {"short_borrow_bps": 50.0, "total": 1843.12, "start_nav_share": 0.018431, "bars": 4512, "short_names": 311}
```

A `setcommission(interest=...)` of the strategy is not applied (the measured
per-symbol schemes replace a strategy's scheme), so this is the only borrow cost.

### Interest on the cash: `cash_rate`

Until 0.2.14 the harness paid nothing on the cash, so a book partly in cash, or long-short,
returned less than it would at a broker, and its Sharpe ratio above the bill
(`sharpe_excess`) was measured too harshly: the rate was subtracted from a return that
never earned it. Since 0.2.15 `run_strategy(..., cash_rate="default")` pays it, at the
3-month Treasury bill of `sharpe_excess` (`pwb.performance.load_short_rate`), on the same
accrual: the annual rate of the bar's date / 252 per weekday bar. A book wholly in cash
returns the bill on every bar and its `sharpe_excess` is exactly zero. `cash_rate="tbill"`
asks for the same thing explicitly (0.2.13).

The way back, to replay an archive of 0.2.14 or before: `run_strategy(..., cash_rate=None)`,
or `PWB_CASH_RATE=none` in the environment for a whole campaign. The NAV is then the one of
0.2.14 bit for bit.

Each bar, before the strategy's `next`, the cash held at the previous close is paid,
with `C` the broker's cash (short proceeds included) and `S` the value of the shorts:

| balance | rate |
|---|---|
| free cash `C - S`, positive | the bill |
| free cash `C - S`, negative (longs funded by the short proceeds, or a debit) | the bill + `cash_rate_debit_spread_bps` (default 0) |
| short proceeds `S` | `cash_rate_short_rebate` x the bill (default 1.0) |

At the defaults this is the bill on `C` itself. The rebate of 1.0 is the papers'
convention (a long-short return is long minus short, each leg above the bill); the
borrow fee is `short_borrow_bps`, charged apart; 0.0 is a retail account that pays
nothing on short proceeds. Under a Reg T margin account the broker already charges a
negative `C` its margin interest (`run_report["margin"]`), so only the debit the short
proceeds funded is charged here. The interest lands in the NAV of the bar; it is
neither a cost nor a flow of the strategy, so the same-book gross keeps it.

`cash_rate` also takes a constant annual rate in decimal (`0.04`) or a dated series.
Off (`None`, `0`, `"none"`, `False`) leaves the NAV of 0.2.14 bit for bit.
`PWB_CASH_RATE`, `PWB_CASH_RATE_SHORT_REBATE` and `PWB_CASH_RATE_DEBIT_SPREAD_BPS` set the
defaults for a whole campaign; the environment is read only when `cash_rate` is left at its
default.

Two cases where the default steps aside, and says so in `run_report["cash_rate"]`
(`resolved: None`, `reason_off`):

- **A strategy that credits the rate itself with `add_cash`** (about 67 published cards credit interest, about 290 call `add_cash` in all,
  GUIDELINES 6 bis). The harness finds the call in the bytecode of the strategy's classes and
  does not pay the rate a second time. The test is static: a strategy that calls `add_cash`
  for something else (a deposit) is also left without the harness's rate, and
  `cash_rate="tbill"` pays it anyway. A strategy whose every call says `kind="cost"` is paid
  (a financing charge on borrowed cash is interest, not a cost: do not declare it so). Passing `"tbill"` on a strategy that credits the rate
  itself counts it twice.

The futures path (`futures=`) is paid since 0.2.25, on the account's cash, margins included. A strategy that
builds its own engine pays it with `pwb.backtesting.CashInterest`: `self.interest = CashInterest()` in
`__init__`, `self.interest.step(self)` first in `next`. Both pay from the account's first move. Elsewhere,
`cash_rate_from="first_move"` does the same: a book whose data start late stays flat until its first trade,
instead of being measured on years of idle cash.

The accrual is per session bar (rate / 252), as `sharpe_excess` charges it: a calendar with
more sessions than the US one earns a little more than the annual rate, a sparser one
less; the excess return over the bill is zero either way. The journal:

```python
strategy.run_report["cash_interest"]
# {"rate": "tbill", "constant_rate": None, "setting": {...}, "short_rebate": 1.0, "debit_spread_bps": 0.0,
#  "account": "cash", "accrual": "...", "total": ..., "credit_cash": ..., "credit_short": ...,
#  "debit": ..., "start_nav_share": ..., "bars": ..., "first": "YYYY-MM-DD", "last": "...",
#  "mean_annual_rate": ..., "by_year": {"1990": {"credit_cash": ..., "credit_short": ...,
#  "debit": ...}, ...}}
```

printed on one `Cash interest: {...}` line. With it on at the default rebate (1.0) and
no debit, `sharpe_excess(nav)` (the default `exposure=1`) is the Sharpe ratio above the
bill of a book whose cash is paid like a broker's; at a lower rebate the short proceeds
earn less than the bill and the default `exposure=1` charges a long-short book too much
again; without the option, pass the book's mean net exposure as `exposure`.

Once an account is closed by the ruin stop (below), its cash earns nothing more: the
frozen NAV stays the ruin bar's.

### Interest on spot currencies: `fx_carry`

A pair of `Forex-Daily-Price` is a spot price: a backtest that holds it books the price change
only, when the holder of a currency also earns its short rate and pays the dollar's.
`run_strategy(..., fx_carry=True)` pays it; it is **off by default** (`PWB_FX_CARRY=1` in the
environment turns it on for a campaign).

Each bar, before the strategy's `next`, every currency position held at the previous close
earns the foreign short rate known at that close (`pwb.datasets.carry`), over the calendar days
since (ACT/365); a short position owes it. The dollar side is counted once:

| `cash_rate` | what `fx_carry` pays | dollar side |
|---|---|---|
| on (the default) | the foreign interest | the cash the position spent or raised, through `cash_rate` |
| off | the whole differential, the `carry` of `fx_carry_return` | charged by `fx_carry` |

The interest lands in the NAV of the bar; it is neither a cost nor a flow of the strategy. A pair
without a rate on a bar is paid nothing: read `uncovered` and `unpaid_bars` before trusting a run,
and keep such a currency out of the book.

A strategy that credits its currencies with `broker.add_cash` must drop that code first: with
`fx_carry=True` the interest would be counted twice, and a warning says so (the environment
variable leaves such a strategy alone). Moving from one to the other, the amounts are the same; they
reach the NAV one bar earlier, since an `add_cash` booked in `next` lands on the next bar. Refused
with `futures=`: the price of a currency future holds the differential.

```python
strategy.run_report["fx_carry"]
# {"total": ..., "foreign": ..., "dollar": 0.0, "dollar_side": "cash_rate", "start_nav_share": ...,
#  "by_symbol": {"AUDUSD": ...}, "sources": {"AUDUSD": ["AU1Y"]}, "uncovered": [],
#  "unpaid_bars": {}, "first": "...", "last": "...", "day_count": "ACT/365", "setting": {...}}
```

### Ruin: an account at or below zero is closed

A book that loses more than its capital -- a short leg through a squeeze, an
unbounded lever -- has a NAV at or below zero. Up to 0.2.12 both engines went on
trading that account, and every later daily return was a ratio of two numbers near
or below zero (catalogue NAVs printing -89 711 % or +187 757 % in a day). Since
0.2.13 `run_strategy` closes the account on the first bar whose NAV (the point the
strategy logs, `broker.getvalue()` at that bar's close) is zero or less, on both
engines alike:

- every open order is cancelled, those sent on that bar included, and nothing
  sent afterwards is accepted (`buy`/`sell`/`order_target_*` return `None`);
- each position counts at that bar's close, as the NAV already does (one with no
  price there counts zero); the strategy's `next` and its notifications are no
  longer called, and `get_latest_positions()` answers zero;
- `log_data` keeps one point per bar, each carrying the ruin bar's NAV: the
  series stops moving there. That NAV is the account's real value, zero or below;
  below zero, the book lost more than its capital (`negative: true`).

```python
strategy.run_report["ruin"]
# None while the NAV stayed above zero, else
# {"date": "2021-01-27", "nav": -3412.5, "nav_before": 18304.1, "frozen_nav": -3412.5,
#  "negative": true, "reason": "nav_at_or_below_zero", "stopped": true, "positions": 212,
#  "unpriced_positions": 0, "cancelled_orders": 9, "refused_orders": 0, "bars_frozen": 1190}
```

The NAV read is the point the strategy logs on the bar, or the broker's value when it
logs nothing on that bar (a strategy that never logs is still stopped and flagged, and
gets no points; one that logs every few bars gets a point on every bar after the ruin).
Every order submitted to the broker afterwards is rejected, its own too: Tradewind's Reg T
margin calls are switched off. The same-book cost marks stop with the NAV. When the
de-leveraging re-runs are on (`deleverage`, the default), they run without the stop, so
the scale they find is the one of 0.2.12; only the run returned, if ruined, is made once
more with the account closed (the same path up to the ruin bar).

A `Ruin: {...}` line is printed and the `solvency` check fails. `ruin_stop=False`
(or `PWB_RUIN_STOP=0` for a whole campaign) records the ruin (`stopped: false`, the
check still fails) and lets the run go on as before 0.2.13, to reproduce a past
measure. A run that never reaches zero is the run of 0.2.12, bit for bit. Not on
the futures path (`futures=`), nor for a strategy that builds its own `Cerebro` instead
of calling `run_strategy`.

### Margin account

US stocks and ETFs trade in a **Reg T margin account** by default (`margin="auto"`; a
panel with any other dataset -- crypto, forex, commodities, indices -- keeps the cash
account, Tradewind's `set_margin("cash")`). The cash account refuses a purchase the cash does
not cover at the open -- a fill whose price opened above the close it was sized on, a book
above 100 % long -- alone and whole, as Interactive Brokers does: the orders behind it are
checked against the cash really left, and the same open's sales count first (up to 0.2.6 a
refused purchase also refused every purchase behind it). A margin account funds it with a loan:

- an order the cash refuses is financed while the account stays within Reg T
  (`equity − 50 % × long − 50 % × short ≥ 0` after it, the sales of the same open counted:
  buying power = equity / 50 %, a short needing 150 %); beyond, it is refused with the
  cause `reg_t_limit`;
- a book under 25 % of its long value plus 30 % of its short value is cut pro rata (margin
  call);
- a debit pays interest each calendar day at the day's reference rate plus Interactive
  Brokers' IBKR Pro spread (+1.5 % to 100 000 USD, +1 % to 1 000 000, +0.75 % to
  50 000 000, +0.5 % above; ACT/360; floor 0.75 %); the USD reference is the effective
  federal funds rate of `All-Daily-Rates` (daily since 1954-07-01).

`margin="reg_t"` or `"cash"` forces the account (`PWB_MARGIN` in the environment for a
campaign); `margin_schedules={"USD": tradewind.margin.MarginSchedule(...)}` changes the
tiers, `margin_benchmark=` the reference rate (a `tradewind.margin.RateSeries`, a callable
or a constant). A debit is a loan, not an underfunded run: only the Reg T refusals count
against `margin_tolerance`. A run the cash account never refused and never left in debit is
the same run, bit for bit. The borrow fees of short positions (`short_borrow_bps`) are
unchanged. `strategy.run_report["margin"]`, printed on one line when the run borrowed:

```
Margin: {"account": "reg_t", "max_debit": 2113.4, "interest": 18.27, "days_in_margin": 41, "financed_orders": 12, "reg_t_refusals": 0, "margin_calls": 0}
```

### Exposure: the leverage of the paper

Since 0.2.15 a run is held to the leverage of the paper it reproduces (the catalogue's
convention of 13 Dec 2026). Declare the kind of book, and the paper's figure when it gives
one:

```python
strategy = run_strategy(..., book="long_short")                     # 1 + 1, the table's default
strategy = run_strategy(..., book="long_only", gross_exposure_cap=1.3)  # the paper says 130 %
strategy = run_strategy(..., book="overlay", gross_exposure_cap=1.0)    # notional: required
```

| `book` | long leg | short leg | gross |
|---|---|---|---|
| `"long_only"` | 1.0 | -- | 1.0 |
| `"long_short"` (dollar neutral) | 1.0 | 1.0 | 2.0 |
| `"market_timing"` | 1.0 | 1.0 | 1.0 |
| `"overlay"` | -- | -- | `gross_exposure_cap`, required |
| `None` (undeclared) | 1.0 | 1.0 | 2.0 |

`gross_exposure_cap` replaces the table's gross (each leg may then hold all of it);
`net_exposure_cap` bounds |long − short| when the paper does. Exposures are shares of the
NAV, every name valued at the bar's close once the bar's orders fill. At the end of each bar,
the orders that would take a leg, the gross or the net above its limit are **cut pro rata to
their increase** -- one factor per leg -- and nothing else: sales of longs, covers of shorts,
the harness's own closes and the orders of earlier bars are never touched, and a position the
prices carried above the limit is not sold. An order cut to nothing is cancelled. The limit
binds whatever the orders were sized on: a strategy that sizes on the buying power of a Reg T
account (`2 × cash`) is brought back to the NAV. Size on the NAV (`order_target_percent`,
`broker.getvalue()`), never on the cash or the buying power.

`strategy.run_report["exposure_rule"]` is the journal, printed on one line when a bar was
capped; `strategy.exposure_series` holds `(date, long, short, long sent, short sent)` of
each bar with orders:

```
Exposure rule: {"book": null, "long": 1.0, "short": 1.0, "gross": 2.0, "net": null, "source": "table", "bars_capped": 12, "bars_checked": 444, "orders_reduced": 31, "orders_cancelled": 4, "min_factor": 0.48, "max_requested_gross": 2.07, "first_capped": "2003-02-28"}
```

`exposure_rule="legacy"` (`PWB_EXPOSURE_RULE=legacy` for a campaign) checks nothing: the run
of 0.2.14 bit for bit, to replay an archived measure. A book that never goes above its
limits is the same run under both. `run_report["exposure_cap"]` keeps its meaning (the
smallest scale of the funding re-runs, a number). The futures path (`futures=`) is not
capped: its contracts post their own margins (`"not_applied": "futures"` in the journal).

Known limits (0.2.15): the rule checks the orders a strategy sends in `next`, `prenext` and
`notify_order`; bracket orders, orders placed in `next_open` under `cheat_on_open` and end-of-session
timers are not cut; neither are `Close` (market-on-close), `Limit` and `Stop` orders, which are not counted as filled (`orders_not_cut` counts those on a name the rule cut), so a book that enters by limit or close order is not held to its limit. The net limit cuts increases only: a sale that widens |net| is never cut, so `net_exposure_cap` is not a hard bound. One whole
share per name (at most 1 % of the NAV) is tolerated over a limit, the rounding of a rebalancing. The tolerance adds to every limit, `net_exposure_cap` included: with `net_exposure_cap=0.0` (allowed, a dollar-neutral paper) a net of 1 % passes.
`orders_not_cut` in the journal counts the orders the rule could not resize.

### Cash a strategy books itself: `add_cash`, and the same-book gross

A strategy may book P&L or a cost as cash, `self.broker.add_cash(x)`, without an order
(an intraday rule settled at the close, a switching cost). `run_report["cash_flows"]`
counts those flows (number, total, by sign, `pending_at_end`); they reach the NAV on the
next bar. When no order was submitted and flows exist, `run_report["funding"]["status"]`
and `run_report["margin"]["status"]` are `"not_checked"`: no check saw the book, whatever
its leverage. Mark a cost so the gross adds it back:

```python
self.broker.add_cash(pnl)                    # P&L, as before
self.broker.add_cash(-fee, kind="cost")      # a cost
```

Every NAV point carries the costs that have reached it -- commissions, short borrow,
`kind="cost"` flows -- and the run gives two gross NAVs of the same orders:
`strategy.nav_gross_samebook_reinvested`, the reference (each day's costs added to that
day's return, `r_gross = r_net + (C_t - C_{t-1}) / NAV_{t-1}`, compounded), and
`strategy.nav_gross_samebook` (net NAV + cumulative costs, not reinvested: kept to
reproduce archived figures; biased once the costs are large against the NAV).
`run_report["same_book"]` has the totals; `pwb.backtesting.samebook_reinvested(net,
gross)` converts an archived pair of series.

`run_strategy(..., extend=False)` reads observed prices only (`get_pricing(...,
extend=False)`): no proxy series before an ETF's listing, in the panel, the cost
schedule and the futures path. The default, `True`, is unchanged.

### Price filters: `data.nominal`

`data.close` is the close back-adjusted for every later split and dividend: AAPL on
2020-08-28 reads 120.96, for a share that traded at 499.23. Compared to a price level
(`>= 5` dollars, penny stocks, a sort on the share price) it keeps the future reverse
splits and drops the future winners. `run_strategy(..., nominal=True)` gives every feed a
`nominal` line, the price of the date (`nominal_close`, see `pwb.datasets.nominal`):

```python
def next(self):
    for d in self.datas:
        if d.nominal[0] < 5:      # not d.close[0]
            continue
```

Orders, fills and the NAV still use the adjusted prices, so the option changes nothing a
strategy does not read. The line is NaN for a name outside `Stocks-Daily-Price` (ETFs,
indices). On Tradewind it needs a release with feed lines
(`pwb.backtesting.feeds.FEED_EXTRA_LINES`); without it `nominal=True` stops before loading.

### Trading near the close: `decision_time`

The harness fills a market order at the next bar's open. A rule set by a close (internal bar
strength, a close reversal) therefore holds the next session and loses the night between that
close and the next open, often all of its return; filling at the same close
(`set_coc(True)`) reads the price it trades at, and the `execution` check fails it.
`run_strategy(..., decision_time="15:50")` cuts every daily bar at 15:50 from
`Stocks-1Min-Price`: open of the day, high and low of the regular-session minutes before
15:50, close = the last trade before 15:50. A market order sent in `next()` fills at that
close, and the NAV is marked there (a position held a day earns 15:50 to 15:50).

```python
strategy = run_strategy(..., symbols=["EWJ", "EWZ", "FXI"], start_date="2010-01-01",
                        decision_time="15:50")
strategy.run_report["decision_time"]
# {"time": "15:50", "first_bar": "2010-01-04", "cut_bars": ..., "bars_without_cut": ..., ...}
```

Nothing on the bar is later than the cut, so the `execution` check passes these same-bar
fills ("signal and fill at the 15:50 cut"). The fill is the last trade before the cut, not
the closing auction, and pays the name's measured half-spread as any fill. US stocks and
ETFs only (the names of `Stocks-Daily-Price` and `ETFs-Daily-Price`), from January 2010; the
bars before the first cut are dropped. `volume` is the volume traded up to the cut, in the
units of the daily `volume` (shares adjusted for every later split).

- **Daily data the strategy loads itself comes one session earlier.** The cut reaches
  the engine's feeds only; a series the strategy loads itself (`load_dataset`,
  `get_pricing`, e.g. the VIX or the S&P 500 close) holds the day's close, after the
  decision. During the run of a `decision_time` backtest, what those two functions hand to
  the strategy's code is lagged one session (`pwb.datasets.session_lag`): a daily series
  reads, on date *t*, the name's row of the session before; any other dated frame
  (quarterly figures, events) moves to the next business day; a `datetime` column of
  midnights counts as dates (the daily files stamped `datetime`); frames with a time of
  day (intraday bars, news) are left as they are and reported. The harness's own reads
  are not lagged. Daily data the script read before the engine loop (at import, or before
  `run_strategy` and passed in `strategy_kwargs`) never saw the lag: the `execution` check
  fails that run and every later `decision_time` run of the same script (the reads of the
  script that calls `run_strategy` and of the files of its strategy classes), and a runner
  can execute the whole script inside `pwb.datasets.lagged_daily_data()` to lag those
  reads too. A
  strategy whose code (the whole script, not only its classes) calls `load_dataset` or
  `get_pricing` warns; `run_report["decision_time"]["strategy_reads"]` counts the reads.
  Read the traded names from `d.high[0]`, `d.low[0]`, `d.close[0]`.
- **No cut, no fill.** A last trade older than `decision_max_staleness` minutes (default
  30), a day without minute bars, or a rejected adjustment factor leaves the day without a
  cut: the feed repeats the previous cut and every order sent on that bar is refused.
- **Half sessions.** A day on which no name trades at or after 13:00 closes at 13:00; the
  cut moves as far before it (15:50 becomes 12:50).
- **Adjustment.** The minute file is not split-adjusted: each day is rescaled by
  `daily open / first regular minute`, kept within 2 % of the median of the last ten
  (a dividend), snapped to a split ratio within 2 %, otherwise the day is rejected.
  Its volume is not split-adjusted either, and misses part of the consolidated volume:
  the minutes to the cut are converted by the median, over the ten days *before* the
  day, of `factor x daily volume / the minutes' whole-day volume`, divided by the
  day's factor. AAPL (2014 7-for-1, 2020 4-for-1) and NVDA (2021 4-for-1, 2024
  10-for-1) cross their splits without a jump in price or volume.
- **Period loading.** `load_period_years=N` reads the daily panel by period as without
  `decision_time`; the minute file is read one session at a time either way.
- **Names without minute bars.** A name of the panel with daily bars but not a single cut
  (no minute bar at all: 133 dated names of the S&P 500 point-in-time universe, such as
  `ACI_20160111`) leaves the panel, listed in `run_report["decision_time"]
  ["names_without_cut"]`. Up to 0.2.9 the first one stopped the run with a `TypeError`.
- **Time zone and cost.** Bars are stamped in New York time (checked on a real shard,
  `PWB_HUB_TESTS=1`). The file is one monthly shard (~350 MB each, downloaded once into
  the Hub cache), sorted by day: each month's shard is fetched once, then read one
  regular session (09:30-15:59) at a time, only that day's row groups, and reduced to one
  row per day and name (in whole minutes, without a string per bar) before the next day.
  Since 0.2.14 the read runs in child processes, three months each, which write each
  month's rows to a temporary folder and exit: the pages the reads freed die with them
  instead of staying in the run's resident memory (`PWB_DECISION_TIME_CHILD=0` reads in
  the run's process; a failed child falls back to it). A 15:50 run of a strategy on the
  S&P 500 point-in-time universe 2010-2026 peaks at 2.1 GB, 17 % above the same run
  without `decision_time` (1.8 GB; 3.5 GB in 0.2.13; 7.6 GB, then a crash, in 0.2.9).
  Same snapshots and NAV, bit for bit. **Known limit:** the strategy's own loading is on
  top, and `get_pricing` builds the `sp500` panel at ~4.2 GB when the prepared cache is
  cold, without `decision_time` as well. On 30 strategies (pilot 3, 14 Dec. 2026), 1 of
  the 50 `decision_time` arms that ran was stopped by the pilot's 4 096 MB limit (4 237 MB
  at the stop, 15:50): a strategy that loads its own `sp500` panel and peaks near 4 GB
  without `decision_time` (3 672 MB in its graded run, 4 258 MB in a warm-up run of the
  same code; its 16:00 arm peaked at 3 432 MB).

### Long-short by quantiles

`CrossSectionalQuantileSignal` ranks the whole universe once per bar and gives each
name `+1` (long quantiles), `-1` (short quantiles) or `0`;
`MonthlyLongShortQuantilePortfolio` trades it on the first session of each month,
equal weight, gross exposure `leverage`. Momentum 12-1 by deciles on the S&P 500,
point in time, with a 50 bp/yr borrow on the short leg:

```python
from pwb.backtesting import (
    CrossSectionalQuantileSignal,
    MonthlyLongShortQuantilePortfolio,
    run_strategy,
)

strategy = run_strategy(
    indicator_cls=CrossSectionalQuantileSignal,
    indicator_kwargs={"lookback": 252, "skip": 21, "quantiles": 10},  # close[-21] / close[-252] - 1
    strategy_cls=MonthlyLongShortQuantilePortfolio,
    strategy_kwargs={"leverage": 0.9},
    symbols=["sp500"],
    start_date="2000-01-01",
    cash=1_000_000.0,
    short_borrow_bps=50,
)
print(strategy.run_report["borrow"])
```

| Parameter | Default | Meaning |
|---|---|---|
| `lookback`, `skip` | `252`, `21` | the score is `close[-skip] / close[-lookback] - 1` |
| `quantiles` | `10` | groups of equal count, `0` the lowest score |
| `long_q`, `short_q` | highest, lowest | an int or a list of quantiles to go long / short |
| `score` | momentum | a callable `score(feed) -> float` reading `[0]` and negative indices only; NaN skips the name |
| `min_names` | `quantiles` | fewer scorable names than this: every signal is `0` |

A name is ranked only on bars where the strategy's `is_member` and `is_tradable`
say so, i.e. a member of the point-in-time universe of the day. The indicator reads the
other names' feeds, so it makes backtrader run bar by bar (`runonce=False`), and a run
with it is slower than a vectorised one. Under `pit_exit="hold"` a feed is flat while
the name is out of the universe: the window of a name that has just come back (or
just listed) may start on that flat price.

### Fees a strategy sets itself

Each symbol is charged its measured half-spread for the year of the bar. A strategy's
own `self.broker.setcommission(...)` can only make fills dearer: **each fill pays the
higher of the two**.

* A percentage scheme (`commission=0.001`, i.e. 0.1 %; `percabs=False` reads `0.1` as
  0.1 %) is a floor on the rate: `max(measured half-spread, requested rate)`. A request
  of 0, or below the measured spread, changes nothing.
* A per-unit scheme (`commtype=COMM_FIXED`, or a `margin`) competes fill by fill:
  `max(spread cost, fee x |size|)`. Its `margin`, `mult`, `stocklike`, `interest` and
  `leverage` are not taken (they would turn a stock into a future); they are listed
  as ignored.
* `name="<symbol>"` applies to that symbol only; each call replaces the previous one.

What was applied is in `strategy.run_report["commission_policy"]` and on one
`Commission policy: {...}` line. `run_strategy(broker_kwargs={"commission": x})` still
replaces the measured schemes altogether.

### Commission on crypto: `crypto_commission_bps`

A crypto platform bills a commission on top of the spread. `run_strategy(...,
crypto_commission_bps=18)` adds it to the half-spread of every name of
`Cryptocurrencies-Daily-Price`, on each side, as a share of the traded value. The default
is 18 basis points; releases up to 0.2.26 charged none.

| platform, 2 January 2027 | first tier | further tiers |
|---|---|---|
| [Interactive Brokers](https://www.interactivebrokers.com/en/pricing/commissions-cryptocurrencies.php) | 0.18 % up to USD 100,000 a month, USD 1.75 minimum per order (at most 1 % of the trade) | 0.15 % to USD 1,000,000, 0.12 % above |
| [Kraken Pro](https://www.kraken.com/pro/fees) | 0.40 % maker, 0.80 % taker | 0.22 % / 0.38 % from USD 10,000 a month, 0.12 % / 0.25 % from USD 100,000, 0.06 % / 0.18 % from USD 1,000,000 |

The Kraken rates were read on its page. The Interactive Brokers page refuses automated reading: its
rates come from the text a search engine quotes, so check them there. 18 bp is the ordinary client of the cheaper of the two. The minimum per order is not
modelled: it matters below USD 1,000 an order. Many papers take 10 bp: pass the paper's own
figure to reproduce it.

- `crypto_commission_bps=0`, or `PWB_CRYPTO_COMMISSION_BPS=0` in the environment for a whole
  campaign, is the way back: the run of 0.2.26 bit for bit.
- A commission given in `broker_kwargs` is charged as is, with nothing added.
- A commission the strategy sets with `broker.setcommission` is compared with half-spread +
  platform commission, and the higher of the two is paid, never their sum.

`strategy.run_report["crypto_commission"]` holds `bps`, `source` and the number of `symbols`
it was added to.

### Replaying a run: dataset revisions

A dataset of the Hub is a git repository, and each republication a commit. A card archived
last month does not replay to the cent if a table it reads has been revised since, and
nothing in a NAV says which commit it was computed on. Two additions answer that.

**The journal.** `strategy.run_report["input_revisions"]` is `{dataset: commit sha}` for every
Hub dataset read since the process started or the previous `run_strategy` returned: the
prices, the fundamentals the strategy loads itself, the cost tables, the universe. The
summary prints it on one line, and a card stores it with its NAV:

```
Input revisions: {"Stocks-Daily-Price": "…", "Stocks-Quarterly-IncomeStatement": "523816a27f6e…", …}
```

A value of `None` is a read at a revision no hash names (the subscriber API, when the Hub's
index could not be consulted).

**The pins.** To replay on older commits, pass them to the run:

```python
strategy = run_strategy(
    ..., dataset_revisions={"Stocks-Quarterly-IncomeStatement": "6feec987",
                            "Stocks-Quarterly-BalanceSheet": "09ec9735"})
```

or set the environment variable, which also pins the `load_dataset` and `get_pricing` calls a
strategy makes itself, so an archived card is replayed without editing it:

```
PWB_DATASET_REVISIONS="Stocks-Quarterly-IncomeStatement=6feec987,Stocks-Quarterly-BalanceSheet=09ec9735"
```

- A revision is a commit hash or a prefix of at least seven hexadecimal digits that names one
  commit; the argument wins over the variable for the same dataset. `paperswithbacktest/` in
  front of the name is accepted.
- A dataset that is not listed is read at its latest commit, as before.
- A revision found neither in the Hub cache nor on the Hub, a prefix of two commits, or a
  malformed value raises `DatasetRevisionError`. A pin never falls back to the latest commit,
  not even for the cost tables, which otherwise degrade to Roll when unreadable.
- A prefix is looked for among the snapshots of the Hub cache first, so a replay offline
  (`PWB_HF_OFFLINE=1`) works on the commits already downloaded. Otherwise the Hub is asked for
  the commit's file list, and only the shards of the window (`load_period_years`, `start` and
  `end`) are downloaded, at that commit. A gated dataset uses the token the loader already uses.
- Through the subscriber API (`PWB_API_KEY`) the file list is asked at the pinned commit and
  must come back at it; the Hub's metadata names the commit's files. A subscriber whose
  Hub access cannot read that metadata (no `HF_ACCESS_TOKEN` on a gated dataset, `PWB_HF_OFFLINE`)
  gets `DatasetRevisionError`, never the latest commit; a prefix is also resolved against
  the Hub's commit list, so without a token it must name a commit already in the cache.
- `run_report["dataset_pins"]` gives `requested`, `unused` (pins no load read: a mistyped name
  would otherwise read the latest commit unnoticed, and a warning is printed) and `mismatched`.
- A pinned run has its own entries in the prepared-data cache, keyed on the commit.

When an archived card no longer replays, run it with the commits stored in its
`input_revisions`: if the NAV comes back, the data moved; if not, the code did.

### Checks

Every `run_strategy` computes five checks, like a CI run, and attaches them to the
strategy it returns as `strategy.checks` (also `strategy.run_report["checks"]`), with
one `Checks: lookahead pass, universe pass, execution pass, costs pass, solvency pass (3 ms)` line:

```json
{"computedBy": "harness", "toolboxVersion": "0.1.49", "computedAt": "2026-11-12T10:00:00Z",
 "items": [{"id": "lookahead", "status": "pass", "summary": "no future data read", "detail": {}},
           {"id": "universe", "status": "pass", "summary": "point-in-time sp500, 1375 names, 531 delisted included", "detail": {}},
           {"id": "execution", "status": "pass", "summary": "signal at close, fill at next open", "detail": {}},
           {"id": "costs", "status": "pass", "summary": "955 of 955 traded names at measured spread (100% of traded value)", "detail": {}},
           {"id": "solvency", "status": "pass", "summary": "NAV stayed above zero", "detail": {}}]}
```

| check | fail | warn |
|---|---|---|
| `lookahead` | the code reads future data: a positive index on a feed (`self.data.close[1]`), quarterly fundamentals merged without a reporting lag, an anchored offset that rolls into the current period (`d - MonthBegin(1)`) | a pattern that needs a reader (`shift(-n)`, a `MonthEnd(1)` correct only on a month end...), or the code could not be found |
| `universe` | -- | a fixed list of single stocks (or of three coins or more) replayed over 5 years or more: today's survivors |
| `execution` | an order filled on the bar whose data produced it (cheat-on-close, cheat-on-open) | nothing was filled; or an `order_target_*` sent on a name that already had an open order on the same bar (see below) |
| `costs` | more than 20 % of the traded value of stocks and ETFs charged the default floor instead of a measured spread | more than 5 % of it; or a flat commission set by the strategy; or a book that held short positions with `short_borrow_bps=0` ("short leg carries no borrow cost") |
| `solvency` | the NAV reached zero or less (`run_report["ruin"]`, see "Ruin" above): the summary gives the date, the NAV and whether the account was closed there | -- |

The rules and thresholds are in `pwb/backtesting/checks.py`; the look-ahead
analysis is `pwb/backtesting/lookahead.py` (also `python -m
pwb.backtesting.lookahead strategy.py`). A check never stops a backtest: one
that cannot run is reported as `warn` with the reason. `PWB_HARNESS_CHECKS=0` in the
environment switches them off. When the book held short positions, the `costs`
detail carries `shortBorrowBps`, `shortBorrowCost`, `shortBorrowStartNavShare` and
`shortNames`, and its summary ends with `short borrow 50 bp/yr (1,843 paid)` or
`short leg carries no borrow cost`.

backtrader sizes `order_target_*` on the position as it stands, blind to orders not
yet filled: a second order on a name in the same bar (`close()` then
`order_target_size(d, 0)`, two cohorts that each retarget the name) is computed as if
the first did not exist, and both are executed -- the position doubles or flips. The
harness still executes them, but counts them in `strategy.same_bar_orders` /
`run_report["same_bar_orders"]` (`orders`, `targets`, `symbols`, `bars`, `first`,
`examples`), prints a `Warning: same-bar orders: ...` line, and the `execution` check
warns when a target was among them. Send one order, or one target, per name and bar.

Post the block unchanged with the run's results:
`requests.post(".../api/v1/me/strategies/{slug}/results", json={..., "checks": strategy.checks})`.

### Option contracts

Option contracts are not price feeds of the harness: an option strategy keeps its own
book, reads it from `Options-Daily-Price` with `load_option_chain`, and fills at the
close. The cost of a fill is half the quoted spread, in dollars, from
`Options-Yearly-TransactionCostParams`:

```python
from pwb.backtesting import options_half_spread, options_cost_breakdown, option_volume_tier

tier = option_volume_tier(mean_daily_option_volume)          # 0 (<1k contracts) to 4 (>1M)
otm = strike / spot if call else spot / strike
cost = 100 * options_half_spread(price, otm, tier=tier, underlying="SPY", year=2018)
options_cost_breakdown(price, otm, tier=tier, underlying="SPY", year=2018)
# OptionCost(half_spread=..., source='extrapolated', year=2026, segment='underlying', method='measured')
```

The half spread depends on the option's price (eight bands), its distance to the money
(within 10 % or beyond) and the underlying: its own row for the 50 underlyings with the
largest option volume (`FB` reads `META`'s), its liquidity tier otherwise. It never
exceeds the price. A year the table has not measured takes the nearest measured year
and says so (`source="extrapolated"`). The table is read once per process; there is no
estimate to fall back to, so an unreachable table raises rather than trading for free.

### Futures contracts

`run_strategy(..., futures=["GC", "BZ"])` trades real contracts of `Futures-Daily-Price`
(Tradewind only, the default engine), and the card keeps its usual shape:

```python
class EmaCrossover(pwb_bt.BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.cross = {d._name: bt.indicators.EMA(d.close, period=20) - bt.indicators.EMA(d.close, period=50)
                      for d in self.datas}

    def next(self):
        super().next()
        for d in self.datas:
            self.order_target_percent(d, 0.45 if self.cross[d._name][0] > 0 else 0.0)

strategy = pwb_bt.run_strategy(None, {}, EmaCrossover, {}, symbols=[], start_date="1990-01-01",
                               cash=10_000_000, futures=["GC", "BZ"])
```

Each root is **one feed named after it**: the ratio-adjusted series of the contract the
roll rule holds, for signals (it was never quoted: it is never traded). An order on that
feed -- `order_target_percent`, `order_target_value`, `order_target_size`, `buy`, `sell`,
`close` -- becomes a number of whole contracts (the notional `price x multiplier` of the
contract held, to the nearest contract), held by a `tradewind.futures.Roller`: rolled on
volume through the root's liquid cycle (gold: February, April, June, August, October,
December; `tradewind.futures.LIQUID_CYCLES`), each roll two orders. Every futures fill
pays the front-month half-spread of the root and of the bar's year
(`Futures-Yearly-FrontMonthCostParams`, nearest year when one is missing, the floor for a
root the table lacks). `self.getposition(feed).size` is the number of contracts held.
The contracts are those the rolled series hold at ranks 1 and 2 (`add_futures(...,
ranks=(1, 2))`), hidden from `self.datas`; other `symbols` trade as usual from the first
futures session (April 2017). `futures_options` sets `roll` (`"volume"`, `"date"` or a
rule), `days_before`, `cycle`, `ranks`, `adjust`, `at_expiry` (`"raise"`: a contract
held past its last trading date stops the run), `margins`, `margin_rate`,
`maintenance_ratio`, `end`. This path does not run the funding re-runs nor the
point-in-time guards. The strategy returned carries `rollers`, `futures_fees`,
`roll_fees`, `forced_closes` and `run_report["futures"]`.

Every contract posts a margin from cash (since 0.2.11): an initial margin of 10 % of its
notional on the day it enters the ranks the run trades (`margin_rate`; 40 % for the bitcoin, ether and VIX
roots), a maintenance margin of 90 % of that
(`maintenance_ratio`). An opening order the cash cannot margin is refused; an equity
under the book's maintenance margin is a margin call that cuts the positions pro rata.
`margins` (per contract, or `{root: number}`) replaces the rate for the roots it names,
`margins=0` posts none (the behaviour up to 0.2.10: any notional, nothing refused).
`run_report` carries `funding`, `margin` (`account: "futures"`, `max_initial_margin_to_nav`,
`max_gross_notional_to_nav`, `refusals`, `margin_calls`) and `borrow` (`total: 0`).

A root named `{"root": "CL", "ranks": (1, 2)}` is held in each rank at once: feed `"CL"`
for the first month, `"CL_2"` for the second (the same roll rule at rank 2,
`tradewind.futures.RollOnVolume(rank=2)`), each traded and sized on its own contract, both
rolled by one `Roller` with a leg per rank (orders netted per contract). For calendar
spreads and gradual rolls; needs Tradewind with rank rules (spec/09 § 11).

#### Chains, listed contracts and costs, point in time

For research outside `run_strategy`, `pwb.datasets` rebuilds what a strategy
could know on each session:

```python
from pwb.datasets import load_futures_chain, load_futures_contracts

chain = load_futures_chain("CL", "2020-01-01", "2024-12-31", ranks=(1, 2),
                           roll_rule="volume", adjustment="none")
listed = load_futures_contracts("ES", as_of="2023-06-30")
```

`load_futures_chain` gives one row per date and rank: the contract held (rolled by the
same Tradewind rule a `Roller` trades, decided at the previous close, among contracts
already listed), its prices (`adjustment="ratio"` or `"difference"` for signals; the raw
settlement stays in `price`), its maturity rank on the session and its cost:
`half_spread_bps` and `cost_per_contract` (currency per contract and side) from
`Futures-Yearly-MaturityRankCostParams` (`costs="rank"`, default), the contract's own row
of `Futures-Yearly-TransactionCostParams` (`costs="contract"`) or
`Futures-Yearly-FrontMonthCostParams` (`costs="front"`), a missing row falling back to the
next of these. A cost row is used only from its `available_from` date: a 2023 session pays
the 2022 figures at best. `load_futures_contracts` lists the contracts whose first trade
date is reached at `as_of`, without the columns only known afterwards (`last_session`,
`n_sessions`, `total_volume`; `realised=True` keeps them).


## List of strategies

Samples of Papers With Backtest strategies:

| **Strategy Name** | **URL** | **Description** |
|---|---|---|
| Relative Strength Strategies for Investing | https://paperswithbacktest.com/strategies/relative-strength-strategies-for-investing | Ranks assets by recent outperformance and tilts toward leaders. |
| Optimal Momentum: A Global Cross-Asset Approach | https://paperswithbacktest.com/strategies/optimal-momentum-a-global-cross-asset-approach | Cross-asset momentum framework to allocate across global markets. |
| Opposing Seasonalities in Treasury vs Equity Returns | https://paperswithbacktest.com/strategies/opposing-seasonalities-in-treasury-versus-equity-returns | Exploits offset seasonal patterns between stocks and Treasuries. |
| Momentum Effects in Country Equity Indexes | https://paperswithbacktest.com/strategies/momentum-effects-in-country-equity-indexes | Country-level equity momentum rotation. |
| Does Trend Following Work on Stocks? | https://paperswithbacktest.com/strategies/does-trend-following-work-on-stocks | Tests simple trend rules on individual equities. |
| Two Centuries of Trend Following | https://paperswithbacktest.com/strategies/two-centuries-of-trend-following | Long-horizon evidence for time-series momentum across assets. |
| The Volatility Effect: Lower Risk Without Lower Return | https://paperswithbacktest.com/strategies/the-volatility-effect-lower-risk-without-lower-return | Low-volatility tilt aiming for higher risk-adjusted returns. |
| Pairs Trading: Performance of a Relative-Value Arbitrage Rule | https://paperswithbacktest.com/strategies/pairs-trading-performance-of-a-relative-value-arbitrage-rule | Classic mean-reversion pairs trading. |
| Best Way to Trade Using the January Barometer | https://paperswithbacktest.com/strategies/what-s-the-best-way-to-trade-using-the-january-barometer | Calendar effect rule based on January returns. |
| Equity Returns at the Turn of the Month | https://paperswithbacktest.com/strategies/equity-returns-at-the-turn-of-the-month | Captures turn-of-month equity seasonality. |
| Payday Anomaly | https://paperswithbacktest.com/strategies/payday-anomaly | Exploits salary/payday related flow seasonality. |
| Fact, Fiction, and Momentum Investing | https://paperswithbacktest.com/strategies/fact-fiction-and-momentum-investing | Evidence-based momentum implementation across assets. |
| Do Momentum and Reversals Coexist? | https://paperswithbacktest.com/strategies/do-momentum-and-reversals-coexist | Combines intermediate momentum with short-term reversal. |
| Testing the Significance of Calendar Effects | https://paperswithbacktest.com/strategies/testing-the-significance-of-calendar-effects | Robustness tests on calendar anomalies. |
| Market Sentiment and an Overnight Anomaly | https://paperswithbacktest.com/strategies/market-sentiment-and-an-overnight-anomaly | Trades overnight edge conditioned on sentiment. |
| Betting Against Beta | https://paperswithbacktest.com/strategies/betting-against-beta | Low-beta long/short factor (BAB). |
| Paired Switching for Tactical Portfolio Allocation | https://paperswithbacktest.com/strategies/paired-switching-for-tactical-portfolio-allocation | Switches between two assets using trend/momentum signals. |
| Pairs Trading on International ETFs | https://paperswithbacktest.com/strategies/pairs-trading-on-international-etfs | Relative-value ETF pairs strategy. |
| Following the Trend | https://paperswithbacktest.com/strategies/following-the-trend | Multi-asset trend following baseline. |
| Time-Series Momentum | https://paperswithbacktest.com/strategies/time-series-momentum | Classical TSMOM across futures/indices. |
| A Quantitative Approach to Tactical Asset Allocation | https://paperswithbacktest.com/strategies/a-quantitative-approach-to-tactical-asset-allocation | TAA using simple momentum and risk screens. |
| Return Asymmetry in Commodity Futures | https://paperswithbacktest.com/strategies/return-asymmetry-in-commodity-futures | Trades commodities exploiting skew/asymmetry. |
| Portfolio Diversification Using VIX Options | https://paperswithbacktest.com/strategies/a-study-in-portfolio-diversification-using-vix-options | Uses VIX options as convex diversifiers. |
| Abnormal Returns with ETF Momentum/Contrarian | https://paperswithbacktest.com/strategies/abnormal-returns-with-momentum-contrarian-strategies-using-exchange-traded-funds | ETF momentum vs contrarian tilts. |
| Exploration of Long-Short ETF Momentum | https://paperswithbacktest.com/strategies/exploration-of-long-short-etf-momentum-strategies | Long-short momentum across ETF universe. |
| Consistent Trends with Strong Momentum RSI | https://paperswithbacktest.com/strategies/finding-consistent-trends-with-strong-momentum-rsi-for-trend-following-and-momentum-strategies | Combines RSI with trend filters. |
| Low Volatility Strategy: Can We Time the Factor? | https://paperswithbacktest.com/strategies/low-volatility-strategy-can-we-time-the-factor | Factor-timing approach for low-vol. |
| Market States and Momentum | https://paperswithbacktest.com/strategies/market-states-and-momentum | Regime-aware momentum allocation. |
| Presidential Partisan Cycles and Stock Returns | https://paperswithbacktest.com/strategies/presidential-partisan-cycles-and-the-cross-section-of-stock-returns | Trades political cycle effects. |
| Protective Asset Allocation (PAA) | https://paperswithbacktest.com/strategies/protective-asset-allocation-paa-a-simple-momentum-based-alternative-for-term-deposits | Downside-aware momentum rotation. |
| Seasonality, Trend Following & Mean Reversion in Bitcoin | https://paperswithbacktest.com/strategies/seasonality-trend-following-and-mean-reversion-in-bitcoin | Crypto seasonality plus trend/reversion. |
| Sector Rotation and Monetary Conditions | https://paperswithbacktest.com/strategies/sector-rotation-and-monetary-conditions | Rotates equity sectors by macro/monetary regime. |
| Stock Return Predictability and Seasonality | https://paperswithbacktest.com/strategies/stock-return-predictability-and-seasonality | Broad calendar/seasonal predictors. |
| The Low-Vol Anomaly in Equity Sectors Years Later | https://paperswithbacktest.com/strategies/the-low-volatility-anomaly-in-equity-sectors-years-later | Sector-level low-vol anomaly replication. |
| The Optimism Cycle: Sell in May | https://paperswithbacktest.com/strategies/the-optimism-cycle-sell-in-may | “Sell in May” timing rule variants. |
| Risk Parity, Momentum & Trend in Allocation | https://paperswithbacktest.com/strategies/the-trend-is-our-friend-risk-parity-momentum-and-trend-following-in-global-asset-allocation | Blends risk parity with momentum. |
| When to Own Stocks and When to Own Gold | https://paperswithbacktest.com/strategies/when-to-own-stocks-and-when-to-own-gold | Switches between equities and gold by trend. |
| Rethinking the Portfolio: Dynamic Hedging with Commodities | https://paperswithbacktest.com/strategies/rethinking-the-portfolio-dynamic-hedging-with-commodities | Uses commodities as dynamic hedges. |
| Risk Premia Harvesting Through Dual Momentum | https://paperswithbacktest.com/strategies/risk-premia-harvesting-through-dual-momentum | Dual momentum (absolute + relative). |
| Earnings Announcement Drift Strategy | https://paperswithbacktest.com/strategies/a-simple-but-well-performing-strategy-based-on-earnings-announcement-drift | Trades post-earnings drift effect. |
| Adaptive Asset Allocation: A Primer | https://paperswithbacktest.com/strategies/adaptive-asset-allocation-a-primer | Robust momentum/correlation-aware TAA. |
| Analysis of Trend-Following Systems | https://paperswithbacktest.com/strategies/analysis-of-trend-following-systems | Compares filters/params for trend systems. |
| Acceleration Strategies | https://paperswithbacktest.com/strategies/acceleration-strategies | Uses momentum acceleration signals. |
| Conservative Formula (India) | https://paperswithbacktest.com/strategies/anish-the-conservative-formula-evidence-from-india | Conservative investing rules in India. |
| Avoid Equity Bear Markets with Market Timing | https://paperswithbacktest.com/strategies/avoid-equity-bear-markets-with-a-market-timing-strategy | Defensive timing rules to sidestep bears. |
| Anomalies Enhanced: Higher-Freq Information | https://paperswithbacktest.com/strategies/anomalies-enhanced-the-value-of-higher-frequency-information | Adds higher-freq signals to classic anomalies. |
| Breadth Momentum & Vigilant Asset Allocation (VAA) | https://paperswithbacktest.com/strategies/breadth-momentum-and-vigilant-asset-allocation-vaa-winning-more-by-losing-less | Breadth-driven momentum with loss control. |
| Betting Against Correlation | https://paperswithbacktest.com/strategies/betting-against-correlation-testing-theories-of-the-low-risk-effect | Low-risk factor via correlation lens. |
| Update of “Loosening Your Collar” (QQQ Collars) | https://paperswithbacktest.com/strategies/an-update-of-loosening-your-collar-alternative-implementations-of-qqq-collars-credit-crisis-and-out-of-sample-performance | Option collar implementations on QQQ. |
| Decreasing Carbon Footprint Benchmarks | https://paperswithbacktest.com/strategies/building-benchmarks-portfolios-with-decreasing-carbon-footprints | Portfolio design with declining carbon intensity. |
| Buy-Side Competition and Momentum Profits | https://paperswithbacktest.com/strategies/buy-side-competition-and-momentum-profits | Momentum returns vs industry competition. |
| Fibonacci Retracements Tests | https://paperswithbacktest.com/strategies/can-returns-breed-like-rabbits-econometric-tests-for-fibonacci-retracements | Tests trading rules using Fibonacci levels. |
| Ownership Breadth & Capital Market Anomalies | https://paperswithbacktest.com/strategies/changes-in-ownership-breadth-and-capital-market-anomalies- | Links ownership breadth to anomaly strength. |
| Chronological Return Ordering | https://paperswithbacktest.com/strategies/chronological-return-ordering-and-the-cross-section-of-international-stock-returns | Return ordering effects across countries. |
| Comomentum: Inferring Arbitrage Activity | https://paperswithbacktest.com/strategies/comomentum-inferring-arbitrage-activity-from-return-correlations | Uses co-momentum/correlations as signals. |
| Credit-Informed Tactical Asset Allocation | https://paperswithbacktest.com/strategies/credit-informed-tactical-asset-allocation | TAA using credit spreads/indicators. |
| Cross-Asset Signals & Time-Series Momentum | https://paperswithbacktest.com/strategies/cross-asset-signals-and-time-series-momentum | Enhances TSMOM with cross-asset leads. |
| Constant Leverage Covering for Equity Momentum | https://paperswithbacktest.com/strategies/constant-leverage-covering-strategy-for-equity-momentum-portfolio-with-transaction-costs | Maintains target leverage with costs. |
| Cross-Asset Skew | https://paperswithbacktest.com/strategies/cross-asset-skew | Trades assets by skewness characteristics. |
| Crypto Factor Portfolios | https://paperswithbacktest.com/strategies/cryptocurrency-factor-portfolios-performance-decomposition-and-pricing-models | Factor construction/pricing in crypto. |
| Bitcoin Futures Expiration Dynamics | https://paperswithbacktest.com/strategies/cryptocurrency-market-dynamics-around-bitcoin-futures-expiration-events | Trades effects near BTC futures expiry. |
| Cross-Country Factor Momentum | https://paperswithbacktest.com/strategies/cross-country-factor-momentum | Momentum in factor returns across countries. |
| Dash for Cash: Month-End Liquidity | https://paperswithbacktest.com/strategies/dash-for-cash-month-end-liquidity-needs-and-the-predictability-of-stock-returns | Month-end liquidity-driven predictability. |
| Deutsche Bank (House Strategy) | https://paperswithbacktest.com/strategies/deutsche-bank | Reproduction of a DB-published allocation. |
| Do Fundamentals Drive Crypto Prices? | https://paperswithbacktest.com/strategies/do-fundamentals-drive-cryptocurrency-prices | Tests fundamental signals in crypto. |
| Diversity Investing | https://paperswithbacktest.com/strategies/diversity-investing | Allocates using diversity/dispersion metrics. |
| Does Sentiment Matter? | https://paperswithbacktest.com/strategies/does-sentiment-matter | Sentiment-driven allocation overlay. |
| Double-Bottom Country Trading | https://paperswithbacktest.com/strategies/double-bottom-country-trading-strategy | Pattern-based country ETF timing. |
| Equilibrium Index & Single-Stock Volatility RP | https://paperswithbacktest.com/strategies/equilibrium-index-and-single-stock-volatility-risk-premia | Volatility risk premia harvest. |
| Equity Sector Rotation via Credit RV | https://paperswithbacktest.com/strategies/equity-sector-rotation-via-credit-relative-value | Rotates sectors using credit relative-value. |
| New Stock Trading Rule: Higher Returns, Lower Risk | https://paperswithbacktest.com/strategies/evidence-on-a-new-stock-trading-rule-that-produces-higher-returns-with-lower-risk | Rule-based stock selection with drawdown control. |
| Equity Convexity & Unconventional Monetary Policy | https://paperswithbacktest.com/strategies/equity-convexity-and-unconventional-monetary-policy | Trades convexity effects around policy shifts. |
| FOMC Meetings & Stock Performance | https://paperswithbacktest.com/strategies/federal-open-market-comitee-meetings-and-stock-market-performance | Event-driven trading around FOMC. |
| Fact, Fiction, and Value Investing | https://paperswithbacktest.com/strategies/fact-fiction-and-value-investing | Evidence-based value factor construction. |
| Firm Complexity & Post-Earnings Drift | https://paperswithbacktest.com/strategies/firm-complexity-and-post-earnings-announcement-drift | Links PEAD strength to firm complexity. |
| Generalized Momentum & Flexible AA (FAA) | https://paperswithbacktest.com/strategies/generalized-momentum-and-flexible-asset-allocation-faa-an-heuristic-approach | Heuristic flexible allocation using generalized momentum. |
| Gold Price Ratios & Aggregate Stock Returns | https://paperswithbacktest.com/strategies/gold-price-ratios-and-aggregate-stock-returns | Uses gold/ratio signals to time equities. |
| Improve Commodity Momentum via Intra-Market Correlation | https://paperswithbacktest.com/strategies/how-to-improve-commodity-momentum-using-intra-market-correlation | Correlation-aware commodity momentum. |
| Growth, Trend Timing & Lethargic AA (LAA) | https://paperswithbacktest.com/strategies/growth-trend-timing-and-variations-lethargic-asset-allocation-laa- | Slow-moving allocation rules (LAA). |
| Geopolitical Sentiment via Google Trends | https://paperswithbacktest.com/strategies/insights-from-the-geopolitical-sentiment-index-made-with-google-trends | Macro risk sentiment indicator trading. |
| Interest-Rate Momentum Across Yield Curves | https://paperswithbacktest.com/strategies/interest-rate-momentum-everywhere-across-global-yield-curves | Momentum on global rates curves. |
| Investor Overconfidence & Security Market Line (China) | https://paperswithbacktest.com/strategies/investor-overconfidence-and-the-security-market-line-new-evidence-from-china | Behavioral tilt in Chinese equities. |
| Is Value Strategy Still Alive? (China A-Shares) | https://paperswithbacktest.com/strategies/is-value-strategy-still-alive-evidence-from-the-chinese-a-share-market | Value factor in China A-shares. |
| Know When to HODL/FODL (Crypto Factors) | https://paperswithbacktest.com/strategies/know-when-to-hodl-em-know-when-to-fodl-em-an-investigation-of-factor-based-investing-in-the-cryptocurrency-space | Factor investing in crypto assets. |
| Learning & Predictability via Technical Analysis | https://paperswithbacktest.com/strategies/learning-and-predictability-via-technical-analysis-evidence-from-bitcoin-and-stocks-with-hard-to-value-fundamentals | TA-based signals for BTC & hard-to-value stocks. |
| Long-Only Quality Strategy (India) | https://paperswithbacktest.com/strategies/implementing-a-systematic-long-only-quality-strategy-in-the-indian-market | Quality tilt implementation in India. |
| Long-Only Factor Portfolios in India | https://paperswithbacktest.com/strategies/long-only-factor-portfolios-in-india | Long-only factor exposures (India). |
| Long-Only Multi-Asset Momentum | https://paperswithbacktest.com/strategies/long-only-multi-asset-momentum-searching-for-absolute-returns | Absolute-return momentum across assets. |
| Liquidity Style of Mutual Funds | https://paperswithbacktest.com/strategies/liquidity-style-of-mutual-funds | Uses liquidity style as a predictor. |
| Market Power, Tech Shocks & Profitability Premium | https://paperswithbacktest.com/strategies/market-power-technology-shocks-and-the-profitability-premium | Profitability premium linked to market power. |
| Market Timing with Aggregate Accruals | https://paperswithbacktest.com/strategies/market-timing-with-aggregate-accruals | Macro accruals-based timing. |
| Market Timing with Aggregate & Idiosyncratic Vol | https://paperswithbacktest.com/strategies/market-timing-with-aggregate-and-idiosyncratic-stock-volatilities | Volatility metrics for timing equities. |
| Market Timing with Moving Averages | https://paperswithbacktest.com/strategies/market-timing-with-moving-averages | MA-based timing overlay. |
| Percent Accruals | https://paperswithbacktest.com/strategies/percent-accruals | Accruals-based stock selection. |
| Popularity: Bridge Between Classical & Behavioral | https://paperswithbacktest.com/strategies/popularity-a-bridge-between-classical-and-behavioral-finance | “Popularity” as unifying factor lens. |
| Predictable End-of-Month Treasury Returns | https://paperswithbacktest.com/strategies/predictable-end-of-month-treasury-returns | Trades EOM patterns in Treasuries. |
| Pure Momentum in Cryptocurrency Markets | https://paperswithbacktest.com/strategies/pure-momentum-in-cryptocurrency-markets | Pure absolute momentum in crypto. |
| Real-Time Profitability of Published Anomalies | https://paperswithbacktest.com/strategies/real-time-profitability-of-published-anomalies-an-out-of-sample-test | Out-of-sample anomaly replication. |
| REIT Momentum & Real Estate Mutual Funds | https://paperswithbacktest.com/strategies/reit-momentum-and-the-performance-of-real-estate-mutual-funds | Momentum within REITs/real estate funds. |
| Reversals & Returns to Liquidity Provision | https://paperswithbacktest.com/strategies/reversals-and-the-returns-to-liquidity-provision | Short-term reversal and liquidity premia. |
| Reversing the Trend of Short-Term Reversal | https://paperswithbacktest.com/strategies/reversing-the-trend-of-short-term-reversal | Conditions where reversal flips. |
| Scaling Up Market Anomalies | https://paperswithbacktest.com/strategies/scaling-up-market-anomalies | Capacity and scalability of anomalies. |
| Short-Term RS, Turnover & Week-High | https://paperswithbacktest.com/strategies/short-term-relative-strength-strategies-turnover-and-the-connection-between-winner-returns-and-the-week-high | RS strategy linked to week-high. |
| Skewness Preference Across Countries | https://paperswithbacktest.com/strategies/skewness-preference-across-countries | Investor skewness preference as signal. |
| Striking Oil—Another Puzzle | https://paperswithbacktest.com/strategies/striking-oil-another-puzzle | Oil-related anomaly in equities. |
| Tactical Allocation in Falling Stocks | https://paperswithbacktest.com/strategies/tactical-allocation-in-falling-stocks-combining-momentum-and-solvency-ratio-signals | Combines momentum with solvency ratios. |
| Tactical Asset Allocation & Commodity Futures | https://paperswithbacktest.com/strategies/tactical-asset-allocation-and-commodity-futures | Commodity futures within TAA. |
| Active vs Passive Smart Factors | https://paperswithbacktest.com/strategies/the-active-vs-passive-smart-factors-market-portfolio-or-both- | Smart beta vs market portfolio blend. |
| The Best Strategies for the Worst Crises | https://paperswithbacktest.com/strategies/the-best-strategies-for-the-worst-crises | Crisis-robust strategy comparison. |
| The Canary | https://paperswithbacktest.com/strategies/the-canary | Canary signals for defensive de-risking. |
| The Dividend Month Premium | https://paperswithbacktest.com/strategies/the-dividend-month-premium | Dividend-month seasonal edge. |
| The Fed Model & Expected Asset Returns | https://paperswithbacktest.com/strategies/the-fed-model-and-expected-asset-returns | Valuation timing using Fed Model. |
| The Conservative Formula: Quant Investing Made Easy | https://paperswithbacktest.com/strategies/the-conservative-formula-quantitative-investing-made-easy | Conservative (quality/low-risk) composite. |
| Small-Firm January Effect Persistence | https://paperswithbacktest.com/strategies/the-persistence-of-the-small-firm-january-effect-is-it-consistent-with-investors-learning-and-arbitrage-efforts | Tests small-cap January effect. |
| The Presidential Term: Is the Third Year the Charm? | https://paperswithbacktest.com/strategies/the-presidential-term-is-the-third-year-the-charm | Trades presidential-year effects. |
| The Other Side of Value: Gross Profitability Premium | https://paperswithbacktest.com/strategies/the-other-side-of-value-the-gross-profitability-premium | Profitability factor long/short. |
| The Seasonality of Bitcoin | https://paperswithbacktest.com/strategies/the-seasonality-of-bitcoin | Seasonal timing rules for BTC. |
| Price of Commodity Risk in Stocks & Futures | https://paperswithbacktest.com/strategies/the-price-of-commodity-risk-in-stock-and-futures-markets | Links commodity risk premia to equities. |
| Valuation of R&D Expenditures | https://paperswithbacktest.com/strategies/the-stock-market-valuation-of-research-and-development-expenditures | Trades firms’ R&D capitalization effects. |
| Time-Varying Global Dollar Risk in FX | https://paperswithbacktest.com/strategies/time-varying-global-dollar-risk-in-currency-markets | Dollar factor timing in FX. |
| Trading the Term Premium | https://paperswithbacktest.com/strategies/trading-the-term-premium | Duration/term-premium timing. |
| Trading Time Seasonality in Electricity Futures | https://paperswithbacktest.com/strategies/trading-time-seasonality-in-electricity-futures | Time-of-day/seasonal electricity futures. |
| US Sector Rotation with Fama-French Alphas | https://paperswithbacktest.com/strategies/us-sector-rotation-with-five-factor-fama-french-alphas | Sector rotation via factor alphas. |
| Volatility as an Asset Class: Holding VIX | https://paperswithbacktest.com/strategies/volatility-as-an-asset-class-holding-vix-in-a-portfolio | Allocates to VIX/vol as separate sleeve. |
| Follow the Smart Money: Relative Sentiment Timing | https://paperswithbacktest.com/strategies/want-smart-beta-follow-the-smart-money-market-and-factor-timing-using-relative-sentiment | Uses relative sentiment for market/factor timing. |
| What Is the Value of Financial News? | https://paperswithbacktest.com/strategies/what-is-the-value-of-financial-news | News-based signal construction. |
| Value and Momentum in Anomalies | https://paperswithbacktest.com/strategies/value-and-momentum-in-anomalies | Combines value & momentum across anomaly set. |
| Why Do US Stocks Outperform EM & EAFE? | https://paperswithbacktest.com/strategies/why-do-us-stocks-outperform-em-and-eafe-regions | Drivers of US equity outperformance. |
| When It Rains, It Pours: Multifactor in Good & Bad Times | https://paperswithbacktest.com/strategies/when-it-rains-it-pours-multifactor-asset-management-in-good-and-bad-times | Regime-aware multifactor allocation. |

## Modules

The backtesting package is composed of a few focused modules:

- `backtest_engine` – glue code that wires together universe selection,
  alpha models, portfolio construction and execution into a Backtrader run.
- `base_strategy` – common bookkeeping and helpers used by all provided
  strategies.
- `commission` – cost models for simulating broker commissions and spreads.
- `option_costs` – half bid-ask spread of a listed option, read from
  `Options-Yearly-TransactionCostParams`.
- `indicators` – reusable signal and technical indicator implementations.
- `optimization_engine` – genetic‑algorithm tooling for parameter searches.
- `portfolio` – utilities for combining the results of several strategies and
  producing performance reports.
- `strategies` – ready‑to‑use Backtrader `Strategy` subclasses.
- `universe` – helpers for building trading universes (e.g. most liquid symbols).


`pwb.backtesting.strategies` ships a collection of portfolio templates
with different rebalancing rules and signal expectations:

- **DailyEqualWeightPortfolio** – holds all assets with a long signal and
  allocates equal weight each day.
- **DailyLeveragePortfolio** – goes long with fixed leverage when the signal is
  1 and is otherwise flat.
- **EqualWeightEntryExitPortfolio** – opens equally‑weighted positions when an
  entry condition triggers and leaves existing winners untouched.
- **DynamicEqualWeightPortfolio** – event‑driven equal‑weight portfolio that can
  rebalance on any signal change or only when the set of long assets changes.
- **MonthlyLongShortPortfolio** – once per month allocates half of the leverage
  to longs and half to shorts based on a universe‑aware signal.
- **MonthlyLongShortQuantilePortfolio** – monthly rebalance that ranks assets
  by a per‑asset signal and goes long the strongest and short the weakest; pair
  it with `CrossSectionalQuantileSignal` (see "Long-short by quantiles").
- **MonthlyRankedEqualWeightPortfolio** – monthly equal‑weight portfolio with an
  optional ranking step and support for keeping only the top *N* assets.
- **QuarterlyTopMomentumPortfolio** – every quarter concentrates exposure in the
  single asset with the strongest recent momentum.
- **RollingSemesterLongShortPortfolio** – semi‑annual rebalancing template that
  accumulates long/short signals over six‑month windows.
- **WeeklyLongShortDecilePortfolio** – rebalances weekly and trades the top and
  bottom deciles of a signal distribution.
- **WeightedAllocationPortfolio** – turns user‑provided weights into integer
  share positions under a leverage constraint.