# Changelog

Earlier releases are described in their pull requests and on PyPI; this file starts
with 0.1.56.

## Unreleased

- `fx_carry_return` and `short_rates` cover ten more currencies: CHF, SEK, NOK, NZD, DKK, MXN, PLN, CZK, HUF and ILS,
  from the 3-month interbank averages of `All-Monthly-InterestRates`. The average of a month is used two calendar
  months after that month starts, so no future figure is read. The thirteen currencies already covered are unchanged. A
  call that passed one of the ten with `missing="nan"` or `"spot"` now gets a rate.
- New: `run_strategy(fx_carry=True)` pays the short rate of the currencies held in spot pairs. The dollar side is
  counted once, by `cash_rate` when it is on and by `fx_carry` otherwise. Off by default: no result changes.
- **Changes results.** `run_strategy` adds a platform commission to the half-spread of crypto names, 18 bp a side
  by default (the first tier of Interactive Brokers' crypto schedule). It charged the half-spread alone.
  `crypto_commission_bps=` sets it, `crypto_commission_bps=0` or `PWB_CRYPTO_COMMISSION_BPS=0` gives the former run.
  Nothing is added to a commission passed in `broker_kwargs`; one the strategy sets with `broker.setcommission` is
  compared with the total and the higher is paid. `run_report["crypto_commission"]` says what was added.
- `load_dataset` reads every published layout. A dataset of one table loads whatever its files are called
  (`Commodities-Monthly-CropReports`, `Commodities-Weekly-EnergyInventories`, `Portfolios-Monthly-AnomalyReturns`,
  where only the latest `releases/<id>/` is read). A dataset of several tables is read with `split=` (`"daily"`,
  `"holdings"`, `"themes"`, `"legacy/futures_only"`); without it, `SeveralTablesError` names them.
  `dataset_tables(path)` lists them. `split="contracts"` and `"open_interest"` load the small tables of
  `Options-Daily-Price`.
- Shards appended next to the numbered ones (`data/train-append-*`) are read: four `Stocks-Weekly-GovernmentContracts*`
  datasets gain their recent rows. Their publication dates are in `split="provenance"`.
- Rows without a `symbol` are still left out, now with a `MissingSymbolWarning` that counts them;
  `keep_missing_symbols=True` returns them. A table where no row has a symbol
  (`Stocks-Weekly-ClinicalTrialRegistry`, `Stocks-Weekly-CFPBComplaintRegistry`) is returned whole instead of empty.
- `Stocks-Daily-SecurityMaster` without `split` still returns its three tables in one frame, with a
  `MixedTablesWarning`; `split="data"`, `"price-series"` or `"security-entities"` reads one.
- Fix: through the API, `split="legacy/futures_only"` returned every table of the dataset instead of the one named.
- `start`/`end` bound the download of tables stored as one file per day (`themes/2024/2024-03-15.parquet`).

## 0.2.26 (2026-12-26)

- Fix: `run_strategy(symbols, futures=...)` stops at the last futures price, with a warning. It ran on to the last
  price of the other symbols: the contracts kept a stale price, were never rolled, and the run failed on their last
  trading date (`FutureExpiryError`).

## 0.2.25 (2026-12-26)

- `run_strategy(futures=...)` pays the short rate on the account's cash, margins included, at the default
  `cash_rate`. A futures position costs no money, so the collateral earns the bill; the path paid nothing and
  its Sharpe ratio above the short rate was too low. `cash_rate=None` gives the former run. An explicit value
  is obeyed there instead of refused.
- New: `run_strategy(cash_rate_from="first_move")` pays the interest from the first close at which the account has
  left its starting cash, so years without a position stay flat. The default (`"start"`) is unchanged; the futures
  path always pays from the first move.
- New: `pwb.backtesting.CashInterest`, the same payment for a strategy that builds its own engine.
- Fix: in a list that names dated instruments (`["AI", "FB_20220609"]`), a bare ticker is the company the index
  lists under it today. It was resolved by window, so an earlier holder of the ticker with more sessions replaced
  the recent company. A list of bare tickers alone is resolved as before.

## 0.2.24 (2026-12-25)

- Fix: `get_pricing(..., keep_single_level=True)` with one field names the columns after the symbols, as
  documented. It named every one of them after the field (`close`, `close`, `close`), so `prices["SPY"]`
  failed. With several fields the columns are still the fields.
- Fix: `nominal=True` and `nominal_factor` apply to a dated series (`CPST_20210421`, an earlier holder of a reused
  ticker) the splits its ticker had while it traded. They were left out, so its nominal price was the split-adjusted
  one: 205 series in the prices of 2026-12-08. Price filters on a universe that holds such series change for them.

## 0.2.23 (2026-12-25)

- Fix: a dated name asked for with a suffix (`"AMR_20120104.STK"`) next to its bare ticker (`"AMR.STK"`) is
  loaded as is. The two were folded into the one covering most of the window: the other left the book without
  an error, or a lookup by name failed. Books on a dated universe that suffix every name change slightly.
- `run_strategy` at the default cash rate: a strategy whose every `add_cash` call says
  `kind="cost"` is now paid the bill (it was left without it, as if it credited interest). Calls
  without `kind` behave as before.
- Fix: a strategy reaching `add_cash` through `getattr(broker, "add_cash")` was not detected and
  its interest was paid twice (two published cards). It is now left without the harness's rate.

## 0.2.22 (2026-12-21)

- `registry.push_returns(experiment, returns, commit=..., unit="total"|"excess")` and
  `python -m pwb.registry push-returns TITLE returns.csv [--unit excess] [--untried N]`: send a series of monthly
  returns as the next numbered version of an experiment (its title), with the commit hash of the code. Private to
  the account. `--from-run RUN_ID` sends the series, commit and name recorded for a run in the local journal
  (always `unit=excess`, the unit the registry records). The same series again is the same version. The site
  accepts it only once its `EXPERIMENT_SHEETS` switch is on (a 404 until then, reported as "switched off").
  Returns never appear in an error or in the output. Nothing changes for `registry.init` / `log` / `push`.

## 0.2.21 (2026-12-21)

- `run_report["funding"]` reports the exposure the book held: `mean_long`, `mean_short`, `mean_gross`
  (legs at each bar's close over that bar's NAV, averaged over every bar of the run) and `max_gross`.
  A book that trades a tenth of its capital now says so, whatever its target weights asked for.
  Reading only: the NAV, the orders and every other figure of the run are unchanged bit for bit.
- `run_strategy(whole_units=True)` (or `PWB_WHOLE_UNITS=1`): an order that names a fractional size
  (`order_target_size(d, nav * w / price)`, `buy(d, size=...)`) fills in whole units on everything but
  crypto. The position the order leads to is truncated toward zero, so a target below one share closes
  the position. Off by default: it changes the measurement (NAV, Sharpe, costs) of the strategies that
  size themselves, so turning it on for the catalogue means a remeasure. `run_report["whole_units"]`
  counts the orders changed and cancelled. `order_target_percent` and `order_target_value` were already
  whole: same run bit for bit.

## 0.2.20 (2026-12-20)

- `pwb.registry`: a run is declared for a question. `registry.init(..., question=ID)` and
  `python -m pwb.registry declare --question ID` refuse without one, and the message lists the open
  questions. `no_question=True` / `--no-question` declares a run that answers none: say it only
  when the user asks for it. The declaration sent to the site carries `question_id` (or
  `no_question`), and the site no longer takes a declaration with neither: update from 0.2.19
  to keep sending. Journals written before are read as they were.

## 0.2.19 (2026-12-20)

- `pwb.registry`: questions, their sub-questions and the runs that answer them
  (`registry.question(...)`, `python -m pwb.registry question ...`); `history` lists them first.
  They are sent to "My experiments" only with the new `send:` key `questions` (default `no`),
  where their status can also be changed by hand.

## 0.2.18 (2026-12-20)

`pwb.backtesting` is unchanged since 0.2.15.

- `pwb.registry`: `run.log(returns, benchmark=..., stress={name: returns})` and
  `run.check("costs" | "tradewind" | "paper", True)`, shown on "My experiments".
- `why` and `fails_if` are no longer sent, whatever `send:` says. Run names now are by default
  (new key `names`); `notes:` is ignored.
- The repository and sub-folder names are no longer sent by default (`repo_name`, `subfolder`).
- New `send:` key `series` (default `no`): the monthly returns of a run and of its benchmark are
  sent, for the charts of "My experiments". Without it no return series leaves your machine.

## 0.2.17 (2026-12-20)

`pwb.backtesting` is unchanged since 0.2.15.

- Fix: `load_dataset` on a dataset that publishes several generations (`WorldModel-Identifiers`,
  `WorldModel-Entities`, `WorldModel-Edges`) returned every generation stacked, each row repeated.
  It now reads the current one named by `manifest.json`. `all_generations=True` gives the previous
  behaviour. `pwb.world_model` already read the current generation.

## 0.2.16 (2026-12-19)

The local experiment registry (#158, #159, #160). `pwb.backtesting` is unchanged since 0.2.15: the
same run on the same data gives the same result.

- `pwb.registry` (new): a local registry of backtest experiments. Declare a run (question,
  failure criterion, config, data revisions, commit) before computing it, then log its excess
  returns: duplicate detection, alpha and correlation against a local book and the nearest run,
  and deflated Sharpe ratios at the account's trial count. CLI: `python -m pwb.registry`.
  Active only where a `.pwb/registry.yml` file exists; `run_strategy` records nothing. See
  `docs/registry.md`.
- `pwb.registry`: send the outbox to "My experiments" on the site with
  `python -m pwb.registry push`, or at each declaration and result with `sync: yes` in
  `registry.yml` (off by default). The key is read in `PWB_API_KEY`; HTTPS only; the body is the
  outbox file, unchanged; what could not be sent is kept and retried.
- `pwb.registry`: a declared verdict (`rejected`, `passed`, `inconclusive`) with
  `run.log(returns, verdict=...)` or `log --verdict`, and added once to a logged run that has
  none with `python -m pwb.registry verdict RUN_ID VERDICT`. The site must know the field to
  accept it.
- `PWB_API_KEY` no longer makes a read fail that works without it: when the API cannot serve
  it (a pinned revision, a refused key, an error) and there is a Hugging Face token
  (`HF_ACCESS_TOKEN`, `HF_TOKEN` or a login), the loaders read from the Hub and warn; an
  unpinned read is refused rather than served from an old local snapshot. Download errors no longer quote the key.
- `PyYAML` is now a declared dependency.

## 0.2.15 (2026-12-17): a book is held to the leverage of its paper

The catalogue's margin convention, decided on 13 Dec 2026: Reg T where it is defined (US
stocks and ETFs, as `margin="auto"` already chose since 0.2.8), sizing on the NAV, and the
exposure capped at the leverage the paper describes. Since 0.2.8 a Reg T account let a book
lever itself on its buying power (a published card went from 0.58 M$ to 2.93 M$) or take
margin calls on a 200 % book; the account now finances what the paper holds, no more.
0.2.14 is the `decision_time` memory release (#155).

- `run_strategy(book=None, gross_exposure_cap=None, net_exposure_cap=None,
  exposure_rule=None)`. `book`: `"long_only"` (gross 1.0), `"long_short"` (1.0 a leg, 2.0
  gross), `"market_timing"` (1.0 gross), `"overlay"` (`gross_exposure_cap` required), or
  `None` (1.0 a leg, 2.0 gross). `gross_exposure_cap` is the paper's figure when it gives
  one; `net_exposure_cap` bounds |long − short|.
- At the end of each bar the orders that would take a leg, the gross or the net above its
  limit are cut pro rata to their increase; reductions are never touched, an order cut to
  nothing is cancelled, the drift of the prices is not sold.
- `run_report["exposure_rule"]` (journal: limits and their source, bars checked and capped,
  orders reduced and cancelled, smallest factor, peaks asked, sent and held) and an
  `Exposure rule:` line; `strategy.exposure_series`. `run_report["exposure_cap"]` (the
  funding re-runs' scale, a number) is unchanged.
- `exposure_rule="legacy"` (`PWB_EXPOSURE_RULE=legacy`): nothing is checked, the run of
  0.2.14 bit for bit, to replay an archive. A book within its limits is the same run under
  both rules. The tests of the funding re-runs of books above the NAV run under "legacy".
- Tolerance: one whole share per name, at most 1 % of the NAV, is accepted over a limit (the
  rounding of a rebalancing). A stop or limit order is not counted as filled. Known limits:
  bracket legs, `next_open` orders under `cheat_on_open` and end-of-session timers are not
  cut; `Close`, `Limit` and `Stop` orders are not cut either and are not counted as filled; the
  net limit cuts increases only (a sale that widens |net| is never cut); `net_exposure_cap=0.0`
  is allowed; `margin` is read case-insensitively; `orders_not_cut` counts the orders the rule
  could not resize.
- `margin="regt"` is read as `"reg_t"`.
- Not applied on the futures path (`futures=`): the journal says `"not_applied": "futures"`.

### Interest on the cash is on by default (draft, with the margin convention)

One release, one change of NAV: the exposure rule above and the rate on the cash land together, so
the catalogue is re-measured once. Decided on 14 Dec 2026 (the sample measure is in
`reading-handoff/reports/cash-rate-sample-2026-12-14.md`).

- `run_strategy(cash_rate="default")` is the new default: `PWB_CASH_RATE` in the environment,
  else `"tbill"` (`backtest_engine.CASH_RATE`). Every book is paid the 3-month bill on its cash
  and on its short proceeds (the rebate of 1.0 of #153 is unchanged), so `sharpe_excess` with
  `exposure=1` is right for a long-short book and a book in cash.
- The way back, to replay an archive of 0.2.14 or before: `cash_rate=None` (also `0`,
  `"none"`, `False`), or `PWB_CASH_RATE=none` for a whole campaign. The NAV is then the one
  of 0.2.14 bit for bit; `exposure_rule="legacy"` alone no longer reproduces 0.2.13, since the
  cash earns the bill.
- A strategy that credits the rate itself with `add_cash` (about 67 published cards credit interest; about 290 call `add_cash`, mostly for costs) is not paid
  a second time: at the default the harness finds `add_cash` in the bytecode of the
  strategy's classes and does not pay the rate. The test is static, so a strategy that
  calls `add_cash` for a deposit is left without the rate too; `cash_rate="tbill"` pays it
  anyway (and counts it twice for a card that credits the bill itself).
- An explicit `cash_rate=None` ignores `PWB_CASH_RATE` (until 0.2.14 `None` read it): it is the
  way back, whatever the environment says. The genetic search of `optimization_engine` passes
  `cash_rate=None` (no bill series loaded per evaluation, no reward for idle cash in the Calmar).
- The futures path: off by default (the journal says so); an explicit `cash_rate` is still
  refused there.
- Journal: `run_report["cash_rate"]` always, with `given` (`default` or `explicit`), `source`
  (`default`, `environment`, `argument`), `resolved` (`"tbill"`, the constant rate itself, `"series"` or
  `None`) and `reason_off`; `run_report["cash_interest"]` (None when off) carries it as
  `setting`.
- `tests/conftest.py` sets `PWB_CASH_RATE=none` for the suite (the books assert exact cash);
  `tests/test_cash_rate_default.py` removes it.
- This changes every catalogue NAV that holds cash (a book in cash gains the bill; see the
  five cards of #153): a campaign must pin the version or set `PWB_CASH_RATE=none` until the
  catalogue is re-measured.

## 0.2.14 (unreleased): `decision_time` memory: the minute read in child processes, fewer copies of the panel

A pilot of 30 strategies on 13 Dec. 2026 (`decision_time` 0.2.12) killed 10 runs above
4 GB, every one on the S&P 500 or `liquid1000` point-in-time universe; five of them stay
between 1.8 and 3.5 GB without `decision_time`. Measured stage by stage (resident size of
the process tree every 0.05 s, and its footprint), most of the difference is not data the
run keeps: it is memory the minute read had freed. Some 4 000 session reads leave the
allocator with freed pages that macOS keeps counting as resident (2.0 GB more resident
than footprint at the end of the read, fiche n. 27 at 15:50), and every later step of the
run (the cut, the point-in-time table, the engine) added its own memory on top. Nothing
changes in what a run computes: same snapshots, same cut panel, same NAV, bit for bit.

- **The minute bars are read by child processes.** When every month's shard is a local
  file (the default route), a child Python process reads and reduces up to three months
  (`decision_time.CHILD_MONTHS`) and writes each month's arrays to a temporary folder as
  soon as it is read; the next child starts clean, and the run's process builds the
  frame once. Same function, same sessions, same order. Any failure of a child falls back
  to the read in the run's process; `PWB_DECISION_TIME_CHILD=0` asks for that read. A child
  whose run was killed (SIGKILL, a timeout) notices it is orphaned before its next session
  (its parent PID changed and that process no longer exists; not checked on Windows),
  removes its folder and stops; folders older than 12 hours are removed at the next run.
  A single child for the whole read still grew to 2.1 GB resident (0.6 GB of footprint);
  reading a week at a time, or the strings as categories, made the residue larger.
- **Fewer copies of the panel.** A session's rows are kept as arrays and joined once a
  month, the frame built once (no frame and index per session); the cut panel is laid out
  in columns, so `_reindex_panel` keeps it without a copy when no leading row is dropped
  (with a leading row dropped the slice is no longer contiguous and `_reindex_panel` makes
  its one copy, as in 0.2.13; avoiding it would take a second pass over the names to know
  the first cut before filling); a name without a single cut
  leaves it in place instead of through `drop` (a copy of the whole panel); its index is a
  copy, not a view on the panel `get_pricing` may map from the prepared cache.
- **The bars without a cut** (some 600 000 on the S&P 500 universe) are kept as a sorted
  dates array per name (`cut_panel(..., compact=True)`, what `apply` asks for) and the
  order guard looks a day up by its number: no `Timestamp` per hole in a set, no `date`
  per hole in the broker's copy. `cut_panel` without `compact` still returns sets.

Measured on the final code, prepared cache warm, peak resident size of the process tree
(`sp500` 2010-2026, MB; without `decision_time` / 15:50 / 16:00; 15:50 in 0.2.13):

| strategy (pilot 2, n.) | without | 15:50 | 16:00 | 15:50 in 0.2.13 |
| --- | ---: | ---: | ---: | ---: |
| 27 (twitter sentiment) | 1 767 | 2 064 (+17 %) | 2 010 (+14 %) | 3 545 |
| 16 (post-earnings drift) | 2 942 | 2 904 (-1 %) | 2 318 | 4 257 |
| 18 (dividend capture) | 2 618 | 2 191 | 2 097 | 2 439 |

Pilot 3 (30 new strategies, 14 Dec. 2026, this code): 24 of the 25 that can run complete in
both arms (the other 5 are strategy failures: four already above 4 GB without
`decision_time`, one missing `cvxpy`), no `execution` failure, and no leak found among the 20
measurable ones: the test is the z-score of the P&L of the fills between the cut and the
official daily close, whose threshold (5.0) comes from the noise of clean strategies (-3.1 to
+2.1 on nine of them); the largest z of the pilot is +2.6. One of the 50 `decision_time` arms
that ran was stopped by the pilot's 4 096 MB limit (4 237 MB at the stop, 15:50). Known limit:
that strategy loads its own `sp500` panel and peaks near 4 GB without `decision_time` too
(3 672 MB in its graded run, 4 258 MB in a warm-up run of the same code; 3 432 MB at 16:00),
so a few hundred MB more can pass 4 GB; and `get_pricing` builds that panel at ~4.2 GB when
the prepared cache is cold.
The strategies of the parity check (n. 20 at 15:50 and without `decision_time`, n. 24,
7 and 10 at 15:50, plus a control run twice) give the same NAV and fills, bit for bit.

## 0.2.13 (unreleased): an account at or below zero is closed; interest on the cash, as an option

Two changes in one release. The ruin stop (#152) is on by default: a run whose NAV reaches
zero or less is closed on that bar; a run that never reaches zero is the run of 0.2.12, bit
for bit. Interest on the cash (#153) is off by default: without `cash_rate` (and with no
`PWB_CASH_RATE` in the environment) nothing is credited, bit for bit the run of 0.2.12. After
a ruin the account is closed, so no interest is paid on the frozen bars.

### An account at or below zero is closed: on by default (#152)

On 13 Dec 2026, 44 published catalogue NAVs went through zero: both engines kept trading
an account whose NAV was zero or less, and every later return was a ratio of two numbers
near or below zero (-89 711 % and +187 757 % in a day). Not the cause of those losses --
a short leg through a squeeze, an unbounded lever, a bad price -- but what turned them into
meaningless series. A run that never reaches zero is unchanged, bit for bit.

- `run_strategy(ruin_stop=None)`: on (`RUIN_STOP`; `PWB_RUIN_STOP=0` switches it off for a
  campaign). On the first bar whose NAV (the point the strategy logs, the broker's value at
  that close) is zero or less, the account is closed, the same way on Tradewind and on
  backtrader: every open order is cancelled (those sent on that bar too, which both engines'
  `cancel` would have let fill), nothing sent afterwards is accepted, the strategy's `next`
  and notifications are no longer called, each position counts at that bar's close (zero
  without a price), `get_latest_positions()` answers zero, and `log_data` carries that NAV on
  every later bar. Below zero it is kept as is (the real value; `negative: true`). Every
  order submitted to the broker afterwards is rejected, the broker's own included
  (Tradewind's Reg T margin calls are switched off); the same-book cost marks stop too. The
  NAV read is the logged point, or the broker's value on a bar the strategy logs nothing.
- The de-leveraging attempts run without the stop, so their search is that of 0.2.12; the
  run returned, if ruined, is made once more with the stop (same path up to the ruin).
- `run_report["ruin"]` (`None`, or `date`, `nav`, `nav_before`, `frozen_nav`, `negative`,
  `reason`, `stopped`, `positions`, `unpriced_positions`, `cancelled_orders`,
  `refused_orders`, `bars_frozen`), `run_report["ruin_stop"]`, `strategy.ruin`, and a
  `Ruin: {...}` line. `FundingAudit` and `FillAudit` stop at the ruin bar.
- A fifth harness check, `solvency`: `pass` while the NAV stays above zero, `fail` with the
  date and the NAV from the ruin bar (also with `ruin_stop=False`, which records the ruin
  and keeps trading, as 0.2.12 did). `checks.CHECK_IDS` gains `"solvency"`.
- Not on the futures path (`futures=`), nor for strategies that build their own `Cerebro`
  (3 of the 44 published series through zero).

### Interest on the cash, at the bill rate (`cash_rate`): an option, off by default (#153)

The harness pays no interest on cash, so `sharpe_excess` (#151) subtracts the bill from
returns that never earned it: too harsh for a long-short book or one often in cash. Off by
default: a run without the option is the run of 0.2.12, bit for bit.

- `run_strategy(cash_rate=None, cash_rate_short_rebate=None, cash_rate_debit_spread_bps=None)`.
  `cash_rate="tbill"` pays the 3-month bill of `sharpe_excess` (`load_short_rate`), on its
  accrual (the rate of the bar's date / 252 per weekday bar): a book wholly in cash returns
  the bill each bar and its `sharpe_excess` is zero. A constant annual rate or a dated series
  is accepted; `None`/`0` is off. Each bar, before `next`, the cash held at the previous close
  is paid: the free cash `C - S` (broker cash less the shorts' value) at the rate when
  positive, at the rate plus `cash_rate_debit_spread_bps` (default 0) when negative; the
  short proceeds `S` at `cash_rate_short_rebate` (default 1.0, the papers' long-minus-short
  convention; the borrow fee stays `short_borrow_bps`) times the rate. Under Reg T the
  broker's margin interest charges a negative cash, so only the debit the short proceeds
  funded is charged here. Environment: `PWB_CASH_RATE`, `PWB_CASH_RATE_SHORT_REBATE`,
  `PWB_CASH_RATE_DEBIT_SPREAD_BPS` (an explicit `None` reads them; `0`/`"none"` force off).
  On the futures path: refused when passed, ignored with a notice when set in the
  environment. The interest lands at once and alone: a strategy's own `add_cash` still
  pending keeps its timing. A strategy that credits interest itself with `add_cash` (59
  published ones) must not run with it (paid twice). Accrual per session bar (rate / 252),
  as `sharpe_excess`: a calendar with more sessions than the US one earns slightly more.
- `run_report["cash_interest"]` (`None` when off, else `rate`, `short_rebate`,
  `debit_spread_bps`, `account`, `total`, `credit_cash`, `credit_short`, `debit`,
  `start_nav_share`, `bars`, `first`, `last`, `mean_annual_rate`, `by_year`) and a
  `Cash interest: {...}` line. Neither a cost nor a strategy flow: the same-book gross keeps it.
- Default: off in 0.2.13, for the bit-for-bit NAVs of the catalogue; the proposal is to turn
  it on in the next behaviour release, with the catalogue's re-measure -- once the 59
  published strategies that credit interest themselves are cleaned (or detected), and with
  the rebate convention (1.0, the papers', not a retail account's) stated on the cards.

## 0.2.13 (also in this release, merged after 0.2.12 was published): `sharpe_excess`, the Sharpe ratio above the 3-month bill

`sharpe_ratio` subtracts no rate unless given a constant one, which flatters a book with
little volatility (3.7 %/yr at 4.4 % volatility: about 0.84 without the rate, 0.23 above a
2.7 % bill) and does not match the Sharpe ratios papers report. Additive; nothing existing
changes.

- `pwb.performance.sharpe_excess(prices, short_rate=None, periods_per_year=252, exposure=1.0)`:
  the catalogue's formula (population standard deviation, `sqrt(252)`) on
  `r_t - exposure * rf_t`, with `rf_t` the 3-month bill of each day / 252 on weekdays, 0 on
  Saturdays and Sundays (any other `periods_per_year`: rate / periods on every row). Missing
  prices are dropped, the series is sorted, duplicated or missing dates raise, a
  time-zone-aware index is read on its own clock, a rate above 100 %/yr warns (percent passed as decimal). `exposure` is the share of the NAV the rate is owed on (the harness
  pays no interest on idle cash or short proceeds: 0 for a dollar-neutral book, the mean net
  exposure for a book partly in cash). `short_rate` may be a dated series or a constant.
- `load_short_rate()`: the series, decimal per year by calendar day. `yield_3_month` of
  `All-Daily-Rates` from 1981-09-01 (carried forward), `tb3ms` of
  `All-Monthly-CoreEconomicData` before (the row dated M+1 holds month M; a discount rate,
  about 0.1 point below the bond-equivalent yield, not converted), from January 1959; an
  earlier date takes the first value, with a warning. Identical, day by day, to the series of the website's
  `/what-works` rule. `build_short_rate` joins the two sources; `daily_short_rate` gives the
  rate accrued on given dates.
- One rate for every book, the US bill: the harness's NAVs are in US dollars.

## 0.2.12 (unreleased): which dataset revision a run read, and replaying an older one

0.2.12 is the one publication of three lots, described below: this section (journal and
pin of the dataset revisions a run reads, #150), 0.2.11 (futures margin, `add_cash` flows,
routes, reinvested same-book gross, #149) and 0.2.10 (`decision_time` look-ahead through
data the strategy loads, one session of lag, and the memory of the minute read, #148).
0.2.10 and 0.2.11 were not published on their own.

A republication of a Hub table (`Stocks-Quarterly-IncomeStatement`, 11 Dec. 2026: 6 848 rows
added, 9 609 revised) made archived cards stop replaying to the cent, and nothing in the
run said whether the data or the code had moved. Additive; a run that sets no pin reads
and returns what it did.

- **Journal.** `run_report["input_revisions"]` is `{dataset: commit sha}` of every Hub
  dataset read since the process started or the previous run ended (prices, fundamentals a
  strategy loads itself, cost tables, universe, options), printed as `Input revisions: {...}`.
  `pwb.datasets.revisions.read_log()` gives the same outside a run. The futures path
  exports it too.
- **Pins.** `run_strategy(..., dataset_revisions={"Name": "sha"})` and the environment
  variable `PWB_DATASET_REVISIONS="Name=sha,Name=sha"` read the named datasets at an older
  commit, for the harness's loads and for the `load_dataset` / `get_pricing` calls a card
  makes itself, without editing it. A prefix of seven digits or more is enough when it names
  one commit (looked for in the Hub cache first, then on the Hub); the argument wins over the
  variable. A dataset that is not listed reads the latest commit. A revision found nowhere,
  an ambiguous prefix or a malformed value raises `DatasetRevisionError`; a pin never falls
  back to the latest commit, and the cost tables, which degrade to Roll when unreadable,
  raise instead. Shard windows (`load_period_years`, `start`/`end`), multi-file datasets,
  the disk caches and gated datasets (the loader's token) follow the pinned commit; through
  the subscriber API the file list is asked at the commit and checked. A pin no load used
  (a mistyped name) is reported in `run_report["dataset_pins"]` and warned.
- **Tables read once per process.** The point-in-time universe, the cost and lambda tables,
  the catalogue index, the options cost model and the margin rate series are memoised for
  the process: a memo is now dropped when the pins change (a second run of a pool process
  with another pin read the first run's table) and every memo hit is journalled again (the
  second run's `input_revisions` lacked those tables), and the prepared-data cache no longer
  resolves a cost table with the revision read before the pin. A run that raises no longer
  leaves its reads in the journal of the next one.
- Documented in `python -m pwb.docs backtesting` ("Replaying a run: dataset revisions").
  Version 0.2.12 follows #148 (0.2.10) and #149 (0.2.11), merged before it.

## 0.2.11 (published in 0.2.12): futures margins, `add_cash` flows, the reinvested same-book gross

Four defects of the engine found by the Sharpe lot 5b (sharpefix5b, 11 Dec. 2026), and
one argument. 0.2.10 is the `decision_time` release (#148).

- **Futures post a margin by default.** Up to 0.2.10 a root `futures_options["margins"]`
  did not name posted none: no order could be refused, no margin call could happen, and
  a card asking for 20x its equity in gold held 16.9x its NAV. Each contract's initial
  margin is now 10 % of its notional on the day it enters the ranks the run trades (its
  first settlement in the loaded window when the run names no ranks)
  (`margin_rate`, `pwb.backtesting.futures_run.DEFAULT_MARGIN_RATE`; 40 % for the
  bitcoin, ether and VIX roots, `DEFAULT_MARGIN_RATES`; read before the contract can
  trade; posted from cash only), its maintenance margin 90 % of that (`maintenance_ratio`).
  `margins` (per contract, or `{root: number}`) overrides it per root; `margins=0`
  restores the unmargined book; `margin_rate=None` without `margins` refuses to run.
  `futures_specs` warns when a root posts no margin. The futures path's `run_report`
  gains `funding` (the `FundingAudit`), `margin` (`account: "futures"`, the rule per
  root, the largest initial margin posted and its share of the NAV, refusals, margin
  calls, the largest gross notional over the NAV) and `borrow` (`total: 0`), so the
  same-book control runs there too. A book under about 10x its NAV in notional, and
  never in a margin call, has the same NAV as before.
- **`add_cash` flows are counted.** A strategy that books its P&L with
  `broker.add_cash` submits no order, and the funding and margin blocks said "0
  refusals" without having seen anything. `run_report["cash_flows"]` counts the
  strategy's own flows (number, total, by sign, pending at the end); `funding.status`
  and `margin.status` are `"not_checked"` when no order was submitted and flows exist
  (`"checked"`, `"no_orders"` otherwise), with a warning. `add_cash(x, kind="cost")`
  marks a flow as a cost (optional: every existing call runs unchanged). A flow booked
  in `next` reaches the NAV on the next bar. The harness's own transfers (borrow,
  point-in-time marks) are not flows of the strategy.
- **Routes of reused tickers.** `get_pricing` left the routes of rejected candidates in
  `attrs["pwb_routes"]` (`HYG_20040511` to StructuredProducts), and `margin="auto"` ran a
  100 % ETF panel on the cash account. The routes are now those of the panel's columns.
  A panel that changes account (cash to Reg T) has the same NAV unless the cash account
  had refused an order or the run borrows.
- **Same-book gross, reinvested.** The engine now marks, on every NAV point, the costs
  that have reached it (commissions, short borrow, `kind="cost"` flows) and gives two
  gross NAVs: `strategy.nav_gross_samebook` (net + cumulative costs, the papers harness's
  definition up to now, kept to reproduce the archives) and
  `strategy.nav_gross_samebook_reinvested`, **the reference**: each day's costs added to
  that day's return and compounded, `r_gross = r_net + (C_t - C_{t-1}) / NAV_{t-1}`.
  The first sits below the net on a long run that compounds a lot and inflates a gross
  Sharpe on another. `run_report["same_book"]` has the totals;
  `pwb.backtesting.samebook_reinvested(net, gross)` converts an archived pair.
- **`run_strategy(extend=False)`**: observed prices only, as `get_pricing(extend=False)`,
  for the panel, the cost schedule's Roll fallback and the futures path's other symbols;
  no proxy series before an ETF's listing. Default `True`, unchanged. Replaces the cards
  that patched `pwb.datasets.get_pricing` for it. `run_report["extend"]` records it.

## 0.2.10 (published in 0.2.12): `decision_time` without look-ahead from loaded data, and under 4 GB

Two defects of `run_strategy(..., decision_time=...)` (#116, since 0.2.6), found by a
pilot of 30 strategies on 11 Dec. 2026.

- **Daily data the strategy loads itself is lagged one session.** Only the engine's feeds
  were cut: a strategy reading the day's VIX or S&P 500 close through `load_dataset` or
  `get_pricing` knew it at 15:50, and beat its own 16:00 control. During the engine loop
  of a `decision_time` run, what those two functions hand to the strategy's code is now
  the frame one session earlier (`pwb.datasets.session_lag`): a daily series reads on
  date *t* the name's row of the session before (its first row is dropped); any other
  dated frame moves to the next business day; a `datetime` column of midnights counts as
  dates (`All-Daily-RiskIndicators`, the short-volume files); frames with a time of day
  (intraday bars, news) are left as they are and reported. The harness's own reads (panel, minute bars, cost tables) are not lagged.
  `pwb.datasets.lagged_daily_data()` lags a whole script, for a runner that executes it.
  This replaces the warning documented by #147 (merged after 0.2.9 was published).
- **The `execution` check sees it.** It reads the whole script, not only the strategy's
  classes, ignoring comments and docstrings; it warns when the strategy loads data, and
  fails a run whose script read daily data before the engine loop (at import, or before
  `run_strategy` and passed in `strategy_kwargs`), which the lag cannot reach, and every
  later run of that script (a second run with another `decision_time` kept passing).
  `run_report["decision_time"]["strategy_reads"]` counts the reads.
- **Memory.** A month's minute shard is fetched once (`pwb.datasets.shard_sources`, the
  files `load_dataset` reads, through the same route) and read one regular session at a
  time (the shards are sorted by day, so only that day's row groups), outside the
  reader's memo and on Arrow's system allocator, then reduced in whole minutes with
  integer keys: no `strftime`, no `groupby` and no string per row. The cut panel is
  filled into one array. On the S&P 500 point-in-time universe 2010-2026 (1 881 names)
  a 15:50 run peaks at 3.5 GB; 0.2.9 reached 7.6 GB before it crashed. Same snapshots
  and the same NAV, to the cent, on four strategies of the pilot.
- **A name without minute bars no longer stops the run.** The first such name of a
  panel (an S&P 500 member under a dated ticker) raised a `TypeError` in the
  adjustment factor. A name without a single cut now leaves the panel and is listed in
  `run_report["decision_time"]["names_without_cut"]`.

## 0.2.9 (unreleased): reproducible quantitative research

- Sharpe diagnostics (PSR and DSR), purged validation and CPCV, and CSCV/PBO
  (#134–#136).
- Triple-barrier and meta-labels, fractional differentiation, event uniqueness,
  sequential bootstrap, and long-only HRP (#137).
- Offline Tradewind integration with synthetic bars and next-open execution (#138).
- Standard activity bars, CUSUM events, return attribution and probability bet
  sizing (#139). Purged feature importance, microstructure and entropy (#140).
- Chow and BSADF structural-break diagnostics and uniqueness-based decay (#141).
- Triple-barrier labels preserve inclusive touches for returns such as -20% on
  a move from 100 to 80. The matching price ends the event before expiry.
- Research guides are available in the Sphinx navigation (#142). See the
  [offline research workflow](docs/research-workflow.md).

### World model (#133)

Uses the C127 technology kernel and resolves ties at rank 50 by entity ID.

## 0.2.8: the showcase as filtered rows for a free key; a Reg T margin account

Requires Tradewind 0.0.9 (`set_margin`). Includes the engine and data changes
from #131 and #132. Version 0.2.7 was never published.

### A free account's key loads the showcase as filtered rows (#131)

A subscriber's key (`PWB_API_KEY`) and the Hub token (`HF_ACCESS_TOKEN`) read exactly as before.

- **A free account backtests the showcase strategy locally.** The account's PWB key carries
  the account's plan, decided by the API at every validation (data keys from the website or
  the MCP tool `issue_data_key` are optional and carry the same rights). On a free account it
  opens the exact rows of the free showcase strategy and nothing else. The API refuses it every shard
  (`403 showcase_only`: a shard holds every symbol of its month); `load_dataset` then reads
  `GET /v1/data/{dataset}/rows` for the rest of the process, with the symbols, columns and
  window it already has, and gets one Parquet file filtered on the server (2.5 MB for the
  showcase, against ~370 MB of shards). Answers are cached in `$PWB_CACHE_DIR/api/rows` and
  revalidated by ETag. `get_pricing`, `extend=True` and the cost tables need no change: the
  routing index and the cost tables come back reduced to the showcase symbols.
- **The switch to rows lasts until the process restarts.** It is remembered per key for the
  life of the Python process. After subscribing, restart the process (a new Python session,
  a restarted notebook kernel) so that the same key reads every dataset again; the API
  applies the new plan within a minute.
- **Same NAV to the bit.** `tests/test_showcase_parity.py` (marker `network`) runs the
  showcase through a free account's key and through the Hub, each in a fresh process, and compares
  the daily NAV, the final positions and the run report exactly. Measured on 10 Dec 2026
  against data-api #327 served locally: 9 425 NAV points identical, final value
  375 798.38009004534 both ways.
- **`ShowcaseOnlyError`** (a `PermissionError`, in `pwb.datasets`): a symbol or dataset
  outside the showcase, with the API's explanation and the pricing link; never silently
  dropped. Versions up to 0.2.6 get a plain `403` on the shards with a free account's key: the
  API's answer says to install `paperswithbacktest>=0.2.7` (0.2.8, the first release
  with it).
- `PWB_API_URL` points the client at another API origin (a local or staging data-api).

### A Reg T margin account for US stocks and ETFs (#132)

**`run_strategy(..., margin="auto")`** (default; `PWB_MARGIN` for a campaign). A panel of US
stocks and ETFs only now trades in a **Reg T margin account**; any other panel (crypto, forex,
commodities, indices, a mix) keeps the cash account
(Tradewind's `set_margin("cash")`). `margin="reg_t"` / `"cash"` force it;
backtrader is always `"cash"`.

- An order the cash cannot fund at the open -- a buy queued ahead of the sale that funds it,
  a fill whose price opened above the close it was sized on, a book above 100 % long -- is
  financed by a margin loan while `equity − 50 % long − 50 % short ≥ 0`, the same open's sales
  counted; beyond, it is refused with the cause `reg_t_limit`. Maintenance call at 25 % of the
  long value plus 30 % of the short value.
- A debit pays interest each calendar day at the effective federal funds rate of
  `All-Daily-Rates` (EUR: `ea_estr`) plus IBKR Pro's tiered spread (+1.5 % to 100 000 USD,
  +1 % to 1 000 000, +0.75 % to 50 000 000, +0.5 % above; IB's public page, 2026-12-10),
  ACT/360, floor 0.75 % (`margin_schedules`, `margin_benchmark`, `margin_benchmarks()`).
- A debit is a loan, not an underfunded run: only Reg T refusals count against
  `margin_tolerance`, so no more cushion re-run for a gap at the open.
- `run_report["margin"]` (`max_debit`, `interest`, `days_in_margin`, `financed_orders`,
  `refusals`, `margin_calls`) and a `Margin:` line.
- A run the cash account never refused and never left in debit is the same run, bit for bit
  (three published strategies, the showcase `the_trend_is_our_friend…` among them).
- Measured (published `strategy.py`, 0.2.6 + Tradewind 0.0.8 against 0.2.8 + 0.0.9):
  `robust_portfolio_optimization_with_value_at_risk_adjusted_sharpe_ratios` 272 refusals → 0,
  Sharpe 0.732 → 0.714, 34 167 USD of interest on a book of 10 M; 
  `a_financial_modeling_approach_to_industry_exchange_traded_funds_selection` 251 refusals and
  a re-run at 99 % → 0 refusals, one run, Sharpe 0.496 → 0.494.
- **The cash account refuses only the order beyond the cash.** Tradewind's default account
  (backtrader's) carries the cash of a refused purchase in the running cash of the open, so
  one purchase beyond the cash refused every purchase behind it. The cash account
  (`set_margin("cash")`, Tradewind 0.0.9) refuses that order alone, whole, as Interactive
  Brokers does, and counts the same open's sales first, at the check and at the fill. A run
  the cash never refused is the same run, bit for bit. Measured on
  `the_diversification_benefits_of_cryptocurrency_factor_portfolios_are_they_there`: 321
  refusals → 226 (the 95 gone were buys filled ahead of the sales of the same open; the 222
  left are single SPY and IEF hedge orders beyond the cash), Sharpe 0.275 → 0.301.

## 0.2.6: `decision_time`, a split belongs to the instrument

Same requirements as 0.2.5. Two changes: an opt-in `decision_time` (without it, a run is the
one 0.2.5 gives), and `nominal_factor` applies a split only to the instrument that made it,
which changes `nominal_*` prices (`nominal=True`) for 378 symbols.

### `decision_time`

**`decision_time="HH:MM"` (opt-in, default `None`).** `run_strategy` can cut every daily bar
at a time of day from `Stocks-1Min-Price` (open of the day, high/low/last of the minutes
before the time) and fill the market orders sent on it at that cut, so a rule set by a close
trades near that close without reading a price it could not have seen. The `execution`
check passes those same-bar fills (and warns when the strategy loads prices itself, which
the cut does not reach); `run_report["decision_time"]` counts the bars cut. A stale cut
(`decision_max_staleness`, 30 min), a missing minute bar or a rejected adjustment factor
leaves the day without a cut, and orders on it are refused. Early closes move the cut before
13:00. US stocks and ETFs, from January 2010. Without the argument nothing changes.

- The minute file is adjusted neither for splits nor to the consolidated volume: prices are
  rescaled by `daily open / first regular minute` (snapped to a split ratio), and the
  volume to the cut is put in the units of the daily `volume` (split-adjusted shares, the
  0.2.4 feed) by the ratio of the days before. Checked on AAPL 2014 and 2020 and NVDA
  2021 and 2024: no jump at the split, cut close within 1.2 % of the daily close.
- A factor more than 2 % from the reference rejects the day, but a level the next day
  confirms is accepted from that next day (an ex-dividend date above 2 %): before, the first
  such dividend rejected every later day of the name (IBS of country ETFs 2010-2019: 35 413
  of 67 100 bars, gross Sharpe 0.69; now 113 days rejected, gross 2.06).
- With `load_period_years=N` the daily panel is read by period as in 0.2.5; the minute
  file is read one month at a time, bounded, either way.

### A split belongs to the instrument, not to the ticker

**`nominal_factor(..., by_instrument=True)` (default).** `Stocks-Daily-Splits` is keyed by
ticker, so 0.2.2 applied to a series every split recorded under its ticker, including those
of a later holder: PSFT (PeopleSoft, last bar 2005-01-07, bought at 26.50) took Powersafe's
3-for-1 of 2007 and closed at 79.47. A split is now applied only if it is dated no later than
the instrument's last bar in `Stocks-Daily-Price` (`after_last_bar_days=0`).

- The 0.2.2 rule also applied splits dated just after a series' last bar on purpose. The
  unadjusted minute prices cover 99 such split rows (1 to 17 days after the last bar), 97
  distinct events (RELV and AINC are recorded twice): on all of them `close` is the raw
  price of the last session, the split is not in it. Almost all are reverse splits (96 of
  99 rows; one plain forward split, PRSR): forward splits are barely tested by this sample.
- `load_last_bars` keeps the last bars it read for the life of the process
  (`_LAST_BAR_MEMO`, never invalidated): a long-running process does not see a new Hub
  revision of `Stocks-Daily-Price` until it is restarted or the memo is cleared.
- On `Stocks-Daily-Price` of 2026-12-08 (revision `1c26996`), 378 symbols change (461 617
  rows, 22 943 stock-months, 6 430 month-ends that cross 5 dollars): 357 of the 359 measured
  on 2026-12-05 (MODI has no price left, RCT no split after its last bar), and 21 listed
  tickers whose split of 2026-11-23 to 2026-12-07 is dated after their last bar in the file
  (SITM, LAB, INVZ, CBSH...). Those 21 drop out once the prices reach the ex-date.
- The last bar comes from the frame when `load_dataset(..., nominal=True)` reads the whole
  history, otherwise from `load_last_bars(symbols)`, only for the symbols with a split after
  their last row.
- `by_instrument=False` is the factor of 0.2.2; `after_last_bar_days=n` keeps splits up to `n`
  days after the last bar.

## 0.2.5 (2026-12-09): consolidated World Model edges, the price panel read by period, small fixes

Same requirements as 0.2.4. The World Model now reads its edges from the consolidated
`WorldModel-Edges` store by default; `get_pricing` can read the panel one period at a time
(opt-in); three defects seen while testing 0.2.4 are fixed.

**World Model edges from `WorldModel-Edges` by default.** `WorldModel()`, `get_graph(...)` and
the other readers read the nine certified edge families (Events, Evidence, Geography,
InputOutput, Markets, Ownership, Strategy, SupplyChain, Technology) from the consolidated
private store `paperswithbacktest/WorldModel-Edges`, pinned to its certified commit
`b1cc3bb8624a0ceb30e4f75ec45e568f5ec326cd` (`pwb.world_model._source.DEFAULT_EDGES_REVISION`;
data-api #306). Same rows, values and dtypes as the per-family repositories on the acceptance
reads (relations and families, several dates; table in the 0.2.5 pull request).

- Research and TextSimilarity are not in the store: they are still listed and read from their
  own `WorldModel-Edges-<Family>` repositories, as before.
- Rollback: `WorldModel(revision={"WorldModel-Edges": None})` (or `revision=` of the
  module-level functions) reads every family from the per-family repositories; a family pin
  (`{"WorldModel-Edges-Strategy": "<sha>"}`) still takes precedence over the store; another
  commit of the store is `{"WorldModel-Edges": "<sha>"}`. Pinning another table
  (`{"WorldModel-Identifiers": ...}`) keeps the store default; a `str` revision keeps the
  per-family repositories.
- `get_graph(families=["Strategy"])` and `families=["Evidence"]` returned `sign` as `int8` from
  the store against `float64` from the per-family repositories, whose generations also held
  entity rows (null `sign`) that an unfiltered read scanned. The reader now casts `sign` to
  `float64` on an unfiltered read of the four families that shipped such rows (Events,
  Evidence, Markets, Strategy), at read time; the published data is untouched. A read by
  `relations=` keeps `int8` on both paths, as before. From the first `known_at` of those
  entity rows until a family's first edge (Evidence 2026-09-12 to 2026-11-23, Events and
  Markets before their first edges), an edge-less unfiltered read keeps the typed empty frame
  the per-family repositories returned (`weight` float32, `sign` float64).

**`world_model.resolve` ends a filing-cover ticker where the SecurityMaster does.**
`resolve("EQR", "2026-12-01")` returned Equity Residential with an interval ending 2027-01-26,
although `Stocks-Daily-SecurityMaster` ends `EQR` on 2026-08-18 (renamed `VMRK`). Cause: the
Identifiers producer keeps a ticker read on an SEC filing cover (`sec_xbrl_notes:`,
`sec_xbrl_cover:`) valid 180 days after the last filing that shows it (`MAX_COVER_AGE`), past a
rename no filing has shown yet. When the SecurityMaster, as known at the query's cutoff, lists
the same entity and ticker, `resolve`/`resolve_panel` now require the date to fall in one of
its intervals and return the intersection of both; otherwise the ticker does not resolve
(`None`). Point in time: before the SecurityMaster learnt the end (2026-08-18), the projection
stands. Other sources, pairs the SecurityMaster does not list, and a source without the
SecurityMaster are unchanged.

**`get_pricing`.**

- A list with no routed symbol (`get_pricing(["EQR"])` without `security_master`, the ticker
  being absent from `Universe-Daily-Price`) raised `KeyError: 'date'`; it returns an empty
  panel in the usual format (`DatetimeIndex` named `date`, `(symbol, field)` columns).
- The docstring listed the suffixes as `{CRYPTO, STOCK, CMDTY, IDX, ETF, FX, BND}`; the code
  routes `{CRP, STK, CMD, IDX, ETF, FXR, BND}` (`BTC.CRP`, `SPX.IDX`).

### The price panel read one period at a time, opt-in

**`run_strategy(..., load_period_years=N)`** (or `PWB_LOAD_PERIOD_YEARS=N`) passes
`period_years=N` to `get_pricing`, which then reads the stocks and ETFs N calendar years at a
time, outside the shard memo and on the system Arrow allocator, and pivots each period before
reading the next. Default off: one read, as before, bit for bit.

- The panel is the single read's, cell for cell: values, dates, column order, column *levels*
  (the harness walks `columns.levels[0]`) and routes. Only names whose rows are independent of
  one another are cut; a ticker both the ETF and stock feeds carry, a reused ticker, an ETF
  extended by its proxy, every other repository (forex, indices, bonds...) and
  `security_master=True` stay one read of the whole window. `tests/test_period_loading.py`.
- Measured (8 Dec 2026, cache off): empty run of 1 422 stocks 1990-2026, `nominal=True`:
  6.1 GB peak RSS and 42 s read at once, 3.4 to 4.3 GB and 21-28 s by year. The loader itself
  stays at ~2.1 GB (panel 0.6 GB); what remains is the harness's copies of the panel (forward
  fill, feeds, cost tables), which this change does not touch.
- Five published strategies (seed 20261208) replayed both ways: NAV bit-identical for four,
  within 1.5e-15 for the fifth, whose own result varies by 1.9e-15 between two full runs
  (it iterates sets of tickers).
- `nominal_price` returns an empty shard-less frame as is instead of raising (a period before
  the table starts).
- The harness no longer copies the panel around (both modes): the flatten, blank and volume
  steps write into the panel's array instead of `pivot_df[columns] = block`, each feed is a
  read-only view on its columns instead of `pivot_df[symbol].copy()`, the reindex is skipped
  when every row is a session, the close copy and the saved volume are dropped once used, the
  Roll fallback reads by period when the panel did, and the allocators' free pages are handed
  back before `cerebro.run`. Same cells, same NAV bit for bit (`tests/test_panel_copies.py`,
  five published strategies). Empty run of 1 422 stocks by year, peak RSS through the 4 GB-capped queue (8 Dec 2026, two runs
  each): 4.26-4.28 GB (stopped) before, 3.36-3.40 after the in-place writes and views,
  3.21-3.23 with the Roll fallback by period, 2.6-2.7 GB with everything.

## 0.2.4 (2026-12-08): `data.volume` is the bar's volume, SecurityMaster, World Model relations

Ten pull requests merged on `main` since 0.2.3 (#118 to #127; #116 stays open). Same
requirements as 0.2.3 (`tradewind>=0.0.5`, `pwb-backtrader>=1.9.78.126`, `pandas>=2.2,<3`).

**Volume (#123, #124).** `run_strategy` loads the volume, so `data.volume` is no longer NaN;
`get_pricing` warns instead of raising on a field no loaded dataset has. Details below.

**SecurityMaster (#119 to #122).** `pwb.world_model.security_master(as_of)` reads the identity
intervals and the price-series map of `Stocks-Daily-SecurityMaster` (public, gated: request
access on its Hub page; `WorldModelAccessNotGranted` says so), point in time on `known_at`,
and refuses a shard without the `known_at` format attestation. `get_pricing(...,
security_master=True, security_master_as_of=None)` reads a stock ticker as the company that
traded under it on each date: `BK` over 2010 returns the bars filed under `BNY`, `EQR` over 2010
those filed under `VMRK`, and `BNY` or `VMRK` over 2010 return nothing. Off by default: without
the option nothing changes. The identity is read at `security_master_as_of` (default
`end_date`), so a window whose intervals were learnt later resolves only with a later `as_of`.
`get_graph(relations="issuer_of")` derives company-to-security edges from the same table.

**World Model relations (#118, #125, #126).** `get_graph` computes the dated relations on
demand: `text_similar` from each year's Business sections, `concerns` from 8-K filings
deduplicated by accession, `nav_corr` over disjoint 36-month windows of catalogue residuals,
and `tech_similar` from `Stocks-Daily-Patents` when a parity receipt covers the current
generation. The archived edge sets stay the default where they exist; a certified generation
of the consolidated `WorldModel-Edges` catalogue is read when present, and
`revision={"WorldModel-Edges": "<sha>"}` pins one.

### `data.volume` is the bar's volume, not NaN

**`run_strategy` loads the volume.** It called `get_pricing(fields=["open", "high", "low",
"close"])` since the first commit of the engine, so every feed read `data.volume` as NaN, on
both engines. 380 published strategies read it (size, turnover, liquidity screens, Amihud);
they computed on NaN, which in most of them means a screen that kept nothing, a fallback
value, or a liquidity filter that never filtered. The list is in the body of pull request
#123. The futures path's other symbols load it too.

- Stocks and ETFs read the volume of their dataset. A real bar whose source has no volume
  reads NaN (it is not forward-filled). A forward-filled bar (a hole, another market's
  session), a bar outside a point-in-time universe (`pit_exit="liquidate"` or `"hold"`) and,
  under `leading_fill="bfill"`, a back-filled bar before the first real one read 0. Under
  `leading_fill="nan"` the bars before the first real one are NaN, as the prices.
- A symbol without volume reads what its dataset stores: `Forex-Daily-Price` stores 0 (EURUSD,
  GBPUSD read 0 on every bar); a dataset or a symbol with no volume at all has no volume column
  in the panel and reads NaN, as before. Nothing raises. `get_pricing` asked for a field no
  loaded dataset has returns NaN for it instead of raising `KeyError`, with a `UserWarning`
  naming the field, the datasets loaded and the fields they have; "volume" read only from
  `VOLUMELESS_PRICE_DATASETS` (forex, indices, crypto, bonds, commodities) stays silent, so
  their backtests print nothing. A strategy dividing by the volume must guard against 0 and
  NaN alike.
- Execution and costs do not change: the volume is only read. backtrader's default broker has
  no `filler` and Tradewind's default fill model is `NextBarFillModel`; neither caps a fill on
  the volume (Tradewind's `VolumeShareFillModel` exists only in the opt-in `realistic`
  profile, which `run_strategy` does not use). Costs are the half-spread of the symbol and
  year. Tested: same fills, commissions and NAV bit for bit with and without the volume
  column, including a volume of 2 shares a bar under orders of thousands
  (`tests/test_volume_feed.py`, both engines).
- `Stocks-Daily-Price.volume` is back-adjusted to today's share basis (AAPL before its 2014
  and 2020 splits is multiplied by 28), for the splits its close is adjusted for; the splits
  left raw in the file's close (mostly reverse splits of small caps) are raw in the volume too.
  **The volume of `Stocks-1Min-Price` is
  not split-adjusted**, despite its `adj_*` columns: a minute strategy comparing volumes across
  a split, or dividing a dollar amount by them, must adjust them itself.
- The strategies that read the volume will move when re-measured on this version; the others
  do not.

## 0.2.3 (December 2026): no price before a series' first real bar

Four pull requests merged on `main` since 0.2.2 (#110, #112, #113, #114). Requires
`tradewind>=0.0.5` (tradewind#68: recursive indicators on a late feed, below) and, for the
backtrader engine, `pwb-backtrader>=1.9.78.126` in place of `backtrader` (pwb-backtrader#2, same fix;
the fork installs the `backtrader` module: run `pip uninstall backtrader` first on an existing
environment).

**FX carry (#114): `pwb.datasets.fx_carry_return`, `bond_excess_return` and `short_rates`.** A backtest of
`Forex-Daily-Price` books the spot change and never the interest differential, which for a
carry trade is most of the return; a backtest of `Bonds-Daily-Price` books the price of a
constant-maturity zero, without its yield. The new functions give, per pair or bond and per
period, the spot (price) return, the `carry` a backtest of the spot is owed, and the total
excess return, from the short rates of `Bonds-Daily-Price` read point in time (rates of `t`
for the period from `t`, median of three quotes, ten days of staleness at most). Currencies
without a bill yield (CHF, SEK, NOK, NZD...) raise unless `missing="nan"` or `"spot"`. Tenors are mixed (AUD, CNY and KRW have only a 1-year yield, against a 3-month
bill for USD or JPY), so each row names the series of each rate (`source_foreign`,
`source_usd`, `source_local`); the day count is ACT/365 for every currency (USD, EUR, CHF
quote ACT/360: about 7 bp a year at 5 %).
Nothing in `run_strategy` changes.


**`leading_fill="nan"` (default, #112).** `run_strategy` back-filled its panel: before a symbol's
first real bar its feed read that first bar, a price from the future, and a strategy reading
a level there (a yield, a rate, a spread, a relative price) knew a value it could not have
known. Those bars are now NaN; holes after the first bar are still forward-filled.

- `leading_fill="bfill"` (or `PWB_LEADING_FILL=bfill`) is the 0.2.2 panel, for the transition.
- `is_listed(data)` on the strategy; `BaseStrategy.is_tradable` answers `False` on NaN.
- A non-zero `order_target_percent`/`order_target_value` on a bar without a price is dropped
  and counted in `listing_audit` instead of being sized on NaN.
- A strategy that raises under `"nan"` is printed and re-run once, from scratch, on the
  back-filled panel: `run_report["leading_fill_used"] == "bfill"`, the exception in
  `run_report["leading_fill_error"]`. A second exception propagates.
- Indicators on a late feed start on its first real bar. A window indicator (`SMA`) is valid
  after `period` real bars. A recursive one (`EMA`, `MACD`, `RSI`, `ATR`) recovers with the
  corrected engines, tradewind >= 0.0.5 (tradewind#68, now required) and pwb-backtrader >=
  1.9.78.126 (pwb-backtrader#2): NaN up to the first real bar, then the indicator of the
  series that starts there, valid after `period` real bars. On earlier engines, and under
  `PWB_ENGINE=backtrader` with the original `backtrader` package (1.9.78.123), it is seeded on
  the leading NaN and stays NaN for the whole run. End-to-end test of 5 Dec 2026 on
  `analysis_of_trend_following_systems` (an EMA on late series): Sharpe 0.3116 on both
  corrected engines, the NAV identical bit for bit to 0.2.2; 0.3017 with tradewind 0.0.4.
- Measured on 240 published strategies (190 that read bonds, forex, indices or rates before
  the series starts, 40 other late series, 10 controls): 100 NAV identical, 138 changed
  (median Sharpe change -0.001), 1 crash on the new version only, 1 timeout on both. Two
  strategies are broken by the change: `regime_detection_based_risk_modeling_of_asset_classes`
  crashes (`int(target / close[0])` on NaN; the fallback above now re-runs it under `"bfill"`)
  and `diversifying_in_public_real_estate_the_ex_post_performance` goes flat (an expanding
  window started at the panel's first bar). Both are fixed in the strategy with `is_listed(d)`.

**World Model: dated security reference.** `security_master(as_of)` reads
identity intervals and the optional price-series map. `issuer_of` retains
published edges until parity, preserves share-class continuity across ticker
changes, and reports unreadable SecurityMaster sources.

**World Model: explicit extra edge fields (#113).** `get_graph(as_of, relations,
columns=[...])` adds stored edge fields to the default projection (WM3 reads the
counterparties' `resolution` this way). Without `columns` the projection is unchanged. A shard
written before a field existed gives a null value; a field absent from every shard selected at
the cutoff raises `ValueError`; `columns` must be a list of non-empty names (`TypeError`).

**World Model v1: manifest-pinned graph reading (#110).** The reader opens only the files a
table's `manifest.json` lists at the requested revision: the `current` generation of a graph
snapshot, or every dated edition of `WorldModel-Edges-InputOutput` (BEA), to which
`get_graph` applies its cutoff on publication time. A manifest that lists a missing or invalid
shard raises `WorldModelNotAvailable`. The WM5 `text_change` relation is read by name.

## 0.2.2 (2026-12-04): `nominal_close` and the WM10 shock lists

**`nominal_close`: the price a stock traded at on the date.** `Stocks-Daily-Price` has no
raw price: `close` and `adj_close` are both back-adjusted for later splits (AAPL on
2020-08-28: 124.81 and 120.96, for a share that traded at 499.23). About 1 240 published
strategies compare one of them to a price threshold
(`reports/price-filter-lookahead-audit-2026-12-02.md`).

- `pwb.datasets.nominal_price(df)` adds `nominal_open/high/low/close` to a frame of
  `Stocks-Daily-Price` loaded with `adjust=False`: the split-adjusted prices times the
  `Stocks-Daily-Splits` ratios dated after each row. `nominal_factor(symbols, dates)` gives
  the factor for any rows, `load_splits()` the table. Checked against the raw price of
  ShortOverShorted: 92.4 % of 844 653 stock-months within 10 % (43.3 % for `adj_close`).
- The 31 distributions recorded as splits (data-api#227) are applied by default: `close` is
  adjusted with the same ratios, and leaving them out divides the price by the ratio (GE on
  2021-07-30: 8.07 instead of 12.95). `distributions=False` leaves them out, read from the
  dataset's `event_type` column when it has one, otherwise from `DISTRIBUTION_ROWS`.
- `load_dataset(..., nominal=True)` (`Stocks-Daily-Price` only) and
  `get_pricing(..., nominal=True)` (or a `nominal_*` field; stocks only, absent for the other
  names) return those columns.
- `run_strategy(..., nominal=True)` builds its feeds with `NominalPandasData`: `data.nominal`
  is the nominal close, NaN outside the stocks; orders, fills and NAV are unchanged. On
  Tradewind it needs feed lines (paperswithbacktest/tradewind#67, not released yet):
  `pwb.backtesting.feeds.FEED_EXTRA_LINES` tells, and `nominal=True` stops before loading
  without them. backtrader has them.
- `adjust=False` documented for what it returns: split-adjusted (not raw) open/high/low/close
  **and** `adj_close`. The branch called `df.drop(columns=["adj_close"])` without keeping the
  result; the dead line is removed and the behaviour kept, because 38 published strategies
  read both columns from one `adjust=False` load.
- Defaults unchanged: without `nominal`, every frame, panel and NAV is the one of 0.2.1 (#108).

**WM10: read and simulate the staged shock exposure lists (#109).**

- `pwb.world_model.shock_lists.simulate_shock(shards, components, *, as_of, method, ...)`
  reads the WM9 lists staged by data-api (#236) without reading graph edges: the latest month
  common to the one to five `ShockComponent`s, same method and universe, evidence bounded by the
  observation date and publications by `available_at`. A single shock keeps the stored rank
  and band; a composite ranks the magnitude per channel on the union of the stored rows. Unknown
  companies are returned apart. `max_age_days` (45 by default) sets the staleness warning.
- Command line: `python -m pwb.world_model.shock_lists --shards ... --as-of ... --method ...
  --components '[...]'`. Documented in French in `docs/world_model_shock.md`.
- Under pandas 3, `simulate_shock` with a channel filter that leaves no row raised
  `TypeError` (the empty string-typed `raw_score` column refused arithmetic); scores, signs and
  channel weights are now cast to float, so it returns the known companies as `not_exposed`, without a score.

**pandas pinned to `>=2.2,<3`.** pandas 3 breaks 448 published strategies and the world-model
joins (37 tests already failed with 0.2.1 under pandas 3.1); the server worker runs 2.3.1.
`paperswithbacktest` and the `pwb-toolbox` alias both require `pandas>=2.2,<3`, so a default
install on Python 3.12 now resolves pandas 2.x.

**Alias.**

- Deprecation alias `pwb-toolbox` 0.2.2 requires `paperswithbacktest>=0.2.2` and `pandas>=2.2,<3`.

## 0.2.1 (2026-12-02): private VX futures in the loader and the engine

- `load_futures`, `contract_symbols` and `add_futures` take `dataset=`; `load_dataset` takes `split=`
  and accepts the `paperswithbacktest/` prefix; new `constant_maturity_weights` and
  `VX_FUTURES_DATASET`; `futures_run(..., futures_options={"dataset": ...})` (#106). Keyword-only,
  defaults unchanged: existing code behaves as in 0.2.0. Reading the private VX chain needs a Hub
  token with access to `paperswithbacktest/Futures-Daily-VX`.
- Deprecation alias `pwb-toolbox` 0.2.1 requires `paperswithbacktest>=0.2.1`.

## 0.2.0 (2026-12-01): `pwb-toolbox` becomes `paperswithbacktest`, import `pwb`

- The package is `pwb` (`pip install paperswithbacktest`); the code is the 0.1.57 code
  (futures chains, `tradewind>=0.0.4`) under its new name (`git mv`, history kept). Engine, defaults and NAVs are unchanged:
  Tradewind by default, `PWB_ENGINE=backtrader` to go back.
- **Deprecation alias**: `pwb-toolbox` 0.2.0 (`compat/pwb-toolbox`, its own release, which
  requires `paperswithbacktest>=0.2.0`) keeps `import pwb_toolbox` working. Every
  `pwb_toolbox.<module>` is the very same module object as `pwb.<module>` (one
  `BaseStrategy`, one engine choice, one cache); importing it warns once
  (`DeprecationWarning`); `python -m pwb_toolbox.engine` still answers.
- `pwb.backtesting.bt` is an import path with the engine's `feeds`, `indicators` and
  `analyzers`: `from pwb.backtesting import bt`, `from pwb.backtesting.bt import
  indicators as btind`. A strategy written that way names no engine and follows
  `PWB_ENGINE` (the form the catalogue codemod writes, paperswithbacktest/tradewind#24).
- Kept on purpose: the cache directory `~/.cache/pwb_toolbox/` (no re-download), the
  `PWB_*` variables, the repository name.
- From `main` since 0.1.57: `run_strategy(futures=[{"root": ..., "ranks": (..., 6)}])` no longer
  fails with `ValueError: rank is 1 to 6, got [7]` (#104): past rank 5 the root keeps every
  listed contract; `pwb.world_model.propagate`, the point-in-time propagation of shocks (#100,
  `docs/world_model_shock.md`).

## 0.1.57 (30 Nov 2026)

**Futures chains, listed contracts and a cost per contract, point in time.** Requires
`tradewind>=0.0.4` (its `RollOnVolume` steps on volume only from the nearest contract, the rule
`load_futures_chain(roll_rule="volume")` rolls by).

- `load_futures_chain(root, start, end, ranks=(1, 2), roll_rule="volume", adjustment="none")`:
  the contract held at each rank of the chain, session by session, rolled by the Tradewind
  rule a `Roller` trades (`"volume"`, `"date"` or a rule instance), decided at the previous
  close among the contracts already listed; rank 2 is the next contract of the cycle and
  rolls on the same bar as rank 1. On CL and ES (2019-01 to 2026-11, ranks 1 and 2) the
  symbols held match the dataset's `continuous` table on every session.
- Each row carries the cost of trading that contract that session: `half_spread_bps`,
  `cost_basis`, `cost_year` and `cost_per_contract` (currency per contract and side), from
  the maturity-rank table (default), the per-contract table or the front-month table, with
  fallback in that order. A yearly cost row is never used before its `available_from` date.
- `load_futures_contracts(root, start, end, as_of)`: the contracts listed at `as_of`, without
  the columns only known once a contract has stopped trading (`realised=True` keeps them).
- `load_futures_costs(basis)` and `costs_as_of(costs, rows, keys)`: the yearly cost tables
  and their point-in-time lookup.
- `dataset=` (or `PWB_FUTURES_DATASET`) reads the `daily` and `contracts` tables of another
  dataset with the same layout, through the loader of `load_dataset`; a `daily` table without
  terms takes the multiplier from its `contracts` table.

## 0.1.56 (30 Nov 2026)

**Tradewind is the default backtest engine.**

- `pwb_toolbox.backtesting` runs on [Tradewind](https://github.com/paperswithbacktest/tradewind)
  (`tradewind>=0.0.3`, Apache 2.0, the backtrader API) unless told otherwise. Tradewind
  is now a requirement of the package, not an extra.
- **The way back**: `PWB_ENGINE=backtrader` in the environment (or
  `pwb_toolbox.engine.select("backtrader")` before importing `pwb_toolbox.backtesting`).
  backtrader stays in `install_requires` for one month after this release so the
  variable alone is enough; it then moves to an extra.
- `PWB_ENGINE` is the variable's new name. `PWB_BACKTEST_ENGINE`, its name from 0.1.43
  to 0.1.55, is still read when `PWB_ENGINE` is not set; when both are set,
  `PWB_ENGINE` wins. `python -m pwb_toolbox.engine --engine NAME` sets both for the
  processes it starts.
- On Tradewind, importing `pwb_toolbox.backtesting` makes the name `backtrader` resolve
  to Tradewind (`pwb_toolbox.engine.bind`), as every parity run did with
  `python -m pwb_toolbox.engine`: a strategy that does `import backtrader as bt` after
  importing pwb_toolbox runs on one engine. If the real backtrader was imported first,
  a `RuntimeWarning` names the two ways out instead of mixing the engines' classes.
- Futures (`run_strategy(futures=...)`, `load_futures`, `add_futures`, from #98) need
  no variable any more: they run on the default engine.
- Known gap, Tradewind only: the `execution` harness check stays `pass` on a strategy
  that calls `broker.set_coc(True)` (it reports `cheatOnClose: true` but counts no
  same-bar fill); the NAV is the same as on backtrader. 29 published catalogue strategies set
  cheat-on-close. `tests/test_harness_checks.py` marks the case `expectedFailure` on
  Tradewind.

Parity behind the switch: campaign on 0.1.54 (both engines, one environment, one
papers tree); every divergence explained in the Tradewind repository
(`parity_0154_divergences.md`); engine fixes in tradewind 0.0.3.
