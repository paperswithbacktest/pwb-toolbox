# Changelog

Earlier releases are described in their pull requests and on PyPI; this file starts
with 0.1.56.

## Unreleased

- `run_strategy(futures=[{"root": ..., "ranks": (..., 6)}])`: a root held down to rank 6, the
  deepest rank of Futures-Daily-Price's `continuous` table, failed before the run with
  `ValueError: rank is 1 to 6, got [7]` (each held rank also loads the contract it rolls into,
  the next rank's). Past rank 5 the root now keeps every listed contract.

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
