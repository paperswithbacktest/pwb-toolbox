# Changelog

Earlier releases are described in their pull requests and on PyPI; this file starts
with 0.1.56.

## 0.2.0 (unreleased): `pwb-toolbox` becomes `paperswithbacktest`, import `pwb`

- The package is `pwb` (`pip install paperswithbacktest`); the code is the 0.1.56 code
  under its new name (`git mv`, history kept). Engine, defaults and NAVs are unchanged:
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

## 0.1.56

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
