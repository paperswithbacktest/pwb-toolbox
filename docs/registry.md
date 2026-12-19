# Experiment registry

`pwb.registry` keeps track of every backtest you try: declare first, compute, then log.
Everything stays on your machine. This version sends nothing: what a future site would receive is
written to `~/.pwb/outbox/`, so you can read it.

Nothing happens without a `.pwb/registry.yml` file: importing the module has no effect, and
`run_strategy` does not record anything by itself.

## Set up

In a git repository, in the folder of a project:

```bash
python -m pwb.registry init --project allocation
git add .pwb/registry.yml && git commit -m "Add experiment registry"
```

The nearest `.pwb/registry.yml` above the current folder is used, so one repository can hold
several projects in several sub-folders, and several repositories share one account journal.

```yaml
project: allocation
send: {config: yes, metrics: yes, repo_name: yes, subfolder: yes}   # omitted means yes
book: my-book             # optional, registered with `python -m pwb.registry book`
on_duplicate: warn        # warn | block (block needs data= at init)
selection: {trials: 1000, sharpe_std: 0.5}   # optional: annualised Sharpe dispersion
```

## Declare, then log

```python
from pwb import registry

run = registry.init(config={"lookback": 252}, why="Does momentum survive after 2016?",
                    fails_if="deflated Sharpe < 0.95", data={"ETFs-Daily-Price": "bd76588"})
returns = backtest(lookback=252)   # your code: returns in excess of cash, indexed by date
run.log(returns)                   # pass rf= instead if the returns are total returns
```

`registry.resume(run_id)` picks up a declared run, `registry.history()` lists runs and recomputes
the deflated Sharpe ratios at today's trial count, and `registry.save_book(name, returns)`
registers the series new runs are compared with.

The same from the command line:

```bash
python -m pwb.registry declare --config '{"lookback": 252}' --why "..." --fails-if "..."
python -m pwb.registry log RUN_ID returns.csv      # CSV columns: date, return
python -m pwb.registry history
python -m pwb.registry book my-book book.csv
```

## Rules

- A modified or untracked file refuses the declaration. At `log` time, new non-code files
  (outputs) are accepted, but the project's committed code must be the declared one.
- Every declared run counts as one trial, across all projects, with or without results.
- Same code, data revisions and config is a duplicate. Code is fingerprinted on the project's
  sub-folder, `.pwb/` excluded.
- Alpha, beta and t: OLS on monthly returns against the book, on the common window, 36 months at
  least, else `not compared`. A missing series gives `not compared`, never a partial figure.
- [Deflated Sharpe ratios](research-statistics.md) use monthly returns: `account` (every trial of
  the account), `selection` (those trials plus the catalogue the strategy was picked from) and
  `alpha` (returns hedged of the book). The bar is 0.95.

## What is in a payload

Question, failure criterion, run name, project, dates, commit, code fingerprint, data revisions,
duplicate flag and, unless masked, config, metrics (including alpha, correlation, nearest run
name), repository and sub-folder. Never code, data, positions or return series. Absolute paths
written in your texts are replaced by `<path>`. Read your `why` and `fails_if`: they are sent as
written.

## Limits

- Dates come from your local clock and results are declared by your machine: nothing here proves
  them to a third party.
- The journal is hash-chained, which reveals edits of past entries, not a full rewrite.
- Git-ignored files are not fingerprinted.
- Linux and macOS only.
- The journal and series live in `~/.pwb` (or `$PWB_HOME`); they are not synchronised between
  machines.
