# Experiment registry

`pwb.registry` keeps track of every backtest you try: declare first, compute, then log.
Everything stays on your machine unless you send it: what the site receives is written to
`~/.pwb/outbox/`, so you can read it first. See [Send to the site](#send-to-the-site).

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
send: {config: no, names: yes, metrics: yes, repo_name: no, subfolder: no, series: no, questions: no}   # the defaults
book: my-book             # optional, registered with `python -m pwb.registry book`
on_duplicate: warn        # warn | block (block needs data= at init)
sync: no                  # yes: send at each declaration and result
selection: {trials: 1000, sharpe_std: 0.5}   # optional: annualised Sharpe dispersion
fingerprint: {include: ["params.json"], exclude: ["results/*"]}   # optional
```

## Declare, then log

```python
from pwb import registry

run = registry.init(config={"lookback": 252}, why="Does momentum survive after 2016?",
                    fails_if="deflated Sharpe < 0.95", data={"ETFs-Daily-Price": "bd76588"})
returns = backtest(lookback=252)   # your code: returns in excess of cash, indexed by date
run.log(returns, verdict="rejected")   # pass rf= too if the returns are total returns
```

`registry.resume(run_id)` picks up a declared run, `registry.history()` lists runs and recomputes
the deflated Sharpe ratios at today's trial count, and `registry.save_book(name, returns)`
registers the series new runs are compared with.

The same from the command line:

```bash
python -m pwb.registry declare --config '{"lookback": 252}' --why "..." --fails-if "..."
python -m pwb.registry log RUN_ID returns.csv --verdict inconclusive   # CSV columns: date, return
python -m pwb.registry verdict RUN_ID rejected     # a logged run that has no verdict yet
python -m pwb.registry history
python -m pwb.registry book my-book book.csv
```

## Market, stress and what you state about a run

```python
run.log(returns, benchmark=spy, stress={"costs x2": slower, "1 day late": late})
run.check("costs", True)        # the returns include trading costs
run.check("tradewind", True)    # replayed in Tradewind, no unexplained gap
run.check("paper", True)        # paper traded as expected
```

`benchmark` is the market over the same dates, in the same units as `returns`. Each entry of
`stress` is your backtest rerun under worse conditions; only its Sharpe ratio, annual return and
maximum drawdown are kept. `check` states a fact about the run, and replaces what was stated before. The site turns these
into figures and rough odds; it writes no verdict.

## Verdict

`verdict` is what you conclude against `fails_if`: `rejected`, `passed` or `inconclusive`.
The registry never deduces it: a Deflated Sharpe ratio above the bar is not a pass when your
criterion says otherwise. Without a declared verdict the site only says whether that ratio is
above or below the bar.

Give it to `log`, or add it later, once, with `python -m pwb.registry verdict RUN_ID rejected`
(`registry.resume(run_id).set_verdict("rejected")`). A verdict cannot be changed or removed,
and adding one does not touch the results. It is a value of a closed list, so it is sent
whatever `send` says, `metrics: no` included.

## Questions

Group runs under the question they answer. A question holds sub-questions; each takes a short
answer, a run, or both, and reads "not tested yet" until then.

```python
q = registry.question("Does cash instead of bonds help?")   # prints nothing; q.id
q.ask("With cash instead of IEF?", run=run)                   # returns 1
q.ask("Does it hold on data not read yet?")                   # not tested yet
q.answer(1, "Only 2021-2022: it loses 0.17 in 2016-2020")
q.close("No.")                                                # status done
registry.open_question(q.id).set_status("frozen")
```

The same from a shell: `python -m pwb.registry question open|ask|answer|close|status`, and
`history` lists questions first, the open ones on top.

Statuses: `not_started`, `frozen`, `in_progress`, `ko`, `done`. A new question is `not_started`
and becomes `in_progress` with its first run, unless a status was chosen.

Questions stay on your machine unless `send: {questions: yes}`: their words say what the idea
is. Once sent, the status can also be changed on "My experiments"; your code does not undo that
unless it sets a status itself. `registry.pull()` (and `history`, when a key is set and the
project syncs) reads such changes back.

## Instruction for your agent

> Set up pwb.registry in this repository (`python -m pwb.registry init`, `sync: yes`). Declare
> every backtest with `registry.init` before you compute it, with a `fails_if` you can check.
> Then log its excess returns with `run.log(returns, verdict=...)`: `rejected` when `fails_if`
> is met, `passed` when it was checked and is not met, `inconclusive` when it could not be
> checked. Do not judge from the Deflated Sharpe ratio alone unless `fails_if` says so.
> Read `PWB_API_KEY` from the environment and never write it to a file.

## Send to the site

Your runs then appear in "My experiments" on paperswithbacktest.com, visible to you only.

```bash
export PWB_API_KEY=...             # your account's API key (never put it in registry.yml)
python -m pwb.registry push        # everything not sent yet; --project NAME to restrict
```

With `sync: yes` in `registry.yml`, a run is also sent when it is declared and when its results
are logged, so the site dates the declaration before the results exist. `push` sends the whole
outbox, projects without `sync` included.

- The request body is the outbox file, unchanged. HTTPS only, redirects are not followed.
- Offline or refused: nothing is lost, the file is sent by a later `push` (or, with `sync: yes`,
  at a later declaration). `log` and `init` never fail because of the network; they warn.
- What the site received is not replaced or deleted by a later push.
- `PWB_API_URL` changes the address (HTTPS).

## Push a series as a version of an experiment (not released yet)

```python
registry.push_returns("PAA tactical allocation", monthly_total_returns, commit="e322ab7")
```

```
python -m pwb.registry push-returns "PAA tactical allocation" returns.csv --commit e322ab7
```

The series (monthly, simple, **total** returns: 0.012 is 1.2 %, at least 24 consecutive months) becomes
the next numbered version (v1, v2...) of the experiment named by its title, with the commit hash of
the code (default: `HEAD` of the current folder). It is private to your account. The same series sent
again is the same version; a different series from the same commit is a new one. The site accepts it
only once its `EXPERIMENT_SHEETS` switch is on; until then the command says it is switched off. The
returns are never printed or put in an error.

## Rules

- A modified or untracked file refuses the declaration. At `log` time, new files that are not
  code or configuration (outputs) are accepted, but the committed code must be the declared one.
- The code fingerprint covers, in the project's sub-folder (`.pwb/` excluded), committed files
  ending in `.py .pyi .pyx .pxd .ipynb .r .jl .sql .sh .rs .c .cc .cpp .h .hpp .java .scala
  .js .m .yml .yaml .toml .ini .cfg`, `Makefile`, `requirements*.txt` and submodules. For a notebook, only its code
  cells. Anything else, JSON and CSV included, does not count: pass such parameters in `config=` or add the
  file to `fingerprint.include`. A result committed as YAML would make a rerun look new: list it
  in `fingerprint.exclude`. Patterns are relative to the project's sub-folder, `*` also matches
  `/`, and `exclude` wins.
- Config values are compared as numbers (`1` and `1.0` are the same config). Dataset names start
  with a letter, revisions are identifiers without spaces, 20 datasets at most.
- Same code, data revisions and config is a duplicate. With `block`, it is refused at `init` and
  again at `log`, when the revisions given there make it one.
- Returns are daily or monthly, with no month missing. Other frequencies are refused.
- Every declared run counts as one trial, across all projects, with or without results.
- Alpha, beta and t: OLS on monthly returns against the book, on the common window, 36 months at
  least, else `not compared`. A missing series gives `not compared`, never a partial figure.
- [Deflated Sharpe ratios](research-statistics.md) use monthly returns: `account` (every trial of
  the account), `selection` (those trials plus the catalogue the strategy was picked from) and
  `alpha` (returns hedged of the book). The bar is 0.95. `selection` and `alpha` are never above
  `account`, and are not computed when it is not.
- The dispersion across trials takes one point per distinct code and config (and per distinct
  series): its first result. A rerun adds a trial, never a point.
- Near-copies (a dummy parameter, a tiny change in the data) do add points and narrow the
  dispersion. So the dispersion is never under the sampling error of a null Sharpe ratio of the
  same length, `1/sqrt(T)` (months; also for `selection` and `alpha`), and the Sharpe ratio to
  beat never goes down: the highest one held after any logged run stays. Logging more runs can
  only lower a run's deflated ratios. An early pair of very different runs therefore weighs on
  what follows, mostly while there are few trials.

## What is in a payload

Project, run id, dates, commit, code fingerprint, data revisions, duplicate flag, the verdict
if you declared one and, unless
masked, metrics (with alpha, correlation and deflated Sharpe ratios), repository and sub-folder.
Never code, data or positions.

- `series: yes` adds the monthly returns of the run and of its `benchmark`, so that the site can
  draw them. Without it, no return series leaves your machine.

- `why` and `fails_if` are never sent. (`notes:`, of 0.2.16 and 0.2.17, is ignored.)
- Run names are sent **exactly as written**; `names: no` masks them. The name of the nearest run
  is sent only if that run allowed names too.
- `config: yes` adds scalar parameters (numbers, booleans, one-line strings of 100 characters at
  most), 32 keys at most; lists and dicts are masked. These strings are not cleaned either.
- The project name is always sent. `init` picks a neutral one unless you pass `--project`.

## Limits

- Dates come from your local clock and results are declared by your machine: nothing here proves
  them to a third party.
- The journal is hash-chained and its head is kept in a second file, `journal.head`: edits and
  truncations are detected. Someone who rewrites both files (or deletes both) is not.
- An incomplete last line, left by an interrupted write, is moved to `journal.partial-*` with a
  warning. If writing the head fails, it catches up later; until then, removing the entries it
  does not yet cover goes unnoticed.
- A commit that changes a code comment and the data at once makes a rerun look like a new point.
- Git-ignored files are not fingerprinted.
- Linux and macOS only.
- The journal and series live in `~/.pwb` (or `$PWB_HOME`); they are not synchronised between
  machines.
