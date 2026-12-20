# World Model

`pwb.world_model` reads the PWB World Model — companies, their
identifiers over time, and the relations between them — **as it was knowable
at a date**. The tables are private datasets on the Hugging Face Hub:

| Dataset | Content |
|---|---|
| `WorldModel-Entities` | One row per version of an entity (name, type, country) |
| `WorldModel-Identifiers` | Tickers, CIKs, CUSIPs... mapped to an `entity_id`, with time intervals |
| `WorldModel-Edges` | Relations between entities: the certified families in one store, read by default |
| `WorldModel-Edges-<Family>` | Relations between entities, one dataset per family (Research, TextSimilarity; rollback) |

Reading them needs a Hub token that can see them (`HF_ACCESS_TOKEN`, or
`huggingface-cli login`).

## The point-in-time rule

Every row carries two clocks:

- `known_at` — when the public could know it. At date T, a row with
  `known_at > T` does not exist: a correction published after T never changes
  what a backtest sees at T.
- `[valid_from, valid_to)` — when the row is true in the world. The interval is
  half-open: `valid_to` is the first day of the next state, and empty when the
  state is still open.

The tables are append-only. To read them at T, each key (an identifier, an
entity, an edge) keeps the rows of its **latest publication** with
`known_at <= T`; the answer is the row whose interval holds the date. A later
publication of a key replaces the earlier one — that is how an interval gets
closed or corrected.

`as_of` is turned into a knowledge cutoff this way:

- a date, or a midnight timestamp without timezone (a daily bar's index): the
  end of that day, New York time — a strategy deciding on that day's close
  may use what was published during the day;
- a timestamp with a time and no timezone: that instant, New York time;
- a timezone-aware timestamp: that instant.

## Resolving a ticker

```python
from pwb import world_model as wm

wm.resolve("GOOGL", "2024-01-02")                # -> "E..." or None
wm.resolve("GOOGL", "2024-01-02", details=True)  # entity_id, cik, name, source, confidence, interval
wm.resolve("0001652044", "2024-01-02", scheme="cik")
```

`None` means the identifier does not resolve at that date with what was known
then; nothing is guessed. A ticker reused by two companies resolves to each at
its own dates.

`date=` tests the intervals on another day than `as_of`: today's knowledge of
who held a ticker years ago. That is research, not a backtest — it reads rows
published after that day.

## A whole panel

A backtest resolves a universe at every rebalance. Do it in one call:

```python
import pandas as pd

dates = pd.bdate_range("2015-01-01", "2020-12-31", freq="BME")
panel = wm.resolve_panel(["AAPL", "GOOGL", "DELL"], dates)   # one row per (ticker, date)
ids = panel.pivot(index="date", columns="ticker", values="entity_id")
```

Each date is its own knowledge cutoff, so the panel is point-in-time row by row.
`pairs=True` zips two equal-length sequences instead of crossing them; `as_of=`
fixes one cutoff for every row. The cost is linear in the number of rows read
and of queries: prefer it to calling `resolve` in a loop.

## The graph

```python
edges = wm.get_graph("2020-12-31", relations=["customer_of"])
```

Returns the edges (`src`, `dst`, `relation`, `weight`, `sign`, `valid_from`,
`valid_to`, `known_at`, `source`, `source_doc`, `confidence`, `method`,
`evidence`) knowable at `as_of` and true on its date. Each edge
`(src, dst, relation, method)` keeps its latest publication.

- `method=None` (or `"latest"`): for each relation, the extractor whose latest
  publication visible at `as_of` is the most recent; `"all"` keeps every
  method side by side; a name or a list selects them.
- `supplier_to` is derived from `customer_of` with `src` and `dst` swapped.
- `date=` tests the intervals on another day than `as_of`. An edge describing a
  past fiscal period is valid over that period, so asking for the period that
  was last reported may need an earlier `date`.
- `period="latest_known"` lets the reader choose the vintage instead: for each
  edge, among the rows with `known_at <= as_of`, the most recent period
  (largest `valid_from`) in its latest publication, whatever `valid_to` says.
  The period read is returned in a `reference_period` column. A 2023 table
  published in 2025 is read at 2026-01-01 and ignored at 2025-01-01, where the
  latest period then known is read. `date=` does not apply.

```python
edges = wm.get_graph("2026-01-01", relations="io_flow", period="latest_known")
```

Use `recipes=True` to compute an explicitly requested relation from dated inputs:

| Relation | Inputs and timing |
| --- | --- |
| `text_similar` | `Stocks-Yearly-Sections10K`. Cosine between business sections using the preceding year's IDF. The filing acceptance is used when available; a date-only filing becomes available at 23:59:59 New York time. |
| `concerns` | `Stocks-Daily-Disclosures8K`, `Stocks-Daily-Text8K`, and `Stocks-Weekly-EarningSurprise`. An event needs both an available observation and an available issuer link. An earnings surprise also needs its release date. |
| `nav_corr` | `Strategies-NAV`. Correlations of residual monthly returns over disjoint 36-month windows. For a New York reading date D, the latest eligible NAV is the last close strictly before D, including for a date without a time. The window must have closed and the pinned NAV snapshot must be public. |

```python
events = wm.get_graph("2025-03-03", relations="concerns", period="latest_known", recipes=True)
correlations = wm.get_graph("2026-01-01", relations="nav_corr", period="latest_known", recipes=True)
```

Include the input dataset revisions in the pin for repeatable results. A
local `Strategies-NAV` directory also requires `publication.json` with
`tag` (the `YYYY-MM-DD` NAV tag) and `published_at` (an ISO 8601 timestamp
with its timezone). Expect a cold text recipe to read the input shards. It
keeps term counts for at most two calendar years at once. Remote recipes
read only the required Parquet columns at the pinned revision.

Published graph families remain the default until parity is established. An unreadable recipe input
raises an error rather than falling back as if the source were unpublished.
Use `families=[...]` without recipe opt-in to select an archived family. The events recipe uses a
new method because the inputs and event set differ from the archive;
select it explicitly with `method="events:v2:filings-and-earnings-surprises"`.
If the selected archive or necessary input is absent and no fallback can
be read, `get_graph` raises `WorldModelNotAvailable`.

An explicit `relations="issuer_of"` request keeps the published issuer edges
when they are known at `as_of`. This preserves existing historical queries
until the linked recipe passes the parity gate. Where no stored issuer edge
is known, the reader can derive company-to-share-class edges from the linked
SecurityMaster. An explicit `families=` always selects stored edges.

The recipe merges adjacent intervals for the same issuer and share class
across a ticker change. Disputed intervals remain gaps. Each result carries
the latest publication of its supporting evidence, including evidence for
its endpoints. A pinned snapshot can only replay the history retained in
that generation; pin an earlier generation when replaying a superseded
open assignment.

```python
securities = wm.security_master("2026-01-01")
price_map = wm.security_master("2026-01-01", price_series=True)
```

These reads return dated identity rows and price aliases, respectively, with
their half-open intervals. Use a preferred successor only when its price is
present on the trading session. An unpublished table raises
`WorldModelUnpublished`. An unreadable manifest or Parquet raises
`WorldModelNotAvailable` and identifies the table.

Each selected SecurityMaster shard must declare the dated format
`pwb.security_master.known_at=dated_evidence_versions_v2` in its Parquet
metadata (data-api #283). In that format `known_at` is the earliest public
proof of a row (filing, effective date or session; `known_at_basis` says
which), and a closed interval is also published open until its end was
public. Both reads apply the reading rule: rows known at `as_of`, then per
(`entity_id`, `ticker`, `valid_from`) — or (`series_symbol`, `entity_id`,
`valid_from`) for the price-series map — the latest version. A Hub 404 may indicate a private dataset that the
credentials cannot read. The reader raises `WorldModelNotAvailable` and
reports the access or availability failure.

### Prices by company: `get_pricing(..., security_master=True)`

Off by default. With the option, a stock ticker passed to
`pwb.datasets.get_pricing` means the company that traded under it on each
date: the identity table, read at `security_master_as_of` (default
`end_date`), gives the owner of the ticker over the window; the price-series
map gives that company's series in `Stocks-Daily-Price`; its bars over those
dates are returned under the requested ticker. `EQR` over 2005 reads the
series now filed under `VMRK`; `VMRK` over 2005 has no bar; a copy the price
files still carry (`duplicate_of`, e.g. `FORD`) is replaced by the series it
repeats. Tickers absent from the SecurityMaster (ETFs, indices, crypto) are
routed as usual.

## Pinning and local builds

```python
model = wm.WorldModel(revision={"WorldModel-Identifiers": "<commit sha>"})
model.resolve("GOOGL", "2024-01-02")
```

A backtest is reproducible from `(as_of, method, revision)`. Without a
revision, the current commit of each table is read and recorded by the
prepared-data cache, except the edges: the certified families are read from
the `WorldModel-Edges` store at a commit pinned in the package (0.2.5:
`b1cc3bb8`). `revision={"WorldModel-Edges": "<sha>"}` reads another commit of
the store, `{"WorldModel-Edges": None}` the per-family `WorldModel-Edges-<Family>`
repositories, and a family pin (`{"WorldModel-Edges-Strategy": "<sha>"}`) takes
precedence over the store. Research and TextSimilarity are read from their own
repositories.

`WorldModel(local_dir=...)`, or the `PWB_WORLD_MODEL_DIR` environment
variable, reads a local build instead of the Hub: one sub-directory per table,
holding the Parquet shards or several generations with a `manifest.json` each
(the newest is read). Shards are named after the year of `known_at`; a read
never opens a shard from after its cutoff.

## Reading a table with `load_dataset`

`load_dataset("WorldModel-Identifiers")` returns the raw rows of the current generation, without
the reading rules above. `all_generations=True` adds the superseded generations (column
`vintage`), including rows that a later build corrected or withdrew: do not resolve an identifier
on that mix.

