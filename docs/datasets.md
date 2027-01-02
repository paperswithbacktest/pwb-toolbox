# Datasets

## List of datasets

| **Dataset Name** | **URL** | **Description** |
|------------------|---------|-----------------|
| All Daily News | [https://paperswithbacktest.com/datasets/all-daily-news](https://paperswithbacktest.com/datasets/all-daily-news) | Daily aggregated financial and macroeconomic news feed. Useful for sentiment analysis and event-driven strategies. |
| Bonds Daily Price | [https://paperswithbacktest.com/datasets/bonds-daily-price](https://paperswithbacktest.com/datasets/bonds-daily-price) | Historical daily bond price data across government and corporate bonds. |
| Commodities Daily Price | [https://paperswithbacktest.com/datasets/commodities-daily-price](https://paperswithbacktest.com/datasets/commodities-daily-price) | Daily price data for major commodities such as oil, gold, and agricultural products. |
| Cryptocurrencies Daily Price | [https://paperswithbacktest.com/datasets/cryptocurrencies-daily-price](https://paperswithbacktest.com/datasets/cryptocurrencies-daily-price) | Historical daily prices for major cryptocurrencies. |
| ETFs Daily Price | [https://paperswithbacktest.com/datasets/etfs-daily-price](https://paperswithbacktest.com/datasets/etfs-daily-price) | Daily closing prices of exchange-traded funds (ETFs) globally. |
| Forex Daily Price | [https://paperswithbacktest.com/datasets/forex-daily-price](https://paperswithbacktest.com/datasets/forex-daily-price) | Daily foreign exchange rates between major and emerging market currencies. |
| Indices Daily Price | [https://paperswithbacktest.com/datasets/indices-daily-price](https://paperswithbacktest.com/datasets/indices-daily-price) | Historical daily prices for global stock market indices. |
| Stocks 1-Min Price | [https://paperswithbacktest.com/datasets/stocks-1min-price](https://paperswithbacktest.com/datasets/stocks-1min-price) | Intraday 1-minute price data for major equities. Ideal for high-frequency or intraday backtests. |
| Stocks Daily Price | [https://paperswithbacktest.com/datasets/stocks-daily-price](https://paperswithbacktest.com/datasets/stocks-daily-price) | Historical daily stock price dataset covering global exchanges. |
| Stocks Quarterly Balance Sheet | [https://paperswithbacktest.com/datasets/stocks-quarterly-balancesheet](https://paperswithbacktest.com/datasets/stocks-quarterly-balancesheet) | Company-level quarterly balance sheet fundamentals. |
| Stocks Quarterly Cash Flow | [https://paperswithbacktest.com/datasets/stocks-quarterly-cashflow](https://paperswithbacktest.com/datasets/stocks-quarterly-cashflow) | Company-level quarterly cash flow statements. |
| Stocks Quarterly Earnings | [https://paperswithbacktest.com/datasets/stocks-quarterly-earnings](https://paperswithbacktest.com/datasets/stocks-quarterly-earnings) | Quarterly earnings reports and EPS data. |
| Stocks Quarterly Income Statement | [https://paperswithbacktest.com/datasets/stocks-quarterly-incomestatement](https://paperswithbacktest.com/datasets/stocks-quarterly-incomestatement) | Quarterly income statements providing revenue, expenses, and profit metrics. |
| Best Alternative Data | [https://paperswithbacktest.com/datasets/best-alternative-data](https://paperswithbacktest.com/datasets/best-alternative-data) | Curated collection of alternative datasets (e.g., sentiment, macro signals, ESG metrics). |

## Arguments

Load daily stock price data for specific symbols using the load_dataset function. The first call retrieves data for Apple and Microsoft. The second call retrieves the same stocks with `adjust=False`: prices adjusted for splits but not for dividends, with `adj_close` next to them (see [Which price](#which-price-adjust-and-nominal)). The third call loads daily price data for the S&P 500 index:

```python
import pwb.datasets as pwb_ds

df = pwb_ds.load_dataset(
    "Stocks-Daily-Price",
    ["AAPL", "MSFT"],
)

df = pwb_ds.load_dataset(
    "Stocks-Daily-Price",
    ["AAPL", "MSFT"],
    adjust=False,
)

df = pwb_ds.load_dataset(
    "Stocks-Daily-Price",
    ["sp500"],
)
```

### Datasets of several tables: `split`

Some datasets hold several tables. `dataset_tables` lists them without downloading anything, and `split`
chooses one. Without `split`, such a dataset raises `SeveralTablesError`, which names the tables.

```python
pwb_ds.dataset_tables("Futures-Daily-Price")  # {"continuous": 1, "contracts": 1, "daily": 1}
pwb_ds.load_dataset("Futures-Daily-Price", split="daily")
pwb_ds.load_dataset("Futures-Weekly-CommitmentsOfTraders", split="legacy/futures_only")
pwb_ds.load_dataset("All-Daily-GlobalEvents", split="themes", start="2024-03-01", end="2024-03-31")
# One quarter of a large table: the beginning of a file name is a split too.
pwb_ds.load_dataset("Funds-Monthly-Holdings", split="holdings/2024q1", columns=["cusip"])
```

`Stocks-Daily-SecurityMaster` is the exception: without `split` it returns its three tables in one frame, as it
always has, with a `MixedTablesWarning`. Read `split="data"` for the tickers alone.

### Rows without a symbol: `keep_missing_symbols`

A row that matches no ticker (a company that never listed, a filing before the ticker is known) is left out by
default, and a `MissingSymbolWarning` says how many were. `keep_missing_symbols=True` returns them, with `None` in
`symbol`. A table where no row has a symbol, such as `Stocks-Weekly-ClinicalTrialRegistry`, is always returned whole.

```python
pwb_ds.load_dataset("Stocks-Yearly-10KTextChange", keep_missing_symbols=True)  # identified by `cik`
```

### Which price: `adjust` and `nominal`

`Stocks-Daily-Price` has no raw price: its `close` and `adj_close` are both
back-adjusted for every later split. On AAPL, 2020-08-28 (4-for-1 split on the 31st):

| call | columns | AAPL `close` on 2020-08-28 |
|---|---|---|
| `load_dataset(...)` (`adjust=True`, also `get_pricing` and `run_strategy`) | `open/high/low/close` adjusted for splits **and** dividends (`adj_close` renamed `close`) | 120.96 |
| `load_dataset(..., adjust=False)` | `open/high/low/close` adjusted for splits only, and `adj_close` | 124.81 (`adj_close` 120.96) |
| `load_dataset(..., nominal=True)` | either of the above, plus `nominal_open/high/low/close` | `nominal_close` 499.23 |

`adjust=False` is therefore not an unadjusted price. A filter or a sort on a price
level must read `nominal_close`: the close times the ratios of `Stocks-Daily-Splits`
dated after the row (`pwb.datasets.nominal_price(df)` on a frame loaded with
`adjust=False`, `nominal_factor(symbols, dates)` for any rows). Checked against the raw
price of ShortOverShorted, 1999-2026: 92.4 % of stock-months within 10 %, against
43.3 % for `adj_close`. The 31 spin-offs recorded as splits (data-api#227) are
applied, because `close` is adjusted with them (`distributions=False` leaves them out).
A split is applied only to the instrument that traded it: one dated after the series'
last bar (a later holder of the ticker, or a series that stopped before it) is left out
(`by_instrument=False` restores the 0.2.2 rule, every split of the ticker).
`get_pricing(..., nominal=True)` adds the `nominal_close` field (stocks only).

The `extend=True` argument instructs the function to return an extended historical data using indices, commodities, and bonds data.

```python
import pwb.datasets as pwb_ds

df = pwb_ds.load_dataset(
    "ETFs-Daily-Price",
    ["SPY", "IEF"],
    extend=True,
)
```

The argument `rate_to_price=False` specifies that bond yield rates should not be converted to price values in the returned data:

```python
import pwb.datasets as pwb_ds

df = pwb_ds.load_dataset(
    "Bonds-Daily-Price",
    ["US10Y"],
    rate_to_price=False,
)
```

The argument `to_usd=False` indicates that the data should not be converted to U.S. dollars, implying that it might be available in another currency.

```python
import pwb.datasets as pwb_ds

df = pwb_ds.load_dataset(
    "Indices-Daily-Price",
    ["US10Y"],
    to_usd=False,
)
```
### Forex pairs: either spelling

`Forex-Daily-Price` holds each currency pair under one spelling, the one with the
longest history (`USDJPY` since 1971, `XAUUSD` since 1970). A pair can be asked
for under either spelling; the loader reads the series the table keeps and
inverts it when the other spelling was asked for (`open`, `close` → `1/x`,
`high` → `1/low`, `low` → `1/high`, volume unchanged).

```python
import pwb.datasets as pwb_ds

# Default to_usd=True: every pair comes back as dollars per unit of the other
# currency, named XXXUSD, whichever spelling was asked for.
pwb_ds.load_dataset("Forex-Daily-Price", ["USDJPY"])  # symbol JPYUSD, ~0.0063
pwb_ds.load_dataset("Forex-Daily-Price", ["JPYUSD"])  # the same series

# to_usd=False: each name as spelled.
pwb_ds.load_dataset("Forex-Daily-Price", ["USDJPY", "JPYUSD"], to_usd=False)
# USDJPY ~158 (raw) and JPYUSD ~0.0063 (its inverse)
```

## Carry: `fx_carry_return`, `bond_excess_return`, `short_rates`

A backtest that holds a `Forex-Daily-Price` pair books the spot change only, and one that
holds a `Bonds-Daily-Price` series books the price of a constant-maturity zero. The papers
report the excess return: spot change plus interest differential for a currency, return in
excess of the local cash rate for a bond. These functions rebuild it from the short rates
of `Bonds-Daily-Price`, each currency reading the first series of its own list with a fresh
quote: USD, GBP, JPY, CAD, IDR, RUB 3M, 1M, 6M, 1Y; EUR German 3M, 6M, 1Y, 1M, then French
3M, 1M, 6M, 1Y; BRL, INR 3M, 6M, 1Y; ZAR 3M only; **AUD, CNY and KRW 1Y only**
(`CURRENCY_RATE_SOURCES`, `COUNTRY_RATE_SOURCES`). CHF, SEK, NOK, NZD, DKK, MXN, PLN, CZK, HUF
and ILS have no bill yield there and read a 3-month interbank rate, a monthly average of
`All-Monthly-InterestRates` (`MONTHLY_RATE_SOURCES`).

```python
from pwb.datasets import fx_carry_return, bond_excess_return, short_rates

short_rates(["USD", "JPY", "AUD"], start="2000-01-01")        # decimals, known at each close
fx = fx_carry_return(["AUDUSD", "USDJPY"], frequency="M")      # long AUD, long JPY vs USD
fx[["date", "symbol", "spot_return", "carry", "total_return"]]
bond_excess_return(["IT10Y", "US10Y"], frequency="M")          # excess over the local cash rate
```

- **Point in time.** The period from the close of `t` to the close of `t'` earns the rates
  quoted at `t` (ACT/365). Each quote is the median of itself and the two before it, so a
  one-day bad print never becomes the rate, and a quote older than `max_stale_days` (10) is
  no rate.
- **Monthly averages are used late.** That table says when it was collected, not when each
  figure came out. So the average of month M is used from the first day of month M+2 (January
  from 1 March), until the next one is due plus `max_stale_days`. It is the latest vintage.

  | currency | series | first day used | note |
  |---|---|---|---|
  | CHF | 3-month; overnight before | 1989-03-01 | overnight until 1999-08; noisy before 1989, left out |
  | SEK | 3-month | 1982-03-01 | |
  | NOK | 3-month | 1979-03-01 | |
  | NZD | 3-month | 1974-02-01 | |
  | DKK | 3-month | 1987-03-01 | the pair starts in 2009 |
  | MXN | 3-month | 1997-03-01 | the overnight series runs about 2.5 points lower, not used |
  | PLN | 3-month | 1991-08-01 | |
  | CZK | 3-month | 1993-03-01 | the pair starts in 2010 |
  | HUF | 3-month; overnight in its gaps | 1991-03-01 | 28 months missing, one zero |
  | ILS | 3-month | 1992-03-01 | |

  An interbank rate holds a bank credit premium a Treasury bill does not: about 0.35 point on
  average in dollars since 1982. It enters the carry of these ten against the dollar bill.
- **Mixed tenors.** A 1-year yield carries a term premium a 3-month bill does not, and it
  enters the carry (AUD against USD is a 1-year rate against a 3-month one). Each row says
  which series each rate came from: `source_foreign` and `source_usd` in `fx_carry_return`,
  `source_local` in `bond_excess_return`, `short_rates(..., return_sources=True)`.
- **Day count.** ACT/365 for every currency. USD, EUR and CHF money markets quote ACT/360,
  so their rates are understated by 1.4 % of themselves, about 7 bp a year at 5 %, and by
  the same amount on both legs when both are 360-day rates.
- **Formula.** Currency: `S'/S * (1 + r_foreign tau) - (1 + r_usd tau)`; `carry` is that minus
  the spot return, the credit a spot backtest is owed. Bond: the zero held from `t` to `t'`
  (`(1 + y)^T / (1 + y')^(T - tau) - 1`) minus the local rate times `tau`.
- **No rate.** SGD, HKD, TRY, THB and most other emerging currencies have no short rate in the
  catalogue. `missing="raise"` (default) names them, `"nan"` leaves their carry
  NaN, `"spot"` gives them none and warns (`CarryRateWarning`).

## Datasets with several generations: `all_generations`

The World Model tables publish a whole new copy at each build and keep the earlier ones.
`load_dataset` reads the current one only, the one the repository's `manifest.json` names (for
`WorldModel-Edges`, the current one of each family). `all_generations=True` reads every copy: a
row is then repeated once per generation that holds it. It is for comparing builds; a
point-in-time read does not need it, as each generation carries the dated history (`known_at`).

## Reading an older revision: `PWB_DATASET_REVISIONS`

`PWB_DATASET_REVISIONS="Name=sha,Name=sha"` makes `load_dataset`, `get_pricing` and the
cost tables read the named datasets at an older commit of the Hub (a prefix of seven digits
or more is enough); a dataset that is not listed is read at its latest commit, and a
revision that cannot be found raises `DatasetRevisionError` instead of reading the latest.
`pwb.datasets.revisions.read_log()` returns `{dataset: sha}` of the loads since the log was
last cleared. See "Replaying a run: dataset revisions" in the backtesting guide
(`python -m pwb.docs backtesting`).

## Minute bars: bound the read with `start`, `end` and `columns`

`Stocks-1Min-Price`, `Cryptocurrencies-1Min-Price` and `Forex-1Min-Price` are
stored as one parquet shard per month (`data/train-YYYY-MM.parquet`, about
350 MB a month for the stocks, ~75 GB in all). `symbols=` alone keeps memory
bounded to the matching rows, but every month is still downloaded. Pass a
window and the columns you use:

```python
import pwb.datasets as pwb_ds

bars = pwb_ds.load_dataset(
    "Stocks-1Min-Price",
    symbols=["SPY", "QQQ"],
    start="2024-01-01",
    end="2024-03-31",
    columns=["adj_open", "adj_close", "volume"],
)
```

- **`start`, `end`** (date-like, inclusive) select the shards to download by
  the month in their names, before anything is fetched, and filter the
  `datetime` column (or `date`) inside the parquet read. A bare date covers the
  whole day (`end="2024-03-31"` keeps the bars of 31 March); a bound with a time
  of day (`"2024-03-15 09:30"`) is compared with the stored timestamps, which
  are naive. One shard on each side of the window may be opened as slack for
  bars shifted across a month boundary; their rows outside the window are
  dropped on read. Either bound may be left open.
- **`columns`** reads only those columns plus the keys (`symbol`,
  `datetime`/`date`). Stock bars have `adj_open`, `adj_high`, `adj_low`,
  `adj_close` and `volume`; crypto and forex bars have `open`, `high`, `low`,
  `close` and `volume`. An unknown column is an error.
- Rows and columns are filtered by Arrow before pandas sees them, so a shard is
  never materialised whole.

The same parameters work on every dataset whose shards are named by period
(the daily price tables are monthly too). On the daily price tables `columns`
selects among the adjusted result, since the adjustment needs every price
column. Without `start`, `end` and `columns`, `load_dataset` behaves as before;
on a minute dataset it then emits an `UnboundedMinuteLoadWarning`, because it is
about to download every month.

## Option chains: `load_option_chain`

`Options-Daily-Price` holds every US-listed option contract that traded since June 2014, one row per contract and session (about 560 million rows, ~20 GB). It is not loaded with `load_dataset`, which downloads every shard before filtering and refuses this dataset. Use `load_option_chain`, which downloads only what it is asked for:

```python
from pwb.datasets import load_option_chain

chain = load_option_chain(
    ["SPY"], "2024-01-01", "2024-03-31",
    columns=["expiration", "strike", "option_type", "close", "volume", "implied_volatility", "delta"],
)
```

- `underlyings` (required): the tickers as the table spells them, the name at the time (`"FB"` before June 2022, `"SPX"` for SPX and SPXW).
- `start`, `end` (required): the session window, inclusive. Only the monthly shards that meet it are opened.
- `columns` (optional): what to download besides `symbol`, `date` and `underlying`. Fewer columns, fewer bytes.

Inside each month only the row groups of the requested chains are fetched, by HTTP range requests: one chain-month costs a few MB (SPY, October 2026: 7.7 MB of a 274 MB shard). `implied_volatility` and the greeks are computed from the last trade of the day; see the dataset card for how far to trust them.

The loader does not answer an empty frame for a reason it could name:

- a source that answers range requests with whole files raises `RangeNotSupportedError` (nothing is downloaded whole); through the API, with `HF_ACCESS_TOKEN` also set, it reads from the Hub instead and says so in a warning;
- a file list whose names carry no month is sorted by the `date` statistics in each file's footer (one range request per file), with a warning;
- a window the table does not cover, or chains with no row in it, return an empty frame with a warning that says which.

## Futures: `load_futures` and `add_futures`

`Futures-Daily-Price` holds every outright contract of CME, CBOT, NYMEX and COMEX since April 2017: one row per contract and session with its terms (`daily`), one row per contract (`contracts`), and continuous series of rank 1 to 6 per root rolled on volume (`continuous`). The layout is Tradewind's `tradewind.futures.future_table`, so a backtest holds real contracts and rolls them with real orders.

```python
from pwb.datasets import add_futures, load_futures

daily = load_futures("CL", start="2020-01-01")                        # one row per CL contract and session
terms = load_futures(["CL", "GC"], kind="contracts")                  # last trade date, multiplier, tick, currency
chain = load_futures("CL", kind="chain")                              # tradewind.futures.FutureChain, no feeds
front = load_futures("CL", kind="continuous", rank=1, adjust="ratio") # open/high/low/close/volume, signals only
curve = load_futures("CL", kind="continuous", rank=[1, 2])            # raw and both adjusted copies, two ranks
```

- `roots`: product codes (`"CL"`, `"ES"`, `"ZN"`), `None` for every root.
- `kind`: `"daily"` (default), `"contracts"`, `"continuous"` or `"chain"` (needs `tradewind.futures`).
- `rank`, `adjust` (`kind="continuous"` only): ranks 1 to 6; `adjust=None` keeps every column, `"ratio"`, `"difference"` or `"none"` returns that series as `open/high/low/close/volume`. Rank 1 is the contract `RollOnVolume(days_before=5)` holds, decided on the previous close; rank *k* is the (*k* - 1)-th listed contract after it.
- `start`, `end`: a date window (`daily`, `continuous`).

**Never trade an adjusted series.** An adjusted level was never quoted, and every one before the latest roll moves when a roll is added. Trade the contracts:

```python
import tradewind as tw
from tradewind.futures import Roller, RollOnVolume
from pwb.datasets import add_futures

class Long(tw.Strategy):
    params = (("chain", None),)

    def __init__(self):
        self.roller = Roller(self, self.p.chain, RollOnVolume())

    def next(self):
        self.roller.target(1)          # one contract, rolled by two orders that each pay their cost

engine = tw.Engine()
chains = add_futures(engine, ["CL"], start="2018-01-01", margins={"CL": 6000}, commission=2.5)
engine.addstrategy(Long, chain=chains["CL"])
engine.broker.setcash(100_000)
engine.run()
```

`add_futures` loads the `daily` rows of the roots, builds a `FutureSpec` per root from the terms (`futures_specs`: multiplier, tick, currency; margins and commission are yours to give, the dataset has none) and calls `tradewind.futures.add_futures`: one feed per contract, the expiries (`at_expiry="raise"` stops a run that holds a contract past its last trade date; `"close"` closes it), the margin model, and the chain each `Roller` rolls on. A settlement flagged `settlement_suspect` (another session's settlement, stamped a day early: `CLK20` reads -37.63 on 17 April 2020) is dropped, so that session settles on its traded close. Only the contracts the rolled series hold at `ranks=(1, 2)` (default) are added, each with all its sessions (`contract_symbols`); `ranks=None` adds every listed month. A strategy in the usual card shape trades futures through `run_strategy(..., futures=[...])` (see the backtesting page). `tradewind.futures` is on Tradewind's `main` after 0.0.2; the reads (`daily`, `contracts`, `continuous`) need no Tradewind.

### Chains, listed contracts and costs, point in time: `load_futures_chain`, `load_futures_contracts`

```python
from pwb.datasets import load_futures_chain, load_futures_contracts, load_futures_costs

chain = load_futures_chain("CL", "2020-01-01", "2024-12-31", ranks=(1, 2), roll_rule="volume", adjustment="none")
listed = load_futures_contracts("ES", as_of="2023-06-30")       # contracts whose first trade date is reached
costs = load_futures_costs("rank")                              # a yearly cost table, available_from as a date
```

- `load_futures_chain` rebuilds each rank with a Tradewind rule (`"volume"`: `RollOnVolume()`, `"date"`: `RollOnDate()`, or a rule instance), decided at the previous close among the contracts already listed. Rank 2 is the next contract of the root's liquid cycle and rolls on the same bar as rank 1. One row per date, root and rank: `symbol`, `last_trade_date`, `rolled`, `open/high/low/close` (adjusted when `adjustment` is `"ratio"` or `"difference"`), `volume`, `adjustment`, `price` (raw settlement), `multiplier`, `maturity_rank` (rank among the root's contracts printing that session, serial months counted).
- Costs per contract and session (`costs=`): `"rank"` (default) reads `Futures-Yearly-MaturityRankCostParams` at the contract's maturity rank, `"contract"` the contract's own row of `Futures-Yearly-TransactionCostParams`, `"front"` `Futures-Yearly-FrontMonthCostParams`; a missing row falls back to the next table. Columns `half_spread_bps`, `cost_basis`, `cost_year`, `cost_per_contract` (half the spread x price x multiplier, per contract and side). **A row is used only from its `available_from` date**: a 2023 session pays 2022 figures at best (`costs_as_of`). `spread=` picks the measure (`"spread_bps"`, `"spread_rth_bps"`, `"spread_med_bps"`, `"eff_spread_bps"`).
- `load_futures_contracts` drops `first_session`, `last_session`, `n_sessions` and `total_volume`, known only once the contract stops trading (`realised=True` keeps them).
- `dataset=` (or `PWB_FUTURES_DATASET`) reads another dataset with the same `daily` and `contracts` tables through the loader of `load_dataset`.

## Kenneth French's Data Library: `load_french`

The Fama-French factors, the momentum and reversal factors, the industry portfolios and the sorted portfolios of [Kenneth R. French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) are loaded on the fly from the author's site. **They are not on the Hub and not behind the PWB API**: the library grants no redistribution right, so the zip is downloaded on your machine and kept in a local cache. Cite the library in anything you build on it.

```python
from pwb.datasets import load_french, load_french_blocks, french_datasets

ff5 = load_french("ff5")                                  # monthly, decimal returns
mom = load_french("mom", frequency="daily")
ind48_ew = load_french("ind48", weighting="equal")
ff3_annual = load_french("ff3", frequency="annual")
firms = load_french("25_size_bm", block="number_of_firms_in_portfolios")
french_datasets()                                         # every file of the library
```

- `name`: an alias (`ff3`, `ff5`, `mom`, `st_rev`, `lt_rev`, `ind5` ... `ind49`, `25_size_bm`, `100_size_bm`) or any file name of the library, e.g. `Portfolios_Formed_on_ME` or `6_Portfolios_ME_Prior_12_2`.
- `frequency`: `monthly`, `annual` (both read the main file), `daily`, `weekly`.
- `weighting`: `value` (default) or `equal`, for portfolio files.
- `block`: any other table of the file (`load_french_blocks(name)` lists them: number of firms, average size, BE/ME...). Those are left as published; return tables are divided by 100.
- `-99.99` and `-999` are NaN. Monthly rows are dated at the month end, annual rows at December 31.

**No point-in-time.** The library is recomputed at each update (about monthly) and the whole history changes with it; only the latest computation is served, so no historical vintage can be loaded. Each frame carries `attrs["downloaded_at"]` and `attrs["crsp_vintage"]` (e.g. `"202609"`) to tie a result to the copy it was computed on.

**Cache.** `$PWB_FRENCH_CACHE_DIR`, else `$PWB_CACHE_DIR/french`, else `~/.cache/pwb/french`; copies are timestamped. A copy younger than `max_age_days` (7) is used without any request, `refresh=True` downloads again, and when the site is unreachable a stale copy is used with a warning.
