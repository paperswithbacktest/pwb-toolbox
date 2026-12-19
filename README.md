<div align="center">
  <img src="static/images/systematic-trading.jpeg" height=200 alt=""/>
  <h1>Papers With Backtest Toolbox</h1>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"/></a>
</div>

The `paperswithbacktest` package (import name `pwb`; formerly `pwb-toolbox`, import `pwb_toolbox`) is designed to provide tools and resources for systematic trading strategies. It includes datasets and strategy ideas to assist in developing and backtesting trading algorithms.


## Installation

To install the package:

```bash
pip install paperswithbacktest
```
This package requires Python 3.10 or higher.

To use PWB datasets, you can supply a Papers With Backtest API key via the `PWB_API_KEY` environment variable. When that is set,
`load_dataset` will download parquet shards directly from the PWB API, four at a time, into a local cache
(`~/.cache/pwb_toolbox/api`, or `$PWB_CACHE_DIR/api`; capped at `PWB_API_CACHE_MAX_GB`, 10 GB by default, least recently
used files evicted first; `PWB_API_CACHE=0` turns it off). A file is kept under its content hash, so a second call, or a
new version of a dataset that leaves a month unchanged, downloads nothing for it. When the API cannot serve a read and
there is a Hugging Face token (`HF_ACCESS_TOKEN`, `HF_TOKEN` or a login), it is read from the Hub, with a warning. If no API key is available, you can
instead login to the Huggingface Hub (where public PWB datasets are hosted) with an access token:

```bash
huggingface-cli login
```

Your PWB key carries your plan's rights (data keys are optional, with the same rights). On a free account it loads the
exact rows of the free showcase strategy, so that one strategy can be backtested on your machine with the catalogue's
figures, and nothing else: `load_dataset` reads filtered rows from the API (`/v1/data/{dataset}/rows`) instead of shards
(0.2.8 and later), and any other symbol or dataset raises `pwb.datasets.ShowcaseOnlyError`. The switch to filtered rows
lasts until the Python process restarts: after subscribing, restart it to read every dataset with the same key.

What `get_pricing`, `load_dataset` and the cost schedules of the backtest harness return is also kept on disk between
processes (`~/.cache/pwb_toolbox/prepared`, or `$PWB_CACHE_DIR/prepared`; capped at `PWB_PREPARED_CACHE_MAX_GB`, 10 GB by
default; `PWB_CACHE=0` turns it off). An entry is keyed on the call, the version of the package and the exact revision
of every dataset read, so a new revision of a dataset is simply another entry; nothing expires by age. A run that falls
back to a degraded mode (a cost table it cannot read, a dataset whose revision is unknown) neither reads nor writes it.

`load_option_chain` keeps the bytes it fetches from `Options-Daily-Price` on disk too (`$PWB_CACHE_DIR/options`; capped
at `PWB_OPTIONS_CACHE_MAX_GB`, 20 GB by default; `PWB_CACHE=0` or `PWB_OPTIONS_CACHE=0` turns it off). Blocks are keyed
on the exact revision of the dataset and the file, so what is read back is what the Hub would have sent; a month read
once by any strategy is read again from disk, without a request. Offline, degraded, or without a known revision (files
listed by the subscriber API), it is neither read nor written.

Futures: `load_futures("CL")` reads `Futures-Daily-Price` (one row per contract and session; `kind="contracts"`,
`"continuous"` with `rank` and `adjust`, or `"chain"`), and `add_futures(engine, ["CL"], margins=...)` adds the
contracts to a Tradewind engine for a `tradewind.futures.Roller`. See [docs/datasets.md](docs/datasets.md).

## Usage

The `paperswithbacktest` package offers a range of functionalities for systematic trading analysis. Here are some examples of how to utilize the package:

### Financial ML research

The additive research modules cover PSR/DSR, purged CV/CPCV, CSCV/PBO, event labels, fractional differentiation, sequential bootstrap and HRP. See [research workflow](docs/research-workflow.md) for an offline Tradewind example and module documentation. Check installed version before importing the new APIs.

### Datasets

The `pwb.datasets` module offers to load datasets for different asset classes, such as bonds, commodities, cryptocurrencies, ETFs, forex, indices, and stocks, using the `get_pricing` or the `load_dataset` functions:

```python
import pwb.datasets as pwb_ds

df = pwb_ds.get_pricing(["AAPL", "MSFT", "GOOGL"])
df = pwb_ds.load_dataset("Bonds-Daily-Price")
df = pwb_ds.load_dataset("Commodities-Daily-Price")
df = pwb_ds.load_dataset("Cryptocurrencies-Daily-Price")
df = pwb_ds.load_dataset("ETFs-Daily-Price")
df = pwb_ds.load_dataset("Forex-Daily-Price")
df = pwb_ds.load_dataset("Indices-Daily-Price")
df = pwb_ds.load_dataset("Stocks-Daily-Price")
df = pwb_ds.load_dataset("Preferreds-Daily-Price")
df = pwb_ds.load_dataset("Warrants-Daily-Price")
df = pwb_ds.load_dataset("StructuredProducts-Daily-Price")
```

The 1-minute datasets (`Stocks-1Min-Price`, `Cryptocurrencies-1Min-Price`, `Forex-1Min-Price`) are one parquet shard per month. Bound the read with `start`, `end` and `columns` so only the months and columns you need are downloaded and read:

```python
bars = pwb_ds.load_dataset(
    "Stocks-1Min-Price",
    symbols=["SPY", "QQQ"],
    start="2024-01-01",
    end="2024-03-31",
    columns=["adj_open", "adj_close", "volume"],
)
```

Without `start`/`end`, a minute dataset still loads but warns (`UnboundedMinuteLoadWarning`): every month is downloaded, about 75 GB for the stocks.

Kenneth French's Data Library (Fama-French factors, momentum, reversals, industry and sorted portfolios) is loaded on the fly with `load_french("ff5")`, `load_french("ind48", frequency="daily")`, etc. These are data from Kenneth R. French's Data Library, downloaded on the user's machine and cached locally; they are not redistributed by Papers With Backtest.

For more, see [docs/datasets.md](/docs/datasets.md).


### Backtesting

The `pwb.backtesting` module offers simple building blocks for running Backtrader simulations.

Since 0.1.56 it runs on [Tradewind](https://github.com/paperswithbacktest/tradewind), the Apache 2.0 engine with the backtrader API, by default; backtrader stays available for one month. Choose once, before `pwb.backtesting` is imported: `PWB_ENGINE=backtrader` in the environment, or `pwb.engine.select("backtrader")` in code. The engine that was not chosen is never imported, and `pwb.backtesting.bt` is the one that was.

Here is a strategy example:

```python
import numpy as np
import backtrader as bt
import pwb.backtesting as pwb_bt
import pwb.datasets as pwb_ds


# ────────────────────────────────────────────────────────────────
# Toy dual-momentum: each month hold SPY if its lookback return > T-bill,
# otherwise sit in BIL. Kept minimal while using pwb_bt & pwb_ds.
# ────────────────────────────────────────────────────────────────

class SimpleMomentum(bt.Indicator):
    """12-month rate of change on close."""
    lines = ("roc",)
    params = (("period", 252),)

    def __init__(self):
        self.lines.roc = bt.indicators.RateOfChange(self.data.close, period=self.p.period)


class MonthlySwitcher(pwb_bt.BaseStrategy):
    params = dict(
        period=252,            # ~12 months
        risky="SPY",
        safe="BIL",
        leverage=1.0,
    )

    def __init__(self):
        super().__init__()
        # Attach momentum indicators to each data feed
        self.mom = {d._name: SimpleMomentum(d, period=self.p.period) for d in self.datas}
        self._last_month = -1

    def next(self):
        super().next()

        # Rebalance only on month change
        today = self.datas[0].datetime.date(0)
        if today.month == self._last_month:
            return
        self._last_month = today.month

        # Use prior bar to emulate "signal at month-end, trade next month"
        idx = -1
        spy_m = float(self.mom[self.p.risky].roc[idx])
        bil_m = float(self.mom[self.p.safe].roc[idx])

        # Decide allocation
        hold_risky = (not np.isnan(spy_m)) and (not np.isnan(bil_m)) and (spy_m > bil_m)

        targets = {
            self.p.risky: self.p.leverage if hold_risky else 0.0,
            self.p.safe:  0.0 if hold_risky else self.p.leverage,
        }

        # Set portfolio targets
        for d in self.datas:
            self.order_target_percent(d, targets.get(d._name, 0.0))


def run_strategy():
    # Minimal universe fetched via pwb_ds inside pwb_bt
    symbols = ["SPY", "BIL"]

    result = pwb_bt.run_strategy(
        indicator_cls=SimpleMomentum,             # kept for compatibility, but not required externally
        indicator_kwargs={"period": 252},
        strategy_cls=MonthlySwitcher,
        strategy_kwargs={"period": 252, "risky": "SPY", "safe": "BIL", "leverage": 1.0},
        symbols=symbols,
        start_date="2005-01-01",
        cash=100_000.0,
    )
    return result


if __name__ == "__main__":
    run_strategy()
```

To explore more, you can find over **140 strategy examples** at [https://paperswithbacktest.com/strategies](https://paperswithbacktest.com/strategies)).

For more about backtesting, see [docs/backtesting.md](/docs/backtesting.md).


### Experiment registry

`pwb.registry` records each backtest before it is computed (question, failure criterion, config, commit), then compares
its returns with what you already tried and deflates its Sharpe ratio by the number of trials. It runs locally, only
where a `.pwb/registry.yml` file exists. See [docs/registry.md](docs/registry.md).

```bash
python -m pwb.registry init --project allocation
```

### Execution

The execution helpers in `pwb.execution` can connect to brokers to run
strategies in real time.  A typical session collects account information,
computes target positions and submits the necessary orders.

Two brokers are supporter today:

- Interactive Brokers
- CCXT (crypto)

For more about execution, see [docs/execution.md](/docs/execution.md).


### Performance Analysis

After running a live trading session, you can analyze the returned equity series using the
`pwb.performance` module.

```python
from pwb.backtesting.examples import GoldenCrossAlpha, EqualWeightPortfolio
from pwb.backtesting import run_backtest
from pwb.backtesting.execution_models import ImmediateExecutionModel
from pwb.performance import total_return, cagr
from pwb.performance.plots import plot_equity_curve

result, equity = run_backtest(
    ManualUniverseSelectionModel(["SPY", "QQQ"]),
    GoldenCrossAlpha(),
    EqualWeightPortfolio(),
    execution=ImmediateExecutionModel(),
    start="2015-01-01",
)

print("Total return:", total_return(equity))
print("CAGR:", cagr(equity))

plot_equity_curve(equity)
```

## Tools

### Interactive Brokers server

To trade PWB strategies live with Interactive Brokers, you can use `pwb-toolbox/tools/ib_server`.

On a ubuntu server (for instance from https://www.ovhcloud.com/), install [Miniconda](https://www.anaconda.com/), [IB TWS](https://www.interactivebrokers.com/), and RDP with:

```bash
cd pwb-toolbox/tools/ib_server
./install.sh
conda activate pwb
```

If TWS is already started:

```bash
PWB_API_KEY="" python -m execute_meta_strategy
```

If TWS isn'y already started:

```bash
TWS_USERNAME="" TWS_PASSWORD="" python -m launch_ib && PWB_API_KEY="" python -m execute_meta_strategy
```

And to run the strategy daily, define the environment variables in `.bashrc` and then set up the following cron:

```bash
30 9 * * Mon-Fri /bin/bash /path/to/run_daily.sh >> /path/to/logfile 2>&1
```

To get logs:

```bash
python -m monitor --logs-dir $HOME/pwb-data/ib/execution_logs
```


NB: Fix to restart the desktop environment:

```bash
ps aux | grep xfce4
sudo pkill -u ubuntu
```


## Contributing

Contributions to the `pwb-toolbox` package are welcome! If you have any improvements, new datasets, or strategy ideas to share, please follow these guidelines:

1. Fork the repository and create a new branch for your feature.
2. Make your changes and ensure they adhere to the package's coding style.
3. Write tests to validate the functionality or provide sample usage examples.
4. Submit a pull request, clearly explaining the purpose and benefits of your contribution.

To build the package, run:

```bash
python -m pip install --upgrade build
rm -r dist
python -m build
```

To upload the package to PyPI, run:

```bash
twine upload dist/*
```

## License

`pwb-toolbox` is licensed under the [Apache License 2.0](LICENSE), starting with the first release after 0.1.53. Versions up to and including 0.1.53 were released under the MIT License; see [NOTICE](NOTICE).
