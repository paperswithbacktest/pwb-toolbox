# pwb-toolbox

The `pwb-toolbox` package provides tools and resources for systematic trading
strategies. It bundles datasets, backtesting helpers, performance analytics and
execution connectors to help you develop and evaluate trading algorithms.

## Installation

```bash
pip install pwb-toolbox
```

This package requires Python 3.10 or higher.

To use PWB datasets, supply a Papers With Backtest API key via the `PWB_API_KEY`
environment variable. When it is set, `load_dataset` downloads parquet shards
directly from the PWB API. Without an API key, log in to the Hugging Face Hub
(where public PWB datasets are hosted) instead:

```bash
huggingface-cli login
```

Your PWB key carries your plan's rights (data keys are optional). On a free
account it loads only the rows of the free showcase strategy: `load_dataset`
reads them filtered on the server (`/v1/data/{dataset}/rows`, paperswithbacktest
0.2.8 and later), and any other symbol or dataset raises
`pwb.datasets.ShowcaseOnlyError`. The switch to filtered rows lasts until the
Python process restarts: after subscribing, restart it.

## Quick start

```python
import pwb.datasets as pwb_ds

df = pwb_ds.get_pricing(["AAPL", "MSFT", "GOOGL"])
df = pwb_ds.load_dataset("Stocks-Daily-Price")
```

## Contents

```{toctree}
:maxdepth: 2

datasets
world_model
world_model_shock
backtesting
execution
registry
```

## Quantitative research

```{toctree}
:maxdepth: 1

research-workflow
research-statistics
research-validation
research-overfitting
research-methods
research-event-data
research-importance-microstructure
research-breaks
research-adaptive-model-selection
research-ensemble-dependence-allocation
research-diagnostics
```

## Links

- [Source code](https://github.com/paperswithbacktest/pwb-toolbox)
- [Papers With Backtest](https://paperswithbacktest.com)
