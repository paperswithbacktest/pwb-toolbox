"""The price a stock actually traded at on the date: ``nominal_close``.

Why
---
``Stocks-Daily-Price`` has no raw price. Its two price columns are both
back-adjusted for every split recorded after the date:

* ``close`` (and ``open``/``high``/``low``): adjusted for splits, not for
  dividends -- what ``load_dataset(..., adjust=False)`` returns;
* ``adj_close``: adjusted for splits **and** dividends -- what
  ``load_dataset(...)`` (``adjust=True``, the default), ``get_pricing`` and
  therefore ``run_strategy`` return under the name ``close``.

AAPL on 2020-08-28 is 124.81 in ``close`` and 120.96 in ``adj_close``; it traded
at 499.23 (4-for-1 split on 2020-08-31). A filter written on a price level
(``close >= 5``, "penny stocks", a sort on the share price) applied to either
column reads a level the stock reached only after later splits: it keeps
future reverse splits and drops future winners. Measured on 2026-12-02
(``reports/price-filter-lookahead-audit-2026-12-02.md``): at 5 dollars, 15 %
of all stock-months fall on the wrong side of the threshold with
``adj_close``, 7.1 % with ``close``.

What
----
``nominal_close = close x product of the Stocks-Daily-Splits ratios
(split_to / split_from) dated strictly after the row's date``. A ratio dated
``d`` applies to the rows before ``d``: the price of the ex-date is already the
post-split price. Checked against the raw price of ShortOverShorted
(``market_cap x 1e6 / number_of_shares``) on 844 653 stock-months, 1999-2026:
92.4 % within 10 %, against 43.3 % for ``adj_close`` (85.0 % against 1.3 % on
the rows followed by a split).

Distributions (paperswithbacktest/data-api#227)
-----------------------------------------------
31 rows of ``Stocks-Daily-Splits`` are spin-offs and other distributions
recorded as ``forward_split`` (DD/Qnity 2025, GE/GE HealthCare 2023, EBAY/PayPal
2015...): the share count did not change. They are **applied by default**,
because ``close`` is back-adjusted with the very same ratios -- removing them
would leave the price divided by the ratio. Measured on the 31 rows, the day
before each one: with the ratio, the nominal price matches the raw price of
ShortOverShorted on every row where ShortOverShorted is sound (GE 2021-07-30:
12.95 against 12.95; MMM 2024-03-28: 106.07 against 106.78; A 2014-10-31: 55.28
against 55.28); without it, it is 1.05 to 2.8 times too low (DD 2025-10-31:
34.16 for a stock that traded near 80; GE 2021-07-30: 8.07).

``distributions=False`` leaves those rows out, for a caller who wants the
factor of the share count rather than of the price. The rows are read from
the ``event_type`` column when the dataset has it (data-api#227 adds it, equal
to ``adjustment_type`` except ``"distribution"`` on those rows), and otherwise
from ``DISTRIBUTION_ROWS`` below, the same 31 rows frozen here.

Limits
------
* The splits table is keyed by ticker: a reused ticker
  (``pwb_ds.get_pricing`` resolves them by date) gets the splits of every
  instrument that traded under it.
* Outside ``Stocks-Daily-Price`` there is no split table: ETFs, indices and the
  other classes have no nominal price here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS_DATASET = "Stocks-Daily-Splits"

#: The price columns a nominal copy is made of, and the name of each copy.
NOMINAL_COLUMNS = {
    "open": "nominal_open",
    "high": "nominal_high",
    "low": "nominal_low",
    "close": "nominal_close",
}

#: The 31 rows of Stocks-Daily-Splits that are distributions (spin-offs,
#: warrants, a share-class exchange) recorded as ``forward_split``; frozen from
#: ``reports/splits-misclassified-2026-12-02.md``. Used only when the dataset
#: has no ``event_type`` column yet -- paperswithbacktest/data-api#227 adds it,
#: and then the column is read instead. The rule that found them:
#: ``forward_split``, non-integer ratio, and ``split_from`` >= 250, or >= 100
#: with a ratio >= 2; plus SLM/Navient 2014 ("1 for 2.798"), added by hand.
DISTRIBUTION_ROWS = frozenset(
    {
        ("ASH", "2005-07-01"),
        ("VLO", "2013-05-02"),
        ("TRC", "2013-08-29"),
        ("SLM", "2014-05-01"),
        ("A", "2014-11-03"),
        ("EBAY", "2015-07-20"),
        ("DHR", "2016-07-05"),
        ("YUM", "2016-11-01"),
        ("AA", "2016-11-01"),
        ("XRX", "2017-01-03"),
        ("ASH", "2017-05-15"),
        ("LEN", "2017-11-09"),
        ("EQT", "2018-11-13"),
        ("DELL", "2018-12-28"),
        ("HSIC", "2019-02-08"),
        ("XPO", "2021-08-02"),
        ("DELL", "2021-11-02"),
        ("IBM", "2021-11-04"),
        ("XPO", "2022-11-01"),
        ("GE", "2023-01-04"),
        ("MDU", "2023-06-01"),
        ("GPUS", "2023-06-23"),
        ("LH", "2023-07-03"),
        ("MMM", "2024-04-01"),
        ("GE", "2024-04-02"),
        ("GPUS", "2024-04-12"),
        ("MDU", "2024-11-01"),
        ("LEN", "2025-01-21"),
        ("FTV", "2025-06-30"),
        ("HON", "2025-10-30"),
        ("DD", "2025-11-03"),
    }
)


def load_splits() -> pd.DataFrame:
    """``Stocks-Daily-Splits`` as ``symbol, date, ratio, event_type``.

    ``ratio`` is ``split_to / split_from`` (4.0 for a 4-for-1 split, 0.125 for a
    1-for-8 reverse split); rows without a usable ratio, and ratios of exactly
    1, are dropped. ``event_type`` is the dataset's own column when it has one,
    otherwise ``adjustment_type`` with ``"distribution"`` on ``DISTRIBUTION_ROWS``.
    """
    from . import load_dataset  # the package imports this module

    return prepare_splits(load_dataset(SPLITS_DATASET))


def prepare_splits(raw: pd.DataFrame) -> pd.DataFrame:
    """The normalised split table (see ``load_splits``) from the dataset's rows."""
    sp = pd.DataFrame(
        {
            "symbol": raw["symbol"].astype(str).to_numpy(),
            "date": pd.to_datetime(raw["date"].astype(str).str[:10]).to_numpy(),
        }
    )
    split_from = pd.to_numeric(raw["split_from"], errors="coerce").to_numpy(dtype=float)
    split_to = pd.to_numeric(raw["split_to"], errors="coerce").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sp["ratio"] = split_to / split_from
    if "event_type" in raw.columns:
        sp["event_type"] = raw["event_type"].astype(str).to_numpy()
    else:
        kind = (
            raw["adjustment_type"].astype(str).to_numpy()
            if "adjustment_type" in raw.columns
            else np.full(len(raw), "split", dtype=object)
        )
        frozen = [
            (s, d) in DISTRIBUTION_ROWS
            for s, d in zip(sp["symbol"], sp["date"].dt.strftime("%Y-%m-%d"))
        ]
        sp["event_type"] = np.where(frozen, "distribution", kind)
    usable = (split_from > 0) & (split_to > 0) & np.isfinite(sp["ratio"].to_numpy())
    sp = sp[usable & (sp["ratio"].to_numpy() != 1.0)]
    return sp.sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)


def nominal_factor(symbols, dates, splits: pd.DataFrame | None = None, *, distributions=True) -> np.ndarray:
    """The factor that turns ``close`` into the price of the date, row by row.

    ``symbols`` and ``dates`` are aligned sequences (one row each). The factor
    is the product of the ratios dated strictly after the row's date, 1.0 for a
    symbol without later splits. ``splits`` is ``load_splits()`` (loaded when
    omitted); ``distributions=False`` leaves the distribution rows out (see the
    module docstring: the default, True, is the one that gives the price).
    """
    if splits is None:
        splits = load_splits()
    if not distributions:
        splits = splits[splits["event_type"] != "distribution"]
    symbols = np.asarray(symbols, dtype=object)
    dates = pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy(dtype="datetime64[ns]")
    out = np.ones(len(symbols), dtype=float)
    if not len(symbols) or splits.empty:
        return out
    by_symbol = {
        s: (g["date"].to_numpy(dtype="datetime64[ns]"), g["ratio"].to_numpy(dtype=float))
        for s, g in splits.groupby("symbol", sort=False)
    }
    rows = pd.Series(np.arange(len(symbols))).groupby(symbols).indices
    for symbol, idx in rows.items():
        found = by_symbol.get(symbol)
        if found is None:
            continue
        split_dates, ratios = found
        # tail[k]: product of the ratios k..end; the row before split k gets tail[k]
        tail = np.append(np.cumprod(ratios[::-1])[::-1], 1.0)
        k = np.searchsorted(split_dates, dates[idx], side="right")
        out[idx] = tail[k]
    return out


def nominal_price(df: pd.DataFrame, splits: pd.DataFrame | None = None, *, distributions=True,
                  assume_split_adjusted=False) -> pd.DataFrame:
    """``df`` with ``nominal_open``/``nominal_high``/``nominal_low``/``nominal_close``.

    ``df`` is a long frame of ``Stocks-Daily-Price`` (``symbol``, ``date`` and
    the price columns) whose ``open``/``high``/``low``/``close`` are the
    split-adjusted ones, i.e. loaded with ``adjust=False``: those frames carry
    ``adj_close`` next to ``close``, and that is how this function recognises
    them. A frame loaded with ``adjust=True`` (the default) holds ``adj_close``
    under the name ``close``, dividends included, and is refused -- use
    ``load_dataset(..., nominal=True)``, which computes the columns before the
    adjustment. ``assume_split_adjusted=True`` skips the check for a frame built
    another way.

    A copy is returned; one nominal column per price column present.
    """
    if not assume_split_adjusted and "adj_close" not in df.columns:
        raise ValueError(
            "nominal_price needs the split-adjusted prices of Stocks-Daily-Price "
            "(load_dataset(..., adjust=False), which keeps adj_close next to close): "
            "this frame has no adj_close, so its close is probably adj_close renamed, "
            "dividends included. Load with nominal=True instead, or pass "
            "assume_split_adjusted=True if close is the split-adjusted close."
        )
    present = [c for c in NOMINAL_COLUMNS if c in df.columns]
    if not present and df.empty and list(df.columns) == ["symbol"]:
        # What the loaders return for a window no shard covers: nothing to
        # price. ``get_pricing(..., period_years=N)`` asks for such windows
        # (a period before the table starts); a single read whose window holds
        # no shard raised here before.
        return df.copy()
    if not present:
        raise ValueError(f"no price column among {list(NOMINAL_COLUMNS)} in {list(df.columns)}")
    out = df.copy()
    if out.empty:
        for column in present:
            out[NOMINAL_COLUMNS[column]] = pd.Series(dtype=float)
        return out
    factor = nominal_factor(out["symbol"].to_numpy(), out["date"].to_numpy(), splits,
                            distributions=distributions)
    for column in present:
        out[NOMINAL_COLUMNS[column]] = pd.to_numeric(out[column], errors="coerce").to_numpy(dtype=float) * factor
    return out
