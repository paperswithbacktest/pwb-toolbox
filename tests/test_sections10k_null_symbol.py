"""``load_dataset`` on a table whose ``symbol`` is null for some rows (Stocks-Yearly-Sections10K before 2006).

The rebuilt table has no ticker for the 10-Ks filed before 2006; its rows are
found by ``cik``. A load without a filter keeps them, a ``symbols`` filter
returns only the rows that have the symbol.
"""

import os
from unittest import mock

import pandas as pd

import pwb.datasets as ds

FRAME = pd.DataFrame({
    "symbol": [None, None, "AAPL", "MSFT"],
    "date": ["2003-03-01", "2004-03-01", "2010-03-01", "2011-03-01"],
    "cik": ["0000000001", "0000000002", "0000320193", "0000789019"],
    "section": "business", "period_end": ["2002-12-31", "2003-12-31", "2009-12-31", "2010-12-31"],
    "text": "x" * 1200, "filing_url": ["u1", "u2", "u3", "u4"],
})


def _hub(name, split=None, hf_token=None, symbols=None, **kwargs):
    frame = FRAME.copy()
    if symbols is not None:
        frame = frame[frame["symbol"].isin(symbols)]
    return frame.reset_index(drop=True)


def _load(**kwargs):
    with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "x"}), \
         mock.patch.object(ds, "_get_pwb_api_key", return_value=None), \
         mock.patch.object(ds, "_load_dataset_from_hf", _hub):
        return ds.load_dataset("Stocks-Yearly-Sections10K", **kwargs)


def test_rows_without_a_symbol_are_kept():
    frame = _load()
    assert len(frame) == 4
    assert frame["symbol"].isna().sum() == 2


def test_a_symbol_filter_returns_only_rows_with_that_symbol():
    frame = _load(symbols=["AAPL"])
    assert frame["cik"].tolist() == ["0000320193"]
