"""``get_pricing(..., security_master=True)``: a ticker read as the company that traded under it.

Fixtures mirror the measured cases of data-api #283:

* Equity Residential, ``EQR`` until 2026-08-17 then ``VMRK``: its whole history
  is filed under ``VMRK``, the ``EQR`` copy was retired.
* ``BK`` was another issuer until 2007-06-29, then Bank of New York Mellon,
  ``BNY`` since 2026-05-21; history filed under ``BNY``, ``BK`` retired.
* ``FORD`` is a frozen, unadjusted copy of Forward Industries (``FWDI``) the
  price files still publish (``duplicate_of``).
"""

import contextlib
import io
import os
from datetime import date, datetime, timezone
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pwb.datasets as ds
from pwb.datasets import pit_universe
from pwb.world_model._security_recipe import BOUNDARY_SCHEMA_METADATA, SECURITY_MASTER
from pwb.world_model._source import LOCAL_DIR_ENV

STK = "paperswithbacktest/Stocks-Daily-Price"


def _bars(symbol, start, end, price):
    dates = pd.bdate_range(start, end)
    closes = np.full(len(dates), price)
    return pd.DataFrame({"symbol": symbol, "date": dates.strftime("%Y-%m-%d"), "open": closes, "high": closes,
                         "low": closes, "close": closes, "volume": 1000})


TABLES = {
    "Stocks-Daily-Price": pd.concat([
        _bars("VMRK", "2003-01-02", "2026-12-04", 50.0),
        _bars("BNY", "2003-01-02", "2026-12-04", 40.0),
        _bars("FORD", "2003-09-10", "2025-11-14", 2.0),
        _bars("FWDI", "2003-01-02", "2026-12-04", 20.0),
    ], ignore_index=True),
    "Universe-Daily-Price": pd.DataFrame({"symbol": ["VMRK", "BNY", "FORD", "FWDI"], "repo_id": STK,
                                          "liquidity": 1.0, "max_pct_change": 0.1}),
}


def _utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def _identity(entity, ticker, start, end, known, *, opened=None):
    base = dict(entity_id=entity, security_entity_id=None, share_class_figi=None, ticker=ticker, cik=None,
                composite_figi=None, cusip=None, valid_from=date.fromisoformat(start))
    rows = [dict(base, valid_to=date.fromisoformat(end) if end else None, known_at=_utc(known))]
    if opened:  # v2: the interval read open until its end was public
        rows.append(dict(base, valid_to=None, known_at=_utc(opened)))
    return rows


def _series(symbol, preferred, entity, start, end, known, *, retired=False, duplicate_of=None):
    return dict(series_symbol=symbol, preferred_series_symbol=preferred, entity_id=entity, composite_figi=None,
                valid_from=date.fromisoformat(start), valid_to=date.fromisoformat(end) if end else None,
                known_at=_utc(known), requires_successor_observation=retired,
                series_status="retired_duplicate" if retired else "published", duplicate_of=duplicate_of)


def _shard(rows, folder):
    """Shards by UTC year of known_at, as the producer writes them (the reader skips later years)."""
    folder.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(BOUNDARY_SCHEMA_METADATA)
    for year in sorted({row["known_at"].year for row in rows}):
        rows_of_year = [i for i, row in enumerate(rows) if row["known_at"].year == year]
        pq.write_table(table.take(rows_of_year), folder / f"train-{year}.parquet")


@pytest.fixture
def master(tmp_path, monkeypatch):
    edition = tmp_path / SECURITY_MASTER / "20261207T120014Z"
    edition.mkdir(parents=True)
    (edition / "manifest.json").write_text('{"kind": "linked"}')
    _shard([
        *_identity("EQR_CO", "EQR", "2003-09-10", "2026-08-18", "2026-08-18", opened="2004-03-01"),
        *_identity("EQR_CO", "VMRK", "2026-08-18", None, "2026-08-19"),
        *_identity("OLD_BK", "BK", "2003-09-10", "2007-06-30", "2007-06-30", opened="2004-03-01"),
        *_identity("BNY_CO", "BK", "2007-07-02", "2026-05-21", "2026-05-21", opened="2007-07-03"),
        *_identity("BNY_CO", "BNY", "2026-05-21", None, "2026-05-22"),
        *_identity("FWD_CO", "FORD", "2003-09-10", "2025-11-17", "2025-11-17", opened="2004-03-01"),
        *_identity("FWD_CO", "FWDI", "2025-11-17", None, "2025-11-18"),
    ], edition / "data")
    _shard([
        _series("VMRK", "VMRK", "EQR_CO", "1993-08-12", None, "2026-08-19"),
        _series("EQR", "VMRK", "EQR_CO", "1993-08-12", "2026-08-18", "2026-08-18", retired=True),
        _series("BNY", "BNY", "BNY_CO", "1973-05-03", None, "2026-05-22"),
        _series("BK", "BNY", "BNY_CO", "1973-05-03", "2026-05-21", "2026-05-21", retired=True),
        _series("FWDI", "FWDI", "FWD_CO", "1994-11-17", None, "2025-11-18"),
        _series("FORD", "FORD", "FWD_CO", "2003-09-10", "2025-11-15", "2026-12-07", duplicate_of="FWDI"),
    ], edition / "price-series")
    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path))
    saved = dict(pit_universe._cache)
    pit_universe._cache.clear()
    yield tmp_path
    pit_universe._cache.clear()
    pit_universe._cache.update(saved)


class _FakeHub:
    def __call__(self, dataset_name, split, hf_token, symbols=None):
        df = TABLES[dataset_name].copy()
        if symbols is not None:
            df = df[df["symbol"].isin(symbols)]
        return df.reset_index(drop=True)


def _pricing(symbols, start, end, **kwargs):
    with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "x"}), \
         mock.patch.object(ds, "_get_pwb_api_key", return_value=None), \
         mock.patch.object(ds, "_load_dataset_from_hf", _FakeHub()), \
         contextlib.redirect_stdout(io.StringIO()):
        return ds.get_pricing(symbols, fields=["close"], start_date=start, end_date=end, **kwargs)


def _closes(prices, symbol):
    if symbol not in prices.columns.get_level_values(0):
        return pd.Series(dtype=float)
    return prices[symbol]["close"].dropna()


def test_eqr_in_2005_reads_the_series_now_filed_under_vmrk(master):
    eqr = _closes(_pricing(["EQR"], "2005-01-01", "2005-12-31", security_master=True), "EQR")
    assert len(eqr) == len(pd.bdate_range("2005-01-01", "2005-12-31")) and (eqr == 50.0).all()


def test_in_2026_eqr_stops_at_the_rename_and_vmrk_starts_there(master):
    prices = _pricing(["EQR", "VMRK"], "2026-01-01", "2026-12-04", security_master=True)
    eqr, vmrk = _closes(prices, "EQR"), _closes(prices, "VMRK")
    assert eqr.index.max() == pd.Timestamp("2026-08-17") and vmrk.index.min() == pd.Timestamp("2026-08-18")
    assert not eqr.index.intersection(vmrk.index).size


def test_vmrk_in_2005_has_no_bar_with_the_option_only(master):
    assert _closes(_pricing(["VMRK"], "2005-01-01", "2005-12-31", security_master=True), "VMRK").empty
    assert len(_closes(_pricing(["VMRK"], "2005-01-01", "2005-12-31"), "VMRK")) > 250


def test_bk_is_bny_mellon_only_from_mid_2007(master):
    bk = _closes(_pricing(["BK"], "2006-01-01", "2010-12-31", security_master=True), "BK")
    assert bk.index.min() == pd.Timestamp("2007-07-02") and (bk == 40.0).all()  # the earlier BK has no series
    bny = _closes(_pricing(["BNY"], "2010-01-01", "2026-12-04", security_master=True), "BNY")
    assert bny.index.min() == pd.Timestamp("2026-05-21")


def test_a_copy_still_published_is_replaced_by_the_series_it_repeats(master):
    ford = _closes(_pricing(["FORD"], "2010-01-01", "2010-12-31", security_master=True), "FORD")
    assert (ford == 20.0).all() and len(ford) > 250
    assert (_closes(_pricing(["FORD"], "2010-01-01", "2010-12-31"), "FORD") == 2.0).all()


def test_identity_is_read_at_the_cutoff(master):
    # Before the BK -> BNY rename was public, BNY was nobody's ticker yet.
    prices = _pricing(["BNY"], "2026-05-01", "2026-05-29", security_master=True, security_master_as_of="2026-05-20")
    assert _closes(prices, "BNY").empty


def test_unlisted_tickers_keep_the_usual_routing(master):
    from pwb.datasets import security_master_prices

    identity = pd.DataFrame({"ticker": ["EQR"], "entity_id": ["E"], "valid_from": [date(2003, 9, 10)],
                             "valid_to": [None]})
    series = pd.DataFrame(columns=["series_symbol", "preferred_series_symbol", "entity_id", "valid_from",
                                   "valid_to", "requires_successor_observation", "duplicate_of"])
    assert security_master_prices.plan(["SPY", "EQR"], "2005-01-01", "2005-12-31", identity=identity,
                                       series=series) == {"EQR": []}
