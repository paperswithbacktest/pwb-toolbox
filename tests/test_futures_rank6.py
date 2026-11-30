"""A root held down to rank 6, the deepest rank of Futures-Daily-Price's ``continuous`` table.

``run_strategy(futures=[{"root": "CL", "ranks": (1, ..., 6)}])`` loads, for each held rank, the
contract it rolls into, i.e. the next rank's. For rank 6 that is rank 7, which the table does
not have: the load raised ``ValueError: rank is 1 to 6, got [7]`` before the run started.
Synthetic tables, no download, no engine.
"""

import pandas as pd

from pwb_toolbox.backtesting import futures_run
from pwb_toolbox.datasets import futures as fds


def _tables():
    days = pd.bdate_range("2020-01-02", "2020-01-10")
    months = list(range(2, 11))                           # CLG20 .. CLV20, nine listed contracts
    rows = []
    for k, m in enumerate(months):
        sym = "CL" + "FGHJKMNQUVXZ"[m - 1] + "20"
        for d in days:
            rows.append(dict(date=d, root="CL", symbol=sym, delivery_year=2020, delivery_month=m,
                             last_trade_date=pd.Timestamp(2020, m, 20) - pd.offsets.MonthBegin(1),
                             multiplier=1000.0, close=50.0 + k, settlement=50.0 + k, volume=100,
                             settlement_suspect=False))
    daily = pd.DataFrame(rows)
    first = daily.drop_duplicates("symbol").reset_index(drop=True)
    cont = pd.concat([daily[daily["symbol"] == first.loc[r - 1, "symbol"]].assign(rank=r)
                      for r in range(1, 7)], ignore_index=True)  # ranks 1-6 only, as published
    return {"daily": daily, "continuous": cont, "contracts": first}


def test_holding_rank_6_loads_the_contract_it_rolls_into(monkeypatch):
    tables = _tables()

    def read(table, use_hf=False, start=None, end=None):
        return tables[table].copy()

    monkeypatch.setattr(fds, "_read_table", read)
    options = dict(futures_run.DEFAULT_OPTIONS)
    daily, _ = futures_run._futures_daily(["CL"], "2020-01-01", options, held={"CL": (1, 2, 3, 4, 5, 6)})
    held = set(tables["continuous"]["symbol"])
    loaded = set(daily["symbol"])
    assert held <= loaded                                   # every contract a rank holds
    assert "CLN20" in loaded                                # and the one rank 6 rolls into
    assert len(held) == 6 and len(loaded) > 6


def test_holding_rank_5_still_loads_ranks_1_to_6_only(monkeypatch):
    tables = _tables()
    monkeypatch.setattr(fds, "_read_table", lambda table, use_hf=False, start=None, end=None: tables[table].copy())
    options = dict(futures_run.DEFAULT_OPTIONS)
    daily, _ = futures_run._futures_daily(["CL"], "2020-01-01", options, held={"CL": (1, 2, 3, 4, 5)})
    assert set(daily["symbol"]) == set(tables["continuous"]["symbol"])
