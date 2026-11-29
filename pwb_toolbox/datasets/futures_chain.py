"""Point-in-time futures chains, listed contracts and a cost model per contract.

``load_futures`` (``futures.py``) reads the tables of ``Futures-Daily-Price`` as they are
stored, including the ``continuous`` table rolled once for everyone. This module rebuilds
what a strategy could have known on each session:

* ``load_futures_chain(root, start, end, ranks, roll_rule, adjustment)``: the contract held
  at each rank of the chain, rolled by a Tradewind rule (``tradewind.futures.RollOnVolume``
  by default, the rule a ``Roller`` trades), each rank decided at the previous close, and
  the cost of trading that contract on that session;
* ``load_futures_contracts(root, start, end, as_of)``: the contracts listed at ``as_of``
  (first trade date reached), without the columns only known afterwards (last session,
  number of sessions, total volume);
* ``load_futures_costs(basis)`` and ``costs_as_of``: the yearly cost tables
  (``Futures-Yearly-TransactionCostParams`` per contract,
  ``Futures-Yearly-MaturityRankCostParams`` per root and maturity rank,
  ``Futures-Yearly-FrontMonthCostParams`` per root), each row used only from its
  ``available_from`` date: a year's spread is never charged before the year is over.

Example::

    from pwb_toolbox.datasets import load_futures_chain, load_futures_contracts

    chain = load_futures_chain("CL", "2020-01-01", "2024-12-31", ranks=(1, 2))
    # one row per date and rank: symbol held, prices, half_spread_bps, cost_per_contract
    listed = load_futures_contracts("ES", as_of="2023-06-30")

``dataset`` names another dataset with the same ``daily`` and ``contracts`` tables (a
private copy, for instance); it is read through the same loader as ``load_dataset``
(``PWB_API_KEY`` or ``HF_ACCESS_TOKEN``). ``PWB_FUTURES_DATASET`` sets the default.
"""
from __future__ import annotations

import dataclasses
import os
import warnings
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from .futures import FUTURES_DAILY_DATASET, _as_roots, _clean, _tradewind_futures, engine_table

Roots = Union[str, Iterable[str]]

#: Columns of the ``contracts`` table only known once the contract has stopped trading.
REALISED_COLUMNS = ("first_session", "last_session", "n_sessions", "total_volume")

COST_DATASETS = {
    "contract": "Futures-Yearly-TransactionCostParams",
    "rank": "Futures-Yearly-MaturityRankCostParams",
    "front": "Futures-Yearly-FrontMonthCostParams",
}
#: Where each basis falls back when its own row is missing (a new contract, a rank never
#: measured): the next basis in the list.
COST_FALLBACK = {"contract": ("contract", "rank", "front"), "rank": ("rank", "front"), "front": ("front",)}
ROLL_RULES = ("volume", "date")
ADJUSTMENTS = ("none", "ratio", "difference")


def _dataset(dataset: Optional[str]) -> str:
    return dataset or os.getenv("PWB_FUTURES_DATASET") or FUTURES_DAILY_DATASET


def _read(dataset: str, table: str, start=None, end=None, use_hf: bool = False) -> pd.DataFrame:
    """One table (``daily`` or ``contracts``) of ``dataset``, through the loaders of ``load_dataset``."""
    from . import _Window, _load_dataset_from_hf, _load_dataset_from_pwb

    bounds = {}
    if table == "daily" and (start is not None or end is not None):
        bounds["window"] = _Window(start, end)
    pwb_api_key = os.getenv("PWB_API_KEY")
    hf_token = os.getenv("HF_ACCESS_TOKEN")
    if not (pwb_api_key and not use_hf) and not hf_token:
        raise ValueError("Set PWB_API_KEY or HF_ACCESS_TOKEN to load datasets.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*carry no period in their names.*")
        if pwb_api_key and not use_hf:
            return _load_dataset_from_pwb(dataset, split=table, pwb_api_key=pwb_api_key, **bounds)
        return _load_dataset_from_hf(dataset, split=table, hf_token=hf_token, **bounds)


def _read_costs(basis: str, use_hf: bool = False) -> pd.DataFrame:
    from . import load_dataset

    return load_dataset(COST_DATASETS[basis], use_hf=use_hf)


def _ts(value) -> Optional[pd.Timestamp]:
    return None if value is None else pd.Timestamp(value).normalize()


def _require_roots(root: Roots) -> list:
    names = _as_roots(root)
    if names is None:
        raise ValueError("name the roots: 'CL' or ['CL', 'ES']")
    return names


# -- contracts --------------------------------------------------------------------------------------


def load_futures_contracts(root: Roots, start=None, end=None, as_of=None, realised: bool = False,
                           dataset: Optional[str] = None, use_hf: bool = False) -> pd.DataFrame:
    """The contracts of ``root`` listed at ``as_of``, point in time.

    Parameters
    ----------
    root : str or list of str
        Product codes (``"CL"``, ``["CL", "ES"]``).
    start, end : date-like, optional
        Keep the contracts alive at some point of ``[start, end]``: last trade date on or
        after ``start``, first trade date on or before ``end``.
    as_of : date-like, optional
        The date the list is known at: only contracts whose ``first_trade_date`` is on or
        before it (default: ``end``; neither: every contract of the table).
    realised : bool
        ``False`` (default) drops ``first_session``, ``last_session``, ``n_sessions`` and
        ``total_volume``, which are only known once the contract has stopped trading.
    dataset : str, optional
        A dataset with the same ``contracts`` table (default ``Futures-Daily-Price``,
        or ``$PWB_FUTURES_DATASET``).
    use_hf : bool
        Read from the Hub even when ``PWB_API_KEY`` is set.

    Returns
    -------
    DataFrame, one row per contract, sorted by root and last trade date.
    """
    names = _require_roots(root)
    df = _clean(_read(_dataset(dataset), "contracts", use_hf=use_hf))
    return _listed(df, names, _ts(start), _ts(end), _ts(as_of if as_of is not None else end), realised)


def _listed(df, names, start, end, as_of, realised) -> pd.DataFrame:
    missing = sorted(set(names) - set(df["root"].unique()))
    if missing:
        warnings.warn(f"no contracts for roots {missing}", stacklevel=3)
    df = df[df["root"].isin(names)]
    if as_of is not None:
        # a contract with no first trade date is kept: nothing says it was not listed yet
        df = df[df["first_trade_date"].isna() | (df["first_trade_date"] <= as_of)]
    if start is not None:
        df = df[df["last_trade_date"] >= start]
    if end is not None:
        df = df[df["first_trade_date"].isna() | (df["first_trade_date"] <= end)]
    if not realised:
        df = df.drop(columns=[c for c in REALISED_COLUMNS if c in df.columns])
    return df.sort_values(["root", "last_trade_date", "symbol"], ignore_index=True)


# -- costs ------------------------------------------------------------------------------------------


def load_futures_costs(basis: str = "rank", roots: Optional[Roots] = None, use_hf: bool = False) -> pd.DataFrame:
    """A yearly futures cost table, ``available_from`` as a date.

    ``basis``: ``"contract"`` (one row per contract and year), ``"rank"`` (per root, year
    and maturity rank, 1 = the nearest expiry on the tape that session, serial months
    counted) or ``"front"`` (per root and year, the busiest contract of each session).
    Spreads are in basis points of the price; ``spread_bps`` is the full quoted spread
    (a trade crosses half of it), ``eff_spread_bps`` the effective one. Use a row only from
    its ``available_from`` date (``costs_as_of`` does).
    """
    if basis not in COST_DATASETS:
        raise ValueError(f"basis is one of {tuple(COST_DATASETS)}")
    df = _read_costs(basis, use_hf=use_hf).copy()
    df["available_from"] = pd.to_datetime(df["available_from"])
    if "root" not in df.columns:  # the rank and front tables key the root as ``symbol``
        df["root"] = df["symbol"]
    names = _as_roots(roots)
    if names is not None:
        df = df[df["root"].isin(names)]
    return df.reset_index(drop=True)


def costs_as_of(costs: pd.DataFrame, rows: pd.DataFrame, keys: Iterable[str], date: str = "date",
                columns: Iterable[str] = ("spread_bps",)) -> pd.DataFrame:
    """For each row of ``rows``, ``columns`` of the latest ``costs`` row with the same
    ``keys`` whose ``available_from`` is on or before ``rows[date]``, plus ``cost_year``
    (the year it measures). NaN where none is available yet. Rows keep their order."""
    keys = list(keys)
    columns = list(columns)
    left = rows[keys + [date]].copy()
    left["_pos"] = np.arange(len(left))
    left[date] = pd.to_datetime(left[date])
    right = costs[keys + ["available_from", "year"] + columns].rename(columns={"year": "cost_year"})
    right = right.dropna(subset=["available_from"])
    for k in keys:  # merge_asof needs the same dtype on both sides
        left[k] = left[k].astype(object)
        right[k] = right[k].astype(object)
    # several rows can share a key and an available_from (rank table: one per year); the
    # latest year wins
    right = right.sort_values(["available_from", "cost_year"]).drop_duplicates(keys + ["available_from"], keep="last")
    out = pd.merge_asof(left.sort_values(date), right.sort_values("available_from"), left_on=date,
                        right_on="available_from", by=keys, direction="backward", allow_exact_matches=True)
    out = out.sort_values("_pos")
    return out[["cost_year"] + columns].reset_index(drop=True)


def _attach_costs(chain: pd.DataFrame, cost_tables: dict, basis: str, spread: str) -> pd.DataFrame:
    """``half_spread_bps``, ``cost_basis``, ``cost_year`` and ``cost_per_contract`` (in the
    contract's currency, per contract and side: half the spread times price times multiplier)."""
    n = len(chain)
    half = np.full(n, np.nan)
    year = np.full(n, np.nan)
    used = np.array([None] * n, dtype=object)
    for b in COST_FALLBACK[basis]:
        todo = np.isnan(half)
        if not todo.any():
            break
        keys = {"contract": ["symbol"], "rank": ["root", "maturity_rank"], "front": ["root"]}[b]
        table = cost_tables[b]
        if b == "rank":
            table = table.rename(columns={"rank": "maturity_rank"})
        found = costs_as_of(table, chain.loc[todo], keys, columns=[spread])
        vals = found[spread].to_numpy(dtype=float) / 2.0
        idx = np.flatnonzero(todo)
        ok = ~np.isnan(vals)
        half[idx[ok]] = vals[ok]
        year[idx[ok]] = found["cost_year"].to_numpy(dtype=float)[ok]
        used[idx[ok]] = b
    chain = chain.copy()
    chain["half_spread_bps"] = half
    chain["cost_basis"] = used
    chain["cost_year"] = pd.array(np.where(np.isnan(year), pd.NA, year), dtype="Int64")
    chain["cost_per_contract"] = half * 1e-4 * chain["price"].abs() * chain["multiplier"]
    return chain


# -- chains -----------------------------------------------------------------------------------------


def _rule(roll_rule, rank: int):
    tw = _tradewind_futures()
    if isinstance(roll_rule, str):
        if roll_rule == "volume":
            return tw.RollOnVolume(rank=rank)
        if roll_rule == "date":
            return tw.RollOnDate(rank=rank)
        raise ValueError(f"roll_rule is one of {ROLL_RULES} or a Tradewind rule")
    if dataclasses.is_dataclass(roll_rule) and hasattr(roll_rule, "rank"):
        return dataclasses.replace(roll_rule, rank=rank)
    raise TypeError("roll_rule is 'volume', 'date' or a Tradewind rule (RollOnVolume(days_before=3), ...)")


def maturity_rank(daily: pd.DataFrame) -> pd.Series:
    """Rank of each contract among the contracts of its root printing that session, by last
    trade date (1 = the nearest expiry), serial months counted: the ``rank`` of
    ``Futures-Yearly-MaturityRankCostParams``. Indexed like ``daily``."""
    return daily.groupby(["root", "date"])["last_trade_date"].rank(method="first").astype(int)


def load_futures_chain(root: Roots, start=None, end=None, ranks: Iterable[int] = (1, 2),
                       roll_rule="volume", adjustment: str = "none", costs: Optional[str] = "rank",
                       spread: str = "spread_bps", dataset: Optional[str] = None,
                       use_hf: bool = False) -> pd.DataFrame:
    """The contract held at each rank of the chain of ``root``, session by session, point in time.

    Each rank is rolled by a Tradewind rule (``tradewind.futures.continuous``): the
    contract of session *d* is the one the rule picks at the close of *d - 1*, among the
    contracts already listed (first trade date reached) of the root's liquid cycle. Rank
    *k* holds the contract *k - 1* places after rank 1 in that cycle and rolls on the same
    bar, as a ``Roller`` with several legs trades them.

    Parameters
    ----------
    root : str or list of str
        Product codes (``"CL"``, ``["CL", "ES"]``).
    start, end : date-like, optional
        Session window. The first session holds the most traded of the two nearest live
        contracts (no earlier history is read).
    ranks : iterable of int
        Ranks to build, 1 = the front of the cycle (default ``(1, 2)``).
    roll_rule : str or Tradewind rule
        ``"volume"`` (default, ``RollOnVolume()``: to the next contract on the first close
        its volume exceeds the held one's, at the latest 5 days before the last trade date),
        ``"date"`` (``RollOnDate()``: 7 days before the last trade date), or a rule
        instance whose ``rank`` is replaced per rank (``RollOnVolume(days_before=3)``).
    adjustment : str
        ``"none"`` (default: the prices of the contracts held, spliced), ``"ratio"`` or
        ``"difference"`` (back-adjusted levels, for signals only: never trade them). The raw
        price of the contract held is always in ``price``.
    costs : str or None
        Cost basis of ``half_spread_bps``: ``"rank"`` (default, the maturity rank of the
        contract on that session in ``Futures-Yearly-MaturityRankCostParams``, then the
        front-month table), ``"contract"`` (the contract's own row of
        ``Futures-Yearly-TransactionCostParams``, then rank, then front), ``"front"``, or
        ``None`` for no cost columns. A row is used only from its ``available_from`` date:
        a session of 2023 is charged with the 2022 figures at best.
    spread : str
        Column of the cost tables: ``"spread_bps"`` (quoted, whole session, default),
        ``"spread_rth_bps"``, ``"spread_med_bps"`` or ``"eff_spread_bps"``.
    dataset : str, optional
        A dataset with the same ``daily`` table (default ``Futures-Daily-Price``, or
        ``$PWB_FUTURES_DATASET``).
    use_hf : bool
        Read from the Hub even when ``PWB_API_KEY`` is set.

    Returns
    -------
    DataFrame, one row per date, root and rank: ``symbol``, ``last_trade_date``,
    ``rolled`` (first session of a new contract), ``open/high/low/close`` (adjusted as
    asked), ``volume``, ``adjustment``, ``price`` (raw settlement of the contract held),
    ``multiplier``, ``maturity_rank`` and, with ``costs``, ``half_spread_bps``,
    ``cost_basis``, ``cost_year`` and ``cost_per_contract`` (currency per contract and side).
    """
    tw = _tradewind_futures()
    names = _require_roots(root)
    ranks = [int(r) for r in ranks]
    if not ranks or any(r < 1 for r in ranks):
        raise ValueError("ranks are whole numbers from 1")
    if adjustment not in ADJUSTMENTS:
        raise ValueError(f"adjustment is one of {ADJUSTMENTS}")
    if costs is not None and costs not in COST_DATASETS:
        raise ValueError(f"costs is one of {tuple(COST_DATASETS)} or None")
    daily = _clean(_read(_dataset(dataset), "daily", start=start, end=end, use_hf=use_hf))
    daily = daily[daily["root"].isin(names)]
    if start is not None:
        daily = daily[daily["date"] >= _ts(start)]
    if end is not None:
        daily = daily[daily["date"] <= _ts(end)]
    missing = sorted(set(names) - set(daily["root"].unique()))
    if missing:
        warnings.warn(f"no sessions for roots {missing} in the window", stacklevel=2)
    if daily.empty:
        raise ValueError(f"no sessions for roots {names} in the window")
    if "multiplier" not in daily.columns:  # a daily table without the terms: take them from its contracts
        terms_table = _clean(_read(_dataset(dataset), "contracts", use_hf=use_hf))
        daily = daily.merge(terms_table[["symbol", "multiplier"]].drop_duplicates("symbol"), on="symbol", how="left")
    table = tw.future_table(engine_table(daily))
    table["maturity_rank"] = maturity_rank(table)
    terms = table.set_index(["date", "symbol"])[["close", "multiplier", "maturity_rank"]].rename(
        columns={"close": "price"})
    frames = []
    for r in sorted(table["root"].unique()):
        t = table[table["root"] == r]
        for k in ranks:
            s = tw.continuous(t, rule=_rule(roll_rule, k), adjust=adjustment, root=r)
            if s.empty:
                continue
            s = s.rename_axis("date").reset_index()
            s.insert(1, "root", r)
            s.insert(2, "rank", k)
            frames.append(s)
    if not frames:
        raise ValueError(f"no contract held at ranks {ranks} for {names} in the window")
    out = pd.concat(frames, ignore_index=True)
    out = out.join(terms, on=["date", "symbol"])
    ltd = table.drop_duplicates("symbol").set_index("symbol")["last_trade_date"]
    out["last_trade_date"] = out["symbol"].map(ltd)
    out = out.sort_values(["root", "date", "rank"], ignore_index=True)
    if costs is not None:
        bases = COST_FALLBACK[costs]
        tables = {b: load_futures_costs(b, roots=names, use_hf=use_hf) for b in bases}
        out = _attach_costs(out, tables, costs, spread)
    return out
