"""``Futures-Daily-Price``: futures contracts, their chains and their rolled series, for Tradewind.

The dataset holds three tables (configs on the Hub):

* ``daily``: one row per contract and session -- OHLC, ``settlement``, ``volume``,
  ``settlement_suspect`` and the contract's terms (``last_trade_date``,
  ``multiplier``, ``tick_size``, ``currency``...). It is the layout of
  ``tradewind.futures.future_table``;
* ``contracts``: one row per contract, the terms alone;
* ``continuous``: rank 1 to 6 per root, rolled on volume
  (``tradewind.futures.RollOnVolume``), raw prices of the contract held plus
  ratio- and difference-adjusted copies **for signals only**.

``load_futures`` reads them, ``futures_specs`` turns the terms into
``tradewind.futures.FutureSpec`` per root, and ``add_futures`` puts the contracts
of some roots into a Tradewind engine (one feed per contract, expiries, margins,
the chain each ``tradewind.futures.Roller`` rolls on)::

    from pwb.datasets import add_futures, load_futures

    daily = load_futures("CL", start="2020-01-01")                 # every CL contract
    chain = load_futures("CL", kind="chain")                       # FutureChain, no feeds
    front = load_futures("CL", kind="continuous", rank=1, adjust="ratio")

    chains = add_futures(engine, ["CL", "GC"], start="2018-01-01", margins={"CL": 6000, "GC": 9000})
    # the contracts of ranks 1-2 only (default); ranks=None adds every listed month
    # in the strategy: self.roller = Roller(self, chains["CL"], RollOnVolume()); self.roller.target(1)

A backtest trades the contracts (``add_futures`` and a ``Roller``), never the
adjusted series: an adjusted level was never quoted, and every one before the
latest roll moves when the next roll is added.

Access is the same as ``load_dataset``: ``PWB_API_KEY`` or ``HF_ACCESS_TOKEN``.
The Tradewind parts need Tradewind 0.0.3 or later (``tradewind.futures``,
extra ``pwb-toolbox[tradewind]``); the reads do not.
"""
from __future__ import annotations

import os
import warnings
from typing import Iterable, Mapping, Optional, Union

import numpy as np
import pandas as pd

FUTURES_DAILY_DATASET = "Futures-Daily-Price"
VX_FUTURES_DATASET = "paperswithbacktest/Futures-Daily-VX"
TABLES = ("daily", "contracts", "continuous")
KINDS = TABLES + ("chain",)
ADJUSTMENTS = {"ratio": "ratio_adj", "difference": "diff_adj"}
DATE_COLUMNS = ("date", "first_trade_date", "last_trade_date", "settlement_date", "first_session", "last_session")

Roots = Union[str, Iterable[str], None]


def _as_roots(roots: Roots) -> Optional[list]:
    if roots is None:
        return None
    if isinstance(roots, str):
        return [roots]
    names = [str(r) for r in roots]
    if not names:
        raise ValueError("roots is empty: name at least one root, or pass None for every root")
    return names


def _read_table(table: str, use_hf: bool = False, start=None, end=None,
                dataset: str = FUTURES_DAILY_DATASET) -> pd.DataFrame:
    """One table of the dataset, through the same sources as ``load_dataset``."""
    from . import _Window, _load_dataset_from_hf, _load_dataset_from_pwb, load_dataset

    if dataset.removeprefix("paperswithbacktest/") == "Futures-Daily-VX":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*carry no period in their names.*")
            rows = load_dataset(VX_FUTURES_DATASET, split=table, start=start, end=end, use_hf=True)
        if table != "continuous":
            # The historical prices were already divided by ten before the
            # 2007 specification change. The modern multiplier also gives
            # the correct dollar value for those renormalised quotations.
            rows = rows.assign(multiplier=1_000.0, tick_size=0.05, currency="USD")
        return rows

    dataset = dataset.removeprefix("paperswithbacktest/")

    bounds = {}
    if table != "contracts" and (start is not None or end is not None):
        bounds["window"] = _Window(start, end)
    pwb_api_key = os.getenv("PWB_API_KEY")
    hf_token = os.getenv("HF_ACCESS_TOKEN")
    if not (pwb_api_key and not use_hf) and not hf_token:
        raise ValueError("Set PWB_API_KEY or HF_ACCESS_TOKEN to load datasets.")
    with warnings.catch_warnings():
        # each table is one file: the window filters its rows, there are no shards to skip
        warnings.filterwarnings("ignore", message=r".*carry no period in their names.*")
        if pwb_api_key and not use_hf:
            return _load_dataset_from_pwb(dataset, split=table, pwb_api_key=pwb_api_key, **bounds)
        return _load_dataset_from_hf(dataset, split=table, hf_token=hf_token, **bounds)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    for col in ("root", "symbol"):
        if col in df.columns:
            df[col] = df[col].astype(object)
    return df


def _continuous_view(df: pd.DataFrame, adjust: Optional[str]) -> pd.DataFrame:
    """``adjust=None``: every column. Otherwise ``open/high/low/close`` are the chosen series
    (``"none"``: the raw prices, the close being the settlement or, where it is missing or
    suspect, the traded close -- the price the adjusted series are built on)."""
    if adjust is None:
        return df
    keys = ["date", "root", "rank", "symbol", "last_trade_date", "rolled"]
    if "known_at" in df:
        keys.append("known_at")
    if adjust == "none":
        good = df["settlement"].notna()
        if "settlement_suspect" in df:
            good &= ~df["settlement_suspect"].astype(bool)
        out = df[keys + ["open", "high", "low"]].copy()
        out["close"] = df["settlement"].where(good, df["close"])
    elif adjust in ADJUSTMENTS:
        prefix = ADJUSTMENTS[adjust]
        out = df[keys].copy()
        for col in ("open", "high", "low", "close"):
            out[col] = df[f"{prefix}_{col}"]
    else:
        raise ValueError("adjust is None, 'none', 'ratio' or 'difference'")
    out["volume"] = df["volume"]
    return out


def load_futures(roots: Roots = None, kind: str = "daily", rank: Union[int, Iterable[int], None] = None,
                 adjust: Optional[str] = None, start=None, end=None, use_hf: bool = False,
                 *, dataset: str = FUTURES_DAILY_DATASET):
    """Read the futures chain and continuous tables.

    Parameters
    ----------
    roots : str or list of str, optional
        Product codes (``"CL"``, ``"ES"``, ``"ZN"``). ``None`` keeps every root.
    kind : str
        ``"daily"`` (default): one row per contract and session, terms joined -- what
        ``tradewind.futures.add_futures`` takes. ``"contracts"``: one row per contract.
        ``"continuous"``: the rolled series. ``"chain"``: a ``tradewind.futures.FutureChain``
        per root, built from the contracts' terms, without feeds (``add_futures`` returns
        chains with feeds); a single root (a ``str``) returns the chain itself, otherwise a
        ``dict`` by root.
    rank : int or list of int, optional
        ``kind="continuous"`` only: ranks to keep, 1 to 6 (default: all).
    adjust : str, optional
        ``kind="continuous"`` only. ``None`` (default) returns every column: the raw prices
        of the contract held and both adjusted copies. ``"ratio"``, ``"difference"`` or
        ``"none"`` returns ``open/high/low/close/volume`` of that series alone. For signals:
        never trade an adjusted series.
    start, end : str or date, optional
        Date window (``daily`` and ``continuous``; ignored by ``contracts`` and ``chain``).
    use_hf : bool
        Read from the Hub even when ``PWB_API_KEY`` is set.
    dataset : str
        Defaults to ``Futures-Daily-Price``. ``Futures-Daily-VX`` is read from the private Hub dataset.
    """
    if kind not in KINDS:
        raise ValueError(f"kind is one of {KINDS}")
    if kind != "continuous" and (rank is not None or adjust is not None):
        raise ValueError("rank and adjust apply to kind='continuous' only")
    names = _as_roots(roots)
    table = "contracts" if kind == "chain" else kind
    source = {"dataset": dataset} if dataset != FUTURES_DAILY_DATASET else {}
    if table == "contracts":
        start = end = None
    df = _clean(_read_table(table, use_hf=use_hf, start=start, end=end, **source))
    if names is not None:
        missing = sorted(set(names) - set(df["root"].unique()))
        if missing:
            warnings.warn(f"{dataset}: no {table} rows for roots {missing}", stacklevel=2)
        df = df[df["root"].isin(names)]
    if kind == "continuous":
        if rank is not None:
            ranks = [rank] if isinstance(rank, int) else [int(r) for r in rank]
            bad = [r for r in ranks if not 1 <= r <= MAX_CONTINUOUS_RANK]
            if bad:
                raise ValueError(f"rank is 1 to {MAX_CONTINUOUS_RANK}, got {bad}")
            df = df[df["rank"].isin(ranks)]
        df = _continuous_view(df, adjust)
    df = df.reset_index(drop=True)
    if kind == "chain":
        chains = chains_from_contracts(df)
        return chains[names[0]] if isinstance(roots, str) and names[0] in chains else chains
    return df


def constant_maturity_weights(daily: pd.DataFrame, maturity: int, min_business_days: int = 5) -> pd.DataFrame:
    """Daily market-value weights of the actual contracts bracketing a calendar-day tenor.

    A time interpolation coefficient is multiplied by its contract price before
    normalisation. The resulting weights invest in the two quoted contracts.
    Sessions without a complete bracket are omitted. Use each row only after
    the underlying settlement has become available.
    """
    day = pd.to_datetime(daily["date"])
    expiry = pd.to_datetime(daily["last_trade_date"])
    price = daily["settlement"].where(daily["settlement"].gt(0), daily["close"])
    valid = expiry.gt(day) & price.gt(0)
    if "known_at" in daily:
        release = pd.to_datetime(daily["known_at"], utc=True, errors="coerce")
        local_day = release.dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.normalize()
        valid &= local_day.eq(day)
    eligible = pd.DataFrame({
        "date": day[valid], "expiry": expiry[valid],
        "symbol": daily.loc[valid, "symbol"], "price": price[valid],
    })
    eligible["days"] = (eligible["expiry"] - eligible["date"]).dt.days
    business_days = np.busday_count(
        eligible["date"].to_numpy(dtype="datetime64[D]"), eligible["expiry"].to_numpy(dtype="datetime64[D]"),
    )
    eligible = eligible.loc[business_days >= min_business_days].sort_values(["date", "days", "symbol"])
    weights = []
    for date, quotes in eligible.groupby("date", sort=False):
        lower = quotes.loc[quotes["days"].le(maturity)]
        upper = quotes.loc[quotes["days"].ge(maturity)]
        if lower.empty or upper.empty:
            continue
        near, far = lower.iloc[-1], upper.iloc[0]
        if near["days"] == far["days"]:
            weights.append((date, near["symbol"], 1.0, near["price"]))
            continue
        near_share = (far["days"] - maturity) / (far["days"] - near["days"])
        near_value = near_share * near["price"]
        far_value = (1 - near_share) * far["price"]
        total = near_value + far_value
        weights.extend((
            (date, near["symbol"], near_value / total, near["price"]),
            (date, far["symbol"], far_value / total, far["price"]),
        ))
    return pd.DataFrame(weights, columns=["date", "symbol", "weight", "price"])


# -- Tradewind --------------------------------------------------------------------------------------


def _tradewind_futures():
    try:
        from tradewind import futures
    except ImportError as exc:  # tradewind missing, or a Tradewind without futures (<= 0.0.2)
        raise ImportError(
            "this needs tradewind.futures: install a Tradewind that has it "
            "(pip install 'tradewind>=0.0.3')"
        ) from exc
    return futures


def chains_from_contracts(contracts: pd.DataFrame) -> dict:
    """A ``tradewind.futures.FutureChain`` per root from the ``contracts`` table (no feeds)."""
    tw = _tradewind_futures()
    chains = {}
    unsized = sorted(contracts.loc[contracts["multiplier"].isna(), "root"].unique())
    if unsized:
        warnings.warn(f"{len(unsized)} roots have no known multiplier and no chain: {unsized[:10]}", stacklevel=3)
    for root, g in contracts[contracts["multiplier"].notna()].groupby("root", sort=True):
        items = [tw.FutureContract(str(root), str(r.symbol), r.last_trade_date, float(r.multiplier),
                                   float(r.tick_size) if pd.notna(r.tick_size) else 0.0,
                                   currency=str(r.currency), first_trade_date=r.first_trade_date)
                 for r in g.itertuples(index=False)]
        chains[str(root)] = tw.FutureChain(str(root), items)
    return chains


def _per_root(value, root, name):
    if value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, Mapping):
        return value.get(root)
    raise TypeError(f"{name} is a number or a mapping root -> number")


def futures_specs(table: pd.DataFrame, margins=None, maintenance_margins=None, commission=0.0,
                  warn_unmargined: bool = True) -> dict:
    """``{root: tradewind.futures.FutureSpec}`` from the terms of ``table`` (``daily`` or ``contracts``).

    The dataset carries no margins: ``margins`` (initial, per contract, in the contract's
    currency) and ``maintenance_margins`` are a number for every root or a mapping by root;
    a root without one posts no margin -- it can then hold any notional, nothing refuses it
    -- and a warning says so (``warn_unmargined``). ``run_strategy(futures=...)`` margins
    such a root at 10 % of each contract's notional instead (``futures_run``).
    ``commission`` is per contract and side, likewise.
    A root whose contracts disagree on the multiplier, tick or currency takes the most
    common value, with a warning: one spec serves every contract of a root.
    """
    tw = _tradewind_futures()
    terms = table.drop_duplicates("symbol") if "date" in table.columns else table
    specs = {}
    unmargined = []
    for root, g in terms.groupby("root", sort=True):
        values = {}
        for col in ("multiplier", "tick_size", "currency"):
            counts = g[col].dropna().value_counts()
            if len(counts) > 1:
                warnings.warn(f"{root}: {len(counts)} values of {col} across its contracts, "
                              f"{counts.index[0]!r} used for all", stacklevel=2)
            values[col] = counts.index[0] if len(counts) else None
        if values["multiplier"] is None:
            raise ValueError(f"{root}: the dataset has no multiplier for this root (its contract size is "
                             "unknown); it cannot be traded")
        initial = _per_root(margins, root, "margins")
        if initial is None:
            unmargined.append(str(root))
        initial = initial or 0.0
        maintenance = _per_root(maintenance_margins, root, "maintenance_margins")
        specs[str(root)] = tw.FutureSpec(
            multiplier=float(values["multiplier"]), tick_size=float(values["tick_size"] or 0.0),
            initial_margin=float(initial), maintenance_margin=None if maintenance is None else float(maintenance),
            commission=float(_per_root(commission, root, "commission") or 0.0),
            currency=str(values["currency"] or "USD"))
    if unmargined and warn_unmargined:
        warnings.warn(f"{len(unmargined)} roots post no margin and can hold any notional: "
                      f"{unmargined[:10]}; pass margins (0 to confirm none)", stacklevel=2)
    return specs


def engine_table(daily: pd.DataFrame) -> pd.DataFrame:
    """``daily`` as ``tradewind.futures.add_futures`` should read it: a suspect settlement
    (another session's, ``settlement_suspect``) is dropped, so the session settles on its
    traded close -- ``CLK20`` on 2020-04-17 is stamped -37.63, the settlement of the 20th."""
    t = daily.copy()
    if "settlement_suspect" in t.columns:
        t["settlement"] = t["settlement"].where(~t["settlement_suspect"].astype(bool))
    return t


#: The deepest rank of the dataset's ``continuous`` table.
MAX_CONTINUOUS_RANK = 6


def contract_entries(roots: Roots, ranks: Iterable[int] = (1, 2), start=None, end=None,
                     use_hf: bool = False, *, dataset: str = FUTURES_DAILY_DATASET) -> dict:
    """``{symbol: first date}`` of the contracts the rolled series of ``roots`` hold at
    ``ranks`` (the ``continuous`` table, rolled on volume) over the window: the date each
    one first enters those ranks, so the first session a strategy rolling the first
    nearby can trade it."""
    ranks = [int(r) for r in ranks]
    source = {"dataset": dataset} if dataset != FUTURES_DAILY_DATASET else {}
    cont = load_futures(roots, kind="continuous", rank=ranks, start=start, end=end, use_hf=use_hf, **source)
    first = cont.groupby(cont["symbol"].astype(str))["date"].min()
    return {sym: pd.Timestamp(day) for sym, day in first.items()}


def contract_symbols(roots: Roots, ranks: Iterable[int] = (1, 2), start=None, end=None,
                     use_hf: bool = False, *, dataset: str = FUTURES_DAILY_DATASET) -> set:
    """The contracts the rolled series of ``roots`` hold at ``ranks`` (the ``continuous``
    table, rolled on volume) over the window: the contracts a strategy rolling the first
    nearby can hold, without the far months it never trades."""
    return set(contract_entries(roots, ranks, start=start, end=end, use_hf=use_hf, dataset=dataset))


def add_futures(engine, roots: Roots, start=None, end=None, margins=None, maintenance_margins=None,
                commission=0.0, continuous_adjust: Optional[str] = None, continuous_rule=None,
                at_expiry: str = "raise", on_margin_call: str = "liquidate", use_hf: bool = False,
                ranks: Optional[Iterable[int]] = (1, 2), *, dataset: str = FUTURES_DAILY_DATASET) -> dict:
    """Load the contracts of ``roots`` and add them to a Tradewind ``engine``.

    One ``FutureData`` per contract (its close is the settlement), the per-contract
    commission, the margin model and the expiries, through ``tradewind.futures.add_futures``;
    returns ``{root: FutureChain}`` with the feeds, for a ``tradewind.futures.Roller``.
    ``continuous_adjust`` (``"ratio"``, ``"difference"``, ``"none"``) adds a non-tradable
    ``<root>_cont`` feed for signals, rolled by ``continuous_rule`` (default
    ``RollOnVolume()``, the rule of the dataset's ``continuous`` table). ``at_expiry``:
    ``"raise"`` stops a run that holds a contract past its last trade date, ``"close"``
    closes it at its last settlement. See ``futures_specs`` for margins and commission.

    ``ranks`` (default ``(1, 2)``): only the contracts the dataset's rolled series hold at
    those ranks over the window are added (``contract_symbols``), each with all its
    sessions -- the first nearby and the next, what a ``Roller`` on the front ever trades,
    instead of every listed month of the root (CL: 118 contracts instead of 168 since 2017,
    each one a feed). ``None`` adds every contract.
    """
    tw = _tradewind_futures()
    names = _as_roots(roots)
    if names is None:
        raise ValueError("name the roots to trade: every root of the table is ~17,000 feeds")
    source = {"dataset": dataset} if dataset != FUTURES_DAILY_DATASET else {}
    daily = load_futures(names, kind="daily", start=start, end=end, use_hf=use_hf, **source)
    if ranks is not None:
        keep = contract_symbols(names, ranks, start=start, end=end, use_hf=use_hf, **source)
        daily = daily[daily["symbol"].isin(keep)]
    found = sorted(daily["root"].unique())
    if not found:
        raise ValueError(f"no sessions for roots {names} in the window")
    specs = futures_specs(daily, margins=margins, maintenance_margins=maintenance_margins, commission=commission)
    rule = continuous_rule if continuous_rule is not None else tw.RollOnVolume()
    return tw.add_futures(engine, engine_table(daily), specs, roots=found, continuous_adjust=continuous_adjust,
                          continuous_rule=rule, on_margin_call=on_margin_call, at_expiry=at_expiry)
