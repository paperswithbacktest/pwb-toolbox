"""Resolve a stock ticker to its company's price series with ``Stocks-Daily-SecurityMaster``.

Opt-in for :func:`pwb.datasets.get_pricing` (``security_master=True``).
``Stocks-Daily-Price`` files a company's whole history under its *current*
ticker and keeps, until the price build removes them, some old-ticker copies of
the same bars. With the option, a requested ticker means "the company that
traded under this ticker on each date":

* the identity table, read point-in-time at ``as_of`` (the v2 reading rule of
  :func:`pwb.world_model.security_master`), gives the company that owned the
  ticker over each part of ``[start, end]``;
* the price-series map gives that company's series in the published files:
  a retired old-ticker copy points to its successor, and a copy still
  published (``duplicate_of``) is replaced by the series it repeats;
* the bars of that series over those dates are returned under the requested
  ticker.

``EQR`` over 2005 therefore returns the bars filed under ``VMRK`` (Equity
Residential's series since its 2026 rename) labelled ``EQR``; ``VMRK`` over 2005
returns nothing, since no company traded as VMRK then; ``FORD`` returns the
bars of ``FWDI`` it is a frozen, unadjusted copy of.

The map describes the files as published, so it is read at the latest
revision; only the identity (who owned the ticker when) is read at ``as_of``.
A ticker the identity table never lists (an ETF, an index, a crypto pair) is
left to the usual routing.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

STOCKS_DATASET = "Stocks-Daily-Price"


@dataclass(frozen=True)
class Piece:
    """Bars of ``series`` from ``start`` (included) to ``stop`` (excluded, ``None`` = open)."""

    series: str
    start: pd.Timestamp
    stop: pd.Timestamp | None


def _ts(value) -> pd.Timestamp | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return pd.Timestamp(value).tz_localize(None) if pd.Timestamp(value).tzinfo else pd.Timestamp(value)


def _overlap(a_start, a_stop, b_start, b_stop):
    start = max(a_start, b_start)
    stops = [s for s in (a_stop, b_stop) if s is not None]
    stop = min(stops) if stops else None
    return (start, stop) if stop is None or start < stop else None


def plan(symbols, start_date, end_date, as_of=None, *, identity=None, series=None, listed=None) -> dict:
    """``{requested ticker: [Piece, ...]}`` for the tickers the identity table lists.

    ``identity`` and ``series`` default to the published SecurityMaster read
    with :func:`pwb.world_model.security_master` (identity at ``as_of``,
    default ``end_date``; series map at the latest revision).
    """
    from ..world_model import security_master

    now = pd.Timestamp.now(tz="UTC")
    if identity is None:
        identity = security_master(as_of if as_of is not None else end_date)
        # Which tickers the SecurityMaster covers is decided on everything known
        # today (VMRK is a stock ticker even though nobody traded as VMRK in
        # 2005); who owned a ticker on each date, on what was known at ``as_of``.
        listed = set(security_master(now)["ticker"]) if listed is None else listed
    elif listed is None:
        listed = set(identity["ticker"])
    if series is None:
        series = security_master(now, price_series=True)
    window_start, window_stop = pd.Timestamp(start_date), pd.Timestamp(end_date) + pd.Timedelta(days=1)
    usable = series[series["duplicate_of"].isna()] if "duplicate_of" in series.columns else series
    by_entity = {entity: rows for entity, rows in usable.groupby("entity_id")}
    duplicates = ({} if "duplicate_of" not in series.columns else
                  dict(zip(series.loc[series["duplicate_of"].notna(), "series_symbol"],
                           series.loc[series["duplicate_of"].notna(), "duplicate_of"])))
    out = {}
    for symbol in symbols:
        if symbol not in listed:
            continue
        pieces = []
        owned = identity[identity["ticker"] == symbol].sort_values("valid_from")
        for row in owned.itertuples(index=False):
            span = _overlap(_ts(row.valid_from), _ts(row.valid_to), window_start, window_stop)
            if span is None:
                continue
            lines = by_entity.get(row.entity_id)
            if lines is None:
                continue
            # A published series first; a retired copy's redirection only fills its gaps.
            lines = lines.sort_values(["requires_successor_observation", "valid_from"], kind="stable")
            for line in lines.itertuples(index=False):
                part = _overlap(span[0], span[1], _ts(line.valid_from), _ts(line.valid_to))
                if part is None:
                    continue
                target = duplicates.get(line.preferred_series_symbol, line.preferred_series_symbol)
                pieces.append(Piece(target, *part))
        out[symbol] = _first_wins(pieces)
    return out


def _first_wins(pieces: list[Piece]) -> list[Piece]:
    """One series per date: a later piece keeps only the days no earlier piece covers."""
    kept: list[Piece] = []
    for piece in pieces:
        fragments = [(piece.start, piece.stop)]
        for other in kept:
            next_fragments = []
            for start, stop in fragments:
                if _overlap(start, stop, other.start, other.stop) is None:
                    next_fragments.append((start, stop))
                    continue
                if start < other.start:
                    next_fragments.append((start, other.start))
                if other.stop is not None and (stop is None or other.stop < stop):
                    next_fragments.append((other.stop, stop))
            fragments = next_fragments
        kept.extend(Piece(piece.series, start, stop) for start, stop in fragments)
    return sorted(kept, key=lambda p: p.start)


def series_needed(pieces_by_symbol: dict) -> list[str]:
    return list(dict.fromkeys(p.series for pieces in pieces_by_symbol.values() for p in pieces))


def apply(df: pd.DataFrame, pieces_by_symbol: dict, keep: set) -> pd.DataFrame:
    """Relabel the loaded series' bars to the requested tickers, date by date.

    ``df`` is the long panel indexed by date with a ``symbol`` column; the
    series loaded only for the plan and not requested themselves (``keep``)
    are dropped.
    """
    if df.empty:
        return df
    symbol = df["symbol"].astype(str)
    parts = [df[symbol.isin(keep)]]
    for requested, pieces in pieces_by_symbol.items():
        for piece in pieces:
            rows = df[(symbol == piece.series) & (df.index >= piece.start)]
            if piece.stop is not None:
                rows = rows[rows.index < piece.stop]
            if not rows.empty:
                parts.append(rows.assign(symbol=requested))
    out = pd.concat(parts)
    return out.sort_index(kind="stable")
