"""Daily bars cut at a time of day, for a strategy that trades near the close.

The harness's daily bar ends at the close, and its only fill is the next bar's
open: a rule whose signal is set by a close (internal bar strength, a close
reversal, a last-half-hour momentum) loses the night between that close and the
next open, often all of its return. Filling at the same close instead
(cheat-on-close) reads the price it trades at, which the ``execution`` check
fails.

``run_strategy(..., decision_time="15:50")`` takes the third way, the one a
trader has: every daily bar is cut at 15:50 from ``Stocks-1Min-Price`` and the
market orders sent on it fill at that cut.

* ``open`` -- the official open of the day, unchanged;
* ``high`` / ``low`` -- the range of the regular-session minute bars stamped
  before 15:50 (09:30 to 15:49, a bar stamped 15:49 closing at 15:50), never
  inside the open;
* ``close`` -- the last trade stamped before 15:50.

Nothing on the bar is later than 15:50, so whatever the strategy computes from
it was known then, and an order sent in ``next()`` fills at that ``close``
(cheat-on-close on the cut bar). The NAV is marked at the cut too: a position
held a day earns 15:50 to 15:50. Two things it is not:

* not the official close: the fill is the last trade before the cut, not the
  closing auction ten minutes later, and the spread charged on it is the
  name's measured half-spread, as for any fill;
* not available everywhere: only names in ``Stocks-1Min-Price`` (US stocks and
  about 1,400 ETFs, January 2010 on). A name outside it is refused before
  anything runs, and the bars before the first cut are dropped.

The minute file is not split-adjusted (EWJ's 1-for-4 of 2016-11-07 shows
unadjusted there), so each day's cut is rescaled to the adjusted daily bar by
the ratio of the two opens -- the open being the one price of the day known
before the cut.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

MINUTE_DATASET = "Stocks-1Min-Price"
#: The daily feeds whose names the minute dataset carries.
MINUTE_ROUTES = ("Stocks-Daily-Price", "ETFs-Daily-Price")
SESSION_OPEN = "09:30"
SESSION_CLOSE = "16:00"
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def parse_decision_time(value) -> str:
    """``"HH:MM"`` inside the regular session, after its first minute."""
    text = str(value).strip()
    if not _HHMM.match(text) or not (SESSION_OPEN < text <= SESSION_CLOSE):
        raise ValueError(
            f"decision_time={value!r}: a time 'HH:MM' after {SESSION_OPEN} and at most "
            f"{SESSION_CLOSE} (New York), e.g. '15:50'"
        )
    return text


def _route_name(route) -> str:
    return str(route or "").rsplit("/", 1)[-1]


def check_routes(symbols, routes: dict) -> None:
    """Refuse the names the minute dataset does not carry."""
    outside = sorted(
        s for s in symbols if _route_name(routes.get(s)) not in MINUTE_ROUTES
    )
    if outside:
        listing = ", ".join(f"{s} ({_route_name(routes.get(s)) or 'unknown feed'})" for s in outside[:10])
        raise ValueError(
            f"decision_time needs {MINUTE_DATASET}, which carries US stocks and ETFs only; "
            f"{len(outside)} name(s) come from another feed: {listing}"
        )


def snapshot_bars(minute: pd.DataFrame, at: str) -> pd.DataFrame:
    """One row per (day, symbol): the regular-session bars stamped before ``at``.

    ``minute`` has ``symbol``, ``datetime`` (naive New York time, as stored) and
    ``adj_open``/``adj_high``/``adj_low``/``adj_close``. Returns ``m_open``
    (first trade of the session), ``high``, ``low``, ``last`` (last trade
    before ``at``), indexed by ``(date, symbol)``.
    """
    if minute is None or minute.empty:
        return pd.DataFrame(columns=["m_open", "high", "low", "last"])
    stamp = pd.to_datetime(minute["datetime"])
    hhmm = stamp.dt.strftime("%H:%M")
    keep = (hhmm >= SESSION_OPEN) & (hhmm < at)
    bars = minute.loc[keep, ["symbol", "adj_open", "adj_high", "adj_low", "adj_close"]].copy()
    bars["date"] = stamp[keep].dt.normalize()
    bars["_t"] = stamp[keep]
    bars = bars.sort_values(["symbol", "_t"], kind="mergesort")
    grouped = bars.groupby(["date", "symbol"], sort=True)
    return pd.DataFrame({
        "m_open": grouped["adj_open"].first(),
        "high": grouped["adj_high"].max(),
        "low": grouped["adj_low"].min(),
        "last": grouped["adj_close"].last(),
    })


def cut_panel(pivot_df: pd.DataFrame, snaps: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The daily ``(symbol, field)`` panel with every bar cut at the decision time.

    A daily bar without a cut (no trade before the time, no minute file that
    day) loses its prices: it becomes a hole, forward-filled like any other.
    Rows before the first cut of any name are dropped. Returns the panel and
    counts for ``run_report["decision_time"]``.
    """
    out = pivot_df.copy()
    symbols = list(pivot_df.columns.get_level_values(0).unique())
    daily_bars = 0
    cut_bars = 0
    first = None
    for symbol in symbols:
        opens = pivot_df[(symbol, "open")]
        has_bar = pivot_df[(symbol, "close")].notna()
        daily_bars += int(has_bar.sum())
        try:
            s = snaps.xs(symbol, level="symbol")
        except KeyError:
            s = pd.DataFrame(columns=snaps.columns)
        s = s.reindex(pivot_df.index)
        factor = opens / s["m_open"]
        factor = factor.where(np.isfinite(factor) & (factor > 0))
        last = s["last"] * factor
        high = np.fmax(s["high"] * factor, opens)
        low = np.fmin(s["low"] * factor, opens)
        ok = has_bar & last.notna() & opens.notna()
        cut_bars += int(ok.sum())
        if ok.any():
            day = ok.index[ok.to_numpy()].min()
            first = day if first is None else min(first, day)
        for field, values in (("open", opens), ("high", high), ("low", low), ("close", last)):
            if (symbol, field) in out.columns:
                out[(symbol, field)] = values.where(ok)
        # a field the cut does not rebuild (volume...) would still tell the day's end
        for field in pivot_df[symbol].columns:
            if field not in ("open", "high", "low", "close"):
                out[(symbol, field)] = np.nan
    if first is None:
        raise ValueError(
            f"decision_time: no bar of {MINUTE_DATASET} before the cut for any of "
            f"{len(symbols)} name(s) over the window"
        )
    dropped = int((out.index < first).sum())
    out = out.loc[out.index >= first]
    info = {
        "first_bar": str(pd.Timestamp(first).date()),
        "daily_bars": daily_bars,
        "cut_bars": cut_bars,
        "bars_without_cut": daily_bars - cut_bars,
        "rows_dropped_before_first_cut": dropped,
    }
    return out, info


def load_minute(symbols, start, end, loader=None) -> pd.DataFrame:
    """The minute bars of ``symbols`` over ``[start, end]``, only the columns the cut reads."""
    if loader is None:
        from .. import datasets as pwb_ds

        loader = pwb_ds.load_dataset
    return loader(
        MINUTE_DATASET,
        symbols=list(symbols),
        start=str(pd.Timestamp(start).date()),
        end=str(pd.Timestamp(end).date()),
        columns=["adj_open", "adj_high", "adj_low", "adj_close"],
    )


def apply(pivot_df: pd.DataFrame, routes: dict, at: str, loader=None) -> tuple[pd.DataFrame, dict]:
    """Load the minute bars and cut the panel: what ``run_strategy`` calls."""
    symbols = list(pivot_df.columns.get_level_values(0).unique())
    check_routes(symbols, routes)
    start = max(pivot_df.index.min(), pd.Timestamp("2010-01-01"))
    minute = load_minute(symbols, start, pivot_df.index.max(), loader=loader)
    panel, info = cut_panel(pivot_df, snapshot_bars(minute, at))
    info["time"] = at
    info["fill"] = "cheat-on-close on the cut bar: the last trade before the decision time"
    return panel, info
