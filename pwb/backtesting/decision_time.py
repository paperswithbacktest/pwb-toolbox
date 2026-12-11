"""Daily bars cut at a time of day, for a strategy that trades near the close.

The harness's daily bar ends at the close, and its only fill is the next bar's
open: a rule whose signal is set by a close (internal bar strength, a close
reversal) loses the night between that close and the next open, often all of
its return. Filling at the same close instead (cheat-on-close) reads the price
it trades at, which the ``execution`` check fails.

``run_strategy(..., decision_time="15:50")`` takes the third way, the one a
trader has: every daily bar is cut at 15:50 from ``Stocks-1Min-Price`` and the
market orders sent on it fill at that cut.

* ``open`` -- the official open of the day, unchanged;
* ``high`` / ``low`` -- the range of the regular-session minute bars stamped
  before the cut (09:30 to 15:49, a bar stamped 15:49 closing at 15:50), never
  inside the open;
* ``close`` -- the last trade stamped before the cut;
* ``volume`` -- the shares traded in those minutes, in the units of the
  daily ``volume`` (see *Volume* below).

Nothing on the bar is later than the cut, so whatever the strategy computes
from its feeds was known then, and an order sent in ``next()`` fills at that
``close`` (cheat-on-close on the cut bar). The NAV is marked at the cut. What
the cut cannot reach is daily data the strategy loads itself
(``load_dataset``, ``get_pricing``): those still hold the full-day close, and
a decision at the cut that reads them looks ahead unless the strategy shifts
them by one day or cuts them itself. The ``execution`` check warns only when
the call is in the source of the strategy's own classes, not elsewhere in
its module.

Rules, each counted in ``run_report["decision_time"]``:

* **Time zone.** ``Stocks-1Min-Price`` stamps bars in naive New York time
  (09:30 is the first regular bar; checked on a real shard by
  ``tests/test_decision_time.py``, opt-in).
* **Stale cut.** The last trade before the cut must be at most
  ``max_staleness`` minutes old (default 30). Otherwise the day has no cut.
* **No cut, no fill.** A day without a cut (stale, no minute bar, factor
  rejected) is a hole: the feed repeats the previous cut, and every order the
  strategy sends on it is refused (``Rejected``), never filled at a stale
  price.
* **Half sessions.** A day on which no name of the panel trades at or after
  13:00 is an early close (13:00): the cut moves as far before 13:00 as it is
  before 16:00 (15:50 becomes 12:50).
* **Adjustment factor.** The minute file is not split-adjusted (EWJ's 1-for-4
  of 2016-11-07 shows unadjusted there), so each day is rescaled to the
  adjusted daily bar by ``daily open / first regular minute``, the one price of
  the day known before the cut. That ratio is checked against the median of
  the last accepted ones: within ``FACTOR_TOLERANCE`` (2 %, a dividend) it is
  kept; within the same tolerance of a split ratio (2, 3, 4... or their
  inverses) the reference moves to the snapped ratio; anything else rejects
  the day (no cut). A rejected ratio that the next day's ratio confirms
  (within the same tolerance) is a new level, not a bad print -- an
  ex-dividend date above 2 % (EWA, EZA, EWS every June and December): the
  next day is accepted and becomes the reference. Without that, the first
  such dividend rejected every later day of the name (IBS of country ETFs
  2010-2019: 35 413 of 67 100 bars, gross Sharpe 0.69 instead of 2.19).
* **Volume.** The minute file's volume is not split-adjusted either, and it
  misses part of the consolidated volume (AAPL 2014-2020: 7 to 14 % below
  ``Stocks-Daily-Price``), while the daily ``volume`` is in shares adjusted
  for every later split (AAPL in 2014: 28 times the shares then traded). The
  minutes to the cut are converted with ``factor x daily volume / minute
  volume of the whole day``, the median of the last ``FACTOR_WINDOW`` days
  *before* the day (never the day's own volume, which is after the cut),
  divided by the day's factor: a split moves the factor, not that ratio. The
  first day of a name, with no day before it, is divided by its factor only.
  Without a daily ``volume`` in the panel the volume stays as the minutes give
  it.
* **Memory.** The minute dataset is one parquet shard per month (~350 MB for
  ``Stocks-1Min-Price``, downloaded once into the Hub cache); it is read one
  month at a time, filtered on the panel's names, and reduced to one row per
  day and name before the next month is read.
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
#: NYSE early close (the day before Independence Day, Black Friday, Christmas Eve).
EARLY_CLOSE = "13:00"
#: Default age limit, in minutes, of the last trade before the cut.
MAX_STALENESS = 30
#: Accepted distance of a day's factor from the reference (or from a split ratio).
FACTOR_TOLERANCE = 0.02
#: Split and reverse-split ratios a factor may jump by.
SPLIT_RATIOS = tuple(sorted(
    {1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 100.0}
    | {1.0 / n for n in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0,
                         40.0, 50.0, 100.0)}
))
#: Accepted factors the reference is the median of.
FACTOR_WINDOW = 10
MINUTE_COLUMNS = ["adj_open", "adj_high", "adj_low", "adj_close", "volume"]
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_SNAP_COLUMNS = ["m_open", "high", "low", "last", "last_stamp", "volume", "day_volume", "cut", "early_close",
                 "stale"]


def parse_decision_time(value) -> str:
    """``"HH:MM"`` inside the regular session, after its first minute."""
    text = str(value).strip()
    if not _HHMM.match(text) or not (SESSION_OPEN < text <= SESSION_CLOSE):
        raise ValueError(
            f"decision_time={value!r}: a time 'HH:MM' after {SESSION_OPEN} and at most "
            f"{SESSION_CLOSE} (New York), e.g. '15:50'"
        )
    return text


def parse_max_staleness(value) -> int:
    minutes = int(value)
    if minutes <= 0:
        raise ValueError(f"max_staleness={value!r}: a number of minutes, 1 or more")
    return minutes


def _minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:5])


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def cut_on_early_close(at: str) -> str:
    """The cut of an early-close day: as far before 13:00 as ``at`` is before 16:00."""
    return _hhmm(_minutes(EARLY_CLOSE) - (_minutes(SESSION_CLOSE) - _minutes(at)))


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


def snapshot_bars(minute: pd.DataFrame, at: str, max_staleness: int = MAX_STALENESS) -> pd.DataFrame:
    """One row per (day, symbol): the regular-session bars stamped before the day's cut.

    ``minute`` has ``symbol``, ``datetime`` (naive New York time, as stored),
    ``adj_open``/``adj_high``/``adj_low``/``adj_close`` and optionally
    ``volume``. Returns ``m_open`` (first regular trade), ``high``, ``low``,
    ``last`` (last trade before the cut), ``last_stamp``, ``volume`` (summed
    to the cut), ``day_volume`` (the whole regular session's, read only for
    the days after), ``cut`` (``"HH:MM"`` of the day), ``early_close`` and
    ``stale`` (the last trade older than ``max_staleness`` minutes), indexed
    by ``(date, symbol)``.
    """
    if minute is None or minute.empty:
        return pd.DataFrame(columns=_SNAP_COLUMNS,
                            index=pd.MultiIndex.from_tuples([], names=["date", "symbol"]))
    stamp = pd.to_datetime(minute["datetime"])
    hhmm = stamp.dt.strftime("%H:%M")
    regular = (hhmm >= SESSION_OPEN) & (hhmm < SESSION_CLOSE)
    day = stamp.dt.normalize()
    # an early close: no name of the panel trades at or after 13:00 that day
    last_regular = hhmm[regular].groupby(day[regular]).max()
    early_days = last_regular[last_regular < EARLY_CLOSE].index
    early = day.isin(early_days)
    cut_late = cut_on_early_close(at)
    day_cut = pd.Series(np.where(early, cut_late, at), index=minute.index)
    keep = regular & (hhmm < day_cut)
    # the whole session's volume: only the days after this one read it (``cut_panel``)
    session = minute.loc[regular]
    vol = session["volume"] if "volume" in session else pd.Series(np.nan, index=session.index)
    day_volume = vol.groupby([day[regular], session["symbol"]]).sum(min_count=1)
    day_volume.index = day_volume.index.set_names(["date", "symbol"])
    bars = minute.loc[keep].copy()
    bars["date"] = day[keep]
    bars["_t"] = stamp[keep]
    if "volume" not in bars:
        bars["volume"] = np.nan
    bars = bars.sort_values(["symbol", "_t"], kind="mergesort")
    grouped = bars.groupby(["date", "symbol"], sort=True)
    out = pd.DataFrame({
        "m_open": grouped["adj_open"].first(),
        "high": grouped["adj_high"].max(),
        "low": grouped["adj_low"].min(),
        "last": grouped["adj_close"].last(),
        "last_stamp": grouped["_t"].last(),
        "volume": grouped["volume"].sum(min_count=1),
    })
    out["day_volume"] = day_volume.reindex(out.index)
    dates = out.index.get_level_values("date")
    is_early = dates.isin(early_days)
    out["early_close"] = is_early
    out["cut"] = np.where(is_early, cut_late, at)
    # a bar stamped hh:mm closes at hh:mm + 1: its age at the cut is cut - (stamp + 1 min)
    cut_ts = dates + pd.to_timedelta([_minutes(c) for c in out["cut"]], unit="m")
    age = (cut_ts - (out["last_stamp"].to_numpy() + pd.Timedelta(minutes=1))) / pd.Timedelta(minutes=1)
    out["stale"] = np.asarray(age) > max_staleness
    return out


def adjustment_factors(opens: pd.Series, m_open: pd.Series, tolerance: float = FACTOR_TOLERANCE):
    """``(factor, rejected)`` per day: ``opens / m_open`` checked against its recent median.

    A day's raw ratio within ``tolerance`` of the reference (median of the last
    ``FACTOR_WINDOW`` accepted ratios) is kept as is -- a dividend moves it by
    that much. Within ``tolerance`` of the reference times a split ratio, the
    snapped value is used and becomes the new reference. Anything else is
    rejected (NaN factor, the day listed), and kept as pending: a next day
    within ``tolerance`` of it confirms a new level (a dividend above the
    tolerance), is accepted and becomes the reference. The rejected day stays
    rejected -- only the day after it reads the confirmation, so nothing is
    known before it happens. The first ratio of a name is taken as it is:
    there is nothing to check it against.
    """
    raw = (opens / m_open).where(lambda s: np.isfinite(s) & (s > 0))
    factor = pd.Series(np.nan, index=raw.index)
    rejected = []
    history: list[float] = []
    pending = None
    log_ratios = np.log(np.asarray(SPLIT_RATIOS))
    for day, value in raw.dropna().items():
        if not history:
            factor[day] = value
            history.append(value)
            continue
        ref = float(np.median(history[-FACTOR_WINDOW:]))
        q = value / ref
        if abs(q - 1.0) <= tolerance:
            factor[day] = value
            history.append(value)
            pending = None
            continue
        ratio = float(SPLIT_RATIOS[int(np.argmin(np.abs(log_ratios - np.log(q))))])
        if abs(q / ratio - 1.0) <= tolerance:
            factor[day] = ref * ratio
            history = [ref * ratio]
            pending = None
            continue
        if pending is not None and abs(value / pending - 1.0) <= tolerance:
            # the level of the day before, rejected then, holds: a new level
            factor[day] = value
            history = [value]
            pending = None
            continue
        rejected.append(day)
        pending = value
    return factor, rejected


def _cut_volume(s: pd.DataFrame, factor: pd.Series, daily_volume: pd.Series) -> pd.Series:
    """The minutes' volume to the cut, in the units of the daily ``volume``.

    ``factor x daily volume / day_volume`` is free of splits (the factor moves
    by the split ratio, the share counts by its inverse); its median over the
    last ``FACTOR_WINDOW`` days strictly before the day, divided by the day's
    factor, converts the minutes to the cut. Nothing of the day after the cut
    is read: the day's own daily volume and ``day_volume`` serve the days after.
    """
    minutes = pd.to_numeric(s["volume"], errors="coerce").astype(float)
    if "day_volume" not in s:
        return minutes
    daily = pd.to_numeric(daily_volume, errors="coerce").astype(float)
    if not daily.notna().any():
        return minutes
    whole = pd.to_numeric(s["day_volume"], errors="coerce").astype(float)
    ratio = (factor * daily / whole).where(lambda r: np.isfinite(r) & (r > 0)).dropna()
    reference = ratio.rolling(FACTOR_WINDOW, min_periods=1).median().reindex(daily.index).ffill().shift(1)
    return minutes / factor * reference.fillna(1.0)


def cut_panel(pivot_df: pd.DataFrame, snaps: pd.DataFrame,
              tolerance: float = FACTOR_TOLERANCE) -> tuple[pd.DataFrame, dict, dict]:
    """The daily ``(symbol, field)`` panel with every bar cut at the decision time.

    Returns the panel, the counts for ``run_report["decision_time"]`` and
    ``{symbol: set of dates}``, the daily bars left without a cut (holes the
    harness refuses to fill on). Rows before the first cut of any name are
    dropped.
    """
    out = pivot_df.copy()
    symbols = list(pivot_df.columns.get_level_values(0).unique())
    counts = {"daily_bars": 0, "cut_bars": 0, "stale": 0, "no_minute_bar": 0, "factor_rejected": 0}
    rejected_days = {}
    uncut = {}
    first = None
    early_days = set()
    for symbol in symbols:
        opens = pivot_df[(symbol, "open")]
        closes = pivot_df[(symbol, "close")]
        has_bar = closes.notna()
        counts["daily_bars"] += int(has_bar.sum())
        try:
            s = snaps.xs(symbol, level="symbol")
        except KeyError:
            s = pd.DataFrame(columns=snaps.columns)
        s = s.reindex(pivot_df.index)
        early_days.update(s.index[s["early_close"].eq(True).to_numpy()])
        factor, rejected = adjustment_factors(opens.where(has_bar), s["m_open"], tolerance)
        if rejected:
            rejected_days[symbol] = [str(pd.Timestamp(d).date()) for d in rejected]
        stale = s["stale"].eq(True)
        last = s["last"] * factor
        high = np.fmax(s["high"] * factor, opens)
        low = np.fmin(s["low"] * factor, opens)
        ok = has_bar & last.notna() & opens.notna() & ~stale
        counts["cut_bars"] += int(ok.sum())
        counts["stale"] += int((has_bar & stale).sum())
        counts["no_minute_bar"] += int((has_bar & s["last"].isna()).sum())
        counts["factor_rejected"] += len(rejected)
        missing = has_bar & ~ok
        if missing.any():
            uncut[symbol] = set(missing.index[missing.to_numpy()])
        if ok.any():
            day = ok.index[ok.to_numpy()].min()
            first = day if first is None else min(first, day)
        for field in pivot_df[symbol].columns:
            if field == "open":
                values = opens
            elif field == "high":
                values = high
            elif field == "low":
                values = low
            elif field == "close":
                values = last
            elif field == "volume":
                values = _cut_volume(s, factor, pivot_df[(symbol, "volume")])
            elif field.startswith("nominal_") and field[len("nominal_"):] in ("open", "high", "low", "close"):
                # the split ratio of the date, a corporate action known before the cut
                ratio = pivot_df[(symbol, "nominal_close")] / closes if (symbol, "nominal_close") in pivot_df else np.nan
                values = {"open": opens, "high": high, "low": low, "close": last}[field[len("nominal_"):]] * ratio
            else:
                values = pd.Series(np.nan, index=pivot_df.index)
            out[(symbol, field)] = pd.Series(values, index=pivot_df.index).where(ok)
    if first is None:
        raise ValueError(
            f"decision_time: no bar of {MINUTE_DATASET} before the cut for any of "
            f"{len(symbols)} name(s) over the window"
        )
    dropped = int((out.index < first).sum())
    out = out.loc[out.index >= first]
    uncut = {k: {d for d in v if d >= first} for k, v in uncut.items()}
    uncut = {k: v for k, v in uncut.items() if v}
    info = {
        "first_bar": str(pd.Timestamp(first).date()),
        **counts,
        "bars_without_cut": counts["daily_bars"] - counts["cut_bars"],
        "rows_dropped_before_first_cut": dropped,
        "early_close_days": sorted(str(pd.Timestamp(d).date()) for d in early_days if d >= first),
        "factor_rejected_days": rejected_days,
    }
    return out, info, uncut


def _months(start, end):
    first = pd.Timestamp(start).to_period("M")
    last = pd.Timestamp(end).to_period("M")
    return list(pd.period_range(first, last, freq="M"))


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
        columns=list(MINUTE_COLUMNS),
    )


def load_snapshots(symbols, start, end, at, max_staleness=MAX_STALENESS, loader=None) -> pd.DataFrame:
    """``snapshot_bars`` month by month: one shard read, reduced, then the next."""
    parts = []
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    for month in _months(lo, hi):
        a = max(lo, month.start_time.normalize())
        b = min(hi, month.end_time.normalize())
        minute = load_minute(symbols, a, b, loader=loader)
        if minute is not None and not minute.empty:
            parts.append(snapshot_bars(minute, at, max_staleness))
        del minute
    if not parts:
        return snapshot_bars(None, at, max_staleness)
    return pd.concat(parts).sort_index()


def apply(pivot_df: pd.DataFrame, routes: dict, at: str, max_staleness: int = MAX_STALENESS,
          loader=None) -> tuple[pd.DataFrame, dict, dict]:
    """Load the minute bars and cut the panel: what ``run_strategy`` calls."""
    symbols = list(pivot_df.columns.get_level_values(0).unique())
    check_routes(symbols, routes)
    start = max(pivot_df.index.min(), pd.Timestamp("2010-01-01"))
    snaps = load_snapshots(symbols, start, pivot_df.index.max(), at, max_staleness, loader=loader)
    panel, info, uncut = cut_panel(pivot_df, snaps)
    info["time"] = at
    info["max_staleness_minutes"] = max_staleness
    info["fill"] = "cheat-on-close on the cut bar: the last trade before the decision time"
    return panel, info, uncut


def refuse_uncut(broker, uncut: dict, audit: dict | None = None) -> dict:
    """Make ``broker`` reject any order sent on a bar left without a cut.

    Such a bar is a hole the harness forward-fills: its close is an earlier
    cut, and a fill there would be at a stale price. Returns
    ``{symbol: {"orders": n, "first": date, "last": date}}``.
    """
    audit = {} if audit is None else audit
    if not uncut:
        return audit
    days = {s: {pd.Timestamp(d).date() for d in v} for s, v in uncut.items()}
    original = broker.submit

    def submit(order, check=True):
        data = order.data
        holes = days.get(getattr(data, "_name", None))
        if holes:
            today = data.datetime.date(0)
            if today in holes:
                entry = audit.setdefault(data._name, {"orders": 0, "first": today, "last": today})
                entry["orders"] += 1
                entry["last"] = today
                order.reject(broker)
                broker.notify(order)
                return order
        return original(order, check=check)

    broker.submit = submit
    return audit
