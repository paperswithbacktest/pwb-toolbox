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
(``load_dataset``, ``get_pricing``): it holds the day's close. During the run
those two functions hand it to the strategy's code one session earlier
(:mod:`pwb.datasets.session_lag`), and the ``execution`` check fails a run
whose script read daily data before the engine loop, where the lag does not
reach (:func:`pwb.datasets.lagged_daily_data` lags a whole script).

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
  ``Stocks-1Min-Price``, downloaded once into the Hub cache), sorted by day.
  It is read one regular session (09:30-15:59) at a time -- only that day's
  row groups, filtered on the panel's names, from the local copy of the
  shard, outside the reader's memo and on Arrow's system allocator -- and
  reduced to one row per day and name in whole minutes and integer keys
  before the next day is read. A month of 1 500 names cost 3.6 GB at once (1.6 GB read,
  2 GB of ``strftime`` and ``groupby``) until 0.2.9.
"""

from __future__ import annotations

import re
import sys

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


_MINUTE_NS = 60 * 10**9
_DAY_NS = 86_400 * 10**9


def _stamps_ns(values) -> tuple[np.ndarray, np.ndarray]:
    """``(nanoseconds, valid)`` of naive timestamps, as ``int64``.

    ``Stocks-1Min-Price`` stores its stamps as strings, which pyarrow hands
    over deduplicated: a month of 1 500 names is 6 million rows but some ten
    thousand distinct stamps. Each distinct stamp is parsed once and the rows
    take theirs by position, instead of a ``Timestamp`` per row.
    """
    values = pd.Series(values) if not isinstance(values, pd.Series) else values
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        stamps = pd.DatetimeIndex(values)
        if stamps.tz is not None:
            stamps = stamps.tz_localize(None)
        ns = stamps.as_unit("ns").asi8.copy()
        valid = ~stamps.isna()
        return ns, np.asarray(valid)
    codes, uniques = pd.factorize(values)
    parsed = pd.to_datetime(pd.Index(uniques)).as_unit("ns")
    table = np.append(parsed.asi8, np.iinfo(np.int64).min)
    valid = codes >= 0
    if len(parsed):
        valid &= ~np.asarray(parsed.isna())[np.where(codes >= 0, codes, 0)]
    ns = table[np.where(codes >= 0, codes, len(parsed))]
    return ns, valid


def _first_valid(values: np.ndarray, starts: np.ndarray, ends: np.ndarray, last: bool = False) -> np.ndarray:
    """The first (or last) non-NaN value of each group ``[starts[i], ends[i])``, as ``groupby().first()``."""
    out = np.full(len(starts), np.nan)
    if not len(starts):
        return out
    position = np.arange(len(values))
    valid = ~np.isnan(values)
    if last:
        best = np.maximum.reduceat(np.where(valid, position, -1), starts)
        ok = best >= starts
    else:
        best = np.minimum.reduceat(np.where(valid, position, len(values)), starts)
        ok = best < ends
    out[ok] = values[best[ok]]
    return out


def _group_sum(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """``groupby().sum(min_count=1)`` over sorted groups: NaN where a group has no value."""
    if not len(starts):
        return np.array([], dtype=values.dtype if values.dtype.kind in "iu" else float)
    if values.dtype.kind in "iu":
        return np.add.reduceat(values, starts)
    values = values.astype(float, copy=False)
    present = ~np.isnan(values)
    total = np.add.reduceat(np.where(present, values, 0.0), starts)
    count = np.add.reduceat(present.astype(np.int64), starts)
    return np.where(count > 0, total, np.nan)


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

    The times are compared as whole minutes since midnight and the rows are
    reduced with sorted integer keys: no string per row (``strftime``) and no
    pandas ``groupby`` on the minute rows, which held 2 GB for a month of
    1 500 names. A day is an early close when no name *of this frame* trades
    at or after 13:00: ``load_snapshots`` reads whole days, never part of a
    day's names, so the frame always holds every name of its days.
    """
    empty = pd.DataFrame(columns=_SNAP_COLUMNS,
                         index=pd.MultiIndex.from_tuples([], names=["date", "symbol"]))
    if minute is None or minute.empty:
        return empty
    ns, valid = _stamps_ns(minute["datetime"])
    day_ns = (ns // _DAY_NS) * _DAY_NS
    of_day = (ns - day_ns) // _MINUTE_NS
    regular = valid & (of_day >= _minutes(SESSION_OPEN)) & (of_day < _minutes(SESSION_CLOSE))
    del valid
    reg = np.flatnonzero(regular)
    del regular
    # a row without a symbol belongs to no group (``groupby`` drops it too)
    sym_code, symbols = pd.factorize(minute["symbol"].to_numpy()[reg], sort=True)
    if (sym_code < 0).any():
        reg, sym_code = reg[sym_code >= 0], sym_code[sym_code >= 0]
    if not len(reg):
        return empty
    reg_day = day_ns[reg]
    reg_minute = of_day[reg]
    del day_ns, of_day
    days, day_code = np.unique(reg_day, return_inverse=True)
    # an early close: no name of the panel trades at or after 13:00 that day
    last_minute = np.full(len(days), -1, dtype=np.int64)
    np.maximum.at(last_minute, day_code, reg_minute)
    early_day = last_minute < _minutes(EARLY_CLOSE)
    cut_late = cut_on_early_close(at)
    cut_minute = np.where(early_day, _minutes(cut_late), _minutes(at))
    n_sym = max(len(symbols), 1)
    key = day_code.astype(np.int64) * n_sym + sym_code
    del sym_code
    # the whole session's volume: only the days after this one read it (``cut_panel``)
    if "volume" in minute:
        reg_volume = minute["volume"].to_numpy()[reg]
        if reg_volume.dtype.kind not in "iuf":
            reg_volume = pd.to_numeric(pd.Series(reg_volume), errors="coerce").to_numpy(dtype=float)
    else:
        reg_volume = np.full(len(reg), np.nan)
    by_key = np.argsort(key, kind="stable")
    sorted_keys = key[by_key]
    bounds = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    session_keys = sorted_keys[bounds]
    session_volume = _group_sum(reg_volume[by_key], bounds)
    del by_key, sorted_keys, bounds
    # the bars before the cut, in (date, symbol, time) order
    keep = np.flatnonzero(reg_minute < cut_minute[day_code])
    del reg_minute
    if not len(keep):
        return empty
    order = keep[np.lexsort((ns[reg[keep]], key[keep]))]
    del keep
    keys = key[order]
    rows = reg[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    group_keys = keys[starts]
    del keys

    def column(name):
        return minute[name].to_numpy(dtype=float)[rows]

    m_open = _first_valid(column("adj_open"), starts, ends)
    high = np.fmax.reduceat(column("adj_high"), starts)
    low = np.fmin.reduceat(column("adj_low"), starts)
    last = _first_valid(column("adj_close"), starts, ends, last=True)
    last_ns = ns[rows[ends - 1]]
    volume = _group_sum(reg_volume[order], starts)
    del rows, order, reg_volume, ns, reg
    group_day = group_keys // n_sym
    dates = pd.DatetimeIndex(days[group_day].astype("datetime64[ns]"))
    # The names as interned strings: one object per name for the whole run.
    # Those of this read would each keep alive the allocator page they share
    # with the read's other, freed strings -- some 100 MB a month of 2 000 names.
    names = np.asarray([sys.intern(str(name)) for name in symbols], dtype=object)
    index = pd.MultiIndex.from_arrays(
        [dates, pd.Index(names[group_keys % n_sym])],
        names=["date", "symbol"],
    )
    out = pd.DataFrame({
        "m_open": m_open,
        "high": high,
        "low": low,
        "last": last,
        "last_stamp": pd.DatetimeIndex(last_ns.astype("datetime64[ns]")),
        "volume": volume,
    }, index=index)
    # every group before the cut has its session total (its bars are session bars)
    out["day_volume"] = session_volume[np.searchsorted(session_keys, group_keys)]
    is_early = early_day[group_day]
    out["early_close"] = is_early
    # two shared strings, not one per row (np.where would make 5 million on the S&P 500)
    cut = np.empty(len(out), dtype=object)
    cut[:] = at
    cut[is_early] = cut_late
    out["cut"] = cut
    # a bar stamped hh:mm closes at hh:mm + 1: its age at the cut is cut - (stamp + 1 min)
    cut_ns = days[group_day] + cut_minute[group_day] * _MINUTE_NS
    age = (cut_ns - (last_ns + _MINUTE_NS)) / _MINUTE_NS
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
    # The cut panel is filled into one float array, column by column: a copy
    # of the panel whose columns are then replaced one by one keeps the
    # replaced block alive next to the new columns (three panels at once for
    # the 2 000 names of the S&P 500 point-in-time universe).
    # A name without a single minute bar gets no column at all (see below).
    columns = pivot_df.columns
    symbols = list(columns.get_level_values(0).unique())
    by_symbol = snaps.groupby(level="symbol", sort=False).indices if len(snaps) else {}
    columns = columns[np.asarray([c[0] in by_symbol for c in columns], dtype=bool)]
    position = {column: i for i, column in enumerate(columns)}
    cut_values = np.full((len(pivot_df.index), len(columns)), np.nan)
    counts = {"daily_bars": 0, "cut_bars": 0, "stale": 0, "no_minute_bar": 0, "factor_rejected": 0}
    rejected_days = {}
    uncut = {}
    first = None
    early_days = set()
    without_cut = []
    for symbol in symbols:
        opens = pivot_df[(symbol, "open")]
        closes = pivot_df[(symbol, "close")]
        has_bar = closes.notna()
        counts["daily_bars"] += int(has_bar.sum())
        rows = by_symbol.get(symbol)
        if rows is not None:
            s = snaps.iloc[rows].droplevel("symbol")
        else:
            s = pd.DataFrame(columns=snaps.columns)
        s = s.reindex(pivot_df.index)
        # A name without a single minute bar (an S&P 500 member gone before
        # 2010) reindexes an empty frame: object columns, on which the factor's
        # ``np.isfinite`` raised a TypeError up to 0.2.9 and stopped the run.
        for column in ("m_open", "high", "low", "last", "volume", "day_volume"):
            if s[column].dtype == object:
                s[column] = pd.to_numeric(s[column], errors="coerce").astype(float)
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
        else:
            without_cut.append(symbol)
            continue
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
            cut_values[:, position[(symbol, field)]] = (
                pd.Series(values, index=pivot_df.index).where(ok).to_numpy(dtype=float)
            )
    if first is None:
        raise ValueError(
            f"decision_time: no bar of {MINUTE_DATASET} before the cut for any of "
            f"{len(symbols)} name(s) over the window"
        )
    head = pivot_df.index < first
    dropped = int(head.sum())
    if pivot_df.index.is_monotonic_increasing:
        cut_values, index = cut_values[dropped:], pivot_df.index[dropped:]
    else:
        cut_values, index = cut_values[~head], pivot_df.index[~head]
    out = pd.DataFrame(cut_values, index=index, columns=columns, copy=False)
    # A name with daily bars but no cut on any of them (no minute bar at all,
    # or only stale and rejected ones) leaves the panel: its feed would hold
    # nothing but holes, which the engine refuses ("no close column"), and
    # its daily bars would be full-day prices. Up to 0.2.9 the first such
    # name stopped the run (an S&P 500 member without minute bars).
    dropped_names = [name for name in without_cut if name in by_symbol]
    if dropped_names:
        out = out.drop(columns=dropped_names, level=0)
    out.columns = out.columns.remove_unused_levels()
    out.attrs = dict(pivot_df.attrs)
    gone = set(without_cut)
    uncut = {k: {d for d in v if d >= first} for k, v in uncut.items() if k not in gone}
    uncut = {k: v for k, v in uncut.items() if v}
    info = {
        "first_bar": str(pd.Timestamp(first).date()),
        **counts,
        "bars_without_cut": counts["daily_bars"] - counts["cut_bars"],
        "rows_dropped_before_first_cut": dropped,
        "early_close_days": sorted(str(pd.Timestamp(d).date()) for d in early_days if d >= first),
        "factor_rejected_days": rejected_days,
        "names_without_cut": sorted(without_cut),
    }
    return out, info, uncut


def _months(start, end):
    first = pd.Timestamp(start).to_period("M")
    last = pd.Timestamp(end).to_period("M")
    return list(pd.period_range(first, last, freq="M"))


def _bound(ts) -> str:
    ts = pd.Timestamp(ts)
    return str(ts.date()) if ts == ts.normalize() else ts.strftime("%Y-%m-%d %H:%M:%S")


def load_minute(symbols, start, end, loader=None) -> pd.DataFrame:
    """The minute bars of ``symbols`` over ``[start, end]``, only the columns the cut reads.

    ``start``/``end`` follow ``load_dataset``: a bare date covers its whole
    day, a bound with a time is taken as written. With the default loader the
    read skips the dataset reader's memo: each window is read once, and the
    memo would keep up to ``PWB_READ_MEMO_MB`` (2 GB) of minute bars alive,
    plus a copy of each read it hands back.
    """
    kwargs = dict(symbols=list(symbols), start=_bound(start), end=_bound(end), columns=list(MINUTE_COLUMNS))
    if loader is not None:
        return loader(MINUTE_DATASET, **kwargs)
    from .. import datasets as pwb_ds

    token = pwb_ds._UNMEMOISED_DATASET.set(MINUTE_DATASET)
    try:
        return pwb_ds.load_dataset(MINUTE_DATASET, **kwargs)
    finally:
        pwb_ds._UNMEMOISED_DATASET.reset(token)


def _sessions(start, end) -> list:
    """``[(09:30, 15:59:59), ...]`` of each weekday in ``[start, end]``: all the cut reads of a day."""
    last_minute = pd.Timedelta(minutes=_minutes(SESSION_CLOSE)) - pd.Timedelta(seconds=1)
    first_minute = pd.Timedelta(minutes=_minutes(SESSION_OPEN))
    days = pd.bdate_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    return [(day + first_minute, day + last_minute) for day in days]


def _read_sources(sources, symbols, a, b) -> pd.DataFrame | None:
    from .. import datasets as pwb_ds

    window = pwb_ds._Window(a, b)
    frames = [pwb_ds._read_one_parquet(src, symbols=list(symbols), columns=list(MINUTE_COLUMNS), window=window)
              for src in sources]
    frames = [f for f in frames if len(f)]
    if not frames:
        return None
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)


def load_snapshots(symbols, start, end, at, max_staleness=MAX_STALENESS, loader=None) -> pd.DataFrame:
    """``snapshot_bars`` over ``[start, end]``, read and reduced one session at a time.

    Only the regular session of one weekday is ever in memory (09:30 to
    15:59, all the cut reads; the shards also hold 04:00 to 20:00), and on
    Arrow's system allocator. The monthly shards are sorted by day, then name:
    a day's read touches only that day's row groups, so each month is still
    read once. With the default loader the month's shard is fetched once
    (``pwb.datasets.shard_sources``: one listing of the API a month, as before)
    and read a day at a time from the local copy; a key that opens filtered
    rows only goes through ``load_dataset`` a day at a time. A window holds
    every name of the panel for its day, which the early-close rule needs.
    """
    from .. import datasets as pwb_ds
    from ..datasets import _system_arrow_pool

    symbols = list(symbols)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    parts = []
    # Arrow's default pool (mimalloc) keeps what each read frees in its own
    # segments: on the S&P 500 universe the process grew by some 100 MB a
    # month of bars, 0.4 GB more than on the system allocator after four.
    with _system_arrow_pool():
        for month in _months(lo, hi):
            m_lo = max(lo, month.start_time.normalize())
            m_hi = min(hi, month.end_time.normalize())
            sessions = _sessions(m_lo, m_hi)
            if not sessions:
                continue
            sources = None
            if loader is None:
                sources = pwb_ds.shard_sources(MINUTE_DATASET, str(m_lo.date()), str(m_hi.date()))
            for a, b in sessions:
                if sources is not None:
                    minute = _read_sources(sources, symbols, a, b)
                else:
                    minute = load_minute(symbols, a, b, loader=loader)
                if minute is not None and not minute.empty:
                    part = snapshot_bars(minute, at, max_staleness)
                    if len(part):
                        parts.append(part)
                del minute
                _release_free_memory()
    if not parts:
        return snapshot_bars(None, at, max_staleness)
    out = pd.concat(parts)
    del parts
    # the sessions come in date order, each sorted: already sorted, no second copy
    return out if out.index.is_monotonic_increasing else out.sort_index()


def _release_free_memory() -> None:
    """Give the pages freed by a window's read back to the system (``backtest_engine``'s helper)."""
    from .backtest_engine import _release_free_memory as release

    release()


def apply(pivot_df: pd.DataFrame, routes: dict, at: str, max_staleness: int = MAX_STALENESS,
          loader=None) -> tuple[pd.DataFrame, dict, dict]:
    """Load the minute bars and cut the panel: what ``run_strategy`` calls."""
    symbols = list(pivot_df.columns.get_level_values(0).unique())
    check_routes(symbols, routes)
    start = max(pivot_df.index.min(), pd.Timestamp("2010-01-01"))
    # the daily load just freed far more than the panel it kept: give it back
    # before the minute bars are read
    _release_free_memory()
    snaps = load_snapshots(symbols, start, pivot_df.index.max(), at, max_staleness, loader=loader)
    panel, info, uncut = cut_panel(pivot_df, snaps)
    del snaps
    _release_free_memory()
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
