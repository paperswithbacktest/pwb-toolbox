"""Daily data a strategy loads itself, lagged one session under ``decision_time``.

``run_strategy(..., decision_time="15:50")`` cuts the engine's feeds at 15:50
(:mod:`pwb.backtesting.decision_time`). A strategy that loads a daily series
itself -- the VIX or the S&P 500 close through ``load_dataset`` or
``get_pricing`` -- would still read the close of the day, ten minutes or more
after its decision: the backtest looks ahead.

While the lag is on (:func:`lagged_daily_data`, which ``run_strategy`` turns
on around the engine loop of a ``decision_time`` run), what ``load_dataset``
and ``get_pricing`` hand to the strategy's code is the frame **one session
earlier**:

* a daily series (one row per name and date, rows at most ``DAILY_GAP_DAYS``
  apart for most names): the row dated *t* carries the values of the name's
  row before it, *t - 1*; the first row of each name is dropped, it has
  nothing before it. ``get_pricing``'s panel is lagged the same way, column
  by column, a hole staying a hole;
* any other frame keyed by ``date`` (quarterly figures, events, several rows
  a day): each date moves to the next business day, the first day the row
  could have been read at a decision taken before the close;
* a frame stamped by ``datetime`` instead of ``date`` is the same when every
  stamp is a midnight (a daily series that happens to be named ``datetime``:
  ``All-Daily-RiskIndicators``, the short-volume files, the weekly files);
* frames stamped by ``datetime`` with a time of day (intraday bars, news) or
  without a date are returned as they are and counted, for the ``execution``
  check to report.

Only the strategy's reads are lagged. A read is the strategy's when, walking
out from the call, the first frame outside ``pwb`` is not the engine
(Tradewind, backtrader) and no ``pwb`` frame on the way is ``run_strategy``
itself: the harness's own panel, the minute bars of the cut, the cost
tables read during the run stay as they are. A pwb helper the strategy calls
(``get_most_liquid_symbols``...) is the strategy's read.

Every read by the strategy's code is journaled (:func:`journal_since`), lagged
or not, so that a run can tell which daily data reached the strategy before
the lag was on -- a module-level ``load_dataset``, a series computed before
``run_strategy`` and passed in ``strategy_kwargs`` -- and the ``execution``
check fails such a run instead of passing it.
"""

from __future__ import annotations

import functools
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import pandas as pd

#: Median spacing, in calendar days, under which a dated frame is a daily series.
DAILY_GAP_DAYS = 5
#: Journal entries kept (the oldest are dropped first).
JOURNAL_LIMIT = 10_000

_PWB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENGINE_MODULES = ("tradewind", "backtrader")
_HARNESS_ENTRIES = frozenset({"run_strategy", "run_futures_strategy"})

#: The decision time the strategy's reads are lagged for, or ``None``.
_LAG: ContextVar = ContextVar("pwb_session_lag", default=None)
#: Set inside a public loader called by the strategy: the loads it makes
#: itself (``get_pricing`` -> ``load_dataset``) are its own, lagged once.
_INSIDE: ContextVar = ContextVar("pwb_session_lag_inside", default=False)

_JOURNAL: list = []
_JOURNAL_DROPPED = [0]


@contextmanager
def lagged_daily_data(decision_time="on"):
    """Lag by one session the daily data the strategy's code loads inside the block.

    ``run_strategy`` turns it on around its engine loop when ``decision_time``
    is set. A runner that executes a whole strategy script (``runpy``) can
    turn it on around the script, so that a series loaded at import time or
    before ``run_strategy`` is lagged too. ``None`` leaves the lag as it is.
    """
    if decision_time is None:
        yield
        return
    token = _LAG.set(str(decision_time))
    try:
        yield
    finally:
        _LAG.reset(token)


def lag_active():
    """The decision time the lag is on for, or ``None``."""
    return _LAG.get()


def _module_dir(name):
    module = sys.modules.get(name)
    path = getattr(module, "__file__", None)
    return os.path.dirname(os.path.abspath(path)) if path else None


def _inside(path, directory) -> bool:
    return bool(directory) and path.startswith(directory + os.sep)


def strategy_read(frame) -> bool:
    """Whether the load called from ``frame`` is the strategy's (see the module docstring)."""
    engines = [d for d in (_module_dir(m) for m in _ENGINE_MODULES) if d]
    while frame is not None:
        try:
            path = os.path.abspath(frame.f_code.co_filename)
        except (TypeError, ValueError):
            path = ""
        if _inside(path, _PWB_DIR):
            if frame.f_code.co_name in _HARNESS_ENTRIES:
                return False
            frame = frame.f_back
            continue
        return not any(_inside(path, d) for d in engines)
    return False


def _caller_file(frame) -> str:
    """The file of the first frame outside ``pwb``, walking out from ``frame``."""
    while frame is not None:
        try:
            path = os.path.abspath(frame.f_code.co_filename)
        except (TypeError, ValueError):
            path = ""
        if not _inside(path, _PWB_DIR):
            return frame.f_code.co_filename
        frame = frame.f_back
    return ""


def _record(entry: dict) -> None:
    _JOURNAL.append(entry)
    if len(_JOURNAL) > JOURNAL_LIMIT:
        drop = len(_JOURNAL) - JOURNAL_LIMIT
        del _JOURNAL[:drop]
        _JOURNAL_DROPPED[0] += drop


def clear_journal() -> None:
    """Forget every read journaled so far (a notebook that read data of its own before a run)."""
    _JOURNAL.clear()
    _JOURNAL_DROPPED[0] = 0
    _RUN_MARK[0] = 0


def journal_mark() -> int:
    """A position in the journal, for :func:`journal_since`."""
    return _JOURNAL_DROPPED[0] + len(_JOURNAL)


def journal_since(mark: int) -> list:
    """The strategy's reads journaled since ``mark``."""
    start = max(mark - _JOURNAL_DROPPED[0], 0)
    return [dict(e) for e in _JOURNAL[start:]]


#: Engine loops running (``engine_loop``): a read made inside one is that run's own.
_IN_RUN = [0]


@contextmanager
def engine_loop():
    """Mark the reads made inside the block as a run's own (``run_strategy`` wraps ``cerebro.run``)."""
    _IN_RUN[0] += 1
    try:
        yield
    finally:
        _IN_RUN[0] -= 1


_RUN_MARK = [0]


def run_mark() -> int:
    """Where the reads made since the last ``run_strategy`` call start."""
    return _RUN_MARK[0]


def set_run_mark(mark: int) -> None:
    _RUN_MARK[0] = mark


def reads_before_the_loop(files=()) -> list:
    """The strategy's reads made outside any engine loop that reach the run being started.

    Those since the last ``run_strategy`` call, and the older ones made by a
    file of the run (``files``: the script that calls ``run_strategy``, the
    files of the strategy's classes): a series a script loads at import and
    keeps -- a module constant, a ``strategy_kwargs`` value -- reaches every
    run of the script, not only the first. The reads a previous run made
    inside its own loop belong to that run.
    """
    everything = journal_since(0)
    recent = len(everything) - max(journal_mark() - max(run_mark(), _JOURNAL_DROPPED[0]), 0)
    files = set(files)
    return [e for i, e in enumerate(everything)
            if not e.get("in_run") and (i >= recent or e.get("file") in files)]


def summarize(entries) -> dict:
    """What the ``execution`` check and ``run_report["decision_time"]`` say about the strategy's reads."""
    lagged = [e for e in entries if e.get("lag")]
    unlagged = [e for e in entries if e.get("kind") == "daily" and not e.get("lag")]
    intraday = [e for e in entries if e.get("kind") == "intraday"]

    def names(rows):
        return sorted({str(e.get("dataset")) for e in rows})

    return {
        "lagged": len(lagged),
        "lagged_datasets": names(lagged),
        "not_lagged": len(unlagged),
        "not_lagged_datasets": names(unlagged),
        "intraday": len(intraday),
        "intraday_datasets": names(intraday),
    }


def _dataset_name(function, args, kwargs) -> str:
    if function == "load_dataset":
        path = args[0] if args else kwargs.get("path")
        return str(path or "").strip().rsplit("/", 1)[-1]
    symbols = args[0] if args else kwargs.get("symbol_list")
    if isinstance(symbols, str):
        symbols = [symbols]
    listed = ", ".join(map(str, list(symbols or [])[:3]))
    more = "..." if symbols and len(symbols) > 3 else ""
    return f"get_pricing({listed}{more})"


def _midnights(stamps) -> bool:
    """Whether every stamp is a midnight: a ``datetime`` column that holds dates."""
    try:
        # the head first: a frame of bars or news has a time of day in its first
        # rows, and a month of minute bars is not normalised for nothing
        head = pd.to_datetime(stamps.head(2000), errors="coerce").dropna()
        if head.empty or not (head == head.dt.normalize()).all():
            return False
        parsed = pd.to_datetime(stamps, errors="coerce").dropna()
        return bool((parsed == parsed.dt.normalize()).all())
    except Exception:  # noqa: BLE001 - an unreadable column is not a date
        return False


def _date_column(frame: pd.DataFrame):
    """The column that dates a frame's rows: ``date``, or a ``datetime`` of midnights; else ``None``."""
    if "date" in frame.columns:
        return "date"
    if "datetime" in frame.columns and _midnights(frame["datetime"]):
        return "datetime"
    return None


def _kind(value) -> str:
    """``daily`` (keyed by date), ``intraday`` (stamped by datetime) or ``undated``."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        if isinstance(value.index, pd.DatetimeIndex):
            return "daily"
        if isinstance(value, pd.DataFrame):
            if _date_column(value) is not None:
                return "daily"
            if "datetime" in value.columns:
                return "intraday"
    return "undated"


def lag_panel(panel):
    """A date-indexed panel (or series) one session earlier, column by column.

    The value at a date is the column's last value strictly before it; a date
    the column had no value at stays empty.
    """
    present = panel.notna()
    return panel.ffill().shift(1).where(present)


def _daily_order(dates: np.ndarray, groups) -> np.ndarray | None:
    """Row positions sorted by (name, date) when the frame is a daily series, else ``None``.

    Daily: one row per name and date, and the median spacing between a name's
    consecutive dates at most ``DAILY_GAP_DAYS`` calendar days.
    """
    position = np.arange(len(dates))
    group_codes = pd.factorize(groups)[0] if groups is not None else np.zeros(len(dates), dtype=np.int64)
    day = dates.astype("datetime64[ns]").astype(np.int64)
    order = np.lexsort((position, day, group_codes))
    g, d = group_codes[order], day[order]
    same_group = g[1:] == g[:-1]
    if (same_group & (d[1:] == d[:-1])).any():
        return None
    gaps = (d[1:] - d[:-1])[same_group]
    if len(gaps) and np.median(gaps) / 86_400e9 > DAILY_GAP_DAYS:
        return None
    return order


def lag_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """``(frame one session earlier, how)``; ``how`` is ``row``, ``business_day`` or ``none``."""
    if isinstance(frame.index, pd.DatetimeIndex):
        return lag_panel(frame.sort_index()), "row"
    column = _date_column(frame)
    if column is None or frame.empty:
        return frame, "none"
    dates = pd.to_datetime(frame[column], errors="coerce")
    if dates.isna().any():
        return frame, "none"
    groups = frame["symbol"].astype(str).to_numpy() if "symbol" in frame.columns else None
    order = _daily_order(dates.to_numpy(), groups)
    if order is not None:
        # In (name, date) order, a row has a row before it when the one sorted
        # just ahead of it is the same name's; it takes that row's values.
        codes = pd.factorize(groups)[0] if groups is not None else np.zeros(len(frame), dtype=np.int64)
        sorted_codes = codes[order]
        has_prev = np.r_[False, sorted_codes[1:] == sorted_codes[:-1]]
        at = np.flatnonzero(has_prev)
        rows, prev = order[at], order[at - 1]
        back = np.argsort(rows, kind="stable")  # the caller's row order
        rows, prev = rows[back], prev[back]
        keys = [c for c in ("symbol", column) if c in frame.columns]
        out = frame[keys].take(rows)
        for column in frame.columns:
            if column not in keys:
                out[column] = frame[column].take(prev).array
        if list(out.columns) != list(frame.columns):
            out = out[list(frame.columns)]
        return out, "row"
    moved = dates + pd.offsets.BDay(1)
    out = frame.copy()
    if pd.api.types.is_datetime64_any_dtype(frame[column].dtype):
        out[column] = moved.array
    else:
        out[column] = moved.dt.date.to_numpy()
    return out, "business_day"


def lag_value(value):
    """``(value one session earlier, how)`` for what a loader returned."""
    if isinstance(value, pd.Series) and isinstance(value.index, pd.DatetimeIndex):
        return lag_panel(value.sort_index()), "row"
    if isinstance(value, pd.DataFrame):
        return lag_frame(value)
    return value, "none"


def lag_strategy_reads(function_name: str):
    """Decorate a public loader: lag and journal what it hands to the strategy's code."""

    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if _INSIDE.get():
                return function(*args, **kwargs)
            caller = sys._getframe(1)
            if not strategy_read(caller):
                return function(*args, **kwargs)
            token = _INSIDE.set(True)
            try:
                value = function(*args, **kwargs)
            finally:
                _INSIDE.reset(token)
            lag = _LAG.get()
            kind = _kind(value)
            how = None
            if lag is not None and kind == "daily":
                value, how = lag_value(value)
                if how == "none":
                    how = None
            try:
                _record({
                    "function": function_name,
                    "dataset": _dataset_name(function_name, args, kwargs),
                    "kind": kind,
                    "lag": how,
                    "decision_time": lag,
                    "in_run": _IN_RUN[0] > 0,
                    "file": _caller_file(caller),
                })
            except Exception:  # noqa: BLE001 - the journal never stops a read
                pass
            return value

        wrapper.__wrapped_loader__ = function
        return wrapper

    return decorate
