from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from io import BytesIO
import os
import re
import tempfile
import threading
import time
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlparse
import warnings

from huggingface_hub import HfApi, get_token, hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from . import generations as _generations
from . import layout as _layout
from . import prepared_cache as _prepared
from . import revisions as _revisions
from .layout import MixedTablesWarning, SeveralTablesError  # noqa: F401  (re-exported)
from .revisions import DatasetRevisionError  # noqa: F401  (re-exported)
from . import session_lag as _session_lag
from .nominal import (  # noqa: F401  (re-exported)
    DISTRIBUTION_ROWS,
    NOMINAL_COLUMNS,
    SPLIT_AFTER_LAST_BAR_DAYS,
    SPLITS_DATASET,
    load_last_bars,
    load_splits,
    nominal_factor,
    nominal_price,
)
from .index_currencies import (  # noqa: F401  (re-exported)
    INDEX_CURRENCY,
    IndexCurrencyWarning,
    convert_indices_to_usd,
    needed_currencies,
)


def _get_hf_token() -> str:
    token = os.getenv("HF_ACCESS_TOKEN")
    if not token:
        raise ValueError("HF_ACCESS_TOKEN not set")
    return token


def _get_pwb_api_key() -> str | None:
    return os.getenv("PWB_API_KEY")


def _symbols_overlap(cell, symbol_set) -> bool:
    """True if a news-style ``symbols`` list cell shares any ticker with ``symbol_set``."""
    if cell is None:
        return False
    return any(symbol in symbol_set for symbol in cell)


def _read_one_parquet(source, symbols=None, columns=None, window=None, keep_missing_symbols=False) -> pd.DataFrame:
    """Read a single parquet source, pushing the symbol filter down when possible.

    ``source`` is a local path (``str``) or a file-like object. When ``symbols``
    is provided, the scalar ``symbol`` column is filtered via parquet predicate
    pushdown (which prunes row groups, so a whole shard is never materialised),
    and the news-style list column ``symbols`` is filtered row-wise right after
    the read. Either way memory stays bounded to a single shard's matching rows
    instead of the full dataset, which is what makes large sharded datasets
    (e.g. the 75 GB 1-minute prices) loadable when a symbol subset is requested.

    ``columns`` (a list) projects the read onto those columns plus the keys
    (``symbol``, ``symbols``, ``date``, ``datetime``) the shard has, and
    ``window`` (a ``_Window``) filters the ``datetime`` column, or the ``date``
    column when there is none, in the same pushed-down read. Arrow filters the
    rows before pandas sees them, so only matching rows of the selected
    columns are ever converted.

    ``keep_missing_symbols`` keeps the rows whose ``symbol`` is null.
    """
    filters = []
    read_columns = None
    if symbols or columns is not None or window is not None:
        schema = pq.read_schema(source)
        if hasattr(source, "seek"):
            source.seek(0)
        if symbols and "symbol" in schema.names:
            filters.append(("symbol", "in", list(symbols)))
        if window is not None:
            filters.extend(window.filters(schema))
        if columns is not None:
            read_columns = _projection(schema, columns)

    df = pd.read_parquet(source, filters=filters or None, columns=read_columns)

    if symbols and "symbol" not in df.columns and "symbols" in df.columns:
        symbol_set = set(symbols)
        df = df[df["symbols"].apply(lambda cell: _symbols_overlap(cell, symbol_set))]

    return _normalise_symbol(df, keep_missing_symbols)


#: Columns every bounded read keeps, whatever ``columns=`` asks for: without
#: them the rows cannot be told apart or placed in time.
_KEY_COLUMNS = ("symbol", "symbols", "date", "datetime")


def _projection(schema, columns) -> list[str]:
    """The keys the shard has, then ``columns``, in order and without repeats."""
    unknown = [c for c in columns if c not in schema.names]
    if unknown:
        raise ValueError(f"unknown columns {unknown}; the dataset has {list(schema.names)}")
    keys = [c for c in _KEY_COLUMNS if c in schema.names]
    return list(dict.fromkeys(keys + list(columns)))


class _Window:
    """An inclusive window on a dataset's time column, from ``start``/``end``.

    A bound given as a bare date covers the whole day: ``end="2024-03-31"``
    keeps every bar of 31 March. A bound with a time of day is taken as is and
    compared with the stored timestamps, which are naive (no time zone) in
    every PWB table.
    """

    def __init__(self, start=None, end=None, rows=True):
        # ``rows=False``: the window only picks the shards to read, and every
        # row of those shards is kept. What ``get_pricing`` uses, since it
        # slices the dates itself afterwards (see ``_pricing_shard_window``).
        self.rows = rows
        self.lo = self._timestamp(start, "start")
        hi = self._timestamp(end, "end")
        # A bare-date end becomes an exclusive bound at the next midnight.
        self.hi_exclusive = hi is not None and hi == hi.normalize()
        self.hi = hi + pd.Timedelta(days=1) if self.hi_exclusive else hi
        if self.lo is not None and self.hi is not None:
            if self.lo >= self.hi if self.hi_exclusive else self.lo > self.hi:
                raise ValueError(f"start {start} is after end {end}")

    @staticmethod
    def _timestamp(value, name):
        if value is None:
            return None
        try:
            ts = pd.Timestamp(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}={value!r} is not a date") from exc
        if ts.tzinfo is not None:
            raise ValueError(
                f"{name}={value!r} carries a time zone; PWB timestamps are stored naive, "
                "pass the bound as it is written in the table"
            )
        return ts

    def key(self):
        """Hashable identity of the row filter, for the read memo."""
        return (self.lo, self.hi, self.hi_exclusive)

    def __repr__(self):
        lo = "..." if self.lo is None else str(self.lo)
        hi = "..." if self.hi is None else str(self.hi)
        return f"[{lo}, {hi}{')' if self.hi_exclusive else ']'}"

    def describe(self) -> str:
        lo = "start" if self.lo is None else self.lo.strftime("%Y-%m-%d")
        if self.hi is None:
            hi = "end"
        else:
            last = self.hi - pd.Timedelta(days=1) if self.hi_exclusive else self.hi
            hi = last.strftime("%Y-%m-%d")
        return f"{lo}..{hi}"

    # -- shard selection ---------------------------------------------------
    def overlaps(self, period_start: pd.Timestamp, period_end: pd.Timestamp) -> bool:
        """True if a shard holding ``[period_start, period_end)`` can hold a
        row of the window.

        One day of slack on each side: a shard is named after the period of
        its source, and its timestamps can be shifted by a time-zone
        conversion (``Cryptocurrencies-1Min-Price``'s June shard opens on
        ``2023-05-31 20:00:00``). Rows outside the window are filtered on read.
        """
        slack = pd.Timedelta(days=1)
        if self.lo is not None and period_end + slack <= self.lo:
            return False
        if self.hi is not None and period_start - slack > self.hi:
            return False
        return True

    # -- row filter --------------------------------------------------------
    def filters(self, schema) -> list[tuple]:
        """Parquet filters for this window on ``schema``'s time column."""
        if "datetime" in schema.names:
            field = schema.field("datetime")
        elif "date" in schema.names:
            field = schema.field("date")
        else:
            raise ValueError(
                f"start/end need a 'datetime' or 'date' column; the dataset has {list(schema.names)}"
            )
        lo, hi, hi_exclusive = self.lo, self.hi, self.hi_exclusive
        kind = field.type
        daily = field.name == "date" or pa.types.is_date(kind)
        if daily:
            # Day granularity: a bound with a time of day keeps its whole day.
            lo = None if lo is None else lo.normalize()
            if hi is not None and not hi_exclusive:
                hi, hi_exclusive = hi.normalize() + pd.Timedelta(days=1), True

        if pa.types.is_string(kind) or pa.types.is_large_string(kind):
            # ISO strings sort as the instants they spell. A midnight bound is
            # written as a bare date, so it compares right whether the table
            # separates date and time with a space or with "T".
            def fmt(ts):
                return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.strftime("%Y-%m-%d %H:%M:%S")
        elif pa.types.is_date(kind):
            def fmt(ts):
                return ts.date()
        elif pa.types.is_timestamp(kind):
            def fmt(ts):
                return ts.tz_localize(kind.tz) if kind.tz else ts
        else:
            raise ValueError(f"start/end cannot filter column {field.name!r} of type {kind}")

        out = []
        if lo is not None:
            out.append((field.name, ">=", fmt(lo)))
        if hi is not None:
            out.append((field.name, "<" if hi_exclusive else "<=", fmt(hi)))
        return out


class MissingSymbolWarning(UserWarning):
    """Rows without a ``symbol`` were left out of a table."""


#: ``[rows]`` left out for want of a symbol by the ``load_dataset`` call in
#: progress, which sets it; ``None`` outside of one.
_MISSING_SYMBOLS: ContextVar = ContextVar("pwb_missing_symbols", default=None)


def _count_missing(rows: int) -> None:
    counter = _MISSING_SYMBOLS.get()
    if counter is not None:
        counter[0] += rows


def _normalise_symbol(df: pd.DataFrame, keep_missing: bool = False) -> pd.DataFrame:
    """``symbol`` as plain ``object`` strings, and no row without one.

    The contract of every PWB feed has been an ``object`` symbol column, and
    strategies lean on it: 106 published ones merge the stock feed on
    ``symbol`` against a fundamentals frame, others loop over
    ``df["symbol"].unique()``. A shard written with pandas metadata hands back
    ``string[python]`` instead, and that is enough to kill both patterns --
    ``pd.merge_asof`` refuses "incompatible merge keys string[python] and
    object", and ``"-" in s`` raises on a ``pd.NA`` symbol. Measured on the
    2026-10-19 campaign: two published strategies died exactly that way after
    ``Stocks-Daily-Price`` was rebuilt as monthly shards on 2026-10-11.

    The feed is fixed upstream, but a reader must not depend on how a shard
    was written. A row without a symbol is dropped, and counted for the warning
    of ``load_dataset``; with ``keep_missing`` it stays, with ``None``.
    """
    if "symbol" not in df.columns:
        return df
    symbol = df["symbol"]
    if symbol.dtype != object or symbol.isna().any():
        keep = symbol.notna()
        if keep_missing:
            df = df.copy()
            df["symbol"] = symbol.astype(object).where(keep, None)
            return df
        if not keep.all():
            _count_missing(int((~keep).sum()))
            df = df[keep]
        df = df.copy()
        df["symbol"] = df["symbol"].astype(object)
    return df


# A dataset read through the subscriber API is one GET per shard, 778 of them for
# ``Stocks-Daily-Price``, and the Hub path caches nothing across them. Measured
# 2026-10-18: a single ``SSL: UNEXPECTED_EOF_WHILE_READING`` on shard 645 lost the
# thirteen minutes before it. One dropped connection in several hundred is the
# normal case for a transfer that long, so a shard is retried before the read
# fails, with a pause that doubles each time.
_HTTP_ATTEMPTS = 4
_HTTP_BACKOFF_SECONDS = 2.0
_HTTP_TIMEOUT_SECONDS = 120


def _http_get(url: str) -> bytes:
    """The body at ``url``, retrying transient transport and server errors.

    Retried: any ``requests`` transport failure (reset, SSL EOF, timeout,
    truncated body) and a 5xx or 429 answer. Not retried: a 4xx other than
    429, which says the request itself is wrong -- a bad key or a missing
    shard -- and will not improve with waiting.
    """
    last_exc = None
    for attempt in range(_HTTP_ATTEMPTS):
        try:
            resp = requests.get(url, timeout=_HTTP_TIMEOUT_SECONDS)
            resp.raise_for_status()
            return resp.content
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status is not None and status != 429 and status < 500:
                # The message of ``requests`` holds the URL, key included.
                raise requests.exceptions.HTTPError(_redact_key(exc), response=exc.response) from None
            last_exc = exc
        except requests.exceptions.RequestException as exc:
            last_exc = exc
        if attempt < _HTTP_ATTEMPTS - 1:
            time.sleep(_HTTP_BACKOFF_SECONDS * 2**attempt)
    raise type(last_exc)(_redact_key(last_exc), response=getattr(last_exc, "response", None)) from None


# --------------------------------------------------------------------------- #
# In-process memo of the shard reads                                          #
# --------------------------------------------------------------------------- #
# A backtest reads the same shards several times in one process. Measured on
# 0.1.49 (12 Nov 2026) for a ``sp500`` point-in-time strategy: the 779 monthly
# shards of ``Stocks-Daily-Price`` were read by ``get_pricing`` (14 s), again by
# the Roll fallback of the cost schedules (4 s), and again by the strategy's own
# ``load_dataset("Stocks-Daily-Price", symbols=["sp500"])`` (18-23 s).
#
# The memo keeps each shard as it came out of ``_read_one_parquet``, keyed by
# the file on disk (path, size, modification time, inode -- a new Hub revision
# is a new snapshot path, a new API download a new blob) and by the filters of
# the read (symbols as a set, columns, row window). The same key is the same
# bytes read with the same filters, so the same frame. A caller never receives
# the stored object: several shards are concatenated into a new frame, a single
# one is copied.
#
# It is bounded (``PWB_READ_MEMO_MB``, default 2048; 0 turns it off). A shard is
# admitted only if it fits once the entries of earlier reads are evicted, least
# recently used first, so a read larger than the budget keeps what it could
# store instead of evicting its own first shards to admit its last ones.
_READ_MEMO_DEFAULT_MB = 2048


def _read_memo_budget() -> int:
    try:
        mb = float(os.getenv("PWB_READ_MEMO_MB", _READ_MEMO_DEFAULT_MB))
    except ValueError:
        mb = _READ_MEMO_DEFAULT_MB
    return int(max(mb, 0) * 1024 * 1024)


def _frame_bytes(df: pd.DataFrame) -> int:
    """Rough size of a frame: its arrays, plus a pointer and a share of a
    string object per object cell (pyarrow deduplicates the strings it
    converts, so ``deep=True`` would mostly count the same objects again)."""
    shallow = int(df.memory_usage(index=True, deep=False).sum())
    objects = sum(len(df) for dtype in df.dtypes if dtype == object)
    return shallow + 24 * objects


class _ReadMemo:
    def __init__(self):
        self._entries = OrderedDict()  # key -> [frame, nbytes, generation]
        self._by_file = defaultdict(set)  # (file, columns, window) -> {key}
        self.missing = {}  # key -> rows the read left out for want of a symbol
        self._lock = threading.Lock()
        self.nbytes = 0
        self.generation = 0
        self.hits = 0
        self.misses = 0

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._by_file.clear()
            self.missing.clear()
            self.nbytes = 0
            self.hits = self.misses = 0

    def next_generation(self) -> int:
        with self._lock:
            self.generation += 1
            return self.generation

    def get(self, key, generation):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            entry[2] = generation
            self._entries.move_to_end(key)
            self.hits += 1
            return entry[0]

    def get_superset(self, key, generation):
        """A stored read of the same file whose symbols include ``key``'s.

        Returns ``(frame, wanted symbols)`` or ``None``. Only for a read with
        a symbol set and a scalar ``symbol`` column; see ``superset_reads``.
        """
        ident, wanted, columns, window = key
        if not wanted:
            return None
        with self._lock:
            for other in self._by_file.get((ident, columns, window), ()):
                have = other[1]
                if have is not None and not wanted <= have:
                    continue
                entry = self._entries[other]
                if "symbol" not in entry[0].columns:
                    continue
                entry[2] = generation
                self._entries.move_to_end(other)
                self.hits += 1
                return entry[0], wanted
        return None

    def put(self, key, frame, generation, budget, missing=0):
        size = _frame_bytes(frame)
        with self._lock:
            if key in self._entries or size > budget:
                return
            for old in list(self._entries):
                if self.nbytes + size <= budget:
                    break
                if self._entries[old][2] >= generation:
                    continue  # read by the current call: never evicted for it
                self._drop(old)
            if self.nbytes + size > budget:
                return
            self._entries[key] = [frame, size, generation]
            self._by_file[(key[0], key[2], key[3])].add(key)
            self.nbytes += size
            if missing:
                self.missing[key] = missing

    def _drop(self, key):
        frame, size, _ = self._entries.pop(key)
        self.missing.pop(key, None)
        group = self._by_file.get((key[0], key[2], key[3]))
        if group is not None:
            group.discard(key)
            if not group:
                del self._by_file[(key[0], key[2], key[3])]
        self.nbytes -= size


_READ_MEMO = _ReadMemo()

#: Set by ``superset_reads()``: a shard may then be served from a stored read
#: of the same file under a larger symbol set, filtered to the symbols asked.
_SUPERSET_READS: ContextVar = ContextVar("pwb_superset_reads", default=False)


@contextmanager
def superset_reads():
    """Let the shard reads inside the block reuse a stored read of a larger
    symbol set.

    The rows are exactly those a direct read returns, in the same order. What
    can differ is the dtype of an integer column: pyarrow hands back ``int64``
    when the rows it converts hold no null and ``float64`` when one does, and a
    larger symbol set can hold a null the smaller one does not. So this is for
    callers that read float columns only -- the cost model's Roll fallback,
    which reads closes -- and never the default.
    """
    token = _SUPERSET_READS.set(True)
    try:
        yield
    finally:
        _SUPERSET_READS.reset(token)


def _file_ident(path: str):
    st = os.stat(path)
    return (path, st.st_size, st.st_mtime_ns, st.st_ino)


def _read_piece(path, symbols, columns, window, generation, budget) -> tuple[pd.DataFrame, bool]:
    """One shard through the memo: ``(frame, stored)``. A stored frame must
    not be handed to a caller as is."""
    if not budget or not isinstance(path, str):
        return _read_one_parquet(path, symbols, columns, window), False
    try:
        ident = _file_ident(path)
    except OSError:
        return _read_one_parquet(path, symbols, columns, window), False
    key = (
        ident,
        frozenset(symbols) if symbols else None,
        tuple(columns) if columns is not None else None,
        window.key() if window is not None else None,
    )
    hit = _READ_MEMO.get(key, generation)
    if hit is not None:
        _count_missing(_READ_MEMO.missing.get(key, 0))
        return hit, True
    if _SUPERSET_READS.get():
        found = _READ_MEMO.get_superset(key, generation)
        if found is not None:
            frame, wanted = found
            sub = frame[frame["symbol"].isin(wanted)].reset_index(drop=True)
            return sub, False
    _READ_MEMO.misses += 1
    counter = [0]
    token = _MISSING_SYMBOLS.set(counter)
    try:
        frame = _read_one_parquet(path, symbols, columns, window)
    finally:
        _MISSING_SYMBOLS.reset(token)
    _count_missing(counter[0])
    _READ_MEMO.put(key, frame, generation, budget, counter[0])
    return frame, True


#: The dataset whose shards a ``get_pricing(..., period_years=N)`` read is
#: loading one period at a time: those reads skip the memo (see
#: ``_pricing_by_period``), every other read -- the split table behind
#: ``nominal``, the proxies behind ``extend`` -- goes through it as usual.
_UNMEMOISED_DATASET: ContextVar = ContextVar("pwb_unmemoised_dataset", default=None)


def _read_parquet_files(paths: list[str], desc: str, symbols=None, columns=None, window=None,
                        memo=True, keep_missing_symbols=False) -> pd.DataFrame:
    if not paths:
        raise ValueError("No parquet files provided.")

    # A read that keeps the rows without a symbol is not what the memo holds.
    budget = _read_memo_budget() if memo and not keep_missing_symbols else 0
    keep = {"keep_missing_symbols": True} if keep_missing_symbols else {}
    generation = _READ_MEMO.next_generation()
    iterator = tqdm(paths, desc=desc, unit="file") if len(paths) > 1 else paths
    frames = []
    stored = False
    for path in iterator:
        if isinstance(path, str) and path.startswith(("http://", "https://")):
            frames.append(_read_one_parquet(BytesIO(_http_get(path)), symbols, columns, window, **keep))
        elif keep:
            frames.append(_read_one_parquet(path, symbols, columns, window, **keep))
        else:
            frame, stored = _read_piece(path, symbols, columns, window, generation, budget)
            frames.append(frame)
    if len(frames) > 1:
        return pd.concat(frames, ignore_index=True)
    return frames[0].copy() if stored else frames[0]


class _Shards(list):
    """The local copies of a table's shards; ``whole``: the window dropped none."""

    whole = False


def _without_any_symbol(source) -> bool:
    """True when no row of a shard has a ``symbol``."""
    if hasattr(source, "seek"):
        source.seek(0)
    if "symbol" not in pq.read_schema(source).names:
        return False
    if hasattr(source, "seek"):
        source.seek(0)
    column = pq.read_table(source, columns=["symbol"])["symbol"]
    return column.null_count == len(column)


def _read_shards(dataset_name: str, sources: list, symbols=None, columns=None, window=None,
                 keep_missing_symbols=False) -> pd.DataFrame:
    """One table from its shards.

    A row without a symbol is left out, unless ``keep_missing_symbols``. In a
    table where no row has one (a registry whose ``symbol`` is reserved for a
    later matching) that would leave nothing: its rows are all kept.
    """
    kwargs = dict(desc=f"Load {dataset_name}", symbols=symbols, columns=columns, window=window,
                  memo=_UNMEMOISED_DATASET.get() != dataset_name)
    if keep_missing_symbols:
        return _read_parquet_files(sources, keep_missing_symbols=True, **kwargs)
    counter = [0]
    token = _MISSING_SYMBOLS.set(counter)
    try:
        df = _read_parquet_files(sources, **kwargs)
    finally:
        _MISSING_SYMBOLS.reset(token)
    if (counter[0] and df.empty and not symbols and getattr(sources, "whole", False)
            and all(_without_any_symbol(source) for source in sources)):
        for source in sources:
            if hasattr(source, "seek"):
                source.seek(0)
        return _read_parquet_files(sources, keep_missing_symbols=True, **kwargs)
    _count_missing(counter[0])
    return df


# A shard named after the period it holds: ``train-2024``, ``train-2024-01``,
# ``train-2024-01-15``. The minute datasets are monthly (``data/train-YYYY-MM.parquet``).
_PERIOD_SHARD = re.compile(r"(?:^|/)(?P<split>[^/]+?)-(?P<period>\d{4}(?:-\d{2}){0,2})\.parquet$")

# One file per day in a directory per year: ``themes/2024/2024-03-15.parquet``.
_DAY_SHARD = re.compile(r"(?:^|/)(?P<year>\d{4})/(?P<period>(?P=year)-\d{2}-\d{2})\.parquet$")


def _shard_period(name: str):
    """``(first instant, first instant after)`` of the period a shard is named
    after, or ``None`` when its name carries none. ``name`` may be a URL."""
    path = name.split("?", 1)[0]
    match = _PERIOD_SHARD.search(path) or _DAY_SHARD.search(path)
    if not match:
        return None
    period = match.group("period")
    start = pd.Timestamp(period if len(period) > 4 else f"{period}-01-01")
    if len(period) == 4:
        return start, start + pd.DateOffset(years=1)
    if len(period) == 7:
        return start, start + pd.DateOffset(months=1)
    return start, start + pd.Timedelta(days=1)


def _shards_in_window(names: list, window, dataset_name: str) -> list:
    """The shards of ``names`` that can hold a row of ``window``, in order.

    Selected by the period in their names, before anything is downloaded.
    When a name carries no period the shards cannot be told apart without
    reading them: every one is kept, the rows outside the window are still
    dropped on read, and a warning says the download is not bounded.
    """
    if window is None:
        return list(names)
    periods = [_shard_period(n) for n in names]
    if not window.rows:
        # Picking shards for ``get_pricing``, which asked for no window of its
        # own: silent, and every shard when the names carry no period.
        if any(p is None for p in periods):
            return list(names)
        return [n for n, p in zip(names, periods) if window.overlaps(*p)]
    if any(p is None for p in periods):
        warnings.warn(
            f"The {len(names)} files of {dataset_name} carry no period in their names; all of "
            "them are downloaded and start/end only filter the rows read from each.",
            stacklevel=5,
        )
        return list(names)
    picked = [n for n, p in zip(names, periods) if window.overlaps(*p)]
    if not picked and periods:
        first = min(p[0] for p in periods).strftime("%Y-%m-%d")
        last = (max(p[1] for p in periods) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        warnings.warn(
            f"No shard of {dataset_name} covers {window.describe()}; the dataset covers "
            f"{first}..{last}. Nothing was downloaded.",
            stacklevel=5,
        )
    else:
        print(f"[datasets] {dataset_name} {window.describe()}: {len(picked)} of {len(names)} shards")
    return picked


#: The shard-picking window of the ``load_dataset`` call in progress, for its
#: loader only (see ``_SHARD_WINDOW`` below).
_LOADER_SHARD_WINDOW: ContextVar = ContextVar("pwb_loader_shard_window", default=None)


def _loader_window(window):
    """``window``, or else the shard-picking window ``get_pricing`` set."""
    if window is not None:
        return window
    picked = _LOADER_SHARD_WINDOW.get()
    if picked is not None:
        _LOADER_SHARD_WINDOW.set(None)
    return picked


def _row_window(window):
    """The window the rows are filtered on: none for a shard-picking one."""
    return window if window is not None and window.rows else None


def _empty_frame(columns=None) -> pd.DataFrame:
    keys = ["symbol"]
    return pd.DataFrame(columns=keys + [c for c in (columns or []) if c not in keys])


# --------------------------------------------------------------------------- #
# Subscriber API: a disk cache and parallel downloads                         #
# --------------------------------------------------------------------------- #
# Until 0.1.49 every ``load_dataset`` call through the API downloaded every
# shard again, one after the other: measured on 12 Nov 2026, 7 ETFs = 587 files,
# 328 MB, ~200 s at every call; 2 symbols of ``Stocks-Daily-Price`` = 779 files,
# 869 MB, 454 s. The Hub path, cached, reads the same 7 ETFs in 3.5 s.
#
# What the API tells about a file's version: its file list carries none, and a
# file answer carries an ``ETag`` (a content hash) -- one round trip per file,
# 0.4-0.7 s, as long as downloading a small shard. The datasets themselves are
# public (gated) on the Hub, whose metadata endpoint gives, in one anonymous
# request per dataset, the current commit and each file's size and SHA-256; and
# the API serves a file list pinned to a commit (``revision=<sha>``). So:
#
# * the file list is asked for at the Hub's current commit, and a file found in
#   the Hub's metadata is cached under its SHA-256 -- a content address: a new
#   commit that leaves a month untouched leaves its cached copy valid, and a
#   cached file is served without asking anything;
# * a file the metadata does not describe (a private dataset, the converted
#   index of a dataset stored as a single file, the Hub unreachable) is cached
#   under its dataset, path, ETag and size, read with a one-byte range request;
# * a file whose version cannot be told is downloaded and not cached.
#
# A download goes to a temporary file, is checked against the expected size
# (and SHA-256 when known), and only then renamed into place: a partial or
# corrupt file is never served. A cached file whose size differs from what is
# expected is downloaded again. Downloads run ``PWB_API_WORKERS`` at a time (4;
# eight drew 429s from the Hub behind the API, see ``_http_download``).
# The cache lives in ``$PWB_CACHE_DIR/api`` (``~/.cache/pwb_toolbox/api`` by
# default, ``$XDG_CACHE_HOME`` honoured), is capped at ``PWB_API_CACHE_MAX_GB``
# (10) with the least recently used files evicted first, and ``PWB_API_CACHE=0``
# turns it off.
#
# A symbol filter cannot cut the download: every published shard is a single
# row group holding every symbol of its period (checked on Stocks-Daily-Price
# and ETFs-Daily-Price), so there is no byte range to skip. Dates do: shards are
# named after their month and only the months of the window are fetched.
_API_BASE_URL = "https://data.paperswithbacktest.com/v1/datasets"
_API_WORKERS_DEFAULT = 4
_API_CACHE_MAX_GB_DEFAULT = 10.0
_API_INDEXES: dict = {}


def _api_cache_root():
    """The cache directory, or ``None`` when ``PWB_API_CACHE=0``."""
    if os.getenv("PWB_API_CACHE", "1").strip() == "0":
        return None
    root = os.getenv("PWB_CACHE_DIR")
    if not root:
        base = os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        root = os.path.join(base, "pwb_toolbox")
    return os.path.join(root, "api")


def _env_number(name, default, cast=float):
    try:
        return cast(os.getenv(name, default))
    except (TypeError, ValueError):
        return cast(default)


def _api_pinned_sha(dataset_name: str):
    """The commit a pin names for a dataset read through the API, or ``None``."""
    if _revisions.requested(dataset_name) is None:
        return None
    return _pinned_sha(f"paperswithbacktest/{dataset_name}", os.getenv("HF_ACCESS_TOKEN") or None)


_API_PINNED_INDEXES: dict = {}


def _api_pinned_index(dataset_name: str, sha: str):
    """``(sha, {path: (size, sha256)})`` of a pinned commit, from the Hub's metadata.

    No fallback: a pinned read that cannot name its files raises, it does not
    read the latest commit.
    """
    key = (dataset_name, sha)
    if key in _API_PINNED_INDEXES:
        return _API_PINNED_INDEXES[key]
    if _hub_offline() or os.getenv("PWB_API_HUB_INDEX", "1").strip() == "0":
        raise DatasetRevisionError(
            f"{dataset_name} is pinned to {sha[:12]} and read through the API, which needs the Hub's "
            "metadata to name that commit's files; the Hub is not consulted "
            "(PWB_HF_OFFLINE / HF_HUB_OFFLINE / PWB_API_HUB_INDEX=0)"
        )
    try:
        info = HfApi(token=os.getenv("HF_ACCESS_TOKEN") or False).dataset_info(
            f"paperswithbacktest/{dataset_name}", revision=sha, files_metadata=True, timeout=30
        )
    except Exception as exc:  # noqa: BLE001
        raise DatasetRevisionError(
            f"revision {sha[:12]} of {dataset_name} cannot be read from the Hub ({type(exc).__name__}: {exc})"
        ) from exc
    files = {}
    for sibling in info.siblings or []:
        lfs = sibling.lfs
        digest = None
        if lfs is not None:
            digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if digest and sibling.size:
            files[sibling.rfilename] = (int(sibling.size), str(digest))
    out = (info.sha or sha, files)
    _API_PINNED_INDEXES[key] = out
    return out


def _api_file_index(dataset_name: str):
    """``(commit, {path: (size, sha256)})`` of the dataset on the Hub, or ``None``.

    One anonymous metadata request per dataset and per process (the published
    datasets are public, gated: their metadata needs no account). ``None`` when
    the Hub is not consulted (``PWB_HF_OFFLINE``, ``HF_HUB_OFFLINE``,
    ``PWB_API_HUB_INDEX=0``) or does not answer.
    """
    pin = _api_pinned_sha(dataset_name)
    if pin is not None:
        return _api_pinned_index(dataset_name, pin)
    if dataset_name in _API_INDEXES:
        return _API_INDEXES[dataset_name]
    out = None
    offline = (
        os.getenv("PWB_HF_OFFLINE", "0") != "0"
        or os.getenv("HF_HUB_OFFLINE", "0") not in ("", "0")
        or os.getenv("PWB_API_HUB_INDEX", "1").strip() == "0"
    )
    if not offline:
        try:
            info = HfApi(token=os.getenv("HF_ACCESS_TOKEN") or False).dataset_info(
                f"paperswithbacktest/{dataset_name}", files_metadata=True, timeout=30
            )
            files = {}
            for sibling in info.siblings or []:
                lfs = sibling.lfs
                sha = None
                if lfs is not None:
                    sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
                if sha and sibling.size:
                    files[sibling.rfilename] = (int(sibling.size), str(sha))
            if info.sha and files:
                out = (info.sha, files)
        except Exception:  # noqa: BLE001 - the ETag route is the fallback
            out = None
    _API_INDEXES[dataset_name] = out
    return out


def _api_listing(dataset_name: str, split: str, pwb_api_key: str, revision=None) -> list:
    """The API's file list for a split.

    The key travels in the ``pwb-api-key`` header, which the API reads before
    the ``pwb_api_key`` query parameter: in the query it ended up in the URL of
    every ``HTTPError`` (``403 Client Error ... for url: ...?pwb_api_key=<key>``),
    so in tracebacks and logs. An error raised here never carries the key.
    """
    params = {"split": split}
    if revision:
        params["revision"] = revision
    try:
        resp = requests.get(
            f"{_api_root()}/v1/datasets/{dataset_name}" if os.getenv("PWB_API_URL") else f"{_API_BASE_URL}/{dataset_name}",
            params=params,
            headers={"pwb-api-key": pwb_api_key},
            timeout=30,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException as exc:
        showcase = _showcase_error(getattr(exc, "response", None))
        if showcase is not None:
            raise showcase from None
        message = _redact_key(exc)
        if pwb_api_key:
            message = message.replace(pwb_api_key, "***")
        raise type(exc)(message, response=getattr(exc, "response", None)) from None
    return resp.json().get("files", [])


def _check_pinned_listing(dataset_name: str, files: list, sha: str) -> None:
    """Every URL of a pinned file list must name the pinned commit."""
    for url in files:
        _, revision = _api_file_path(url, dataset_name)
        if revision != sha:
            raise DatasetRevisionError(
                f"{dataset_name} is pinned to {sha[:12]} but the API listed a file at "
                f"{str(revision)[:12] if revision else 'no revision'}: it cannot serve that commit"
            )


def _api_file_path(url: str, dataset_name: str):
    """``(repository path, revision)`` of an API file URL; the path is ``None``
    for a file of the Hub's converted index (``/parquet/...``)."""
    parsed = urlparse(url)
    prefix = f"/v1/datasets/{dataset_name}/"
    path = unquote(parsed.path[len(prefix):]) if parsed.path.startswith(prefix) else None
    if path is not None and path.startswith("parquet/"):
        path = None
    revision = dict(parse_qsl(parsed.query)).get("revision")
    return path, revision


def _api_probe(url: str):
    """``(etag, size)`` of a file, from a one-byte range request; ``None`` when
    the answer does not carry both."""
    for throttled in range(1, _HTTP_429_ATTEMPTS + 1):
        _api_gate_wait()
        try:
            resp = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=_HTTP_TIMEOUT_SECONDS)
        except requests.exceptions.RequestException:
            return None
        if resp.status_code != 429:
            break
        resp.close()
        _api_gate_close(resp, throttled)
    else:
        return None
    try:
        etag = resp.headers.get("ETag") or resp.headers.get("etag")
        if resp.status_code == 206:
            total = (resp.headers.get("Content-Range") or "").rsplit("/", 1)[-1]
        elif resp.status_code == 200:
            total = resp.headers.get("Content-Length")
        else:
            return None
        if not etag or not str(total).isdigit():
            return None
        return etag.strip().strip('"'), int(total)
    finally:
        resp.close()


# Too many requests: the API answers 429 when the Hub behind it throttles its
# token, which every subscriber shares. Measured on 12 Nov 2026: eight parallel
# downloads, right after ~3 400 other file requests on the same token, drew 429s
# within the minute, and four retries 2-8 s apart were not enough to see the
# window reopen. So a 429 pauses every download of the process (the gate below),
# for the ``Retry-After`` the answer gives or 30 s doubling up to 5 min, and is
# retried up to ``_HTTP_429_ATTEMPTS`` times; other failures keep the policy of
# ``_http_get``.
_HTTP_429_ATTEMPTS = 8
_HTTP_429_WAIT_SECONDS = 30.0
_HTTP_429_MAX_WAIT_SECONDS = 300.0
_API_GATE = {"until": 0.0}
_API_GATE_LOCK = threading.Lock()


def _api_gate_wait() -> None:
    while True:
        with _API_GATE_LOCK:
            delay = _API_GATE["until"] - time.monotonic()
        if delay <= 0:
            return
        time.sleep(min(delay, 5.0))


def _api_gate_close(resp, throttled: int) -> None:
    wait = None
    header = (resp.headers.get("Retry-After") if resp is not None else None) or ""
    if header.strip().isdigit():
        wait = float(header.strip())
    if wait is None:
        wait = _HTTP_429_WAIT_SECONDS * 2 ** (throttled - 1)
    wait = min(wait, _HTTP_429_MAX_WAIT_SECONDS)
    with _API_GATE_LOCK:
        _API_GATE["until"] = max(_API_GATE["until"], time.monotonic() + wait)


def _redact_key(text: str) -> str:
    """``text`` without the API key: the query parameter of the file URLs, and
    the value itself (``requests`` quotes a malformed header value)."""
    text = re.sub(r"(pwb_api_key=)[^&\s'\"]+", r"\1***", str(text))
    key = os.getenv("PWB_API_KEY")
    if key:
        for form in (key, repr(key)[1:-1], key.strip()):
            if form:
                text = text.replace(form, "***")
    return text


def _http_download(url: str, fh) -> tuple[int, str]:
    """Stream ``url`` into the open file ``fh``: ``(bytes, sha256)``.

    The retry policy of ``_http_get``, except for a 429 (see above); a retry
    starts the file over. An error never carries the API key.
    """
    import hashlib

    last_exc = None
    failures = throttled = 0
    while True:
        _api_gate_wait()
        fh.seek(0)
        fh.truncate()
        digest = hashlib.sha256()
        size = 0
        resp = None
        try:
            with requests.get(url, stream=True, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
            return size, digest.hexdigest()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 429:
                throttled += 1
                last_exc = exc
                if throttled >= _HTTP_429_ATTEMPTS:
                    break
                _api_gate_close(exc.response, throttled)
                continue
            if status is not None and status < 500:
                raise requests.exceptions.HTTPError(_redact_key(exc), response=exc.response) from None
            last_exc = exc
        except requests.exceptions.RequestException as exc:
            last_exc = exc
        failures += 1
        if failures >= _HTTP_ATTEMPTS:
            break
        time.sleep(_HTTP_BACKOFF_SECONDS * 2 ** (failures - 1))
    raise type(last_exc)(_redact_key(last_exc)) from None


class _CorruptDownload(IOError):
    pass


def _api_fetch(url: str, root, cache_name, expect):
    """One file: a cached path, or a fresh download (``(source, was_cached)``).

    ``cache_name`` is the file's name in the cache (``None``: not cacheable);
    ``expect`` is ``(size, sha256 or None)``.
    """
    if root is None or cache_name is None:
        return BytesIO(_http_get(url)), False
    final = os.path.join(root, "blobs", cache_name)
    size, sha = expect
    try:
        if os.path.getsize(final) == size:
            os.utime(final, None)  # least recently used goes first
            return final, True
    except OSError:
        pass
    tmpdir = os.path.join(root, "tmp")
    os.makedirs(tmpdir, exist_ok=True)
    os.makedirs(os.path.dirname(final), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="dl-", suffix=".part", dir=tmpdir)
    try:
        with os.fdopen(fd, "w+b") as fh:
            got, digest = _http_download(url, fh)
            fh.flush()
            os.fsync(fh.fileno())
        if got != size or (sha is not None and digest != sha):
            raise _CorruptDownload(
                f"{cache_name}: got {got} bytes"
                + (f", sha256 {digest[:12]}" if sha is not None else "")
                + f"; expected {size}" + (f", sha256 {sha[:12]}" if sha is not None else "")
            )
        os.replace(tmp, final)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return final, False


def _api_cache_evict(root, keep) -> None:
    """Delete the least recently used files until the cache fits its cap,
    never one of ``keep``; and temporary files a dead process left behind."""
    cap = _env_number("PWB_API_CACHE_MAX_GB", _API_CACHE_MAX_GB_DEFAULT) * 1024**3
    blobs = os.path.join(root, "blobs")
    entries = []
    try:
        with os.scandir(blobs) as it:
            for entry in it:
                try:
                    st = entry.stat()
                except OSError:
                    continue
                entries.append((st.st_mtime, st.st_size, entry.path))
    except OSError:
        return
    total = sum(e[1] for e in entries)
    keep = {os.path.abspath(k) for k in keep}
    for _mtime, size, path in sorted(entries):
        if total <= cap:
            break
        if os.path.abspath(path) in keep:
            continue
        try:
            os.unlink(path)
            total -= size
        except OSError:
            pass
    tmpdir = os.path.join(root, "tmp")
    cutoff = time.time() - 24 * 3600
    try:
        with os.scandir(tmpdir) as it:
            for entry in it:
                try:
                    if entry.stat().st_mtime < cutoff:
                        os.unlink(entry.path)
                except OSError:
                    pass
    except OSError:
        pass


def _api_fetch_all(dataset_name: str, urls: list, index, root) -> list:
    """Every file of ``urls``, in order: cached paths or in-memory downloads."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    plans = []
    for url in urls:
        path, revision = _api_file_path(url, dataset_name)
        meta = None
        if index is not None and path is not None and revision == index[0]:
            meta = index[1].get(path)
        if meta is not None:
            plans.append((url, f"sha256-{meta[1]}.parquet", meta))
        else:
            plans.append((url, None, None))

    def run(plan):
        # A download that does not match what was expected is tried once more
        # (re-probed: an unpinned file may have changed in between), then fails.
        for attempt in (1, 2):
            url, name, expect = plan
            if root is not None and name is None:
                probe = _api_probe(url)
                if probe is not None:
                    etag, size = probe
                    where = path_of(url)
                    key = hashlib.sha256(f"{dataset_name}\n{where}\n{etag}\n{size}".encode()).hexdigest()
                    name, expect = f"etag-{key}.parquet", (size, None)
            try:
                return _api_fetch(url, root, name, expect)
            except _CorruptDownload:
                if attempt == 2:
                    raise

    def path_of(url):
        path, _ = _api_file_path(url, dataset_name)
        return path if path is not None else urlparse(url).path

    workers = max(1, min(int(_env_number("PWB_API_WORKERS", _API_WORKERS_DEFAULT, int)), len(plans)))
    results = [None] * len(plans)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, plan): i for i, plan in enumerate(plans)}
        done = tqdm(total=len(plans), desc=f"PWB {dataset_name}", unit="file", disable=len(plans) < 2)
        try:
            from concurrent.futures import as_completed

            for future in as_completed(futures):
                results[futures[future]] = future.result()
                done.update(1)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            done.close()
    cached = sum(1 for _, was_cached in results if was_cached)
    stored = [src for src, _ in results if isinstance(src, str)]
    print(f"PWB {dataset_name}: {len(plans)} files, {cached} from the local cache, "
          f"{len(plans) - cached} downloaded")
    if root is not None and stored:
        _api_cache_evict(root, stored)
    return [src for src, _ in results]


# --------------------------------------------------------------------------- #
# Showcase key: filtered rows (0.2.8)                                         #
# --------------------------------------------------------------------------- #
# A free account gets one dataset key: ``datasets:showcase``, which loads the
# exact rows the free showcase strategy reads -- its ETFs, the series that
# extend their history, their rows of the routing index and of the cost
# tables -- and nothing else (Papers With Backtest, 10 Dec 2026). The API never
# hands such a key a shard (a shard holds every symbol of its month): it
# answers ``403 showcase_only``, and this client then asks
# ``/v1/data/{dataset}/rows`` instead, which filters on the server and returns
# one Parquet file in the dataset's own schema. The rows are those the Hub
# route reads, file by file, so a backtest is the same to the bit
# (``tests/test_showcase_parity.py``).
#
# A symbol or a dataset outside the showcase raises ``ShowcaseOnlyError`` with
# the API's own explanation; it is never dropped silently. Answers are cached
# in ``$PWB_CACHE_DIR/api/rows`` and revalidated by ETag.
_API_ROOT_DEFAULT = "https://data.paperswithbacktest.com"
_API_ACCESS: dict = {}


class ShowcaseOnlyError(PermissionError):
    """A free showcase key asked for data outside the showcase strategy.

    The message is the API's: what was refused, which strategy the key opens,
    and the pricing page. It never carries the key.
    """


def _key_id(pwb_api_key) -> str:
    import hashlib

    return hashlib.sha256(str(pwb_api_key or "").encode()).hexdigest()


def _api_root() -> str:
    """The API's origin: ``PWB_API_URL`` (a local or staging server), else production."""
    return (os.getenv("PWB_API_URL") or _API_ROOT_DEFAULT).rstrip("/")


def _showcase_error(resp):
    """``ShowcaseOnlyError`` for an API answer ``403 showcase_only``, else ``None``."""
    if resp is None or getattr(resp, "status_code", None) != 403:
        return None
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001 - not the API's JSON
        return None
    if not isinstance(body, dict) or body.get("code") != "showcase_only":
        return None
    message = str(body.get("error") or "This free key loads only the showcase strategy's data.")
    return ShowcaseOnlyError(_redact_key(message))


def _window_bounds(window):
    """``(start, end)`` strings the API parses back into the same window."""
    def fmt(ts):
        return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.isoformat()

    start = None if window.lo is None else fmt(window.lo)
    end = None
    if window.hi is not None:
        end = (window.hi - pd.Timedelta(days=1)).strftime("%Y-%m-%d") if window.hi_exclusive else fmt(window.hi)
    return start, end


def _api_rows_fetch(dataset_name: str, params: dict, pwb_api_key: str):
    """``(source, revision)``: a cached file path, or the answer in memory."""
    import hashlib
    import json

    url = f"{_api_root()}/v1/data/{dataset_name}/rows"
    root = _api_cache_root()
    stem = meta = None
    cached = None
    if root is not None:
        ident = json.dumps([_api_root(), dataset_name, sorted(params.items()), _key_id(pwb_api_key)[:16]])
        stem = os.path.join(root, "rows", hashlib.sha256(ident.encode()).hexdigest())
        meta = stem + ".json"
        try:
            with open(meta, encoding="utf-8") as fh:
                cached = json.load(fh)
            if not os.path.exists(stem + ".parquet"):
                cached = None
        except (OSError, ValueError):
            cached = None
    headers = {"pwb-api-key": pwb_api_key}
    if cached and cached.get("etag"):
        headers["If-None-Match"] = cached["etag"]

    failures = throttled = 0
    while True:
        _api_gate_wait()
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=_HTTP_TIMEOUT_SECONDS)
        except requests.exceptions.RequestException as exc:
            failures += 1
            if failures >= _HTTP_ATTEMPTS:
                if cached:
                    print(f"PWB {dataset_name}: API unreachable ({type(exc).__name__}); using the cached rows")
                    os.utime(stem + ".parquet", None)
                    return stem + ".parquet", cached.get("revision")
                raise type(exc)(_redact_key(exc).replace(pwb_api_key, "***")) from None
            time.sleep(_HTTP_BACKOFF_SECONDS * 2 ** (failures - 1))
            continue
        if resp.status_code == 429 and throttled + 1 < _HTTP_429_ATTEMPTS:
            throttled += 1
            _api_gate_close(resp, throttled)
            continue
        if resp.status_code >= 500 and failures + 1 < _HTTP_ATTEMPTS:
            failures += 1
            time.sleep(_HTTP_BACKOFF_SECONDS * 2 ** (failures - 1))
            continue
        break

    if resp.status_code == 304 and cached:
        os.utime(stem + ".parquet", None)
        print(f"PWB {dataset_name}: rows from the local cache")
        return stem + ".parquet", cached.get("revision")
    showcase = _showcase_error(resp)
    if showcase is not None:
        raise showcase
    if resp.status_code >= 400:
        detail = ""
        try:
            body = resp.json()
            detail = str(body.get("error") or "") if isinstance(body, dict) else ""
        except Exception:  # noqa: BLE001
            detail = ""
        raise requests.exceptions.HTTPError(
            f"{resp.status_code} from the PWB API for {dataset_name} rows"
            + (f": {_redact_key(detail)}" if detail else ""),
            response=resp,
        )
    revision = resp.headers.get("X-PWB-Revision")
    body = resp.content
    print(f"PWB {dataset_name}: {len(body) / 1e6:.2f} MB of rows downloaded")
    if stem is None:
        return BytesIO(body), revision
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="rows-", suffix=".part", dir=os.path.dirname(stem))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(body)
        os.replace(tmp, stem + ".parquet")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    with open(meta, "w", encoding="utf-8") as fh:
        json.dump({"etag": resp.headers.get("ETag"), "revision": revision}, fh)
    return stem + ".parquet", revision


def _load_rows_from_pwb(dataset_name: str, split: str, pwb_api_key: str, symbols=None,
                        columns=None, window=None, keep_missing_symbols=False) -> pd.DataFrame:
    """The rows of ``dataset_name`` through ``/v1/data/{dataset}/rows``."""
    window = _loader_window(window)
    params = {"split": split}
    if symbols:
        params["symbols"] = ",".join(sorted({str(s) for s in symbols}))
    if columns is not None:
        params["columns"] = ",".join(columns)
    if window is not None:
        start, end = _window_bounds(window)
        if start is not None:
            params["start"] = start
        if end is not None:
            params["end"] = end
        if not window.rows:
            params["shards"] = "1"
    pin = _api_pinned_sha(dataset_name)
    if pin is not None:
        params["revision"] = pin
    source, revision = _api_rows_fetch(dataset_name, params, pwb_api_key)
    if pin is not None and not (revision and str(revision).startswith(pin[:7])):
        raise DatasetRevisionError(
            f"{dataset_name} is pinned to {pin[:12]} but the API answered rows from "
            f"{str(revision)[:12] if revision else 'an unnamed revision'}"
        )
    # The commit the rows were read at, where provenance and the prepared-data
    # cache look for it.
    if pin is None:  # a pinned read must not stand for the dataset's latest commit
        _API_INDEXES[dataset_name] = (revision, {}) if revision else None
    _prepared.note_revision("api", dataset_name, revision)
    return _read_shards(dataset_name, [source], symbols, columns, _row_window(window), keep_missing_symbols)


def _hub_token():
    """The token the Hub is read with when the API fails: ``HF_ACCESS_TOKEN``,
    else ``HF_TOKEN`` or the cached login, as ``huggingface_hub`` finds them."""
    return os.getenv("HF_ACCESS_TOKEN") or get_token()


class _StaleSnapshotRefused(RuntimeError):
    """The API failed and the Hub cannot name the current commit."""


#: Set while the Hub stands in for the API: a local snapshot of unknown age
#: must not replace an unpinned read.
_CURRENT_HUB_ONLY: ContextVar = ContextVar("pwb_current_hub_only", default=False)


def _read_from_hub(dataset_name: str, exc: Exception, via_hub):
    """``via_hub()`` in place of the API read that raised ``exc``."""
    mode = _CURRENT_HUB_ONLY.set(True)
    try:
        return via_hub()
    except _StaleSnapshotRefused as refused:
        raise _StaleSnapshotRefused(
            f"{dataset_name}: the PWB API could not serve this read ({type(exc).__name__}: "
            f"{_redact_key(exc)}), and {refused}"
        ) from None
    except Exception as hub_exc:  # noqa: BLE001 - the API's error says more
        raise exc from hub_exc
    finally:
        _CURRENT_HUB_ONLY.reset(mode)


def _hub_after_api(dataset_name: str, via_api, via_hub):
    """``via_api()``; when it fails and there is a Hub token, ``via_hub(token)``.

    ``PWB_API_KEY`` is also the key of ``pwb.registry``: setting it must not
    break a read that works from the Hub. The API cannot serve every pinned
    commit (its converted index is the latest one only), the Hub can. Without a
    token, or when the Hub fails too, the API's error is raised.
    """
    try:
        return via_api()
    except (ValueError, ShowcaseOnlyError, requests.exceptions.RequestException, _CorruptDownload) as exc:
        hf_token = _hub_token()
        if not hf_token:
            raise
        result = _read_from_hub(dataset_name, exc, lambda: via_hub(hf_token))
        _warn_hub_after_api(dataset_name, exc, hf_token)
        return result


def _hub_source(dataset_name: str, hf_token) -> str:
    """Where the read that stood in for the API came from."""
    repo_id = f"paperswithbacktest/{dataset_name}"
    pin = _pinned_sha(repo_id, hf_token)  # memoised by the read itself
    if pin is not None and (repo_id, "pin", pin) in _LOCAL_PINS:
        return "the pinned commit in the local Hub cache"
    return "the Hugging Face Hub"


def _warn_hub_after_api(dataset_name: str, exc: Exception, hf_token) -> None:
    warnings.warn(
        f"{dataset_name}: the PWB API could not serve this read ({type(exc).__name__}: "
        f"{_redact_key(exc)}); read from {_hub_source(dataset_name, hf_token)} instead.",
        stacklevel=3,
    )


def _load_dataset_from_pwb(dataset_name: str, split: str, pwb_api_key: str, symbols=None,
                           columns=None, window=None, keep_missing_symbols=False) -> pd.DataFrame:
    # Passed on only when asked for, as in ``load_dataset``.
    extra = {"keep_missing_symbols": True} if keep_missing_symbols else {}
    return _hub_after_api(
        dataset_name,
        lambda: _load_from_api(dataset_name, split, pwb_api_key, symbols, columns, window, **extra),
        lambda token: _load_dataset_from_hf(dataset_name, split, token, symbols, columns, window, **extra),
    )


def _load_from_api(dataset_name: str, split: str, pwb_api_key: str, symbols=None,
                   columns=None, window=None, **extra) -> pd.DataFrame:
    # A free account's showcase key reads filtered rows, never shards (see
    # ``_load_rows_from_pwb``). Learnt from the API's first refusal, then
    # remembered for the process.
    if _API_ACCESS.get(_key_id(pwb_api_key)) == "showcase":
        return _load_rows_from_pwb(dataset_name, split, pwb_api_key, symbols, columns, window, **extra)
    try:
        return _load_shards_from_pwb(dataset_name, split, pwb_api_key, symbols, columns, window, **extra)
    except ShowcaseOnlyError:
        _API_ACCESS[_key_id(pwb_api_key)] = "showcase"
        return _load_rows_from_pwb(dataset_name, split, pwb_api_key, symbols, columns, window, **extra)


def _load_shards_from_pwb(dataset_name: str, split: str, pwb_api_key: str, symbols=None,
                          columns=None, window=None, keep_missing_symbols=False) -> pd.DataFrame:
    window = _loader_window(window)
    sources = _pwb_shard_sources(dataset_name, split, pwb_api_key, window)
    if not sources:
        return _empty_frame(columns)
    return _read_shards(dataset_name, sources, symbols, columns, _row_window(window), keep_missing_symbols)


def _pwb_shard_sources(dataset_name: str, split: str, pwb_api_key: str, window) -> list:
    """The local copies of the API's shards that ``window`` needs (all without one), fetched if missing."""
    root = _api_cache_root()
    pinned = _api_pinned_sha(dataset_name) is not None
    index = _api_file_index(dataset_name) if root is not None or pinned else None
    files = None
    if index is not None:
        try:
            files = _api_listing(dataset_name, split, pwb_api_key, revision=index[0])
        except Exception:  # noqa: BLE001 - an API that does not pin: plain list
            if pinned:
                raise  # a pin never falls back to the latest commit
            files, index = None, None
    if pinned:
        _check_pinned_listing(dataset_name, files, index[0])
    if files is None:
        files = _api_listing(dataset_name, split, pwb_api_key)
    # Read at the commit the Hub index named, or at whatever the API serves
    # today -- which no cache key can name.
    _prepared.note_revision("api", dataset_name, index[0] if index is not None else None)
    if not files:
        raise ValueError(f"No files available for dataset '{dataset_name}' and split '{split}'")

    files = _api_select(dataset_name, split, files, index)
    files = _api_current_generation(dataset_name, split, files)
    picked = _shards_in_window(files, window, dataset_name)
    if not picked:
        return []
    shards = _Shards(_api_fetch_all(dataset_name, picked, index, root))
    shards.whole = len(picked) == len(files)
    return shards


def _api_select(dataset_name: str, split: str, urls: list, index) -> list:
    """The API's file list, brought to the files the Hub route reads.

    The API looks for the split in the file names and lists every Parquet file
    when none carries it, so a table named by its directory
    (``split="legacy/futures_only"``) came back with all the others. The names
    come from the Hub's metadata (``index``), else from the list itself. The
    default split of a dataset of several tables keeps the API's list.
    """
    paths = [_api_file_path(url, dataset_name)[0] for url in urls]
    named = None not in paths
    if index is not None:
        repo_files = sorted(index[1])
    elif named:
        repo_files = sorted(paths)
    else:
        return urls
    default = split == _layout.DEFAULT_SPLIT
    try:
        wanted = _select_files(dataset_name, repo_files, split)
    except SeveralTablesError as exc:
        _warn_mixed_tables(dataset_name, exc.tables)
        return urls
    if default:
        everything = [f for f in repo_files if f.endswith(".parquet")]
        if set(wanted) == set(_list_hf_split_parquet_files(repo_files, split) or everything):
            return urls
    if named:
        # A list of the current generation only is a part of ``wanted``.
        if set(paths) == set(wanted) or (_generations.has_generations(paths) and set(paths) < set(wanted)):
            return urls
        if set(wanted) <= set(paths):
            by_path = dict(zip(paths, urls))
            return [by_path[path] for path in wanted]
    if index is None:
        return urls
    first = urlparse(urls[0])
    query = {**dict(parse_qsl(first.query)), "revision": index[0]}
    prefix = f"/v1/datasets/{dataset_name}/"
    return [first._replace(path=prefix + quote(path, safe="/+="), query=urlencode(query)).geturl() for path in wanted]


def _api_current_generation(dataset_name: str, split: str, urls: list) -> list:
    """The URLs of ``urls`` without the superseded generations.

    ``manifest.json`` is read through the API at the revision of the listed
    files; ``_api_file_path`` names each URL's path in the repository.
    """
    if _generations.ALL_GENERATIONS.get():
        return urls
    paths = [_api_file_path(url, dataset_name)[0] for url in urls]
    if not _generations.has_generations(paths):
        return urls
    first = next(u for u, p in zip(urls, paths) if _generations.has_generations([p]))
    parsed = urlparse(first)
    prefix = f"/v1/datasets/{dataset_name}/"
    content = _http_get(parsed._replace(path=prefix + _generations.MANIFEST).geturl())
    with tempfile.TemporaryDirectory() as directory:
        selected = _generations.parse_manifest(dataset_name, content, directory)
    return _keep_current(dataset_name, split, urls, paths, selected)


def _list_hf_split_parquet_files(repo_files: list[str], split: str) -> list[str]:
    # Shards named after the period they hold (``train-2024-01``, ``train-2010``)
    # win over every other layout. A repository holding both is one whose
    # layout changed and whose old files stayed: ``All-Daily-News`` on
    # 2026-11-08 had six ``train-0000k-of-00006`` files (2022-03 to 2026-07-01)
    # next to 57 monthly ones (2022-03 to 2026-11), the same rows twice.
    dated = re.compile(rf"(^|/){re.escape(split)}-\d{{4}}(-\d{{2}}){{0,2}}\.parquet$")
    matched = [f for f in repo_files if dated.search(f)]
    if matched:
        return sorted(matched)

    patterns = [
        re.compile(rf"(^|/){re.escape(split)}-\d{{5}}-of-\d{{5}}\.parquet$"),
        re.compile(rf"(^|/){re.escape(split)}\.parquet$"),
    ]
    matched = [f for f in repo_files if any(p.search(f) for p in patterns)]
    if matched:
        return sorted(matched)

    # Fallback for unusual naming conventions.
    return sorted([f for f in repo_files if f.endswith(".parquet") and f"/{split}" in f])


def _warn_mixed_tables(dataset_name: str, names: list) -> None:
    warnings.warn(
        f"{dataset_name} holds several tables ({', '.join(names)}) and this read puts them in one frame; "
        f"pass split= to read one, e.g. split={names[0]!r}.",
        MixedTablesWarning,
        stacklevel=3,
    )


def _select_files(dataset_name: str, repo_files: list, split: str) -> list:
    """The Parquet files of ``split``: see :mod:`pwb.datasets.layout`."""
    files = _layout.select(dataset_name, repo_files, split, _list_hf_split_parquet_files)
    if split == _layout.DEFAULT_SPLIT:
        names = _layout.mixed(repo_files, files)
        if names:
            _warn_mixed_tables(dataset_name, names)
    return files if _generations.ALL_GENERATIONS.get() else _layout.latest_release(files)


_HUB_SNAPSHOTS: dict = {}
#: ``{(repo_id, pin prefix): commit sha}``: a pin resolved to a full commit hash.
_PIN_SHAS: dict = {}
#: Repos whose revision came from a local snapshot (offline, or the Hub
#: unreachable): the option byte cache stays off for them (option_cache).
_HUB_LOCAL_FALLBACK: set = set()
#: Keys of ``_HUB_SNAPSHOTS`` whose pinned files are the cached snapshot's.
_LOCAL_PINS: set = set()


def _local_snapshot(repo_id: str):
    """The newest snapshot of ``repo_id`` in the Hub cache: ``(sha, files)``, or ``None``."""
    root = os.path.join(HF_HUB_CACHE, f"datasets--{repo_id.replace('/', '--')}", "snapshots")
    if not os.path.isdir(root):
        return None
    snapshots = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not snapshots:
        return None
    newest = max(snapshots, key=os.path.getmtime)
    files = []
    for dirpath, _dirs, names in os.walk(newest):
        for name in names:
            files.append(os.path.relpath(os.path.join(dirpath, name), newest))
    return os.path.basename(newest), sorted(files)


def _local_snapshot_shas(repo_id: str) -> list:
    """The commits of ``repo_id`` that have a snapshot directory in the Hub cache."""
    root = os.path.join(HF_HUB_CACHE, f"datasets--{repo_id.replace('/', '--')}", "snapshots")
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def _local_snapshot_files(repo_id: str, sha: str):
    """The files of the cached snapshot ``sha`` of ``repo_id``, or ``None``."""
    base = os.path.join(HF_HUB_CACHE, f"datasets--{repo_id.replace('/', '--')}", "snapshots", sha)
    if not os.path.isdir(base):
        return None
    files = []
    for dirpath, _dirs, names in os.walk(base):
        for name in names:
            files.append(os.path.relpath(os.path.join(dirpath, name), base))
    return sorted(files)


def _hub_offline() -> bool:
    return os.getenv("PWB_HF_OFFLINE", "0") != "0" or os.getenv("HF_HUB_OFFLINE", "0") not in ("", "0")


def _is_connectivity_failure(exc: Exception) -> bool:
    """True for a Hub that did not answer; False for a Hub that said no (404, 401...)."""
    from huggingface_hub.errors import HfHubHTTPError

    return not isinstance(exc, HfHubHTTPError)


def _pinned_sha(repo_id: str, hf_token):
    """The commit hash ``PWB_DATASET_REVISIONS`` / ``dataset_revisions`` ask for, or ``None``.

    A prefix is looked for among the snapshots of the Hub cache first (no
    request), then among the commits of the repository on the Hub. A revision
    found nowhere, or a prefix of two commits, raises
    :class:`DatasetRevisionError`: a pin never falls back to the latest commit.
    """
    prefix = _revisions.requested(repo_id)
    if prefix is None:
        return None
    memo_key = (repo_id, prefix)
    if memo_key in _PIN_SHAS:
        return _PIN_SHAS[memo_key]
    name = _revisions.short_name(repo_id)
    sha = None
    if len(prefix) == 40:
        sha = prefix
    else:
        local = [c for c in _local_snapshot_shas(repo_id) if c.startswith(prefix)]
        if len(local) > 1:
            raise DatasetRevisionError(
                f"revision {prefix!r} of {name} is ambiguous in the cache: {', '.join(c[:12] for c in local)}"
            )
        if local:
            sha = local[0]
    if sha is None:
        if _hub_offline():
            raise DatasetRevisionError(
                f"revision {prefix!r} of {name} is not in the Hub cache ({HF_HUB_CACHE}) and the Hub is "
                "not consulted (PWB_HF_OFFLINE / HF_HUB_OFFLINE)"
            )
        try:
            commits = HfApi(token=hf_token).list_repo_commits(repo_id, repo_type="dataset")
        except Exception as exc:  # noqa: BLE001 - one message for every cause
            raise DatasetRevisionError(
                f"revision {prefix!r} of {name}: not in the Hub cache and the Hub's commits could not be "
                f"listed ({type(exc).__name__}: {exc})"
            ) from exc
        found = sorted({c.commit_id for c in commits if str(c.commit_id).startswith(prefix)})
        if len(found) > 1:
            raise DatasetRevisionError(
                f"revision {prefix!r} of {name} is ambiguous on the Hub: {', '.join(c[:12] for c in found)}"
            )
        if not found:
            raise DatasetRevisionError(f"revision {prefix!r} of {name}: no such commit on the Hub")
        sha = found[0]
    _PIN_SHAS[memo_key] = sha
    return sha


def _pinned_hub_snapshot(repo_id: str, hf_token, sha: str):
    """``(sha, files)`` of the commit ``sha``: the Hub's file list, else the cached snapshot's."""
    key = (repo_id, "pin", sha)
    if key in _HUB_SNAPSHOTS:
        snapshot = _HUB_SNAPSHOTS[key]
        _prepared.note_revision("hub", repo_id, snapshot[0])
        return snapshot
    name = _revisions.short_name(repo_id)
    failure = None
    snapshot = None
    if not _hub_offline():
        try:
            info = HfApi(token=hf_token).dataset_info(repo_id, revision=sha, files_metadata=False)
            snapshot = (info.sha or sha, sorted(sibling.rfilename for sibling in info.siblings))
        except Exception as exc:  # noqa: BLE001
            if not _is_connectivity_failure(exc):
                raise DatasetRevisionError(
                    f"revision {sha[:12]} of {name} cannot be read from the Hub ({type(exc).__name__}: {exc})"
                ) from exc
            failure = exc
            print(f"[datasets] Hub unreachable for {repo_id} ({type(exc).__name__}); "
                  f"using the local snapshot {sha[:12]}")
    if snapshot is None:
        files = _local_snapshot_files(repo_id, sha)
        if files is None:
            raise DatasetRevisionError(
                f"revision {sha[:12]} of {name} is not in the Hub cache ({HF_HUB_CACHE}) and the Hub "
                "was not consulted or did not answer"
            ) from failure
        _HUB_LOCAL_FALLBACK.add(repo_id)
        _LOCAL_PINS.add(key)
        snapshot = (sha, files)
    if not snapshot[0].startswith(sha[:7]):
        raise DatasetRevisionError(f"{name}: asked for {sha[:12]}, the Hub answered {snapshot[0][:12]}")
    _HUB_SNAPSHOTS[key] = snapshot
    _prepared.note_revision("hub", repo_id, snapshot[0])
    return snapshot


def _hub_snapshot(repo_id: str, hf_token: str):
    """``(sha, files)`` of the dataset's current revision: one Hub request per
    dataset and per process, none at all with ``PWB_HF_OFFLINE=1``.

    The previous loader asked the Hub for the file list, then let
    ``hf_hub_download`` revalidate every shard against the Hub before reading
    it from the cache: 778 shards for the daily stock prices, one HTTPS round
    trip each, 173 s of a 187 s load on a warm cache (measured 30 Oct 2026,
    ``_ssl.SSLSocket.read`` 802 calls), against 1 s to read the parquet files.
    Pinning the revision to the commit hash lets ``hf_hub_download`` return a
    cached file without a request; a new commit on the Hub changes the hash and
    downloads what it must. Offline, or when the Hub is unreachable, the newest
    local snapshot is used and said so.

    A dataset pinned by ``PWB_DATASET_REVISIONS`` or
    ``run_strategy(dataset_revisions=...)`` is read at that commit instead (see
    :mod:`pwb.datasets.revisions`), and a commit that cannot be found raises.
    """
    pinned = _pinned_sha(repo_id, hf_token)
    if pinned is not None:
        return _pinned_hub_snapshot(repo_id, hf_token, pinned)
    current_only = _CURRENT_HUB_ONLY.get()
    if repo_id in _HUB_SNAPSHOTS and not (current_only and repo_id in _HUB_LOCAL_FALLBACK):
        snapshot = _HUB_SNAPSHOTS[repo_id]
        _prepared.note_revision("hub", repo_id, snapshot[0])
        return snapshot
    offline = os.getenv("PWB_HF_OFFLINE", "0") != "0" or os.getenv("HF_HUB_OFFLINE", "0") not in ("", "0")
    failure = None
    if not offline:
        try:
            info = HfApi(token=hf_token).dataset_info(repo_id, files_metadata=False)
            snapshot = (info.sha, sorted(sibling.rfilename for sibling in info.siblings))
            _HUB_SNAPSHOTS[repo_id] = snapshot
            _prepared.note_revision("hub", repo_id, snapshot[0])
            return snapshot
        except Exception as exc:  # noqa: BLE001 - the local copy is the fallback
            failure = exc
            if not current_only:
                print(f"[datasets] Hub unreachable for {repo_id} ({type(exc).__name__}); using the local snapshot")
    if current_only:
        raise _StaleSnapshotRefused(
            "the Hugging Face Hub did not give the current revision "
            f"({type(failure).__name__ if failure else 'offline'}): the local snapshot may be out of "
            "date and was not used"
        ) from failure
    snapshot = _local_snapshot(repo_id)
    _HUB_LOCAL_FALLBACK.add(repo_id)
    if snapshot is None:
        raise RuntimeError(
            f"No local snapshot of {repo_id} in {HF_HUB_CACHE} and the Hub was not consulted "
            f"(offline={offline})."
        ) from failure
    _HUB_SNAPSHOTS[repo_id] = snapshot
    _prepared.note_revision("hub", repo_id, snapshot[0])
    return snapshot


def _load_dataset_from_hf(dataset_name: str, split: str, hf_token: str, symbols=None,
                          columns=None, window=None, keep_missing_symbols=False) -> pd.DataFrame:
    window = _loader_window(window)
    local_files = _hf_shard_sources(dataset_name, split, hf_token, window)
    if not local_files:
        return _empty_frame(columns)
    return _read_shards(dataset_name, local_files, symbols, columns, _row_window(window), keep_missing_symbols)


def _hf_shard_sources(dataset_name: str, split: str, hf_token: str, window) -> list:
    """The Hub cache's copies of the shards ``window`` needs (all without one), downloaded if missing."""
    repo_id = f"paperswithbacktest/{dataset_name}"
    sha, repo_files = _hub_snapshot(repo_id, hf_token)
    parquet_files = _select_files(dataset_name, repo_files, split)
    parquet_files = _hub_current_generation(dataset_name, split, hf_token, sha, parquet_files)
    # Only the shards of the window are downloaded: a month of 1-minute stock
    # bars is ~350 MB, the whole table ~75 GB.
    listed = len(parquet_files)
    parquet_files = _shards_in_window(parquet_files, window, dataset_name)
    if not parquet_files:
        return []

    iterator = tqdm(parquet_files, desc=f"HF {dataset_name}", unit="file") if len(parquet_files) > 1 else parquet_files
    local_files = _Shards(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=file_name,
            revision=sha,
            token=hf_token,
        )
        for file_name in iterator
    )
    local_files.whole = len(parquet_files) == listed
    return local_files


def _hub_current_generation(dataset_name: str, split: str, hf_token: str, sha: str, files: list) -> list:
    """``files`` without the superseded generations (see :mod:`pwb.datasets.generations`)."""
    if _generations.ALL_GENERATIONS.get() or not _generations.has_generations(files):
        return files
    try:
        manifest = hf_hub_download(
            repo_id=f"paperswithbacktest/{dataset_name}",
            repo_type="dataset",
            filename=_generations.MANIFEST,
            revision=sha,
            token=hf_token,
        )
    except Exception as exc:  # noqa: BLE001 - never fall back to every generation
        raise ValueError(_generations._unreadable(dataset_name, type(exc).__name__)) from exc
    selected = _generations.current_files(dataset_name, manifest)
    return _keep_current(dataset_name, split, files, files, selected)


def _keep_current(dataset_name: str, split: str, files: list, paths: list, selected: set) -> list:
    """The ``files`` whose repository path (in ``paths``) is in ``selected``."""
    kept = [f for f, path in zip(files, paths) if path in selected]
    if not kept:
        raise ValueError(
            f"No parquet files found for split '{split}' in the current generation of "
            f"'{dataset_name}'."
        )
    return kept


def shard_sources(path, start=None, end=None, *, split="train", use_hf=False):
    """Local copies of the shards of ``path`` that hold ``[start, end]``, downloaded if missing.

    The files ``load_dataset`` would read, through the same route (the PWB
    API with ``PWB_API_KEY``, the Hub otherwise), for a caller that reads them
    piece by piece with :func:`_read_one_parquet` -- the minute bars of
    ``decision_time``, a day at a time. ``None`` when the key only opens
    filtered rows (a free account's showcase key): the caller then goes
    through ``load_dataset``.
    """
    name = str(path).strip().removeprefix("paperswithbacktest/")
    window = _Window(start, end) if start is not None or end is not None else None
    pwb_api_key = _get_pwb_api_key()
    if pwb_api_key and not use_hf:
        if _API_ACCESS.get(_key_id(pwb_api_key)) == "showcase":
            return None

        def via_api():
            try:
                return _pwb_shard_sources(name, split, pwb_api_key, window)
            except ShowcaseOnlyError:
                _API_ACCESS[_key_id(pwb_api_key)] = "showcase"
                return None

        return _hub_after_api(name, via_api, lambda token: _hf_shard_sources(name, split, token, window))
    hf_token = os.getenv("HF_ACCESS_TOKEN")
    if not hf_token:
        raise ValueError("Set PWB_API_KEY or HF_ACCESS_TOKEN to load datasets.")
    return _hf_shard_sources(name, split, hf_token, window)

STOCKS_DAILY_DATASET = "Stocks-Daily-Price"

DAILY_PRICE_DATASETS = [
    "Bonds-Daily-Price",
    "Commodities-Daily-Price",
    "Cryptocurrencies-Daily-Price",
    "ETFs-Daily-Price",
    "Forex-Daily-Price",
    "Indices-Daily-Price",
    "Preferreds-Daily-Price",
    "Stocks-Daily-Price",
    "StructuredProducts-Daily-Price",
    "Warrants-Daily-Price",
]


#: The index composition as of 2026, frozen. Reached through the explicit
#: ``"sp500-frozen"`` pseudo-symbol, and nothing else should use it: replaying
#: today's 503 members over an earlier period is look-ahead twice over -- it
#: holds names that had not yet been added, and it never holds the names that
#: mattered then and have since been removed or delisted. ``"sp500"`` resolves
#: to the point-in-time universe instead (see ``pit_universe``); this list is
#: kept so the difference between the two can be measured rather than argued.
SP500_SYMBOLS = [
    "MMM",
    "AOS",
    "ABT",
    "ABBV",
    "ACN",
    "ADBE",
    "AMD",
    "AES",
    "AFL",
    "A",
    "APD",
    "ABNB",
    "AKAM",
    "ALB",
    "ARE",
    "ALGN",
    "ALLE",
    "LNT",
    "ALL",
    "GOOGL",
    "GOOG",
    "MO",
    "AMZN",
    "AMCR",
    "AEE",
    "AEP",
    "AXP",
    "AIG",
    "AMT",
    "AWK",
    "AMP",
    "AME",
    "AMGN",
    "APH",
    "ADI",
    "ANSS",
    "AON",
    "APA",
    "AAPL",
    "AMAT",
    "APTV",
    "ACGL",
    "ADM",
    "ANET",
    "AJG",
    "AIZ",
    "T",
    "ATO",
    "ADSK",
    "ADP",
    "AZO",
    "AVB",
    "AVY",
    "AXON",
    "BKR",
    "BALL",
    "BAC",
    "BK",
    "BBWI",
    "BAX",
    "BDX",
    "BRK-B",
    "BBY",
    "TECH",
    "BIIB",
    "BLK",
    "BX",
    "BA",
    "BKNG",
    "BWA",
    "BSX",
    "BMY",
    "AVGO",
    "BR",
    "BRO",
    "BF-B",
    "BLDR",
    "BG",
    "BXP",
    "CHRW",
    "CDNS",
    "CZR",
    "CPT",
    "CPB",
    "COF",
    "CAH",
    "KMX",
    "CCL",
    "CARR",
    "CTLT",
    "CAT",
    "CBOE",
    "CBRE",
    "CDW",
    "CE",
    "COR",
    "CNC",
    "CNP",
    "CF",
    "CRL",
    "SCHW",
    "CHTR",
    "CVX",
    "CMG",
    "CB",
    "CHD",
    "CI",
    "CINF",
    "CTAS",
    "CSCO",
    "C",
    "CFG",
    "CLX",
    "CME",
    "CMS",
    "KO",
    "CTSH",
    "CL",
    "CMCSA",
    "CAG",
    "COP",
    "ED",
    "STZ",
    "CEG",
    "COO",
    "CPRT",
    "GLW",
    "CPAY",
    "CTVA",
    "CSGP",
    "COST",
    "CTRA",
    "CRWD",
    "CCI",
    "CSX",
    "CMI",
    "CVS",
    "DHR",
    "DRI",
    "DVA",
    "DAY",
    "DECK",
    "DE",
    "DELL",
    "DAL",
    "DVN",
    "DXCM",
    "FANG",
    "DLR",
    "DFS",
    "DG",
    "DLTR",
    "D",
    "DPZ",
    "DOV",
    "DOW",
    "DHI",
    "DTE",
    "DUK",
    "DD",
    "EMN",
    "ETN",
    "EBAY",
    "ECL",
    "EIX",
    "EW",
    "EA",
    "ELV",
    "EMR",
    "ENPH",
    "ETR",
    "EOG",
    "EPAM",
    "EQT",
    "EFX",
    "EQIX",
    "EQR",
    "ERIE",
    "ESS",
    "EL",
    "EG",
    "EVRG",
    "ES",
    "EXC",
    "EXPE",
    "EXPD",
    "EXR",
    "XOM",
    "FFIV",
    "FDS",
    "FICO",
    "FAST",
    "FRT",
    "FDX",
    "FIS",
    "FITB",
    "FSLR",
    "FE",
    "FI",
    "FMC",
    "F",
    "FTNT",
    "FTV",
    "FOXA",
    "FOX",
    "BEN",
    "FCX",
    "GRMN",
    "IT",
    "GE",
    "GEHC",
    "GEV",
    "GEN",
    "GNRC",
    "GD",
    "GIS",
    "GM",
    "GPC",
    "GILD",
    "GPN",
    "GL",
    "GDDY",
    "GS",
    "HAL",
    "HIG",
    "HAS",
    "HCA",
    "DOC",
    "HSIC",
    "HSY",
    "HES",
    "HPE",
    "HLT",
    "HOLX",
    "HD",
    "HON",
    "HRL",
    "HST",
    "HWM",
    "HPQ",
    "HUBB",
    "HUM",
    "HBAN",
    "HII",
    "IBM",
    "IEX",
    "IDXX",
    "ITW",
    "INCY",
    "IR",
    "PODD",
    "INTC",
    "ICE",
    "IFF",
    "IP",
    "IPG",
    "INTU",
    "ISRG",
    "IVZ",
    "INVH",
    "IQV",
    "IRM",
    "JBHT",
    "JBL",
    "JKHY",
    "J",
    "JNJ",
    "JCI",
    "JPM",
    "JNPR",
    "K",
    "KVUE",
    "KDP",
    "KEY",
    "KEYS",
    "KMB",
    "KIM",
    "KMI",
    "KKR",
    "KLAC",
    "KHC",
    "KR",
    "LHX",
    "LH",
    "LRCX",
    "LW",
    "LVS",
    "LDOS",
    "LEN",
    "LLY",
    "LIN",
    "LYV",
    "LKQ",
    "LMT",
    "L",
    "LOW",
    "LULU",
    "LYB",
    "MTB",
    "MRO",
    "MPC",
    "MKTX",
    "MAR",
    "MMC",
    "MLM",
    "MAS",
    "MA",
    "MTCH",
    "MKC",
    "MCD",
    "MCK",
    "MDT",
    "MRK",
    "META",
    "MET",
    "MTD",
    "MGM",
    "MCHP",
    "MU",
    "MSFT",
    "MAA",
    "MRNA",
    "MHK",
    "MOH",
    "TAP",
    "MDLZ",
    "MPWR",
    "MNST",
    "MCO",
    "MS",
    "MOS",
    "MSI",
    "MSCI",
    "NDAQ",
    "NTAP",
    "NFLX",
    "NEM",
    "NWSA",
    "NWS",
    "NEE",
    "NKE",
    "NI",
    "NDSN",
    "NSC",
    "NTRS",
    "NOC",
    "NCLH",
    "NRG",
    "NUE",
    "NVDA",
    "NVR",
    "NXPI",
    "ORLY",
    "OXY",
    "ODFL",
    "OMC",
    "ON",
    "OKE",
    "ORCL",
    "OTIS",
    "PCAR",
    "PKG",
    "PLTR",
    "PANW",
    "PARA",
    "PH",
    "PAYX",
    "PAYC",
    "PYPL",
    "PNR",
    "PEP",
    "PFE",
    "PCG",
    "PM",
    "PSX",
    "PNW",
    "PNC",
    "POOL",
    "PPG",
    "PPL",
    "PFG",
    "PG",
    "PGR",
    "PLD",
    "PRU",
    "PEG",
    "PTC",
    "PSA",
    "PHM",
    "QRVO",
    "PWR",
    "QCOM",
    "DGX",
    "RL",
    "RJF",
    "RTX",
    "O",
    "REG",
    "REGN",
    "RF",
    "RSG",
    "RMD",
    "RVTY",
    "ROK",
    "ROL",
    "ROP",
    "ROST",
    "RCL",
    "SPGI",
    "CRM",
    "SBAC",
    "SLB",
    "STX",
    "SRE",
    "NOW",
    "SHW",
    "SPG",
    "SWKS",
    "SJM",
    "SW",
    "SNA",
    "SOLV",
    "SO",
    "LUV",
    "SWK",
    "SBUX",
    "STT",
    "STLD",
    "STE",
    "SYK",
    "SMCI",
    "SYF",
    "SNPS",
    "SYY",
    "TMUS",
    "TROW",
    "TTWO",
    "TPR",
    "TRGP",
    "TGT",
    "TEL",
    "TDY",
    "TFX",
    "TER",
    "TSLA",
    "TXN",
    "TXT",
    "TMO",
    "TJX",
    "TSCO",
    "TT",
    "TDG",
    "TRV",
    "TRMB",
    "TFC",
    "TYL",
    "TSN",
    "USB",
    "UBER",
    "UDR",
    "ULTA",
    "UNP",
    "UAL",
    "UPS",
    "URI",
    "UNH",
    "UHS",
    "VLO",
    "VTR",
    "VLTO",
    "VRSN",
    "VRSK",
    "VZ",
    "VRTX",
    "VTRS",
    "VICI",
    "V",
    "VST",
    "VMC",
    "WRB",
    "GWW",
    "WAB",
    "WBA",
    "WMT",
    "DIS",
    "WBD",
    "WM",
    "WAT",
    "WEC",
    "WFC",
    "WELL",
    "WST",
    "WDC",
    "WY",
    "WMB",
    "WTW",
    "WYNN",
    "XEL",
    "XYL",
    "YUM",
    "ZBRA",
    "ZBH",
    "ZTS",
]


#: Size of the point-in-time universe ``"sp500"`` resolves to. 500 to match
#: what the papers using ``"sp500"`` mean by "large US equities"; the published
#: table carries ranks up to 1000, so this is the only line to change.
SP500_PIT_TOP_N = 500

#: The pseudo-symbols that name a point-in-time liquidity universe, and the
#: rank they cut at. ``"sp500"`` is the historical name; ``"liquid1000"`` is the
#: same table read to its full depth, for the papers whose cross-section is the
#: liquid mid-cap market rather than its top -- industry reversals, the
#: small-stock premium, anything that sorts on characteristics within a wide
#: panel. Both are enforced per date by :func:`pit_universe.apply_pit_membership`.
#:
#: Each value is ``(top_n, min_months)``: the rank the universe cuts at, and
#: the point-in-time tenure a name needs before it counts (see
#: :func:`pit_universe.load_pit_universe`). ``"liquid1000"`` carries a
#: twelve-month floor because the strategies written for a wide cross-section
#: cannot afford a feed per brief visitor: 3,954 names ever in the top 1000
#: against 2,674 with a year of tenure, and the backtest time follows the
#: feed count.
PIT_UNIVERSES = {
    "sp500": (SP500_PIT_TOP_N, 0),
    "liquid1000": (1000, 12),
}


def _resolve_universe(symbols):
    """Expand the universe pseudo-symbols, and say whether to filter per date.

    Returns ``(symbol_filter, pit_spec, pit_added, explicit)``:

    * ``pit_spec`` is ``None`` unless a point-in-time universe was asked for
      (``"sp500"`` or ``"liquid1000"``, see :data:`PIT_UNIVERSES`), in which
      case it is the ``(top_n, min_months)`` pair and the caller must also run
      :func:`pit_universe.apply_pit_membership` with it on the loaded frame. Asking for both in one call is refused: they would
      need two different per-date cuts on the same frame. The expansion here only widens the *load* to every name
      that ever belonged; it is the per-date pass that keeps each one to its
      own window.
    * ``pit_added`` is the set the universe contributed. ``get_pricing`` needs
      it because ``Universe-Daily-Price`` does not know these symbols: it
      indexes 21 117 names while ``Stocks-Daily-Price`` carries 36 676 since
      the delisted half was merged in. 553 of the 2 013 point-in-time names --
      AABA, ABK, AET, AGN, ALTR, AKS, the bought-out and the bankrupt -- have no
      row in the index, and routing by it alone would drop a quarter of the
      universe behind a ``Warning`` nobody reads during a 4 178-backtest
      campaign. They are US common stocks by construction, so they route
      straight to ``Stocks-Daily-Price``.
    * ``explicit`` is what the caller named itself, pseudo-symbols aside. The
      per-date cut must spare these: ``["sp500", "SPY"]`` means the members by
      date plus SPY on every date, and SPY was never a member. Applied to the
      whole frame, the cut used to delete every such hedge or benchmark, and
      the strategy then died on a missing feed or ran unhedged.
    """
    out = list(symbols)

    if "sp500-frozen" in out:
        out.remove("sp500-frozen")
        out += SP500_SYMBOLS

    pit_top_n = None
    pit_added = frozenset()
    asked = [name for name in PIT_UNIVERSES if name in out]
    if len(asked) > 1:
        raise ValueError(
            f"{asked} name two point-in-time universes of different depth; "
            "load them in two calls, each gets its own per-date membership"
        )
    explicit = frozenset(s for s in out if s not in PIT_UNIVERSES)
    if asked:
        from .pit_universe import pit_symbols

        name = asked[0]
        out.remove(name)
        pit_top_n = PIT_UNIVERSES[name]
        pit_added = frozenset(pit_symbols(*pit_top_n))
        out += sorted(pit_added - explicit)

    return out, pit_top_n, pit_added, explicit


# ---------------------------------------------------------------- forex pairs
#
# ``Forex-Daily-Price`` carries each currency pair under ONE spelling once the
# table is republished from data-api #52: the one whose series starts first
# (``USDJPY`` since 1971, ``XAUUSD`` since 1970). Until then 27 pairs sit in the
# table twice -- the long series and a stub of the other spelling (``JPYUSD``
# since 2009, ``USDXAU``...) -- and ``to_usd`` renamed the long one onto the
# stub's name, so every common date loaded twice. After the republication the
# stubs are gone, and a strategy that names one (``symbols=["JPYUSD"]``) would
# receive nothing, without an error.
#
# The loader therefore resolves a pair, not a spelling. It always reads both
# spellings of every name it is asked for, keeps the one series the published
# rule keeps (the same rule as data-api ``public/forex/pairs.py``, so the table
# before and after the republication loads identically), and serves the name
# that was asked for from it, inverted when the spellings differ.
FOREX_DAILY_DATASET = "Forex-Daily-Price"

#: Columns a quote inversion maps to ``1 / x`` in place.
_INVERTED_IN_PLACE = ("open", "close", "adj_open", "adj_close")
#: Columns that trade places under ``1 / x``: the day's low of USD/JPY is the
#: day's high of JPY/USD. Inverting them in place leaves ``high < low`` on every
#: bar, which is what ``to_usd`` used to hand back for the 29 inverted pairs.
_INVERTED_SWAPPED = (("high", "low"), ("adj_high", "adj_low"))


def forex_inverse(symbol) -> str:
    """``USDJPY`` -> ``JPYUSD``. A name that is not two 3-letter codes is its own inverse."""
    name = str(symbol)
    if len(name) != 6 or not name.isalpha():
        return name
    return name[3:] + name[:3]


def _invert_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """Prices of the inverse pair: ``1/x`` for open/close, high and low swapped.

    Volume and every other column are left as they are. Works on a copy.
    """
    out = frame.copy()
    for col in _INVERTED_IN_PLACE:
        if col in out.columns:
            out[col] = 1.0 / out[col].astype("float64")
    for high, low in _INVERTED_SWAPPED:
        if high in out.columns and low in out.columns:
            hi = 1.0 / out[low].astype("float64")
            lo = 1.0 / out[high].astype("float64")
            out[high], out[low] = hi, lo
        else:
            for col in (high, low):
                if col in out.columns:
                    out[col] = 1.0 / out[col].astype("float64")
    return out


def forex_shadow_directions(frame: pd.DataFrame) -> dict:
    """``{dropped: kept}`` for every pair present under both spellings.

    The rule of data-api ``public/forex/pairs.py``: the spelling whose series
    starts first, then the one with more rows, then the ``USD``-first one.
    Empty once the table is republished, since it then holds one spelling per
    pair; until then it names the 27 stubs (``JPYUSD``, ``USDXAU``...).
    """
    if frame.empty or "symbol" not in frame.columns or "date" not in frame.columns:
        return {}
    dates = pd.to_datetime(frame["date"])
    span = dates.groupby(frame["symbol"]).agg(["min", "count"])
    symbols = set(span.index)
    out = {}
    for symbol in sorted(symbols):
        other = forex_inverse(symbol)
        if other == symbol or other not in symbols or symbol in out or other in out:
            continue
        a, b = span.loc[symbol], span.loc[other]
        key_a = (a["min"], -int(a["count"]), not symbol.startswith("USD"))
        key_b = (b["min"], -int(b["count"]), not other.startswith("USD"))
        kept, dropped = (symbol, other) if key_a <= key_b else (other, symbol)
        out[dropped] = kept
    return out


def _forex_widen_filter(symbol_filter):
    """The names to read for a request: each one and its inverse."""
    if symbol_filter is None:
        return None
    out = list(symbol_filter)
    seen = set(out)
    for symbol in symbol_filter:
        other = forex_inverse(symbol)
        if other not in seen:
            out.append(other)
            seen.add(other)
    return out


def _forex_resolve_directions(df: pd.DataFrame, requested, to_usd: bool) -> pd.DataFrame:
    """One series per pair, served under the requested names.

    ``df`` is the raw read of the requested names and their inverses.

    * The shadow spelling of a pair present twice is dropped first (see
      :func:`forex_shadow_directions`), so the published table before and
      after data-api #52 gives the same answer.
    * ``to_usd=True`` stops there: the conversion that follows renames every
      pair to ``XXXUSD`` and inverts what needs it, so asking for ``JPYUSD``,
      ``USDJPY`` or both yields the one ``JPYUSD`` series, never two and never
      inverted twice.
    * ``to_usd=False`` returns each requested name as spelled: the raw rows
      when the table keeps that spelling, the inverted rows of the kept
      spelling otherwise (``JPYUSD`` from ``USDJPY``). A pair asked for under
      both spellings comes back under both, one the inverse of the other.
    """
    if df.empty or "symbol" not in df.columns:
        return df
    shadows = forex_shadow_directions(df)
    if shadows:
        df = df[~df["symbol"].isin(shadows)]
    if to_usd or requested is None:
        return df.reset_index(drop=True)

    present = set(df["symbol"].unique())
    frames = []
    for symbol in dict.fromkeys(requested):
        if symbol in present:
            frames.append(df[df["symbol"] == symbol])
            continue
        other = forex_inverse(symbol)
        if other != symbol and other in present:
            inverted = _invert_quotes(df[df["symbol"] == other])
            inverted["symbol"] = symbol
            frames.append(inverted)
    if not frames:
        return df.iloc[0:0].reset_index(drop=True)
    return pd.concat(frames, ignore_index=True)


def _forex_to_usd(df: pd.DataFrame) -> pd.DataFrame:
    """Every pair quoted as dollars per unit of the other currency, named ``XXXUSD``.

    ``USDJPY`` at 158 becomes ``JPYUSD`` at 0.0063; a pair already ending in
    ``USD`` is left alone. High and low are swapped by the inversion, see
    :func:`_invert_quotes`.
    """
    if df.empty or "symbol" not in df.columns:
        return df
    flip = ~df["symbol"].astype(str).str.endswith("USD")
    if not flip.any():
        return df
    df = df.copy()
    inverted = _invert_quotes(df.loc[flip])
    inverted["symbol"] = inverted["symbol"].astype(str).str[3:] + "USD"
    df.loc[flip] = inverted
    return df


def _with_forex_inverse_names(universe: pd.DataFrame) -> pd.DataFrame:
    """The catalogue index, plus each forex pair under its other spelling.

    The loader answers ``JPYUSD`` from ``USDJPY`` (see
    :func:`_forex_resolve_directions`), so the index must route both spellings
    to ``Forex-Daily-Price``: ``get_pricing`` and the cost model look a bare
    name up there, and after the republication drops the 27 stubs from the
    index ``JPYUSD`` would otherwise be "no dataset found". A spelling the index
    already knows, under any repository, is never overridden.
    """
    if universe.empty or not {"symbol", "repo_id"}.issubset(universe.columns):
        return universe
    is_fx = universe["repo_id"].astype(str).str.split("/").str[-1] == FOREX_DAILY_DATASET
    fx = universe[is_fx]
    if fx.empty:
        return universe
    known = set(universe["symbol"].astype(str))
    alias = fx.assign(symbol=fx["symbol"].astype(str).map(forex_inverse))
    alias = alias[(alias["symbol"] != fx["symbol"].astype(str)) & ~alias["symbol"].isin(known)]
    alias = alias.drop_duplicates("symbol")
    if alias.empty:
        return universe
    return pd.concat([universe, alias], ignore_index=True)


class UnboundedMinuteLoadWarning(UserWarning):
    """A minute dataset was loaded without ``start``/``end``: every monthly
    shard is downloaded."""


# ``Stocks-1Min-Price``, ``Cryptocurrencies-1Min-Price``, ``Forex-1Min-Price``...
_MINUTE_DATASET = re.compile(r"-1min-", re.IGNORECASE)


def is_minute_dataset(path) -> bool:
    """True for the 1-minute bar datasets, stored as one parquet shard per month."""
    return bool(_MINUTE_DATASET.search(str(path).strip().rsplit("/", 1)[-1]))


def _warn_unbounded_minute(name: str, symbols) -> None:
    price = "adj_close" if name.lower().startswith("stocks-") else "close"
    scope = "every month" if symbols is not None else "every month of every symbol"
    warnings.warn(
        f"{name} is stored as one shard per month (Stocks-1Min-Price is ~75 GB): without "
        f"start/end, load_dataset downloads {scope} before returning. Bound the read so only "
        f"the months you need are downloaded, e.g. load_dataset({name!r}, symbols=['SPY'], "
        f"start='2024-01-01', end='2024-03-31', columns=[{price!r}, 'volume']).",
        UnboundedMinuteLoadWarning,
        # load_dataset, the prepared-data cache and the session lag (``session_lag``)
        # stand between this function and the caller
        stacklevel=5,
    )


def dataset_tables(path) -> dict:
    """``{table: number of files}`` of a dataset: the values ``split=`` takes.

    Read from the file list on the Hub; nothing is downloaded.
    """
    name = str(path).strip().removeprefix("paperswithbacktest/")
    index = _api_file_index(name)
    files = sorted(index[1]) if index is not None else _hub_snapshot(f"paperswithbacktest/{name}", _hub_token())[1]
    if not _generations.ALL_GENERATIONS.get():
        files = _layout.latest_release(files)
    return {table: len(paths) for table, paths in _layout.tables(files).items()}


def _load_dataset_uncacheable(arguments) -> bool:
    """The ``load_dataset`` calls the prepared-data cache leaves alone."""
    name = str(arguments.get("path")).strip().rsplit("/", 1)[-1]
    return (
        is_minute_dataset(name)
        or name.lower() == "options-daily-price"
        or _SHARD_WINDOW.get() is not None
        or _SUPERSET_READS.get()
    )


@_prepared.cached("load_dataset", skip=_load_dataset_uncacheable)
def load_dataset(
    path,
    symbols=None,
    adjust=True,
    extend=False,
    to_usd=True,
    rate_to_price=True,
    use_hf=False,
    start=None,
    end=None,
    columns=None,
    *,
    split="train",
    nominal=False,
    all_generations=False,
    keep_missing_symbols=False,
):
    """Load a PWB dataset as a pandas DataFrame.

    Parameters
    ----------
    path : str
        Dataset name, optionally prefixed with ``paperswithbacktest/``.
    symbols : str or list of str, optional
        Keep only these symbols. The filter is pushed down to each shard's
        read, so memory stays bounded to the matching rows. Universe names
        (``"sp500"``...) are resolved as before.
    adjust : bool
        Which prices of a daily price table come back under ``open``,
        ``high``, ``low`` and ``close``. On ``Stocks-Daily-Price`` **neither
        setting gives the price the stock traded at**: the table's two price
        columns are both back-adjusted for every later split.

        * ``True`` (default): ``adj_close``, adjusted for splits and
          dividends (a total-return series), under the name ``close``; the
          open, high and low are scaled by the same factor, and there is no
          ``adj_close`` column.
        * ``False``: the table's own ``open``/``high``/``low``/``close``,
          adjusted for splits but not for dividends, **and** ``adj_close``
          next to them. It is not an unadjusted price: AAPL on 2020-08-28 is
          124.81, for a share that traded at 499.23. Strategies rely on
          getting both columns from one read, so ``adj_close`` stays.

        For the price of the date, pass ``nominal=True``.
    extend, to_usd, rate_to_price : bool
        Post-processing of the daily price datasets. ``rate_to_price``
        turns the yields of ``Bonds-Daily-Price`` into zero-coupon prices,
        the TIPS real yields (``US5YT``...) included; see
        ``_convert_bond_rates_to_prices``.
    use_hf : bool
        Read from the Hugging Face Hub even when ``PWB_API_KEY`` is set.
    start, end : date-like, optional
        Inclusive window on the ``datetime`` column (the ``date`` column when
        there is none). Only the shards whose period intersects the window
        are downloaded -- a minute dataset is one shard per month -- and rows
        outside it are dropped inside the parquet read. A bare date covers the
        whole day: ``end="2024-03-31"`` keeps every bar of 31 March. A bound
        with a time (``"2024-03-15 09:30"``) is compared with the stored naive
        timestamps as written.
    columns : list of str, optional
        Read only these columns, plus the keys the table has (``symbol``,
        ``date``/``datetime``). For the minute datasets the read never
        materialises the other columns. An unknown column is an error.

    split : str, optional
        The table to read, for a dataset that holds several: ``"daily"``,
        ``"contracts"`` or ``"continuous"`` of ``Futures-Daily-Price``,
        ``"legacy/futures_only"`` of ``Futures-Weekly-CommitmentsOfTraders``.
        ``dataset_tables(path)`` lists them. Without it, a dataset of one table
        is read whatever its files are called, and a dataset of several raises
        ``SeveralTablesError`` with their names. ``Stocks-Daily-SecurityMaster``
        still returns its three tables in one frame, with a
        ``MixedTablesWarning``; ``split="data"`` reads the tickers alone.
    nominal : bool, optional
        ``Stocks-Daily-Price`` only: add ``nominal_open``, ``nominal_high``,
        ``nominal_low`` and ``nominal_close``, the prices the stock traded at
        on the date (the split-adjusted prices times the
        ``Stocks-Daily-Splits`` ratios dated after it; see
        :mod:`pwb.datasets.nominal`). What a filter or a sort on a price
        *level* must read. The other columns are those ``adjust`` gives.

    all_generations : bool, optional
        Some datasets (the World Model tables) publish a whole new copy of
        the table at each build and keep the earlier ones; only the current
        one, named by the repository's ``manifest.json``, is read. ``True``
        reads every generation: a row is then repeated once per generation it
        belongs to, told apart by the ``vintage`` column. Point-in-time reads
        do not need it (``known_at`` is in each generation); it is for
        comparing builds. To replay one build, pin the dataset revision.
    keep_missing_symbols : bool, optional
        Rows without a ``symbol`` (a filing matched to no ticker, a bond, a
        private company) are left out by default, with a
        ``MissingSymbolWarning`` that counts them. ``True`` returns them, with
        ``None`` as symbol. A table where no row has a symbol is always
        returned whole. A ``symbols`` filter excludes them in either case.

    Without ``start``, ``end`` and ``columns`` the behaviour is unchanged. A
    minute dataset loaded without ``start``/``end`` still loads, but warns
    (``UnboundedMinuteLoadWarning``): it downloads every month, ~75 GB for
    ``Stocks-1Min-Price``. An intraday strategy should bound its read::

        bars = load_dataset("Stocks-1Min-Price", symbols=["SPY", "QQQ"],
                            start="2024-01-01", end="2024-03-31",
                            columns=["adj_open", "adj_close", "volume"])
    """
    if str(path).strip().rsplit("/", 1)[-1].lower() == "options-daily-price" and (
        # its small tables, ``contracts`` and ``open_interest``, are loaded by name
        not re.fullmatch(r"[a-z_]+", str(split)) or _layout.DEFAULT_SPLIT.startswith(str(split))
    ):
        # ~560 M rows, ~20 GB: this function downloads every shard before it
        # filters, which is how Stocks-1Min-Price filled a disk on 2026-11-05.
        # Compared without case: the Hub resolves "options-daily-price" to the
        # same repository, and an exact match let that spelling through.
        raise ValueError(
            "Options-Daily-Price is not loaded whole: use "
            "pwb.datasets.load_option_chain(underlyings, start, end, columns=...), "
            "which downloads only the chains and months asked for."
        )

    if isinstance(path, str):
        path = path.removeprefix("paperswithbacktest/")
    pwb_api_key = _get_pwb_api_key()

    if isinstance(columns, str):
        columns = [columns]
    if columns is not None:
        columns = list(columns)
    # The shards ``get_pricing`` picked for this read, if it is one of its
    # own (see ``_pricing_shard_window``). Consumed here, so that a load made
    # from inside this one -- the forex table behind ``to_usd``, the proxies
    # behind ``extend`` -- reads every shard as before.
    shard_window = _SHARD_WINDOW.get()
    if shard_window is not None:
        _SHARD_WINDOW.set(None)
    window = _Window(start, end) if start is not None or end is not None else None
    if window is None and is_minute_dataset(path):
        _warn_unbounded_minute(str(path).strip().rsplit("/", 1)[-1], symbols)
    # The daily price tables are post-processed below (adjustment, currency,
    # direction of forex pairs) from their full set of price columns, so
    # ``columns`` selects among the result instead of the read.
    read_columns = None if path in DAILY_PRICE_DATASETS else columns
    # Passed on only when asked for, so a loader replaced in a test or a
    # wrapper keeps the signature it has always had.
    bounds = {}
    if read_columns is not None:
        bounds["columns"] = read_columns
    if window is not None:
        bounds["window"] = window
        shard_window = None
    if keep_missing_symbols:
        bounds["keep_missing_symbols"] = True

    # Resolve the symbol filter up front (on a copy, so the caller's list is
    # never mutated) so it can be pushed down to the per-shard parquet reads
    # instead of concatenating every shard in memory and filtering afterwards.
    if isinstance(symbols, str):
        symbols = [symbols]  # 29 callers pass the bare string, so honour it

    symbol_filter = None
    pit_top_n = None
    pit_only = None
    if isinstance(symbols, list):
        symbol_filter, pit_top_n, pit_added, explicit = _resolve_universe(symbols)
        pit_only = pit_added - explicit

    # A forex pair is read under both spellings: the table keeps one per pair
    # and the caller may name the other (see _forex_resolve_directions).
    read_filter = symbol_filter
    if path == FOREX_DAILY_DATASET:
        read_filter = _forex_widen_filter(symbol_filter)

    # The shard window reaches the loader through a context variable rather
    # than an argument, for the same reason as ``bounds``; a loader that
    # ignores it reads every shard, and ``get_pricing`` cuts the dates anyway.
    loader_token = _LOADER_SHARD_WINDOW.set(shard_window)
    generations_token = _generations.ALL_GENERATIONS.set(bool(all_generations))
    missing = [0]
    missing_token = _MISSING_SYMBOLS.set(missing)
    try:
        if pwb_api_key and not use_hf:
            df = _load_dataset_from_pwb(path, split=split, pwb_api_key=pwb_api_key, symbols=read_filter, **bounds)
        else:
            hf_token = os.getenv("HF_ACCESS_TOKEN")
            if not hf_token:
                raise ValueError("Set PWB_API_KEY or HF_ACCESS_TOKEN to load datasets.")
            df = _load_dataset_from_hf(path, split=split, hf_token=hf_token, symbols=read_filter, **bounds)
    finally:
        _MISSING_SYMBOLS.reset(missing_token)
        _generations.ALL_GENERATIONS.reset(generations_token)
        _LOADER_SHARD_WINDOW.reset(loader_token)

    if missing[0] and symbol_filter is None:
        warnings.warn(
            f"{path}: {missing[0]:,} of the {missing[0] + len(df):,} rows read have no symbol and are left "
            "out; pass keep_missing_symbols=True to get them.",
            MissingSymbolWarning,
            stacklevel=4,  # past the prepared-data cache and the session lag
        )

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])

    # Safety net: the reads above already push the symbol filter down, but keep a
    # post-filter so the result is identical regardless of the shard column layout.
    if read_filter is not None:
        if "symbol" in df.columns:
            df = df[df["symbol"].isin(read_filter)].copy()
        if "symbols" in df.columns:
            symbol_set = set(read_filter)
            df = df[
                df["symbols"].apply(lambda cell: _symbols_overlap(cell, symbol_set))
            ].copy()

    # The load above widened to every name that ever belonged to the universe.
    # This is the pass that keeps each one to the dates it actually belonged;
    # the names the caller asked for by itself are not its business.
    if pit_top_n is not None:
        from .pit_universe import apply_pit_membership

        df = apply_pit_membership(df, *pit_top_n, only=pit_only)

    if path == FOREX_DAILY_DATASET:
        df = _forex_resolve_directions(df, symbol_filter, to_usd=to_usd)

    if path == "Universe-Daily-Price":
        df = _with_forex_inverse_names(df)

    if nominal:
        if path != STOCKS_DAILY_DATASET:
            raise ValueError(
                f"nominal=True: nominal prices exist for {STOCKS_DAILY_DATASET} only "
                f"(the split table is a table of stocks), not for {path!r}"
            )
        # From the split-adjusted columns, before ``adjust`` replaces them with
        # the dividend-adjusted ones.
        # The last bar of each symbol bounds its splits (see
        # pwb.datasets.nominal): when nothing cut the dates, it is in the frame.
        whole = window is None and shard_window is None and pit_top_n is None
        last_bars = (pd.to_datetime(df["date"]).groupby(df["symbol"].astype(str)).max()
                     if whole and len(df) else None)
        df = nominal_price(df, assume_split_adjusted=True, last_bars=last_bars)

    if path in DAILY_PRICE_DATASETS:
        if adjust and "adj_close" in df.columns:
            adj_factor = df["adj_close"] / df["close"]
            df["adj_open"] = df["open"] * adj_factor
            df["adj_high"] = df["high"] * adj_factor
            df["adj_low"] = df["low"] * adj_factor
            df.drop(columns=["open", "high", "low", "close"], inplace=True)
            df.rename(
                columns={
                    "adj_open": "open",
                    "adj_high": "high",
                    "adj_low": "low",
                    "adj_close": "close",
                },
                inplace=True,
            )
        # adjust=False: the table's split-adjusted open/high/low/close, and
        # adj_close kept next to them. Until 0.2.1 this branch called
        # ``df.drop(columns=["adj_close"])`` without keeping the result, so
        # adj_close always stayed; 38 published strategies read both columns
        # from one ``adjust=False`` load (a dividend yield, a total return next
        # to a price), so the behaviour is kept and the dead line removed.

    if path in DAILY_PRICE_DATASETS and (extend and path == "ETFs-Daily-Price"):
        df = __extend_etfs(df)

    if path in DAILY_PRICE_DATASETS and to_usd:
        if path == FOREX_DAILY_DATASET:
            df = _forex_to_usd(df)
        elif path == "Indices-Daily-Price":
            df = _indices_to_usd(df, symbol_filter)

    if path in DAILY_PRICE_DATASETS and rate_to_price and path == "Bonds-Daily-Price":
        df = _convert_bond_rates_to_prices(df)

    if columns is not None and read_columns is None:
        unknown = [c for c in columns if c not in df.columns]
        if unknown:
            raise ValueError(f"unknown columns {unknown}; the dataset has {list(df.columns)}")
        keys = [c for c in _KEY_COLUMNS if c in df.columns]
        df = df[list(dict.fromkeys(keys + columns))]

    return df


def _indices_to_usd(df: pd.DataFrame, requested=None) -> pd.DataFrame:
    """Every index level in dollars; see :mod:`pwb.datasets.index_currencies`."""
    if df.empty or "symbol" not in df.columns:
        return df
    currencies = needed_currencies(df["symbol"].unique())
    if currencies:
        # Asked for under the XXXUSD spelling: with to_usd=True the forex
        # loader serves the long series whatever the stored spelling.
        df_forex = load_dataset(
            FOREX_DAILY_DATASET,
            symbols=[f"{ccy}USD" for ccy in currencies],
            to_usd=True,
            columns=["open", "high", "low", "close"],
        )
    else:
        df_forex = None
    return convert_indices_to_usd(df, df_forex, requested=requested)


#: The maturity a ``Bonds-Daily-Price`` symbol encodes: ``US10Y``, ``US3M``, and
#: the inflation-indexed (TIPS) real yields ``US5YT``, ``US10YT``, ``US30YT``,
#: whose trailing ``T`` the pattern before 0.1.54 did not read -- they were left
#: as yields in percent, a "price" that goes through zero (US5YT -1.97 in 2021).
_BOND_MATURITY = re.compile(r"(\d+)([YM])(T?)$")


class UnconvertedBondRateWarning(UserWarning):
    """A ``Bonds-Daily-Price`` symbol whose maturity cannot be read stayed a yield."""


def _convert_bond_rates_to_prices(df: pd.DataFrame, face_value: float = 100.0) -> pd.DataFrame:
    """Convert bond yields (in percent) to zero-coupon prices, in place.

    The stored series are yields in percent. A symbol that encodes its maturity
    -- ``US10Y``, ``US2Y``, ``US3M``, and the real yields of inflation-indexed
    bonds ``US5YT``/``US10YT``/``US30YT`` -- becomes the price of a zero-coupon
    bond of that maturity, ``face_value / (1 + y) ** tau``. For a ``...T``
    series that is the *real* price of an inflation-indexed zero: it exceeds
    ``face_value`` when the real yield is negative, and its return carries
    neither the coupon (like every series here) nor the inflation accretion of
    the principal.

    Rows whose symbol encodes no maturity are left as yields and named in an
    ``UnconvertedBondRateWarning``: a yield traded as a price is a series that
    can go through zero.

    Assumes columns: ['symbol', 'open', 'high', 'low', 'close'].
    """
    if df.empty or "symbol" not in df.columns:
        return df
    m = df["symbol"].astype(str).str.extract(_BOND_MATURITY)  # number, unit, real
    num = pd.to_numeric(m[0], errors="coerce")
    unit = m[1]

    years = pd.Series(np.nan, index=df.index, dtype="float64")
    years[unit == "Y"] = num[unit == "Y"]
    years[unit == "M"] = num[unit == "M"] / 12.0

    mask = years.notna() & (years > 0)
    if not mask.all():
        left = sorted(df.loc[~mask, "symbol"].astype(str).unique())
        warnings.warn(
            f"Bonds-Daily-Price: no maturity readable in {left}; these rows stay "
            "yields in percent, not prices (rate_to_price could not convert them)",
            UnconvertedBondRateWarning,
            stacklevel=4,
        )
    if not mask.any():
        return df

    y = years[mask]
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            continue
        r = df.loc[mask, col] / 100.0  # percent -> fraction
        df.loc[mask, col] = face_value / (1.0 + r) ** y

    return df


# The name before 0.1.54, kept for callers that reached for it.
__convert_bond_rates_to_prices = _convert_bond_rates_to_prices


#: ``{ETF: [dataset, proxy]}``: the history ``extend=True`` splices in front of
#: an ETF, scaled to its first common close (see ``__extend_etfs``).
_ETF_PROXIES = {
        "AGG": ["Bonds-Daily-Price", "US10Y"],
        "EPP": ["Indices-Daily-Price", "HSI"],
        "EWA": ["Indices-Daily-Price", "AS30"],  # Australia
        "EWO": ["Indices-Daily-Price", "ATX"],  # Austria
        "EWK": ["Indices-Daily-Price", "BEL20"],  # Belgium
        "EWZ": ["Indices-Daily-Price", "IBOV"],  # Brazil
        "EWC": ["Indices-Daily-Price", "SPTSX"],  # Canada
        "FXI": ["Indices-Daily-Price", "SSE50"],  # China
        "EWQ": ["Indices-Daily-Price", "CAC"],  # France
        "EWG": ["Indices-Daily-Price", "DAX"],  # Germany
        "EWH": ["Indices-Daily-Price", "HSI"],  # Hong Kong
        "EWI": ["Indices-Daily-Price", "FTSEMIB"],  # Italy
        "EWJ": ["Indices-Daily-Price", "NKY"],
        "EWM": ["Indices-Daily-Price", "FBMKLCI"],  # Malaysia
        "EWW": ["Indices-Daily-Price", "MEXBOL"],  # Mexico
        "EWN": ["Indices-Daily-Price", "AEX"],  # Netherlands
        "EWS": ["Indices-Daily-Price", "FSSTI"],  # Singapore
        "EZA": ["Indices-Daily-Price", "TOP40"],  # South Africa
        "EWP": ["Indices-Daily-Price", "IBEX"],  # Spain
        "EWD": ["Indices-Daily-Price", "OMX"],  # Sweden
        "EWL": ["Indices-Daily-Price", "SMI"],  # Switzerland
        "EWT": ["Indices-Daily-Price", "TWSE"],  # Taiwan
        "EWU": ["Indices-Daily-Price", "UKX"],  # United Kingdom
        "GLD": ["Commodities-Daily-Price", "GC1"],
        "GSG": ["Commodities-Daily-Price", "GC1"],
        "IEF": ["Bonds-Daily-Price", "US10Y"],
        "IEV": ["Indices-Daily-Price", "SX5E"],
        "IWB": ["Indices-Daily-Price", "SPX"],
        "QQQ": ["Indices-Daily-Price", "NDX"],
        "SHY": ["Bonds-Daily-Price", "US1Y"],
        "SPY": ["Indices-Daily-Price", "SPX"],
        "THD": ["Indices-Daily-Price", "SET50"],  # Thailand
        "USO": ["Commodities-Daily-Price", "CL1"],
}


def __extend_etfs(df_etfs):

    mapping = _ETF_PROXIES
    symbols = df_etfs.symbol.unique()
    mapping = {k: v for k, v in mapping.items() if k in symbols}

    # Nothing to extend → just return the input
    if not mapping:
        return df_etfs.copy()

    # ------------------------------------------------------------------ step 2
    grouped = defaultdict(list)  # {path: [proxy1, proxy2, ...]}
    for _, (path, proxy) in mapping.items():
        grouped[path].append(proxy)

    # Load each dataset only if there's at least one proxy symbol
    other_frames = []
    for path, proxies in grouped.items():
        if proxies:  # skip empty lists
            other_frames.append(load_dataset(path, proxies, to_usd=True))

    # If no proxy data could be loaded, fall back to raw ETF data
    if not other_frames:
        return df_etfs.copy()

    df_others = pd.concat(other_frames, ignore_index=True)

    # ------------------------------------------------------------------ step 3
    frames = []
    for etf, (__, proxy) in mapping.items():
        etf_data = df_etfs[df_etfs["symbol"] == etf]
        proxy_data = df_others[df_others["symbol"] == proxy]

        if etf_data.empty or proxy_data.empty:
            frames.append(etf_data)  # keep raw ETF if proxy missing
            continue

        # Find first overlapping date
        first_common = etf_data.loc[
            etf_data["date"].isin(proxy_data["date"]), "date"
        ].min()
        if pd.isna(first_common):
            frames.append(etf_data)  # no overlap → keep raw ETF
            continue

        # Compute adjustment factor on that date
        k = (
            etf_data.loc[etf_data["date"] == first_common, "close"].iloc[0]
            / proxy_data.loc[proxy_data["date"] == first_common, "close"].iloc[0]
        )

        # Scale proxy history before the overlap
        hist = proxy_data[proxy_data["date"] < first_common].copy()
        hist[["open", "high", "low", "close"]] *= k
        hist["symbol"] = etf

        # Combine proxy history + actual ETF data
        frames.append(pd.concat([hist, etf_data]))

    # Add ETFs that were never in the mapping
    untouched = set(symbols) - set(mapping)
    frames.append(df_etfs[df_etfs["symbol"].isin(untouched)])

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )


ALLOWED_FIELDS = {"open", "high", "low", "close", "volume", *NOMINAL_COLUMNS.values()}


# Which repository a bare ticker resolves to when ``Universe-Daily-Price`` lists
# it in several, first match wins. ``Universe-Daily-Price`` carries one row per
# (symbol, repo_id) and no preference, and until 2026-10-18 the reader took the
# last row -- which is ``Stocks-Daily-Price`` by alphabetical accident. That was
# harmless while the stock feed held stocks only. Since the vendor merge of
# 2026-10-11 it also holds every US-listed ETF and the 2024-25 crypto ETFs, so
# the index regenerated on 2026-10-17 sent 6 229 bare tickers to the stock feed:
# 5 155 ETFs, 1 058 crypto. Measured on the published strategies: 816 of them
# name a bare ETF ticker -- SPY 484, TLT 128, IEF 123, GLD 105, IWM 104, QQQ 92 --
# and for each the series now started on 2003-09-10 (the first vendor session)
# instead of 1993 for SPY, 1999 for QQQ, 2002 for TLT, and ``__extend_etfs``'
# proxies (SPY <- SPX, GLD <- GC1 ...) no longer applied, since they act on the
# ETF feed alone.
#
# The ETF feed goes first: it holds nothing but ETFs, is adjusted for total
# return, and is the longer history. Stocks stay ahead of everything else, which
# is what the last-row rule always did: a ticker that is both a stock and a
# coin -- ABT, CAKE, STX, LTC, DASH, SOL, LINK -- is used as the stock by 583
# published strategies against 463 crypto-themed ones, and the ``.CRP``,
# ``.IDX`` suffixes exist for the rest.
#
# The three repositories at the tail hold what the US equity feed used to mix
# into ``Stocks-Daily-Price`` -- preferred shares, warrants / rights / units,
# and structured products (ETNs excepted, which stay ETFs) -- sorted upstream
# by instrument type since the split of 2026-11. A ticker that changed class
# over its life (a SPAC unit that became a common stock, a preferred whose
# ticker was later reused) can sit in two of these feeds at once; the stock
# reading wins, which is also what an untyped symbol defaults to upstream.
_BARE_SYMBOL_PRIORITY = (
    "ETFs-Daily-Price",
    "Stocks-Daily-Price",
    "Indices-Daily-Price",
    "Cryptocurrencies-Daily-Price",
    "Bonds-Daily-Price",
    "Commodities-Daily-Price",
    "Forex-Daily-Price",
    "Preferreds-Daily-Price",
    "Warrants-Daily-Price",
    "StructuredProducts-Daily-Price",
)


def _bare_symbol_routes(universe: pd.DataFrame) -> dict:
    """``{symbol: repo_id}`` from the index, one repository per bare ticker.

    Ties are broken by ``_BARE_SYMBOL_PRIORITY``; a repository the list does
    not know sorts after every one it does, so a new feed cannot silently
    capture a ticker.
    """
    rank = {name: i for i, name in enumerate(_BARE_SYMBOL_PRIORITY)}
    frame = universe[["symbol", "repo_id"]].dropna().copy()
    frame["_rank"] = [
        rank.get(str(r).split("/")[-1], len(rank)) for r in frame["repo_id"]
    ]
    frame = frame.sort_values(["symbol", "_rank"], kind="stable")
    frame = frame.drop_duplicates("symbol", keep="first")
    return dict(zip(frame["symbol"], frame["repo_id"]))


# A ticker that both the ETF feed and the stock feed carry is not settled by
# the priority above: the index regenerated on 2026-11-02 lists 1 459 of them,
# and since that day the ETF reading has won every one. For 878 the two feeds
# hold the same series (an ETF the stock feed still carries), so the choice is
# moot. The rest are a ticker reused by two instruments, and "ETF first" then
# hands a strategy a fund it never asked for: bare ``META`` -- named in 518
# published strategies, rank 4 of the liquid universe since 2022 -- became a
# thematic ETF quoted 148 sessions in 2021-22 at 12-15 dollars, in place of
# the stock quoted since 2012; ``BNY``, ``CALY``, ``FB``, ``TOT`` likewise.
# Swapping the order would only move the error to ``HYG``, ``GDX``, ``VEA``,
# live ETFs whose ticker a stock carried for a few weeks in 2003-04.
#
# So between these two feeds the series that covers the requested window wins:
# the most sessions between ``start_date`` and ``end_date``, a tie going to the
# priority above. A name the point-in-time universe brought in never reaches
# this point: the universe is built from US common stocks.
_ARBITRATED_REPOS = ("ETFs-Daily-Price", "Stocks-Daily-Price")

# Two feeds of one ticker quote one instrument when they trade on the same
# sessions -- nine in ten of the sessions either carries -- or, failing that,
# when their closes agree where they meet (a median gap under 2 % in log
# terms). The session test is the one that matters: 862 of the 1 459 pairs are
# a fund the stock feed still carries, and 18 of them differ by a split or
# total-return adjustment that the price test alone would read as two
# instruments. A reused ticker does not share sessions: ``BNY`` the fund and
# ``BNY`` the bank overlap on 6 170 of 13 480 sessions, ``META`` on 148 of 3 627.
_SAME_SERIES_SESSIONS = 0.9
_SAME_SERIES_LOG_GAP = 0.02
# One instrument in both feeds: the ETF copy is kept while it has at least this
# share of the stock copy's sessions in the window. The stock feed routinely
# runs a few sessions past the ETF feed; that alone must not move a fund.
_SAME_SERIES_COVERAGE = 0.95


def _arbitrated_symbols(universe: pd.DataFrame) -> frozenset:
    """Bare tickers the index lists under every repository of ``_ARBITRATED_REPOS``."""
    frame = universe[["symbol", "repo_id"]].dropna()
    repos = frame["repo_id"].astype(str).str.split("/").str[-1]
    frame = frame[repos.isin(_ARBITRATED_REPOS)]
    counts = frame.drop_duplicates().groupby("symbol")["repo_id"].nunique()
    return frozenset(counts[counts >= len(_ARBITRATED_REPOS)].index.astype(str))


def _same_series(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """True when two feeds of one ticker quote the same instrument."""
    left = a.drop_duplicates("date").set_index("date")["close"]
    right = b.drop_duplicates("date").set_index("date")["close"]
    union = left.index.union(right.index)
    common = left.index.intersection(right.index)
    if len(union) and len(common) / len(union) >= _SAME_SERIES_SESSIONS:
        return True
    both = pd.concat([left, right], axis=1, join="inner").dropna()
    both = both[(both.iloc[:, 0] > 0) & (both.iloc[:, 1] > 0)]
    if both.empty:
        return False
    gap = np.abs(np.log(both.iloc[:, 0].astype(float) / both.iloc[:, 1].astype(float)))
    return bool(np.median(gap) < _SAME_SERIES_LOG_GAP)


def _arbitrate_collisions(frames: dict, contested, start_date, end_date) -> dict:
    """Keep, for each contested ticker, the one feed that covers the window.

    ``frames`` maps a repository name to its loaded long frame. Every contested
    ticker was loaded from each repository of ``_ARBITRATED_REPOS``; the rows
    of the losing feed are dropped here, before the frames are concatenated
    (two feeds under one name would otherwise be averaged by the pivot).
    Returns the frames, filtered.
    """
    if not contested:
        return frames
    # ``None`` leaves that side of the window open, as ``df.loc[None:None]``
    # does below; ``pd.Timestamp(None)`` is NaT, which no session is between,
    # and would hand every collision to the ETF feed on a 0-0 tie.
    start = pd.Timestamp.min if start_date is None else pd.Timestamp(start_date)
    end = pd.Timestamp.max if end_date is None else pd.Timestamp(end_date)
    rank = {name: i for i, name in enumerate(_BARE_SYMBOL_PRIORITY)}
    drop = {repo: set() for repo in frames}
    for sym in sorted(contested):
        parts = {}
        for repo in _ARBITRATED_REPOS:
            frame = frames.get(repo)
            if frame is None or frame.empty:
                continue
            rows = frame[frame["symbol"].astype(str) == sym]
            if not rows.empty:
                rows = rows.assign(date=pd.to_datetime(rows["date"]))
                parts[repo] = rows
        if len(parts) < 2:
            continue  # only one feed has rows: nothing to choose
        etf, stock = (parts[repo] for repo in _ARBITRATED_REPOS)
        same = _same_series(etf, stock)
        sessions = {
            repo: int(rows["date"].between(start, end).sum()) for repo, rows in parts.items()
        }
        if same:
            # One fund in both feeds: the ETF feed's copy is the adjusted one,
            # and the one ``__extend_etfs`` extends -- as long as it covers the
            # window. 64 of the pairs are a closed-end fund or a REIT that the
            # ETF feed only carries from 2020-22 while the stock feed has it
            # since 1980-2006 (DHC, named in 23 strategies, NXDT, STEW, BRW):
            # the ETF copy would cut decades off the history.
            etf_repo, stock_repo = _ARBITRATED_REPOS
            if sessions[etf_repo] >= _SAME_SERIES_COVERAGE * sessions[stock_repo]:
                winner = etf_repo
            else:
                winner = stock_repo
        else:
            winner = min(parts, key=lambda repo: (-sessions[repo], rank.get(repo, len(rank))))
        for repo in parts:
            if repo != winner:
                drop[repo].add(sym)
        loser = next(repo for repo in parts if repo != winner)
        if sessions[loser] and not same:
            kind = {"ETFs-Daily-Price": "ETF", "Stocks-Daily-Price": "STK"}
            print(
                f"Warning: '{sym}' names two instruments in the window: "
                f"{winner} ({sessions[winner]} sessions, used) and "
                f"{loser} ({sessions[loser]} sessions, ignored). "
                f"Pass '{sym}.{kind[loser]}' for the other one, "
                f"or '{sym}.{kind[winner]}' to make this choice explicit."
            )
    out = {}
    for repo, frame in frames.items():
        if drop.get(repo):
            frame = frame[~frame["symbol"].astype(str).isin(drop[repo])]
        out[repo] = frame
    return out


# A reused ticker is published one instrument per name since the price sort of
# 2026-11 (data-api #55): the instrument that traded under the ticker last
# keeps it bare, each earlier one is ``<TICKER>_<YYYYMMDD>`` -- the last day it
# traded under the ticker (``ASO`` is Academy Sports since 2020,
# ``ASO_20061103`` AmSouth Bancorporation). A strategy written before that
# names the bare ticker for the instrument of its own window: ``FB`` for
# Facebook in 2015 would otherwise load the buffer ETF that took the ticker in
# 2025 -- no row in the window, and no error. So a bare ticker is resolved by
# window: of the instruments that traded under it, the one with the most
# sessions in [start_date, end_date] is loaded, under the bare name the
# strategy asked for, with a warning naming it. Two instruments are never
# stitched together; naming a dated symbol explicitly bypasses all of this.
_DATED_NAME = re.compile(r"^(?P<ticker>.+)_(?P<day>\d{8})$")


def _dated_names(universe: pd.DataFrame) -> dict:
    """``{bare ticker: [dated names]}`` from the index."""
    out = defaultdict(set)
    for sym in universe["symbol"].dropna().astype(str):
        match = _DATED_NAME.match(sym)
        if match:
            out[match.group("ticker")].add(sym)
    return {k: sorted(v) for k, v in out.items()}


def _reused_groups_disjoint(reused: dict) -> bool:
    """Whether no name (a candidate or the bare ticker itself) belongs to two groups.

    Then the groups do not see each other: a group only drops or renames rows
    of its own names, into its own bare ticker, so the order in which the
    sequential loop takes them changes nothing.
    """
    seen = set()
    for bare, names in reused.items():
        touched = set(names) | {bare}
        if touched & seen:
            return False
        seen |= touched
    return True


def _resolve_reused_tickers(frames: dict, reused: dict, start_date, end_date) -> dict:
    """Keep, for each reused bare ticker, the one instrument that covers the window.

    ``reused`` maps the bare ticker to the names loaded for it (itself, when the
    index has it, and its dated names). The winner's rows are renamed to the
    bare ticker; the other candidates' rows are dropped.

    One pass over each frame, whatever the number of reused tickers: the
    sequential loop (``_resolve_reused_tickers_sequential``) converted, compared
    and copied the whole panel once per reused ticker -- 620 to 1 450 s, half
    the run, for the strategies that load 2 700 names or more (A3, 23 Nov 2026).
    The result is the loop's, frame for frame, including what it did to the
    ``symbol`` column (converted to ``str`` in every frame still holding rows
    when a winner is renamed) and to the frames it emptied (left alone after).
    When two groups share a name the loop's order matters, and the loop runs.
    """
    if not reused:
        return frames
    if not _reused_groups_disjoint(reused):
        return _resolve_reused_tickers_sequential(frames, reused, start_date, end_date)
    start = pd.Timestamp.min if start_date is None else pd.Timestamp(start_date)
    end = pd.Timestamp.max if end_date is None else pd.Timestamp(end_date)
    wanted = list({name for names in reused.values() for name in names})

    # The rows of every candidate name, frame by frame: one conversion and one
    # membership test per frame.
    live = []
    for repo, frame in frames.items():
        if frame is None or frame.empty:
            continue
        sym = frame["symbol"].astype(str)
        hit = sym.isin(wanted).to_numpy()
        live.append((repo, frame, sym, hit))

    # spans[bare][name] as the loop computed it: from the last frame that holds
    # rows of the name, its rows in frame order; keys inserted frame by frame
    # in the order of ``names`` (the warning lists the other instruments so).
    spans = {bare: {} for bare in reused}
    for _, frame, sym, hit in live:
        if not hit.any():
            continue
        positions = np.flatnonzero(hit)
        by_name = pd.Series(positions).groupby(sym.to_numpy()[positions], sort=False).indices
        dates = frame["date"]
        for bare, names in reused.items():
            for name in names:
                where = by_name.get(name)
                if where is None:
                    continue
                days = pd.to_datetime(dates.iloc[positions[where]])
                spans[bare][name] = (int(((days >= start) & (days <= end)).sum()),
                                     days.min(), days.max())

    steps = []  # (losers, best, bare) of each group with rows, in the loop's order
    for bare, names in reused.items():
        found = spans[bare]
        if not found:
            continue
        # The loop filled ``spans`` name by name inside each frame; the order of
        # its keys only breaks ties, and the key below has none.
        best = max(found, key=lambda n: (found[n][0], n == bare, n))
        losers = [n for n in found if n != best]
        steps.append((losers, best, bare))
    if not steps:
        return frames

    group_of = {}
    for index, (losers, _, _) in enumerate(steps):
        for name in losers:
            group_of[name] = index
    renamed_at = [index for index, (_, best, bare) in enumerate(steps) if best != bare]
    renames = {best: bare for _, best, bare in steps if best != bare}
    every_loser = list(group_of)
    for repo, frame, sym, _ in live:
        gone = sym.isin(every_loser).to_numpy()
        kept = frame[~gone].copy()
        if renamed_at:
            # The loop renames in a frame only while it still has rows: up to
            # (and including) the step that drops its last one.
            emptied_at = len(steps)
            if gone.all():
                emptied_at = max(group_of[name] for name in pd.unique(sym.to_numpy()[gone]))
            if renamed_at[0] <= emptied_at:
                ksym = kept["symbol"].astype(str)
                kept["symbol"] = ksym.where(~ksym.isin(list(renames)), ksym.map(renames))
        frames[repo] = kept

    for losers, best, bare in steps:
        found = spans[bare]
        if best != bare or any(found[n][0] for n in losers):
            def describe(n):
                count, first, last = found[n]
                return f"'{n}' ({first:%Y-%m-%d}..{last:%Y-%m-%d}, {count} sessions in the window)"
            others = "; ".join(describe(n) for n in losers) or "none"
            loaded_as = f", loaded as '{bare}'" if best != bare else ""
            print(
                f"Warning: '{bare}' named several instruments over time; for this window it "
                f"resolves to {describe(best)}{loaded_as}. Other instruments under '{bare}': "
                f"{others}. Instruments are never stitched; name one explicitly to choose it."
            )
    return frames


def _resolve_reused_tickers_sequential(frames: dict, reused: dict, start_date, end_date) -> dict:
    """One reused ticker after the other: the implementation up to 0.1.54, kept for
    the cases ``_resolve_reused_tickers`` cannot do in one pass (see there).

    Keep, for each reused bare ticker, the one instrument that covers the window.

    ``reused`` maps the bare ticker to the names loaded for it (itself, when the
    index has it, and its dated names). The winner's rows are renamed to the
    bare ticker; the other candidates' rows are dropped.
    """
    if not reused:
        return frames
    start = pd.Timestamp.min if start_date is None else pd.Timestamp(start_date)
    end = pd.Timestamp.max if end_date is None else pd.Timestamp(end_date)
    for bare, names in reused.items():
        spans = {}
        for frame in frames.values():
            if frame is None or frame.empty:
                continue
            sym = frame["symbol"].astype(str)
            for name in names:
                rows = frame.loc[sym == name, "date"]
                if rows.empty:
                    continue
                days = pd.to_datetime(rows)
                spans[name] = (int(((days >= start) & (days <= end)).sum()),
                               days.min(), days.max())
        if not spans:
            continue
        best = max(spans, key=lambda n: (spans[n][0], n == bare, n))
        losers = [n for n in spans if n != best]
        for repo, frame in list(frames.items()):
            if frame is None or frame.empty:
                continue
            sym = frame["symbol"].astype(str)
            frame = frame[~sym.isin(losers)].copy()
            if best != bare:
                sym = frame["symbol"].astype(str)
                frame["symbol"] = sym.where(sym != best, bare)
            frames[repo] = frame
        if best != bare or any(spans[n][0] for n in losers):
            def describe(n):
                count, first, last = spans[n]
                return f"'{n}' ({first:%Y-%m-%d}..{last:%Y-%m-%d}, {count} sessions in the window)"
            others = "; ".join(describe(n) for n in losers) or "none"
            loaded_as = f", loaded as '{bare}'" if best != bare else ""
            print(
                f"Warning: '{bare}' named several instruments over time; for this window it "
                f"resolves to {describe(best)}{loaded_as}. Other instruments under '{bare}': "
                f"{others}. Instruments are never stitched; name one explicitly to choose it."
            )
    return frames


class _Routes(dict):
    """A read-only record carried in ``DataFrame.attrs``: copied by reference.

    pandas deep-copies ``attrs`` into the result of most operations; a strategy
    that runs a thousand of them on the panel should not copy two thousand
    routes each time.
    """

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _routes_in_panel(routes: dict, symbols) -> "_Routes":
    """``routes`` cut to the columns the final panel holds.

    The routing before the load names every candidate a bare ticker was read
    under: a reused ticker's dated names (``HYG_20040511`` routed to
    ``StructuredProducts-Daily-Price``) and the losers of an ETF/stock
    collision. Their rows are dropped or renamed to the bare ticker, so no
    column carries them; left in the routes, they made ``margin="auto"`` read
    a 100 % ETF panel as mixed and run it on the cash account (0.2.8, mamf).
    """
    keep = set(symbols)
    out = _Routes()
    for name, repo_id in routes.items():
        if name in keep:
            out[name] = repo_id
    return out


def _loaded_routes(grouped: dict, loaded: dict, resolved: set) -> dict:
    """``{symbol: repository}`` -- where each column of ``get_pricing`` was read from.

    ``grouped`` is the routing before the load; for the names whose feed is
    settled by the data itself (a ticker both the ETF and the stock feeds carry,
    a reused ticker) the repository that kept the rows answers instead.
    """
    routes = _Routes()
    for repo_id, names in grouped.items():
        for name in names:
            routes.setdefault(name, repo_id)
    for name in resolved:
        for repo_id, frame in loaded.items():
            if frame is not None and not frame.empty and (frame["symbol"] == name).any():
                routes[name] = repo_id
                break
    return routes


# --------------------------------------------------------------------------- #
# Shards ``get_pricing`` reads                                                #
# --------------------------------------------------------------------------- #
# ``get_pricing`` slices its panel to ``[start_date, end_date]`` and, until
# 0.1.50, read every shard to do it: the 779 monthly shards of
# ``Stocks-Daily-Price`` back to 1962 for a backtest starting in 1998 (456 of
# them before 2000), and the 587 of ``ETFs-Daily-Price`` back to 1978. It now
# reads only the shards whose month can hold a row of the window (one day of
# slack each side, as ``_Window.overlaps``), and keeps every row of those
# shards: the dates are still cut by the ``df.loc[start_date:end_date]`` below,
# so the rows that reach the panel are the ones they always were.
#
# Only where nothing before the cut reads the dates outside the window:
#
# * the two repositories stored as monthly shards (the others are one file);
# * not for a ticker both feeds carry (``_arbitrate_collisions`` compares the
#   two whole series) or a reused ticker (``_resolve_reused_tickers`` prints
#   each instrument's first and last date);
# * not for ``ETFs-Daily-Price`` with ``extend=True`` when a requested ETF has
#   a proxy: ``__extend_etfs`` scales the proxy at the ETF's first close.
#
# The forex table is a single file and its direction rule reads whole series;
# it is read in full, as are the loads made from inside ``load_dataset``.
_SHARD_WINDOW: ContextVar = ContextVar("pwb_shard_window", default=None)
_PRUNABLE_REPOS = ("Stocks-Daily-Price", "ETFs-Daily-Price")


def _pricing_shard_window(repo_id, names, extend, contested, reused_names, start_date, end_date):
    """The shard-picking window for one of ``get_pricing``'s loads, or ``None``."""
    if repo_id not in _PRUNABLE_REPOS or (start_date is None and end_date is None):
        return None
    if any(name in contested or name in reused_names for name in names):
        return None
    if repo_id == "ETFs-Daily-Price" and extend and any(name in _ETF_PROXIES for name in names):
        return None
    try:
        return _Window(start_date, end_date, rows=False)
    except ValueError:
        return None


def _pricing_load_kwargs(repo_id, extend, nominal) -> dict:
    """The ``load_dataset`` arguments of one repository of a ``get_pricing`` read."""
    kwargs = {"extend": extend}
    if nominal and repo_id == STOCKS_DAILY_DATASET:
        # Passed only when asked for, so a loader replaced in a test keeps
        # the signature it has always had.
        kwargs["nominal"] = True
    return kwargs


def _load_for_pricing(repo_id, names, extend, shard_window, nominal=False):
    kwargs = _pricing_load_kwargs(repo_id, extend, nominal)
    if shard_window is None:
        return load_dataset(repo_id, names, **kwargs)
    token = _SHARD_WINDOW.set(shard_window)
    try:
        return load_dataset(repo_id, names, **kwargs)
    finally:
        _SHARD_WINDOW.reset(token)


# --------------------------------------------------------------------------- #
# ``get_pricing`` one period at a time (``period_years``)                     #
# --------------------------------------------------------------------------- #
# Read in one go, a panel holds several copies of the whole history at some
# point: the long frame of every row (strings and date objects included), the
# memo keeping each shard as read (up to ``PWB_READ_MEMO_MB``), their
# concatenation, the sort and the pivot. 600 stocks over 1990-2026 (a 0.27 GB
# panel) peak at 3.4 GB in ``get_pricing`` alone. With ``period_years=N`` the
# names that allow it are read N calendar years at a time -- the shards of
# the period, outside the memo -- and each period is pivoted before the next
# one is read, so the loader holds one period of long rows on top of the panel
# it is building.
#
# The panel is the one the single read returns, cell for cell, column levels
# included. Everything ``get_pricing`` does to a row of those names depends on
# that row alone: the adjustment (``adj_close / close`` of the row), the
# nominal price (the splits dated after the row), the point-in-time cut (the
# membership of the row's date), the window, and the pivot (one cell per date
# and symbol). What reads a whole series stays a single read of the whole
# window, as before: a ticker both the ETF and the stock feed carry (the two
# series are compared), a reused ticker (instruments ranked by sessions in the
# window), an ETF extended by its proxy (scaled at the ETF's first close), and
# every repository other than the two monthly-sharded ones (forex directions,
# index currencies, bond rates). ``security_master=True`` is never cut.
def _pricing_periods(start_date, end_date, years):
    """``[(first day, last day), ...]``: blocks of ``years`` calendar years that
    cover ``[start_date, end_date]``, or ``None`` when the window cannot be cut
    that way (an open side, a time of day or a zone, an empty window)."""
    if years is None:
        return None
    if isinstance(years, bool) or int(years) != years or years < 1:
        raise ValueError(f"period_years={years!r}: a whole number of years, 1 or more")
    if start_date is None or end_date is None:
        return None
    try:
        lo, hi = pd.Timestamp(start_date), pd.Timestamp(end_date)
    except (ValueError, TypeError):
        return None
    if lo.tzinfo is not None or hi.tzinfo is not None:
        return None
    if lo != lo.normalize() or hi != hi.normalize() or lo > hi:
        return None
    out = []
    while lo <= hi:
        last = min(pd.Timestamp(year=lo.year + int(years), month=1, day=1) - pd.Timedelta(days=1), hi)
        out.append((lo, last))
        lo = last + pd.Timedelta(days=1)
    return out


def _period_names(grouped, extend, contested, reused_names) -> dict:
    """``{repository: [names]}`` that ``get_pricing`` may read one period at a time."""
    out = {}
    for repo_id in _PRUNABLE_REPOS:
        names = [
            name for name in dict.fromkeys(grouped.get(repo_id, ()))
            if name not in contested and name not in reused_names
            and not (repo_id == "ETFs-Daily-Price" and extend and name in _ETF_PROXIES)
        ]
        if names:
            out[repo_id] = names
    return out


@contextmanager
def _system_arrow_pool():
    """Arrow's allocations on the system allocator for the duration.

    The default pool of the macOS and Linux wheels, mimalloc, keeps what the
    parquet reads free in its own segments: after the 37 yearly reads of
    1 422 stocks the process held 2.07 GB, against 1.56 GB with the system
    allocator (same panel; measured 8 Dec 2026). The pool only decides where
    the bytes live, never what they are.
    """
    previous = pa.default_memory_pool()
    if previous.backend_name == "system":
        yield
        return
    pa.set_memory_pool(pa.system_memory_pool())
    try:
        yield
    finally:
        pa.set_memory_pool(previous)


def _pricing_by_period(grouped, by_period, periods, **kwargs):
    """The panel of ``get_pricing``, read one period at a time; ``None`` when no
    row falls in the window (``get_pricing`` then reads as it always did, and
    returns the empty panel it always returned)."""
    with _system_arrow_pool():
        return _pricing_by_period_reads(grouped, by_period, periods, **kwargs)


def _pricing_by_period_reads(grouped, by_period, periods, *, contested, reused, fields, extend,
                             nominal, pit_top_n, pit_cut, pit_only, start_date, end_date,
                             keep_single_level):
    reused_names = {name for names in reused.values() for name in names}
    first_member = None
    if pit_top_n is not None and not pit_cut:
        from .pit_universe import load_pit_universe

        first_member = load_pit_universe(*pit_top_n)["date"].min()

    def rows(frames):
        # The steps of ``get_pricing`` between the concatenation and the pivot.
        df = pd.concat(frames, ignore_index=True)
        if pit_top_n is not None and pit_cut and not df.empty:
            from .pit_universe import apply_pit_membership

            df = apply_pit_membership(df, *pit_top_n, only=pit_only)
        df["date"] = pd.to_datetime(df["date"])
        if first_member is not None and not df.empty:
            early = df["symbol"].astype(str).isin(pit_only) & (df["date"] < first_member)
            df = df[~early]
        df.set_index("date", inplace=True)
        df.sort_index(inplace=True)
        return df.loc[start_date:end_date]

    columns, symbols = set(), set()

    def pivot(df):
        columns.update(df.columns)
        symbols.update(df["symbol"].unique())
        if df.empty:
            return None
        df = df.copy() if any(f not in df.columns for f in fields) else df
        for field in fields:
            if field not in df.columns:
                df[field] = np.nan
        return df.pivot_table(values=fields, index=df.index, columns="symbol")

    # The names that stay a single read, exactly as the single read does them.
    loaded = {}
    for repo_id, syms in grouped.items():
        cut = by_period.get(repo_id, ())
        names = [name for name in dict.fromkeys(syms) if name not in cut]
        if not names:
            continue
        ext_flag = extend if repo_id != "Indices-Daily-Price" else False
        # What is left of a monthly-sharded repository is a contested, reused
        # or proxied name, which the single read never windows either.
        shard_window = _pricing_shard_window(
            repo_id, names, ext_flag, contested, reused_names, start_date, end_date
        )
        df_part = _load_for_pricing(repo_id, names, ext_flag, shard_window, nominal)
        if not df_part.empty:
            loaded[repo_id] = df_part
    loaded = _arbitrate_collisions(loaded, contested, start_date, end_date)
    loaded = _resolve_reused_tickers(loaded, reused, start_date, end_date)
    routes = _loaded_routes(grouped, loaded, contested | set(reused))
    frames = [frame for frame in loaded.values() if not frame.empty]
    whole = pivot(rows(frames)) if frames else None
    del frames
    repos = set(loaded)
    loaded = None

    blocks = []
    for lo, hi in periods:
        window = _Window(lo, hi, rows=False)
        parts = []
        for repo_id, names in by_period.items():
            # Each period's shards are read once: kept in the memo, they would
            # pile up to the whole history this exists to avoid holding.
            token = _UNMEMOISED_DATASET.set(repo_id)
            try:
                part = _load_for_pricing(repo_id, names, extend, window, nominal)
            finally:
                _UNMEMOISED_DATASET.reset(token)
            if not part.empty:
                parts.append(part)
                repos.add(repo_id)
        wide = pivot(rows(parts).loc[lo:hi]) if parts else None
        del parts
        side = whole.loc[lo:hi] if whole is not None else None
        pieces = [w for w in (side, wide) if w is not None and not w.empty]
        if len(pieces) == 2:
            blocks.append(pd.concat(pieces, axis=1).sort_index())
        elif pieces:
            blocks.append(pieces[0])
    if not blocks:
        return None

    nominal_fields = set(NOMINAL_COLUMNS.values())
    missing = [
        field for field in fields
        if field not in columns and not (nominal and field in nominal_fields)
    ]
    if missing:
        _warn_missing_fields(missing, sorted(repos), columns)
    # One allocation for the panel, filled block by block, each block freed
    # once copied in: ``concat`` + ``swaplevel`` + ``sort_index`` would hold
    # up to four copies of the panel at once. The layout is the pivot's: the
    # columns sorted by (symbol, field), one float64 block, one row per date.
    # The single read's pivot keeps every symbol and field in the levels of its
    # columns, those without a value included (an unused level); the harness
    # walks ``columns.levels[0]``, so the levels are rebuilt as it has them.
    sym_level = pd.Index(sorted(symbols), dtype=object)
    field_level = pd.Index(sorted(fields), dtype=object)
    names = list(blocks[0].columns.names)[::-1]  # [symbol, None] once swapped
    labels = sorted({(sym, field) for block in blocks for field, sym in block.columns})
    position = {label: i for i, label in enumerate(labels)}
    index = blocks[0].index.append([block.index for block in blocks[1:]]) if len(blocks) > 1 \
        else blocks[0].index
    values = np.full((len(labels), len(index)), np.nan)
    row = 0
    while blocks:
        block = blocks.pop(0)
        at = [position[(sym, field)] for field, sym in block.columns]
        values[at, row:row + len(block)] = block.to_numpy(dtype=float).T
        row += len(block)
        del block
    columns_index = pd.MultiIndex(
        levels=[sym_level, field_level],
        codes=[
            sym_level.get_indexer([sym for sym, _ in labels]),
            field_level.get_indexer([field for _, field in labels]),
        ],
        names=names,
    )
    prices = pd.DataFrame(values.T, index=index, columns=columns_index, copy=False)
    del values
    routes = _routes_in_panel(routes, {sym for sym, _ in labels})
    if keep_single_level and isinstance(prices.columns, pd.MultiIndex):
        # The symbols for one field; the fields for several (one symbol's bars), as before.
        prices.columns = prices.columns.get_level_values(0 if len(fields) == 1 else -1).tolist()
    prices.attrs["pwb_routes"] = routes
    return prices


#: Price datasets whose volume is absent or meaningless (0 or a tick count, no
#: shares): a ``get_pricing`` read of "volume" that finds none there is expected
#: and stays silent, so a forex, index, crypto, bond or commodity backtest
#: (``run_strategy`` always asks for the volume) prints no warning.
VOLUMELESS_PRICE_DATASETS = frozenset({
    "Forex-Daily-Price",
    "Indices-Daily-Price",
    "Cryptocurrencies-Daily-Price",
    "Bonds-Daily-Price",
    "Commodities-Daily-Price",
})


def _warn_missing_fields(missing, repos, available) -> None:
    """Warn that ``get_pricing`` returns NaN for fields no loaded dataset has.

    The field used to raise ``KeyError`` in the pivot; since 0.2.4 it is NaN,
    which a caller could take for missing rows. "volume" read only from
    ``VOLUMELESS_PRICE_DATASETS`` is expected and not reported.
    """
    reported = [
        field for field in missing
        if not (field == "volume" and repos and set(repos) <= VOLUMELESS_PRICE_DATASETS)
    ]
    if not reported:
        return
    have = sorted(c for c in available if c not in ("symbol",))
    warnings.warn(
        f"get_pricing: no loaded dataset provides {', '.join(repr(f) for f in reported)}; "
        f"returned as NaN. Datasets loaded: {', '.join(repos) or 'none'}. "
        f"Fields available: {', '.join(have) or 'none'}.",
        UserWarning,
        stacklevel=3,
    )


@_prepared.cached("get_pricing", skip=lambda arguments: _SUPERSET_READS.get())
def get_pricing(
    symbol_list,
    fields=None,  # ← default set below
    start_date="1980-01-01",
    end_date=date.today().isoformat(),
    extend=False,
    keep_single_level=False,  # backward-compat flag
    pit_cut=True,
    nominal=False,
    security_master=False,
    security_master_as_of=None,
    period_years=None,
):
    """
    Fetch OHLC pricing for the requested symbols.

    Parameters
    ----------
    symbol_list : str | list[str]
        One ticker or a list of tickers. Supports suffixed form "SYM.CAT"
        where CAT in {CRP, STK, CMD, IDX, ETF, FXR, BND} (``BTC.CRP`` is the
        bitcoin, ``SPX.IDX`` the S&P 500 index). An unknown suffix falls back
        to the routing of the full symbol.
    fields : list[str] | None
        Any subset of ["open", "high", "low", "close", "volume"], plus
        ``nominal_open``/``nominal_high``/``nominal_low``/``nominal_close``
        (which imply ``nominal=True``). Defaults to ["close"] for backward
        compatibility. ``close`` is the dividend- and split-adjusted close
        (``load_dataset``'s ``adjust=True``), not the price of the date.
    start_date, end_date : str (YYYY-MM-DD)
        Slice the date index (inclusive).
    extend : bool
        Pass-through to `load_dataset(..., extend=extend)`.
    keep_single_level : bool
        If `True` and only one field is requested, flatten the columns so the
        output matches the old behaviour (columns = symbols).  If `False`
        you always get a two-level MultiIndex `(symbol, field)`.
    pit_cut : bool
        With a point-in-time universe (``"sp500"``, ``"liquid1000"``), drop the
        rows of each name outside its membership (the default). ``False`` keeps
        every price row of every name that was ever a member: what
        ``run_strategy`` needs to value a position held through an exit at its
        real prices, membership being enforced on the orders instead.
    nominal : bool
        Add ``nominal_close`` to ``fields`` (unless a nominal field is already
        asked for): the price a stock traded at on the date, for a filter or a
        sort on a price level (see :mod:`pwb.datasets.nominal`). It exists for
        the names read from ``Stocks-Daily-Price`` only; for the others
        (ETFs, indices, crypto...) the column is absent from the panel.
        ``False`` (default): the panel is the one of the releases before it.
    security_master : bool
        Resolve each stock ticker through ``Stocks-Daily-SecurityMaster``
        (:mod:`pwb.datasets.security_master_prices`): on each date, the bars of
        the company that traded under the ticker then, read from that
        company's series, under the requested ticker. ``EQR`` in 2005 reads
        the series now filed under ``VMRK``; ``VMRK`` in 2005 has no bar; an
        old-ticker copy the price files still carry (``duplicate_of``) is
        replaced by the series it repeats. Tickers the SecurityMaster does not
        list are routed as usual. ``False`` (default): unchanged behaviour.
    security_master_as_of : date-like, optional
        Knowledge cutoff of the identity read (who owned a ticker when).
        Defaults to ``end_date``.
    period_years : int, optional
        Read the stocks and ETFs ``period_years`` calendar years at a time and
        pivot each period before reading the next, instead of reading the whole
        window at once: the peak memory of the read is the panel plus one
        period of rows, not several copies of the whole history. The panel is
        the same, cell for cell (see ``_pricing_by_period`` for which names
        are cut and why the result cannot differ). ``None`` (default): one
        read, as before. Ignored with ``security_master=True`` and when either
        date is open.

    Returns
    -------
    pd.DataFrame
        * MultiIndex columns (symbol, field) when `len(fields) > 1`
        * Single-level columns     (symbol)      when one field & keep_single_level=True
    """
    if fields is None:
        fields = ["close"]
    if isinstance(symbol_list, str):
        symbol_list = [symbol_list]
    pit_top_n = None
    pit_added = frozenset()
    explicit = frozenset()
    if isinstance(symbol_list, list):
        # _resolve_universe copies, where the previous code mutated the
        # caller's list in place: a strategy that kept ``SYMS = ["sp500"]`` and
        # called twice lost the pseudo-symbol on the second call.
        symbol_list, pit_top_n, pit_added, explicit = _resolve_universe(symbol_list)

    resolved_pieces = {}
    if security_master:
        from . import security_master_prices

        resolved_pieces = security_master_prices.plan(
            symbol_list, start_date, end_date,
            security_master_as_of if security_master_as_of is not None else end_date)
        symbol_list = [sym for sym in symbol_list if sym not in resolved_pieces]

    fields = [f.lower() for f in fields]
    bad = [f for f in fields if f not in ALLOWED_FIELDS]
    if bad:
        raise ValueError(f"Invalid field(s): {bad}. Allowed: {sorted(ALLOWED_FIELDS)}")
    nominal_fields = set(NOMINAL_COLUMNS.values())
    if nominal and not nominal_fields.intersection(fields):
        fields = fields + ["nominal_close"]
    nominal = bool(nominal_fields.intersection(fields))

    # --------------------------------------------------------------- download
    # Direct routing for suffixed symbols (skip Universe lookup)
    SUFFIX_TO_REPO = {
        "CRP": "paperswithbacktest/Cryptocurrencies-Daily-Price",
        "STK": "paperswithbacktest/Stocks-Daily-Price",
        "CMD": "paperswithbacktest/Commodities-Daily-Price",
        "IDX": "paperswithbacktest/Indices-Daily-Price",
        "ETF": "paperswithbacktest/ETFs-Daily-Price",
        "FXR": "paperswithbacktest/Forex-Daily-Price",
        "BND": "paperswithbacktest/Bonds-Daily-Price",
    }

    universe = load_dataset("Universe-Daily-Price")
    mapping = _bare_symbol_routes(universe)
    arbitrated = _arbitrated_symbols(universe)

    grouped = defaultdict(list)
    unmapped = []
    contested = set()
    dated = _dated_names(universe)
    # "AMR_20120104.STK" asks for the dated name as much as "AMR_20120104" does.
    requested = set(symbol_list) | {
        sym.rsplit(".", 1)[0] for sym in symbol_list
        if "." in sym and sym.rsplit(".", 1)[1].upper() in SUFFIX_TO_REPO
    }
    reused = {}
    # A list that names a dated instrument of the stock table ("AI_20201023") is written in the
    # vocabulary of the dated universe, where the bare "AI" is the company that holds the ticker
    # today. Resolved by window, it was replaced by the earlier holder when that one had more
    # sessions, and the recent company could never be bought.
    every_dated = {name for names in dated.values() for name in names}
    speaks_dated = any(
        name in every_dated and mapping.get(name) == SUFFIX_TO_REPO["STK"]
        for name in requested - (pit_added - explicit)  # what the caller wrote itself
    )

    def _reuse_candidates(bare, repo_filter=None):
        """Bare ticker plus its dated names, grouped by repository; False if none."""
        names = [n for n in dated.get(bare, []) if n not in requested]
        if not names:
            return False
        if speaks_dated and mapping.get(bare) is not None and (
            repo_filter is None or mapping.get(bare) == repo_filter
        ):
            return False  # the bare name is the instrument the index lists under it
        picked = []
        for name in [bare] + names:
            repo_full = mapping.get(name) if name != bare or repo_filter is None else repo_filter
            if not isinstance(repo_full, str):
                continue
            if repo_filter is not None and repo_full != repo_filter:
                continue
            grouped[repo_full.split("/")[1]].append(name)
            picked.append(name)
        if not picked:
            return False
        reused[bare] = picked
        return True

    for sym in symbol_list:
        # Case 1: suffixed like "BTC.CRP" → route directly, use base symbol for the dataset
        if "." in sym:
            base, cat = sym.rsplit(".", 1)
            repo_full = SUFFIX_TO_REPO.get(cat.upper())
            if repo_full and _reuse_candidates(base, repo_full):
                continue  # resolved by window within that repository
            if repo_full:
                repo_id = repo_full.split("/")[1]  # dataset name only
                grouped[repo_id].append(base)  # dataset expects base ticker
                continue
            # unknown suffix → fall back to Universe mapping on the full symbol

        # Case 2: a name the point-in-time universe brought in. The universe
        # is built from US common stocks, so it is one, whatever else the
        # index lists under the same ticker: routed by the index, ``META``
        # became an ETF of 2021-22 on 2026-11-02 and left every "sp500"
        # backtest from its first session in the universe.
        if sym in pit_added and sym not in explicit:
            grouped["Stocks-Daily-Price"].append(sym)
            continue

        # Case 3: a ticker both the ETF and the stock feeds carry -- load
        # both, keep the one covering the window (_arbitrate_collisions).
        if sym in arbitrated:
            for repo_id in _ARBITRATED_REPOS:
                grouped[repo_id].append(sym)
            contested.add(sym)
            continue

        # Case 4: normal symbol → use Universe mapping; a reused ticker is
        # resolved by window among the instruments that traded under it.
        if _reuse_candidates(sym):
            continue
        repo_full = mapping.get(sym)
        repo_id = repo_full.split("/")[1] if isinstance(repo_full, str) else None
        if repo_id:
            grouped[repo_id].append(sym)
        elif sym in pit_added:
            # Universe-Daily-Price is stale with respect to the merged price
            # dataset and misses the delisted names -- which are exactly the
            # ones the survivorship fix exists to bring back. The universe is
            # built from US common stocks, so route there without the index.
            grouped["Stocks-Daily-Price"].append(sym)
        else:
            print(f"Warning: No dataset found for symbol '{sym}'")
            unmapped.append(sym)

    if resolved_pieces:
        from . import security_master_prices

        # The map is a map of Stocks-Daily-Price: its series go there directly.
        grouped[STOCKS_DAILY_DATASET].extend(security_master_prices.series_needed(resolved_pieces))

    periods = None if resolved_pieces else _pricing_periods(start_date, end_date, period_years)
    if periods:
        by_period = _period_names(
            grouped, extend, contested, {name for names in reused.values() for name in names}
        )
        if by_period:
            prices = _pricing_by_period(
                grouped, by_period, periods, contested=contested, reused=reused,
                fields=fields, extend=extend, nominal=nominal, pit_top_n=pit_top_n,
                pit_cut=pit_cut, pit_only=pit_added - explicit, start_date=start_date,
                end_date=end_date, keep_single_level=keep_single_level,
            )
            if prices is not None:
                return prices

    loaded = {}
    pruned = []
    reused_names = {name for names in reused.values() for name in names}
    for repo_id, syms in grouped.items():
        ext_flag = extend if repo_id != "Indices-Daily-Price" else False
        names = list(dict.fromkeys(syms))
        shard_window = _pricing_shard_window(
            repo_id, names, ext_flag, contested, reused_names, start_date, end_date
        )
        df_part = _load_for_pricing(repo_id, names, ext_flag, shard_window, nominal)
        if shard_window is not None:
            pruned.append((repo_id, names, ext_flag))
        if not df_part.empty:
            loaded[repo_id] = df_part
    if pruned and not loaded:
        # Nothing in the window anywhere: read everything, as before, so the
        # panel comes out the way it always did for an empty window.
        for repo_id, names, ext_flag in pruned:
            df_part = load_dataset(repo_id, names, **_pricing_load_kwargs(repo_id, ext_flag, nominal))
            if not df_part.empty:
                loaded[repo_id] = df_part
    loaded = _arbitrate_collisions(loaded, contested, start_date, end_date)
    loaded = _resolve_reused_tickers(loaded, reused, start_date, end_date)
    routes = _loaded_routes(grouped, loaded, contested | set(reused))
    frames = [frame for frame in loaded.values() if not frame.empty]

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # The per-repo loads above were given concrete symbols, so load_dataset
    # never saw the pseudo-symbol and could not filter per date. Do it here,
    # while the frame is still long: after the pivot, membership would have to
    # be expressed as a mask over a (date, symbol) grid.
    if pit_top_n is not None and pit_cut and not df.empty:
        from .pit_universe import apply_pit_membership

        # Only the names the universe brought in: a hedge or benchmark named
        # by the caller next to "sp500" stays on every date.
        df = apply_pit_membership(df, *pit_top_n, only=pit_added - explicit)

    if df.empty and "date" not in df.columns:
        # Nothing loaded at all -- every name resolved to dates with no
        # company behind the ticker, or no name was routed to any dataset
        # (``["EQR"]`` without ``security_master``): an empty panel, not the
        # KeyError an empty concat would give.
        df = pd.DataFrame(columns=["date", "symbol", *fields])
    df["date"] = pd.to_datetime(df["date"])
    if pit_top_n is not None and not pit_cut and not df.empty:
        # Uncut, the panel still starts with the table: before its first
        # session no name is a member, and the cut would have left no row.
        # Without this a "sp500" backtest silently gained 1990-2003.
        from .pit_universe import load_pit_universe

        first = load_pit_universe(*pit_top_n)["date"].min()
        early = df["symbol"].astype(str).isin(pit_added - explicit) & (df["date"] < first)
        df = df[~early]
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)
    df = df.loc[start_date:end_date]
    if resolved_pieces:
        from . import security_master_prices

        df = security_master_prices.apply(df, resolved_pieces, keep=set(symbol_list))
        for requested in resolved_pieces:
            routes[requested] = STOCKS_DAILY_DATASET

    # ------------------------------------------------------------- reshape
    if nominal:
        # No stock in the panel: no nominal column was loaded at all.
        for field in nominal_fields.intersection(fields):
            if field not in df.columns:
                df[field] = np.nan
    missing = [field for field in fields if field not in df.columns]
    if missing and not df.empty:
        _warn_missing_fields(missing, sorted(loaded), df.columns)
    for field in missing:
        # A dataset without the field: NaN, dropped by the pivot below like
        # any all-NaN column, instead of a KeyError.
        df[field] = np.nan
    prices = df.pivot_table(values=fields, index=df.index, columns="symbol")
    prices = prices.swaplevel(axis=1).sort_index(axis=1)
    # Only the columns the panel holds: a candidate whose rows were dropped
    # (a reused ticker's losing dated name) has no column and no route.
    routes = _routes_in_panel(
        routes,
        prices.columns.get_level_values(0) if isinstance(prices.columns, pd.MultiIndex)
        else prices.columns,
    )

    if keep_single_level and isinstance(prices.columns, pd.MultiIndex):
        # The symbols for one field; the fields for several (one symbol's bars), as before.
        prices.columns = prices.columns.get_level_values(0 if len(fields) == 1 else -1).tolist()

    # Which feed each column came from, for the harness's checks: a bare
    # ticker's class (stock, ETF, index...) is decided here and nowhere else.
    prices.attrs["pwb_routes"] = routes
    return prices


# Under ``decision_time`` the daily data the strategy's code loads itself is
# handed over one session earlier (``session_lag``); the harness's own reads
# are not. Outermost, around the prepared-data cache: what the cache keeps is
# the frame as read, never a lagged one.
load_dataset = _session_lag.lag_strategy_reads("load_dataset")(load_dataset)
get_pricing = _session_lag.lag_strategy_reads("get_pricing")(get_pricing)
lagged_daily_data = _session_lag.lagged_daily_data


from .options import OPTIONS_DAILY_DATASET, load_option_chain  # noqa: E402  (needs _hub_snapshot above)
from .futures import (  # noqa: E402,F401  (needs the loaders above)
    FUTURES_DAILY_DATASET,
    add_futures,
    contract_symbols,
    futures_specs,
    load_futures,
)
from .futures_chain import (  # noqa: E402,F401  (needs the loaders above)
    costs_as_of,
    load_futures_chain,
    load_futures_contracts,
    load_futures_costs,
)
from .french import (  # noqa: E402,F401  (Kenneth French's library, downloaded by the user)
    FRENCH_ALIASES,
    french_datasets,
    load_french,
    load_french_blocks,
)
from .carry import (  # noqa: E402,F401  (needs load_dataset above)
    COUNTRY_RATE_SOURCES,
    CURRENCY_RATE_SOURCES,
    CarryRateWarning,
    bond_excess_return,
    fx_carry_return,
    short_rates,
)
