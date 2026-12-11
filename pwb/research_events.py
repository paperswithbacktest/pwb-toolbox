"""Causal event sampling and standard activity bars.

Original implementation of mathematical methods described in López de Prado,
Advances in Financial Machine Learning (2018), chapters 2 and 3.
"""
import numpy as np
import pandas as pd


def cusum_events(close, threshold):
    """Return timestamps crossing a two-sided cumulative log-return threshold.

    close is a finite positive Series on a unique increasing DatetimeIndex.
    threshold is a positive scalar or a Series with exactly the same index.
    A varying threshold must be known before observing the corresponding
    return. No threshold estimation or implicit alignment is performed.
    The two accumulators reset independently after their respective hits.
    """
    if not isinstance(close, pd.Series) or not isinstance(close.index, pd.DatetimeIndex):
        raise ValueError("close must be a datetime-indexed Series")
    index = close.index
    p = close.to_numpy(dtype=float)
    if (index.hasnans or not index.is_unique or not index.is_monotonic_increasing
            or not len(index) or not np.isfinite(p).all() or np.any(p <= 0)):
        raise ValueError("need finite positive prices on a sorted unique index")
    if isinstance(threshold, pd.Series):
        if not threshold.index.equals(index):
            raise ValueError("threshold index must match close")
        h = threshold.to_numpy(dtype=float)
    elif np.ndim(threshold) == 0:
        h = np.full(len(p), float(threshold))
    else:
        raise ValueError("threshold must be scalar or aligned Series")
    if not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("threshold must be finite and positive")
    up = down = 0.
    hits = []
    for i, change in enumerate(np.diff(np.log(p)), start=1):
        up = max(0., up + change)
        down = min(0., down + change)
        crossed = up >= h[i] or down <= -h[i]
        if up >= h[i]:
            up = 0.
        if down <= -h[i]:
            down = 0.
        if crossed:
            hits.append(i)
    return index.take(np.asarray(hits, dtype=int))


def activity_bars(trades, threshold, *, kind="dollar", include_partial=False):
    """Aggregate ordered single-instrument executions into standard bars.

    Input DataFrame has a chronological DatetimeIndex (duplicate timestamps
    allowed; row order must be actual execution order), positive price and
    positive size columns. kind is tick (trade count), volume (size), or
    dollar (price * size, in the quote currency). Threshold is fixed and
    must be selected without future data. Trades are indivisible: a bar
    closes at the first trade reaching the threshold, with overshoot kept
    in that bar and no carry. Incomplete last bar is dropped by default.
    Returns explicit start/end timestamps, OHLC, volume, notional, count and
    completion flag. Do not mix assets, quote currencies or contract units.
    """
    if not isinstance(trades, pd.DataFrame) or not isinstance(trades.index, pd.DatetimeIndex):
        raise ValueError("trades must have a DatetimeIndex")
    if (trades.index.hasnans or not trades.index.is_monotonic_increasing
            or not {"price", "size"} <= set(trades.columns)):
        raise ValueError("need chronological trades with price and size")
    if kind not in ("tick", "volume", "dollar"):
        raise ValueError("kind must be tick, volume or dollar")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if kind == "tick" and threshold != int(threshold):
        raise ValueError("tick threshold must be an integer")
    p, q = (trades[c].to_numpy(dtype=float) for c in ("price", "size"))
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("trade prices and sizes must be finite and positive")
    with np.errstate(over="ignore"):
        notionals = p * q
    if not np.isfinite(notionals).all():
        raise ValueError("notional overflow")
    activity = {"tick": np.ones(len(p)), "volume": q, "dollar": notionals}[kind]
    fields = ["start", "end", "open", "high", "low", "close",
              "volume", "notional", "ticks", "complete"]
    records = []
    start, running = 0, 0.

    def emit(end, complete):
        prices = p[start:end+1]
        volume = float(q[start:end+1].sum())
        notional = float(notionals[start:end+1].sum())
        if not np.isfinite([volume, notional]).all():
            raise ValueError("bar aggregate overflow")
        records.append((trades.index[start], trades.index[end],
                        prices[0], prices.max(), prices.min(), prices[-1],
                        volume, notional, end-start+1, complete))

    for i, value in enumerate(activity):
        running += float(value)
        if running >= threshold:
            emit(i, True)
            start, running = i + 1, 0.
    if include_partial and start < len(p):
        emit(len(p)-1, False)
    return pd.DataFrame.from_records(records, columns=fields)
