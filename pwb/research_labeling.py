"""Close-to-close event labels and conditional meta-labels.

Reference: Lopez de Prado, Advances in Financial Machine Learning (2018),
chapter 3. Labels describe observed prices, not executable fills.
"""
import numpy as np
import pandas as pd


def triple_barrier(close, events, *, profit_multiple=1., stop_multiple=1.):
    """Label fully observed event windows.

    close: positive finite Series with unique increasing DatetimeIndex.
    events: DataFrame indexed by unique start timestamps, with end (vertical
      barrier, exact timestamp on close), target (positive return scale known
      at start), and optional side (+1/-1, known at start).
    Barrier touches use signed simple price returns, inclusive thresholds,
    beginning at the next observation. Zero multiple disables a barrier.
    Horizontal touches at the vertical timestamp take precedence.
    label is +1/-1 for a profit/stop touch, 0 for expiry. signed_return is
    retained separately. No intrabar inference, costs or fill simulation.
    """
    if not isinstance(close, pd.Series) or not isinstance(close.index, pd.DatetimeIndex):
        raise ValueError("close must have a DatetimeIndex")
    idx = close.index
    prices = close.to_numpy(dtype=float)
    if (idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing
            or not len(idx) or not np.isfinite(prices).all() or np.any(prices <= 0)):
        raise ValueError("need sorted unique timestamps and finite positive prices")
    if (not isinstance(events, pd.DataFrame)
            or not isinstance(events.index, pd.DatetimeIndex)
            or events.index.hasnans or not events.index.is_unique or events.empty
            or not {"end", "target"} <= set(events.columns)):
        raise ValueError("events need unique datetime starts, end and target")
    ends = pd.DatetimeIndex(pd.to_datetime(events["end"], errors="raise"))
    if events.index.tz != idx.tz or ends.tz != idx.tz or ends.hasnans:
        raise ValueError("event timestamps must match close timezone")
    begin = idx.get_indexer(events.index)
    end = idx.get_indexer(ends)
    target = events["target"].to_numpy(dtype=float)
    side = (events["side"].to_numpy(dtype=float) if "side" in events
            else np.ones(len(events)))
    if (np.any(begin < 0) or np.any(end <= begin)
            or not np.isfinite(target).all() or np.any(target <= 0)
            or not np.isin(side, [-1, 1]).all()):
        raise ValueError("invalid or unobserved event interval, target or side")
    if (not np.isfinite([profit_multiple, stop_multiple]).all()
            or min(profit_multiple, stop_multiple) < 0):
        raise ValueError("barrier multiples must be finite and nonnegative")
    exit_pos, labels, realized = [], [], []
    for a, b, t, s in zip(begin, end, target, side):
        with np.errstate(over="ignore", invalid="ignore"):
            # Subtract prices before division to preserve inclusive touches.
            path = s * ((prices[a + 1:b + 1] - prices[a]) / prices[a])
        if not np.isfinite(path).all():
            raise ValueError("nonfinite event returns")
        up = (path >= profit_multiple * t) if profit_multiple else np.zeros(len(path), bool)
        down = (path <= -stop_multiple * t) if stop_multiple else np.zeros(len(path), bool)
        hits = np.flatnonzero(up | down)
        k = int(hits[0]) if len(hits) else len(path) - 1
        label = (1 if up[k] else -1) if len(hits) else 0
        exit_pos.append(a + 1 + k)
        labels.append(label)
        realized.append(float(path[k]))
    return pd.DataFrame({"exit": idx.take(np.array(exit_pos, dtype=int)),
                         "label": np.array(labels, dtype=int),
                         "signed_return": realized}, index=events.index)


def meta_labels(signed_returns, round_trip_cost=0.):
    """Binary target: 1 if the primary side's realized net return is positive.

    Costs are a nonnegative return fraction, scalar or matching 1D array.
    Output is a training target, never a feature. Includes expiry events.
    """
    r = np.asarray(signed_returns, dtype=float)
    c = np.asarray(round_trip_cost, dtype=float)
    if (r.ndim != 1 or not np.isfinite(r).all()
            or (c.ndim != 0 and c.shape != r.shape)
            or not np.isfinite(c).all() or np.any(c < 0)):
        raise ValueError("invalid returns or costs")
    return (r > c).astype(int)
