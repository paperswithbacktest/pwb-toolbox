"""Event uniqueness and sequential bootstrap (AFML, chapter 4)."""
from numbers import Integral
import numpy as np
import pandas as pd


def _indicator(matrix):
    a = np.asarray(matrix)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isin(a, [0, 1]).all():
        raise ValueError("expected nonempty binary bar-by-event indicator matrix")
    a = a.astype(float)
    lengths = a.sum(axis=0)
    if np.any(lengths == 0):
        raise ValueError("every event must touch at least one bar")
    return a, lengths


def average_uniqueness(indicator):
    """Mean inverse concurrency over each event's active bars."""
    a, lengths = _indicator(indicator)
    concurrency = a.sum(axis=1)
    inverse = np.divide(1., concurrency, out=np.zeros_like(concurrency),
                        where=concurrency > 0)
    return (inverse @ a) / lengths


def sequential_bootstrap(indicator, *, sample_length=None, seed=None):
    """Draw event indices with replacement, weighted by marginal uniqueness.

    Rows are observed bars and columns are event information intervals.
    Only pass training-fold events; never construct weights from test labels.
    Each draw recomputes expected uniqueness conditional on prior draws.
    Dense reference implementation, O(bars * events * sample_length).
    """
    a, lengths = _indicator(indicator)
    n = a.shape[1] if sample_length is None else sample_length
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("sample_length must be a positive integer")
    rng = np.random.default_rng(seed)
    concurrency = np.zeros(a.shape[0])
    draws = np.empty(n, dtype=int)
    for k in range(n):
        scores = ((1. / (concurrency + 1.)) @ a) / lengths
        chosen = rng.choice(a.shape[1], p=scores / scores.sum())
        draws[k] = chosen
        concurrency += a[:, chosen]
    return draws


def event_indicator(bars, starts, ends, *, max_cells=10_000_000):
    """Dense binary matrix of realized return endpoints in (start, end].

    All timestamps must be exact observed bars on the same unique calendar.
    Inputs describe one asset and one training fold. The return ending at
    start predates the event, so it is excluded. No implicit date snapping.
    Bound allocation with max_cells.
    """
    if not all(isinstance(x, pd.DatetimeIndex) for x in (bars, starts, ends)):
        raise ValueError("use explicit DatetimeIndex inputs")
    if (bars.hasnans or not bars.is_unique or not bars.is_monotonic_increasing
            or starts.hasnans or ends.hasnans or not len(starts)
            or len(starts) != len(ends) or starts.tz != bars.tz or ends.tz != bars.tz):
        raise ValueError("invalid event/calendar timestamps")
    if (isinstance(max_cells, bool) or not isinstance(max_cells, Integral)
            or max_cells < 1 or len(bars) * len(starts) > max_cells):
        raise ValueError("indicator exceeds max_cells or invalid limit")
    a, b = bars.get_indexer(starts), bars.get_indexer(ends)
    if np.any(a < 0) or np.any(b <= a):
        raise ValueError("need fully observed nonempty event intervals")
    row = np.arange(len(bars))[:, None]
    return (row > a) & (row <= b)


def return_attribution_weights(indicator, log_returns):
    """Absolute concurrency-adjusted event log-return sums, mean normalized.

    Input rows are return endpoints, columns are events from a training fold.
    An uncovered bar contributes zero; never mix different assets' returns.
    Zero total attribution is undefined and raises rather than fabricating
    equal weights.
    """
    a, _ = _indicator(indicator)
    r = np.asarray(log_returns, dtype=float)
    if r.shape != (a.shape[0],) or not np.isfinite(r).all():
        raise ValueError("log returns must be finite and align with rows")
    c = a.sum(axis=1)
    per_event = np.divide(r, c, out=np.zeros_like(r), where=c > 0)
    weights = np.abs(per_event @ a)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("zero or invalid total return attribution")
    return weights / total * len(weights)


def time_decay_factors(uniqueness, *, decay=1.):
    """Linear decay along cumulative event uniqueness, oldest first.

    At cumulative zero (before the first event), nonnegative decay is
    the extrapolated initial factor; at the final event it is 1.
    A negative decay in (-1, 0) removes the initial -decay fraction of
    cumulative uniqueness. Return factors, not normalized sample weights.
    Input must contain positive finite training-only uniqueness values.
    """
    u = np.asarray(uniqueness, dtype=float)
    if (u.ndim != 1 or not len(u) or not np.isfinite(u).all()
            or np.any((u <= 0) | (u > 1)) or not np.isfinite(decay)
            or not -1 < decay <= 1):
        raise ValueError("need uniqueness in (0,1] and decay in (-1,1]")
    cumulative = np.cumsum(u / np.max(u))
    x = cumulative / cumulative[-1]
    if decay >= 0:
        return decay + (1 - decay) * x
    return np.maximum(0., (x + decay) / (1 + decay))
