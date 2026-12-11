"""Event uniqueness and sequential bootstrap (AFML, chapter 4)."""
from numbers import Integral
import numpy as np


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
