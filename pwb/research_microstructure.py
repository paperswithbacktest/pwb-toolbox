"""Small microstructure and symbolic information diagnostics.

See López de Prado, Advances in Financial Machine Learning, chapters 18–19;
Roll (1984), doi:10.1111/j.1540-6261.1984.tb03897.x;
Amihud (2002), doi:10.1016/S1386-4181(01)00024-6.
These are descriptive estimates, not execution models.
"""
from collections import Counter
from math import log2
from numbers import Integral

import numpy as np
import pandas as pd


def _vector(values, *, positive=False, minimum=1):
    a = np.asarray(values, dtype=float)
    if (a.ndim != 1 or len(a) < minimum or not np.isfinite(a).all()
            or (positive and np.any(a <= 0))):
        raise ValueError("invalid finite one-dimensional observations")
    return a


def tick_rule(prices):
    """Price-change signs; unchanged executions carry prior nonzero sign.

    Initial sign is zero (unknown), not an inferred buyer-initiated trade.
    This is a proxy for aggressor side, not exchange-provided trade direction.
    """
    p = _vector(prices, positive=True)
    signs = np.zeros(len(p), dtype=int)
    for i, change in enumerate(np.diff(p), start=1):
        signs[i] = int(np.sign(change)) if change else signs[i-1]
    return signs


def roll_spread(prices):
    """Roll effective spread in price units from adjacent price changes.

    Returns 2*sqrt(-sample covariance) when covariance is negative, zero
    for exactly zero covariance, and NaN when positive (model fails).
    Assumes roughly stationary efficient-price increments and bid-ask bounce.
    Requires >=4 equally spaced or consistently sampled prices; no annualizing.
    """
    p = _vector(prices, positive=True, minimum=4)
    d = np.diff(p)
    covariance = float(np.cov(d[1:], d[:-1], ddof=1)[0, 1])
    if not np.isfinite(covariance) or covariance > 0:
        return float("nan")
    return float(2 * np.sqrt(-covariance))


def amihud_illiquidity(simple_returns, traded_notional):
    """Mean absolute simple return per unit of traded quote-currency value.

    Use matched observations of a single asset, normally daily. No arbitrary
    volume scaling or missing-value filtering. Currency and notional
    conventions must be comparable before cross-asset comparisons.
    """
    r = _vector(simple_returns)
    q = _vector(traded_notional, positive=True)
    if r.shape != q.shape:
        raise ValueError("returns and notional must align")
    value = float(np.mean(np.abs(r) / q))
    if not np.isfinite(value):
        raise ValueError("illiquidity estimate overflow")
    return value


def _symbols(values):
    a = np.asarray(values, dtype=object)
    if a.ndim != 1 or not len(a) or pd.isna(a).any():
        raise ValueError("need nonmissing one-dimensional discrete symbols")
    try:
        # Validate hashability rather than silently stringify values.
        Counter(a)
    except TypeError as e:
        raise ValueError("symbols must be hashable") from e
    return list(a)


def _entropy(counts):
    total = sum(counts.values())
    return float(-sum((n / total) * log2(n / total) for n in counts.values()))


def shannon_entropy(symbols):
    """Empirical discrete Shannon entropy, bits per symbol."""
    return _entropy(Counter(_symbols(symbols)))


def conditional_entropy(symbols, *, order=1):
    """Plug-in H(next symbol | preceding order symbols), in bits.

    Joint and context counts use the same complete overlapping windows,
    avoiding boundary-sample mismatches. Order zero is Shannon entropy.
    Large order/alphabet relative to sample size biases the estimate down.
    Encode numeric data causally before calling; never fit bins on test data.
    """
    a = _symbols(symbols)
    if isinstance(order, bool) or not isinstance(order, Integral) or not 0 <= order < len(a):
        raise ValueError("order must be a nonnegative integer below sample size")
    if order == 0:
        return _entropy(Counter(a))
    joint = Counter(tuple(a[i-order:i+1]) for i in range(order, len(a)))
    contexts = Counter()
    for window, n in joint.items():
        contexts[window[:-1]] += n
    total = len(a) - order
    # Compute conditional entropy directly, avoiding cancellation of two Hs.
    return float(-sum((n / total) * log2(n / contexts[w[:-1]])
                      for w, n in joint.items()))
