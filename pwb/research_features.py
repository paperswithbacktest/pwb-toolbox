"""Causal fixed-width fractional differentiation (AFML, chapter 5)."""
from numbers import Integral
import numpy as np


def fractional_weights(d, *, tolerance=1e-4, max_terms=10000):
    """Lag-ordered binomial weights, truncated before first abs(weight)<tolerance.

    Supports 0 <= d <= 1. Fail if max_terms is insufficient; no silent cap.
    The coefficient threshold is not a bound on total discarded mass.
    """
    if (not np.isfinite(d) or not 0 <= d <= 1
            or not np.isfinite(tolerance) or not 0 < tolerance < 1
            or isinstance(max_terms, bool) or not isinstance(max_terms, Integral)
            or max_terms < 1):
        raise ValueError("invalid differencing order, tolerance or max_terms")
    weights = [1.]
    for k in range(1, max_terms + 1):
        nxt = weights[-1] * (k - 1 - d) / k
        if abs(nxt) < tolerance:
            return np.array(weights)
        if k == max_terms:
            break
        weights.append(nxt)
    raise ValueError("max_terms insufficient for requested tolerance")


def fractional_difference(values, d, *, tolerance=1e-4, max_terms=10000):
    """Causal convolution; warmup positions are NaN, no filling or fitting.

    One finite chronological series per call. Fit the order and truncation
    on training data only, then freeze them. Historical warmup is allowed.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("need a nonempty finite one-dimensional series")
    w = fractional_weights(d, tolerance=tolerance, max_terms=max_terms)
    result = np.full(len(x), np.nan)
    if len(x) >= len(w):
        result[len(w)-1:] = np.convolve(x, w, mode="valid")
    return result
