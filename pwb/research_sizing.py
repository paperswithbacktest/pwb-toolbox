"""Probability-based conviction sizing (AFML, chapter 10)."""
from numbers import Integral

import numpy as np
from scipy.special import ndtr


def probability_bet_size(probability, *, n_classes=2, side=1, allow_reversal=False):
    """Transform calibrated class probabilities into bounded signed exposures.

    z = (p - 1/K) / sqrt(p*(1-p)); conviction = 2*Phi(z)-1.
    Default clips negative conviction to zero (no reversal of primary side).
    With allow_reversal=True, below-chance probability reverses that side.
    Endpoints p=0/1 use analytic limits. Scalar or 1D probability; side must
    be scalar or matching 1D array of -1/+1. Output is a target fraction,
    not an order, leverage decision or optimal Kelly fraction.
    """
    p = np.asarray(probability, dtype=float)
    s = np.asarray(side, dtype=float)
    if (isinstance(n_classes, bool) or not isinstance(n_classes, Integral)
            or n_classes < 2):
        raise ValueError("n_classes must be an integer >= 2")
    if (p.ndim > 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or (s.ndim != 0 and s.shape != p.shape)
            or not np.isin(s, [-1, 1]).all()):
        raise ValueError("invalid probability or side")
    with np.errstate(divide="ignore"):
        z = (p - 1. / n_classes) / np.sqrt(p * (1 - p))
    conviction = 2 * ndtr(z) - 1
    if not allow_reversal:
        conviction = np.maximum(conviction, 0.)
    result = s * conviction
    return float(result) if result.ndim == 0 else result
