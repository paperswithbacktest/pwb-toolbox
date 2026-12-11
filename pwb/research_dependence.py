"""Discrete information and distance-correlation diagnostics.

AFML ch.18; Szekely, Rizzo and Bakirov (2007), Measuring and Testing
Dependence by Correlation of Distances, doi:10.1214/009053607000000505.
These are empirical dependence measures, not independent-sample tests.
"""
from collections import Counter
from math import log2
from numbers import Integral

import numpy as np
import pandas as pd


def _discrete(a):
    x = np.asarray(a, dtype=object)
    if x.ndim != 1 or not len(x) or pd.isna(x).any():
        raise ValueError("need nonmissing one-dimensional discrete symbols")
    try:
        Counter(x)
    except TypeError as exc:
        raise ValueError("symbols must be hashable") from exc
    return list(x)


def mutual_information(x, y):
    """Empirical discrete mutual information in bits (aligned samples)."""
    a, b = _discrete(x), _discrete(y)
    if len(a) != len(b):
        raise ValueError("samples must align")
    joint, ca, cb = Counter(zip(a,b)), Counter(a), Counter(b)
    n = len(a)
    return max(0., float(sum((v/n)*log2(v*n/(ca[i]*cb[j]))
                            for (i,j), v in joint.items())))


def variation_of_information(x, y, *, normalized=False):
    """H(X|Y)+H(Y|X), in bits; optional divide by joint entropy."""
    a, b = _discrete(x), _discrete(y)
    if len(a) != len(b):
        raise ValueError("samples must align")
    n = len(a)
    joint, ca, cb = Counter(zip(a,b)), Counter(a), Counter(b)
    vi = float(sum((v/n)*log2(ca[i]*cb[j]/(v*v))
                   for (i,j),v in joint.items()))
    if not normalized:
        return max(0., vi)
    h = -sum((v/n)*log2(v/n) for v in joint.values())
    return float(np.clip(vi/h, 0, 1)) if h > 0 else 0.


def distance_correlation(x, y, *, max_observations=2000):
    """Biased sample distance correlation, scalar or multivariate rows.

    Uses Euclidean distances with double centering (not unbiased U-centering).
    Constant samples return zero. O(n^2) memory; enforce an explicit bound.
    No p-value or adjustment for serial dependence is returned.
    """
    from scipy.spatial.distance import pdist, squareform
    if isinstance(max_observations,bool) or not isinstance(max_observations,Integral) or max_observations<2:
        raise ValueError("max_observations must be >=2")
    arrays = []
    for values in (x,y):
        a = np.asarray(values,dtype=float)
        if a.ndim == 1:
            a = a[:,None]
        if (a.ndim!=2 or not a.shape[1] or not 2<=len(a)<=max_observations
                or not np.isfinite(a).all()):
            raise ValueError("need finite aligned sample rows within budget")
        arrays.append(a)
    if len(arrays[0]) != len(arrays[1]):
        raise ValueError("samples must align")
    centered = []
    for a in arrays:
        scale = np.max(np.abs(a))
        if scale == 0:
            return 0.
        d = squareform(pdist(a/scale))
        d = d-d.mean(axis=0)[None,:]-d.mean(axis=1)[:,None]+d.mean()
        centered.append(d)
    a,b = centered
    denominator = np.sqrt(np.mean(a*a)*np.mean(b*b))
    if denominator <= 0:
        return 0.
    return float(np.sqrt(np.clip(np.mean(a*b)/denominator,0,1)))
