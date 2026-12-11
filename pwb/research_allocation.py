"""Long-only hierarchical risk parity (AFML, chapter 16).

Original implementation of correlation clustering and recursive bisection.
"""
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def hierarchical_risk_parity(covariance):
    """Allocate unit capital to assets in covariance matrix input order.

    Accepts a finite symmetric positive-semidefinite covariance matrix
    with strictly positive diagonal. Uses single-linkage clustering of
    sqrt((1-correlation)/2), then inverse-variance cluster risk and
    recursive bisection. No return forecasts, leverage, turnover or caps.
    Singular matrices are allowed unless a cluster has zero variance.
    Clustering ties may depend on input ordering.
    """
    cov = np.asarray(covariance, dtype=float)
    if (cov.ndim != 2 or not cov.shape[0] or cov.shape[0] != cov.shape[1]
            or not np.isfinite(cov).all() or np.any(np.diag(cov) <= 0)):
        raise ValueError("need finite square covariance with positive diagonal")
    cov = cov / np.max(np.diag(cov))
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    cov = (cov + cov.T) / 2
    if np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    n = len(cov)
    if n == 1:
        return np.ones(1)
    vol = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(vol, vol), -1, 1)
    distance = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="single"))
    weights = np.ones(n)

    def variance(indices):
        c = cov[np.ix_(indices, indices)]
        diagonal = np.diag(c)
        inverse = diagonal.min() / diagonal
        w = inverse / inverse.sum()
        v = float(w @ c @ w)
        if v <= 0 or not np.isfinite(v):
            raise ValueError("cluster variance must be positive")
        return v

    queue = [order]
    while queue:
        group = queue.pop()
        if len(group) < 2:
            continue
        left, right = np.array_split(group, [len(group) // 2])
        vl, vr = variance(left), variance(right)
        weights[left] *= vr / (vl + vr)
        weights[right] *= vl / (vl + vr)
        queue.extend([left, right])
    return weights / weights.sum()
