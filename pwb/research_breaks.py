"""Fixed-break regression and right-tailed unit-root research diagnostics.

Chow (1960), Econometrica, doi:10.2307/1910133; Phillips, Shi and Yu
(2015), International Economic Review, doi:10.1111/iere.12131; AFML ch.17.
Independent implementations of the mathematical definitions.

Raw BSADF statistics are not p-values or automatic bubble/market signals.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.stats import f


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _ols(x, y):
    """QR OLS on full-rank finite design; return coefficients, RSS and R."""
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) < k:
        raise ValueError("insufficient observations or rank-deficient regression")
    q, r = np.linalg.qr(x, mode="reduced")
    beta = np.linalg.solve(r, q.T @ y)
    resid = y - x @ beta
    rss = float(resid @ resid)
    if not np.isfinite(rss):
        raise ValueError("regression residual overflow")
    return beta, rss, r


@dataclass(frozen=True)
class ChowResult:
    statistic: float
    p_value: float
    numerator_df: int
    denominator_df: int


def chow_test(X, y, split):
    """Test a pre-specified break in all regression coefficients.

    X includes any desired intercept/trend; split is the first row of the
    second segment. Classical F test assumes independent normal errors,
    constant variance, and a breakpoint fixed before inspecting results.
    Do not use this p-value for a breakpoint selected by scanning.
    """
    x, target = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    split = _integer(split, "split", 1)
    if (x.ndim != 2 or not x.shape[1] or target.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(target).all()):
        raise ValueError("need finite aligned 2D design and 1D response")
    n, k = x.shape
    if split <= k or n - split <= k:
        raise ValueError("each regime needs more rows than coefficients")
    _, pooled, _ = _ols(x, target)
    _, left, _ = _ols(x[:split], target[:split])
    _, right, _ = _ols(x[split:], target[split:])
    unrestricted = left + right
    if unrestricted <= 0:
        raise ValueError("zero residual variance; Chow F undefined")
    denominator_df = n - 2*k
    statistic = max(0., pooled - unrestricted) / k / (unrestricted / denominator_df)
    if not np.isfinite(statistic):
        raise ValueError("nonfinite Chow statistic")
    return ChowResult(float(statistic), float(f.sf(statistic, k, denominator_df)),
                      k, denominator_df)


def _series(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("need a finite one-dimensional level series")
    return x


def adf_t_statistic(values, *, lags=0, trend=False):
    """OLS t-statistic on lagged level in delta-y regression.

    Intercept always included; optional deterministic linear trend.
    Lags are fixed, not selected on the input. Reject singular designs
    and zero residual variance. For explosive-root inference the relevant
    tail is the right tail, not conventional left-tailed ADF p-values.
    """
    y = _series(values)
    lags = _integer(lags, "lags", 0)
    if len(y) <= 2*lags + 3 + int(bool(trend)):
        raise ValueError("not enough observations for ADF regression")
    # Scaling and centering with an intercept preserves the level t-statistic.
    scale = np.max(np.abs(y))
    if scale == 0:
        raise ValueError("constant series")
    y = y / scale
    y = y - y.mean()
    d = np.diff(y)
    n = len(d) - lags
    columns = [np.ones(n), y[lags:-1]]
    if trend:
        columns.append(np.arange(n, dtype=float) / n)
    columns += [d[lags-j:len(d)-j] for j in range(1, lags+1)]
    x = np.column_stack(columns)
    # Normalize nonconstant columns to improve conditioning; coefficient
    # standard errors transform by the same positive factor.
    norms = np.linalg.norm(x[:, 1:], axis=0)
    if np.any(norms == 0):
        raise ValueError("constant ADF regressor")
    x[:, 1:] /= norms
    beta, rss, r = _ols(x, d[lags:])
    if rss <= 0:
        raise ValueError("zero residual variance")
    inverse_r = np.linalg.solve(r, np.eye(x.shape[1]))
    variance = rss / (n - x.shape[1]) * float(inverse_r[1] @ inverse_r[1])
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError("invalid level coefficient variance")
    return float(beta[1] / np.sqrt(variance))


def bsadf_series(values, *, min_window, lags=0, trend=False,
                 max_window=None, max_regressions=100_000):
    """Backward supremum ADF at each endpoint (chronological prefix only).

    For every endpoint, maximize the right-tailed ADF t-statistic over
    starts yielding windows of min_window or more level observations.
    Optional max_window defines an explicitly bounded-window variant.
    Warmup positions are NaN. Degenerate windows raise rather than being
    silently skipped. The guard bounds the number of regressions, not RAM
    or elapsed time. This reference algorithm is intended for bounded
    research samples, not high-frequency production.

    No critical values are supplied: calibrate the actual window, lag,
    deterministic-term and monitoring protocol independently. Ordinary
    ADF critical values are not valid for this supremum statistic.
    """
    y = _series(values)
    lags = _integer(lags, "lags", 0)
    minimum = _integer(min_window, "min_window", 2*lags + 4 + int(bool(trend)))
    budget = _integer(max_regressions, "max_regressions", 1)
    maximum = len(y) if max_window is None else _integer(max_window, "max_window", minimum)
    if minimum > len(y):
        return np.full(len(y), np.nan)
    count = sum(min(end, maximum)-minimum+1 for end in range(minimum, len(y)+1))
    if count > budget:
        raise ValueError("BSADF regression budget exceeded")
    result = np.full(len(y), np.nan)
    for end in range(minimum, len(y)+1):
        result[end-1] = max(
            adf_t_statistic(y[start:end], lags=lags, trend=trend)
            for start in range(max(0, end-maximum), end-minimum+1)
        )
    return result
