"""Selection-aware Sharpe diagnostics for research, not trading signals.

References:
Bailey and Lopez de Prado, The Sharpe Ratio Efficient Frontier (2012).
Bailey and Lopez de Prado, The Deflated Sharpe Ratio (2014),
https://doi.org/10.3905/jpm.2014.40.5.094.

Use equally spaced excess returns and *per-observation* Sharpe ratios.
The asymptotic formula does not correct for serial dependence.
"""

from dataclasses import dataclass
from math import e, isfinite, sqrt
from numbers import Integral

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm


@dataclass(frozen=True)
class SharpeEstimate:
    """Unannualized Sharpe and central moments (Pearson kurtosis)."""

    sharpe: float
    observations: int
    skewness: float
    kurtosis: float


def estimate_sharpe(excess_returns) -> SharpeEstimate:
    """Estimate Sharpe from a one-dimensional finite excess-return series.

    Sample standard deviation (ddof=1) for Sharpe, empirical standardized
    central moments for skewness and non-excess kurtosis. No missing-value
    filtering, annualization, frequency inference or risk-free adjustment.
    """
    r = np.asarray(excess_returns, dtype=float)
    if r.ndim != 1 or r.size < 4 or not np.isfinite(r).all():
        raise ValueError("need at least four finite, equally spaced returns")
    # Normalize scale first so the statistic is invariant to return units.
    scale = np.max(np.abs(r))
    if scale == 0:
        raise ValueError("constant returns have undefined Sharpe")
    r = r / scale
    centered = r - np.mean(r)
    sd = np.std(r, ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        raise ValueError("constant returns have undefined Sharpe")
    z = centered / np.sqrt(np.mean(centered ** 2))
    return SharpeEstimate(float(np.mean(r) / sd), int(r.size),
                          float(np.mean(z ** 3)), float(np.mean(z ** 4)))


def probabilistic_sharpe_ratio(
    estimate: SharpeEstimate, benchmark_sharpe: float = 0.0
) -> float:
    """Asymptotic one-sided PSR against a fixed per-period Sharpe threshold.

    Kurtosis is Pearson (normal = 3), not excess. Both Sharpe ratios must
    have the same frequency. Not a calibrated probability of future profit.
    """
    s, t, g3, g4 = (estimate.sharpe, estimate.observations,
                    estimate.skewness, estimate.kurtosis)
    if (isinstance(t, bool) or not isinstance(t, Integral) or t < 4
            or not all(isfinite(x) for x in (s, g3, g4, benchmark_sharpe))
            or g4 < 1 or g4 + 1e-10 < 1 + g3 ** 2):
        raise ValueError("invalid observations, moments or Sharpe threshold")
    variance_factor = 1 - g3 * s + (g4 - 1) * s ** 2 / 4
    if not isfinite(variance_factor) or variance_factor <= 0:
        raise ValueError("nonpositive or invalid estimated Sharpe variance")
    return float(ndtr((s - benchmark_sharpe) * sqrt(t - 1)
                      / sqrt(variance_factor)))


def expected_maximum_sharpe(
    trial_sharpe_std: float, independent_trials: int
) -> float:
    """Approximate expected best Sharpe under a zero-mean Gaussian null.

    The caller supplies the cross-trial Sharpe standard deviation in native
    frequency and a defensible number of independent trials. No automatic
    estimation of effective trials. The extreme-value approximation is
    asymptotic; especially for small trial counts it is approximate.
    """
    if (isinstance(independent_trials, bool)
            or not isinstance(independent_trials, Integral)
            or independent_trials < 1):
        raise ValueError("independent_trials must be a positive integer")
    if not isfinite(trial_sharpe_std) or trial_sharpe_std < 0:
        raise ValueError("trial_sharpe_std must be finite and nonnegative")
    if independent_trials == 1:
        return 0.0
    if trial_sharpe_std == 0:
        raise ValueError("multiple trials require positive Sharpe dispersion")
    gamma = 0.5772156649015329
    # Inverse survival avoids rounding 1 - 1/N to 1 for large N.
    return float(trial_sharpe_std * (
        (1 - gamma) * norm.isf(1 / independent_trials)
        + gamma * norm.isf(1 / (independent_trials * e))
    ))


def deflated_sharpe_ratio(
    estimate: SharpeEstimate, trial_sharpe_std: float, independent_trials: int
) -> float:
    """PSR against the expected maximum Sharpe under the selection null."""
    threshold = expected_maximum_sharpe(trial_sharpe_std, independent_trials)
    return probabilistic_sharpe_ratio(estimate, threshold)
