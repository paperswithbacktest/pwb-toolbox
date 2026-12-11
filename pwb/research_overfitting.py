"""Combinatorially symmetric cross-validation of fixed strategy returns.

Reference: Bailey, Borwein, Lopez de Prado and Zhu, The Probability of
Backtest Overfitting (2017), doi:10.21314/JCF.2016.322.
Original implementation of the mathematical definitions.

CSCV measures selection instability in an observed candidate set, not
future profitability. It does not refit models, purge labels or simulate
prospective deployment.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class CSCVSplit:
    """Evidence from one symmetric partition, with equally weighted IS ties."""

    in_sample_blocks: tuple[int, ...]
    selected: tuple[int, ...]
    in_sample_sharpe: float
    out_of_sample_sharpe: tuple[float, ...]
    relative_ranks: tuple[float, ...]
    logits: tuple[float, ...]
    overfit_fraction: float
    strict_below_median_fraction: float


@dataclass(frozen=True)
class CSCVResult:
    pbo: float
    strict_below_median: float
    splits: tuple[CSCVSplit, ...]
    n_candidates: int
    n_observations: int
    n_blocks: int


def _positive_int(value, name):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or value < 1):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _sharpe(columns, blocks):
    """Native-frequency sample Sharpe; constant columns are undefined."""
    scale = np.max(np.abs(columns), axis=0)
    if np.any(scale == 0):
        raise ValueError(f"zero returns in blocks {blocks}; Sharpe undefined")
    normalized = columns / scale
    sigma = normalized.std(axis=0, ddof=1)
    if np.any(sigma <= 0):
        raise ValueError(f"constant returns in blocks {blocks}; Sharpe undefined")
    values = normalized.mean(axis=0) / sigma
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite Sharpe in blocks {blocks}")
    return values


def probability_of_backtest_overfitting(
    excess_returns, *, n_blocks=8, max_splits=10000
) -> CSCVResult:
    """Estimate PBO with exhaustive symmetric splits and Sharpe selection.

    Parameters
    ----------
    excess_returns : array-like, shape (observations, candidates)
        Aligned, equally spaced, finite net excess returns. Columns are
        fixed candidate backtests, including unsuccessful trials; rows
        are chronological. No imputation, dropping or automatic alignment.
        Callers must align and verify provenance before calling this function.
    n_blocks : int
        Even number of equal contiguous blocks. Observation count must
        divide exactly, and each half must contain >= 2 observations.
    max_splits : int
        Safety bound on the number of symmetric partitions.

    Notes
    -----
    Select the highest in-sample Sharpe in each partition; evaluate its
    out-of-sample rank (ascending, average ties) among *all* candidates.
    Relative rank is rank/(N+1), logit is log(p/(1-p)). PBO is the average
    fraction of logits <= 0. Exact IS ties are averaged uniformly within
    each partition, avoiding arbitrary column-order tie breaking. The
    strict-below-median rate is also returned to make the treatment of
    median ties explicit.

    Constant-return candidates in any half make Sharpe undefined; fail
    rather than silently exclude candidates or partitions. An all-zero
    failed experiment needs an explicit alternative scoring protocol,
    not silent removal. CSCV assumes the candidate return matrix is
    already valid; it cannot repair leakage or incomplete trial logs.
    """
    n_blocks = _positive_int(n_blocks, "n_blocks")
    max_splits = _positive_int(max_splits, "max_splits")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be even and at least two")
    if comb(n_blocks, n_blocks // 2) > max_splits:
        raise ValueError("split count exceeds max_splits")

    matrix = np.asarray(excess_returns, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("need a 2D return matrix with at least two candidates")
    n_rows, n_candidates = matrix.shape
    if n_rows < 4 or n_rows % n_blocks or n_rows < n_blocks:
        raise ValueError("need >=4 rows evenly divisible into nonempty blocks")
    if not np.isfinite(matrix).all():
        raise ValueError("returns must be finite; align candidates explicitly")

    blocks = np.split(matrix, n_blocks, axis=0)
    all_groups = tuple(range(n_blocks))
    scores = {}
    # Cache only one vector of scores per symmetric half, not return matrices.
    for groups in combinations(all_groups, n_blocks // 2):
        scores[groups] = _sharpe(np.concatenate([blocks[g] for g in groups]),
                                  groups)

    results = []
    for groups, ins in scores.items():
        complement = tuple(g for g in all_groups if g not in groups)
        outs = scores[complement]
        selected = np.flatnonzero(ins == ins.max())
        ranks = rankdata(outs, method="average")[selected] / (n_candidates + 1)
        logits = np.log(ranks) - np.log1p(-ranks)
        # Compare ranks directly to avoid floating-point sign issues at 0.5.
        results.append(CSCVSplit(
            groups, tuple(map(int, selected)), float(ins.max()),
            tuple(map(float, outs[selected])), tuple(map(float, ranks)),
            tuple(map(float, logits)), float(np.mean(ranks <= .5)),
            float(np.mean(ranks < .5)),
        ))
    return CSCVResult(
        float(np.mean([r.overfit_fraction for r in results])),
        float(np.mean([r.strict_below_median_fraction for r in results])),
        tuple(results), n_candidates, n_rows, n_blocks,
    )
