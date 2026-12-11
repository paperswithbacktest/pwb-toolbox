"""Fold-local feature diagnostics for financial ML (AFML, chapter 8).

The supplied CV must be PurgedCombinatorialCV and use positional rows
corresponding exactly to X/y. Importance is diagnostic, not causality.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import check_scoring

from .research_validation import PurgedCombinatorialCV


@dataclass(frozen=True)
class FeatureImportance:
    """Per-split values in input column order; splits are dependent."""
    method: str
    per_split: np.ndarray
    baseline_scores: np.ndarray

    @property
    def mean(self):
        return self.per_split.mean(axis=0)


def purged_feature_importance(estimator, X, y, cv, *, scoring, method="permutation",
                              n_repeats=5, seed=0):
    """Fit fresh models on purged training rows; report importance by split.

    X must be a finite numeric matrix and y a matching 1D target. Put any
    fitted preprocessing inside a cloneable sklearn pipeline. Row order and
    event intervals must agree with the supplied CV; the function cannot
    verify economic data availability. Explicit scoring is required.

    method:
      permutation: held-out baseline score minus score after independently
        shuffling a feature on test rows, averaged over n_repeats.
      single: held-out score of a model using only that input column (SFI);
        values are raw scores, not differences from the all-feature model.
      impurity: feature_importances_ of each fitted full model (MDI).
        Requires the estimator to expose one value per input feature.

    Ordinary permutation breaks time/asset dependence and may produce
    unrealistic feature combinations. This is a diagnostic rather than a
    calibrated significance test. Do not select features on a final holdout.
    Correlated features can substitute for each other. No iid standard errors
    across the overlapping splits are reported.
    """
    if not isinstance(cv, PurgedCombinatorialCV):
        raise ValueError("use a PurgedCombinatorialCV with actual information intervals")
    a = np.asarray(X, dtype=float)
    target = np.asarray(y)
    if (a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all()
            or target.ndim != 1 or len(target) != len(a)):
        raise ValueError("need finite 2D X and aligned 1D y")
    # Explicitly verify that the CV covers exactly these positional rows.
    groups = np.concatenate([cv.group_indices(g) for g in range(cv.n_groups)])
    if not np.array_equal(np.sort(groups), np.arange(len(a))):
        raise ValueError("CV rows do not match X")
    if scoring is None:
        raise ValueError("supply an explicit scorer")
    if method not in ("permutation", "single", "impurity"):
        raise ValueError("unknown feature importance method")
    if (isinstance(n_repeats, bool) or not isinstance(n_repeats, Integral)
            or n_repeats < 1):
        raise ValueError("n_repeats must be a positive integer")
    scorer = check_scoring(estimator, scoring=scoring)
    rng = np.random.default_rng(seed)
    values, baselines = [], []
    for split in cv.split():
        train, test = split.train, split.test
        model = clone(estimator).fit(a[train], target[train])
        baseline = float(scorer(model, a[test], target[test]))
        if method == "permutation":
            result = permutation_importance(
                model, a[test], target[test], scoring=scorer,
                n_repeats=n_repeats, random_state=int(rng.integers(0, 2**31 - 1)),
            ).importances_mean
        elif method == "single":
            result = np.empty(a.shape[1])
            for j in range(a.shape[1]):
                single = clone(estimator).fit(a[train, j:j+1], target[train])
                result[j] = scorer(single, a[test, j:j+1], target[test])
        else:
            if not hasattr(model, "feature_importances_"):
                raise ValueError("estimator does not expose impurity importance")
            result = np.asarray(model.feature_importances_, dtype=float)
        if result.shape != (a.shape[1],) or not np.isfinite(result).all() or not np.isfinite(baseline):
            raise ValueError("invalid feature importance or held-out score")
        values.append(result)
        baselines.append(baseline)
    return FeatureImportance(method, np.stack(values), np.asarray(baselines))
