"""Strictly trailing purged folds, nested selection and binary calibration.

AFML chapters 7–10: label completion, selection isolation, probability
calibration and transparent baselines. This is a conservative walk-forward
protocol, distinct from symmetric CPCV.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import check_scoring
from sklearn.model_selection import ParameterGrid

from .research_validation import _timestamps


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _intervals(starts, ends):
    a, b = _timestamps(starts), _timestamps(ends)
    if (not len(a) or len(a) != len(b) or np.any(a[1:] < a[:-1])
            or np.any(b < a)):
        raise ValueError("need sorted, aligned closed information intervals")
    return a, b


def _folds(a, b, groups):
    dates, inverse = np.unique(a, return_inverse=True)
    if len(dates) < groups+1:
        raise ValueError("not enough distinct dates for walk-forward splits")
    blocks = np.array_split(np.arange(len(dates)), groups+1)
    for block in blocks[1:]:
        test = np.flatnonzero(np.isin(inverse, block))
        cutoff = a[test[0]]
        train = np.flatnonzero((a < cutoff) & (b < cutoff))
        if not len(train):
            raise ValueError("purging leaves no trailing training observations")
        yield train, test


def purged_walk_forward(starts, ends, *, n_splits=4):
    """Expanding training folds, purging labels touching the test start.

    Group equal start timestamps together. The first chronological block is
    warmup; each later block is tested once. No post-test embargo because
    no future rows are eligible for training. Include feature information
    spans in intervals where required. Returns positional indices.
    """
    a, b = _intervals(starts, ends)
    return list(_folds(a, b, _positive(n_splits, "n_splits")))


@dataclass(frozen=True)
class NestedFold:
    train: np.ndarray
    test: np.ndarray
    best_params: dict
    inner_scores: tuple
    outer_score: float
    prediction: np.ndarray


def nested_walk_forward(estimator, X, y, starts, ends, *, param_grid, scoring,
                        outer_splits=4, inner_splits=3, max_candidates=100):
    """Nested grid selection; no outer scores feed inner decisions.

    All fitted transforms belong inside a cloneable sklearn pipeline.
    All candidates use identical inner folds and explicit scoring. Tie
    breaks follow deterministic ParameterGrid order. No hidden retries or
    dropped failures. Returns outer-fold predictions and trial evidence.
    These outer folds are development evaluation, not the untouched final
    prospective holdout. The function does not consume that holdout.
    """
    a, b = _intervals(starts, ends)
    x, target = np.asarray(X, dtype=float), np.asarray(y)
    if (x.ndim != 2 or not x.shape[1] or len(x) != len(a)
            or target.shape != (len(a),) or not np.isfinite(x).all()
            or scoring is None):
        raise ValueError("need aligned finite X, y and explicit scoring")
    outer_splits = _positive(outer_splits, "outer_splits")
    inner_splits = _positive(inner_splits, "inner_splits")
    max_candidates = _positive(max_candidates, "max_candidates")
    grid = ParameterGrid(param_grid)
    if not 1 <= len(grid) <= max_candidates:
        raise ValueError("candidate count exceeds budget or is zero")
    candidates = list(grid)
    scorer = check_scoring(estimator, scoring=scoring)
    results = []
    for train, test in _folds(a, b, outer_splits):
        folds = list(_folds(a[train], b[train], inner_splits))
        scores = []
        for params in candidates:
            vals = []
            for it, iv in folds:
                model = clone(estimator).set_params(**params).fit(x[train[it]], target[train[it]])
                vals.append(float(scorer(model, x[train[iv]], target[train[iv]])))
            if not np.isfinite(vals).all():
                raise ValueError("nonfinite inner score")
            scores.append(float(np.mean(vals)))
        best = candidates[int(np.argmax(scores))]
        model = clone(estimator).set_params(**best).fit(x[train], target[train])
        outer = float(scorer(model, x[test], target[test]))
        if not np.isfinite(outer):
            raise ValueError("nonfinite outer score")
        results.append(NestedFold(train, test, dict(best), tuple(scores),
                                  outer, np.asarray(model.predict(x[test]))))
    return results


def calibrate_binary(estimator, X, y, starts, ends, *, n_splits=4):
    """Train binary base model and sigmoid calibration on trailing OOF scores.

    Base estimator must implement predict_proba and binary labels 0/1.
    Calibration sees only predictions from models that did not train on
    those rows. The caller must pass *outer training data only*; evaluate
    calibration on a separately held-out period. No model selection here.
    Fit base model again on all supplied training rows; calibrator maps
    clipped log-odds of its probability to calibrated probability.
    """
    a, b = _intervals(starts, ends)
    x, target = np.asarray(X, dtype=float), np.asarray(y)
    if (x.ndim != 2 or len(x) != len(a) or not x.shape[1]
            or target.shape != (len(a),) or not np.isfinite(x).all()
            or not np.array_equal(np.unique(target), [0, 1])):
        raise ValueError("need finite aligned features and both binary labels")
    probability, labels = [], []
    for train, test in _folds(a, b, _positive(n_splits, "n_splits")):
        if len(np.unique(target[train])) != 2:
            raise ValueError("calibration training fold lacks a class")
        model = clone(estimator).fit(x[train], target[train])
        probability.extend(_positive_probability(model, x[test]))
        labels.extend(target[test])
    if len(np.unique(labels)) != 2:
        raise ValueError("OOF calibration labels lack a class")
    calibrator = LogisticRegression(solver="lbfgs").fit(_log_odds(probability), labels)
    model = clone(estimator).fit(x, target)
    return BinaryCalibration(model, calibrator)


def _positive_probability(model, X):
    classes = np.asarray(model.classes_)
    if not np.array_equal(classes, [0, 1]):
        raise ValueError("base model must expose classes 0,1")
    p = np.asarray(model.predict_proba(X), dtype=float)
    if (p.shape != (len(X), 2) or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1.)):
        raise ValueError("invalid probability output")
    return p[:, 1]


def _log_odds(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


@dataclass(frozen=True)
class BinaryCalibration:
    estimator: object
    calibrator: object

    def predict_proba(self, X):
        return self.calibrator.predict_proba(_log_odds(_positive_probability(self.estimator, X)))
