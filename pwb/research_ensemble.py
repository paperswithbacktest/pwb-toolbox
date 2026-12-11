"""Training-fold sequential bagging and orthogonal feature preprocessing."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .research_sampling import sequential_bootstrap


def orthogonal_features(n_components=None):
    """Unfitted standardized PCA pipeline; fit only within training folds.

    No feature-selection or stationarity decision is performed automatically.
    Eigenvector signs are arbitrary; record the learned transformation.
    """
    return make_pipeline(StandardScaler(), PCA(n_components=n_components, svd_solver="full"))


@dataclass(frozen=True)
class SequentialBagging:
    """Fitted ensemble; classes are in sorted global training-label order."""
    models: tuple
    classes_: np.ndarray
    draws: tuple

    def predict_proba(self, X):
        probabilities = np.zeros((len(X), len(self.classes_)))
        for model in self.models:
            p = np.asarray(model.predict_proba(X), dtype=float)
            classes = np.asarray(model.classes_)
            if (p.shape != (len(X), len(classes)) or not np.isfinite(p).all()
                    or np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1.)):
                raise ValueError("invalid base probability output")
            for j, cls in enumerate(classes):
                position = np.flatnonzero(self.classes_ == cls)
                if len(position) != 1:
                    raise ValueError("unexpected base model class")
                probabilities[:, position[0]] += p[:, j]
        return probabilities / len(self.models)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def fit_sequential_bagging(estimator, X, y, indicator, *, n_estimators=10,
                           sample_length=None, seed=0):
    """Fit fresh estimators on sequential-bootstrap draws of one training fold.

    Indicator columns match the supplied X/y rows; rows are observed bars.
    Each draw is with replacement; retain duplicate samples and log indices.
    A fresh random_state is set on every estimator/pipeline parameter named
    random_state, if exposed. If a draw lacks a required class and the model
    cannot fit, fail explicitly instead of retrying until successful.
    No OOB score: overlapping event labels invalidate naive OOB evaluation.
    Use purged validation for evaluation; bound dense indicator size.
    """
    a, target, ind = np.asarray(X, dtype=float), np.asarray(y), np.asarray(indicator)
    if (a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all()
            or target.shape != (len(a),) or ind.ndim != 2 or ind.shape[1] != len(a)):
        raise ValueError("X, y and event indicator columns must align")
    if (isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral)
            or n_estimators < 1):
        raise ValueError("n_estimators must be positive")
    classes = np.unique(target)
    if len(classes) < 2:
        raise ValueError("need at least two training classes")
    rng = np.random.default_rng(seed)
    models, draws = [], []
    for _ in range(n_estimators):
        indices = sequential_bootstrap(ind, sample_length=sample_length,
                                       seed=int(rng.integers(0, 2**31-1)))
        model = clone(estimator)
        seeds = {key:int(rng.integers(0, 2**31-1))
                 for key in sorted(model.get_params(deep=True))
                 if key.split("__")[-1] == "random_state"}
        model.set_params(**seeds).fit(a[indices], target[indices])
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise ValueError("base classifier must expose probabilities and classes")
        models.append(model)
        draws.append(indices)
    return SequentialBagging(tuple(models), classes, tuple(draws))
