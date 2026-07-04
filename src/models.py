"""
models.py
=========
Defines every classifier used in the 8-model comparison:

    Custom (implemented from scratch, scikit-learn compatible):
        - FuzzyKNN
        - RotationForest
        - FuzzyRandomForest

    Off-the-shelf (scikit-learn / boosting libraries):
        - ExtraTreesClassifier
        - GradientBoostingClassifier
        - LGBMClassifier
        - XGBClassifier
        - CatBoostClassifier

`build_model_registry()` returns the single source of truth consumed by
both `train.py` (baseline + GWO-optimised training) and
`feature_selection.py` (GWO hyperparameter search spaces).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, NamedTuple, Sequence

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils import RANDOM_STATE

__all__ = [
    "FuzzyRandomForest",
    "FuzzyKNN",
    "RotationForest",
    "ModelSpec",
    "build_model_registry",
]


# --------------------------------------------------------------------------- #
# Custom Model 1 — Fuzzy Random Forest
# --------------------------------------------------------------------------- #
class FuzzyRandomForest(BaseEstimator, ClassifierMixin):
    """Random forest whose prediction is the *averaged* per-tree class
    probability (a soft / "fuzzy" vote) rather than a hard majority vote.
    """

    def __init__(self, n_estimators=100, max_depth=None,
                 min_samples_split=2, fuzzy_m=1.0, random_state=RANDOM_STATE):
        self.n_estimators = int(round(max(1, n_estimators)))
        self.max_depth = (
            int(round(max_depth)) if max_depth and not np.isnan(max_depth) else None
        )
        self.min_samples_split = int(round(max(2, min_samples_split)))
        self.fuzzy_m = fuzzy_m
        self.random_state = random_state

    def fit(self, X, y):
        self._rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._rf.fit(X, y)
        self.classes_ = self._rf.classes_
        return self

    def predict_proba(self, X):
        return np.array([t.predict_proba(X) for t in self._rf.estimators_]).mean(axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Custom Model 2 — Fuzzy KNN
# --------------------------------------------------------------------------- #
class FuzzyKNN(BaseEstimator, ClassifierMixin):
    """K-Nearest-Neighbours classifier with fuzzy class membership, based
    on Keller et al.'s Fuzzy-KNN algorithm.
    """

    def __init__(self, n_neighbors=5, m=2.0):
        self.n_neighbors = n_neighbors
        self.m = m

    def fit(self, X, y):
        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = np.unique(y)

        knn = KNeighborsClassifier(n_neighbors=min(self.n_neighbors + 1, len(X)))
        knn.fit(X, y)
        dists, idxs = knn.kneighbors(X)

        self.U_ = np.zeros((len(X), len(self.classes_)))
        for i, nb_idx in enumerate(idxs):
            nb_idx = nb_idx[1:] if dists[i, 0] < 1e-10 else nb_idx
            for ci, c in enumerate(self.classes_):
                self.U_[i, ci] = (y[nb_idx] == c).mean()

        self._nbrs = NearestNeighbors(n_neighbors=self.n_neighbors, n_jobs=-1).fit(X)
        return self

    def predict_proba(self, X):
        exp = 2.0 / (self.m - 1)
        dists, idxs = self._nbrs.kneighbors(X)
        dists = np.where(dists < 1e-10, 1e-10, dists)
        weights = 1.0 / (dists ** exp)
        w_sum = weights.sum(axis=1, keepdims=True)

        proba = np.zeros((len(X), len(self.classes_)))
        for ci in range(len(self.classes_)):
            proba[:, ci] = (weights * self.U_[idxs, ci]).sum(axis=1) / w_sum[:, 0]

        row_sum = proba.sum(axis=1, keepdims=True)
        return proba / np.where(row_sum == 0, 1, row_sum)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Custom Model 3 — Rotation Forest
# --------------------------------------------------------------------------- #
class RotationForest(BaseEstimator, ClassifierMixin):
    """Ensemble of decision trees, each trained on a PCA-rotated feature
    space (Rodriguez et al., 2006), which encourages diversity between
    trees while preserving all variance in the data.
    """

    def __init__(self, n_estimators=20, K=3, random_state=RANDOM_STATE):
        self.n_estimators = n_estimators
        self.K = K
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        self.rotations_ = []
        n_feat = X.shape[1]

        for _ in range(self.n_estimators):
            feat_order = rng.permutation(n_feat)
            groups = np.array_split(feat_order, self.K)
            R = np.zeros((n_feat, n_feat))
            for grp in groups:
                pca = PCA(n_components=len(grp))
                idx = rng.choice(len(X), size=int(0.75 * len(X)), replace=False)
                pca.fit(X[np.ix_(idx, grp)])
                for ri, fi in enumerate(grp):
                    R[fi, grp] = pca.components_[ri]
            dt = DecisionTreeClassifier(random_state=int(rng.integers(1e6)))
            dt.fit(X @ R, y)
            self.estimators_.append(dt)
            self.rotations_.append(R)
        return self

    def predict_proba(self, X):
        proba = np.zeros((len(X), len(self.classes_)))
        for dt, R in zip(self.estimators_, self.rotations_):
            proba += dt.predict_proba(X @ R)
        return proba / self.n_estimators

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Model registry — shared by train.py and feature_selection.py
# --------------------------------------------------------------------------- #
class ModelSpec(NamedTuple):
    """Everything needed to baseline-train and GWO-optimise one model."""

    factory: Callable[[Sequence[float]], Any]
    lower_bounds: Sequence[float]
    upper_bounds: Sequence[float]
    param_names: Sequence[str]
    default_model: Any


def build_model_registry(random_state: int = RANDOM_STATE) -> Dict[str, ModelSpec]:
    """Build the ordered dict of all 8 models with their GWO search spaces.

    Returns:
        Dict mapping model display name -> ModelSpec(factory, lb, ub,
        param_names, default_model_instance).
    """
    registry: Dict[str, ModelSpec] = {
        "Fuzzy KNN": ModelSpec(
            factory=lambda p: FuzzyKNN(n_neighbors=max(1, int(round(p[0]))), m=p[1]),
            lower_bounds=[3, 1.5],
            upper_bounds=[15, 3.0],
            param_names=["n_neighbors", "m"],
            default_model=FuzzyKNN(n_neighbors=5, m=2.0),
        ),
        "Rotation Forest": ModelSpec(
            factory=lambda p: RotationForest(
                n_estimators=max(5, int(round(p[0]))),
                K=max(2, int(round(p[1]))),
                random_state=random_state,
            ),
            lower_bounds=[10, 2],
            upper_bounds=[50, 8],
            param_names=["n_estimators", "K"],
            default_model=RotationForest(n_estimators=20, K=3, random_state=random_state),
        ),
        "Fuzzy Random Forest": ModelSpec(
            factory=lambda p: FuzzyRandomForest(
                n_estimators=max(10, int(round(p[0]))),
                max_depth=int(round(p[1])),
                min_samples_split=max(2, int(round(p[2]))),
                fuzzy_m=p[3],
                random_state=random_state,
            ),
            lower_bounds=[10, 3, 2, 1.0],
            upper_bounds=[150, 20, 20, 3.0],
            param_names=["n_estimators", "max_depth", "min_samples_split", "fuzzy_m"],
            default_model=FuzzyRandomForest(n_estimators=100, random_state=random_state),
        ),
        "Extra Trees": ModelSpec(
            factory=lambda p: ExtraTreesClassifier(
                n_estimators=max(50, int(round(p[0]))),
                max_depth=max(3, int(round(p[1]))),
                min_samples_leaf=max(1, int(round(p[2]))),
                random_state=random_state,
                n_jobs=-1,
            ),
            lower_bounds=[50, 3, 1],
            upper_bounds=[200, 20, 10],
            param_names=["n_estimators", "max_depth", "min_samples_leaf"],
            default_model=ExtraTreesClassifier(
                n_estimators=100, random_state=random_state, n_jobs=-1
            ),
        ),
        "Gradient Boosting": ModelSpec(
            factory=lambda p: GradientBoostingClassifier(
                n_estimators=max(50, int(round(p[0]))),
                learning_rate=p[1],
                max_depth=max(2, int(round(p[2]))),
                random_state=random_state,
            ),
            lower_bounds=[50, 0.01, 2],
            upper_bounds=[200, 0.30, 8],
            param_names=["n_estimators", "learning_rate", "max_depth"],
            default_model=GradientBoostingClassifier(
                n_estimators=100, random_state=random_state
            ),
        ),
        "LGBM": ModelSpec(
            factory=lambda p: LGBMClassifier(
                n_estimators=max(50, int(round(p[0]))),
                learning_rate=p[1],
                max_depth=max(3, int(round(p[2]))),
                random_state=random_state,
                verbose=-1,
            ),
            lower_bounds=[50, 0.01, 3],
            upper_bounds=[200, 0.30, 15],
            param_names=["n_estimators", "learning_rate", "max_depth"],
            default_model=LGBMClassifier(
                n_estimators=100, random_state=random_state, verbose=-1
            ),
        ),
        "XGBoost": ModelSpec(
            factory=lambda p: XGBClassifier(
                n_estimators=max(50, int(round(p[0]))),
                learning_rate=p[1],
                max_depth=max(2, int(round(p[2]))),
                random_state=random_state,
                eval_metric="logloss",
                verbosity=0,
            ),
            lower_bounds=[50, 0.01, 2],
            upper_bounds=[200, 0.30, 10],
            param_names=["n_estimators", "learning_rate", "max_depth"],
            default_model=XGBClassifier(
                n_estimators=100,
                random_state=random_state,
                eval_metric="logloss",
                verbosity=0,
            ),
        ),
        "CatBoost": ModelSpec(
            factory=lambda p: CatBoostClassifier(
                iterations=max(50, int(round(p[0]))),
                learning_rate=p[1],
                depth=max(2, int(round(p[2]))),
                random_seed=random_state,
                verbose=0,
            ),
            lower_bounds=[50, 0.01, 2],
            upper_bounds=[200, 0.30, 10],
            param_names=["iterations", "learning_rate", "depth"],
            default_model=CatBoostClassifier(
                iterations=100, random_seed=random_state, verbose=0
            ),
        ),
    }
    return registry
