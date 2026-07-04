"""
balancing.py
============
Custom SMOTE-Tomek implementation used to correct the class imbalance in
the diabetes dataset (majority class "No" vastly outnumbers "Yes").

- SMOTE step: synthesises new minority-class samples along the line
  segment between a minority sample and one of its k nearest minority
  neighbours, until both classes are the same size.
- Tomek Links step: removes majority-class samples that form a Tomek
  Link with a minority-class sample (i.e. each is the other's nearest
  neighbour across classes), cleaning up the decision boundary.

This mirrors the original research notebook's from-scratch implementation
rather than relying on the `imbalanced-learn` package, so results are
reproducible without that extra dependency.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.utils import RANDOM_STATE, get_logger

logger = get_logger(__name__)


class SMOTETomek:
    """From-scratch SMOTE oversampling followed by Tomek Link cleaning.

    Args:
        k: Number of neighbours used for SMOTE synthetic sample generation.
        random_state: Seed for reproducibility.
    """

    def __init__(self, k: int = 5, random_state: int = RANDOM_STATE):
        self.k = k
        self.random_state = random_state

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        maj_cls = classes[np.argmax(counts)]
        min_cls = classes[np.argmin(counts)]
        n_to_generate = counts.max() - counts.min()

        logger.info(
            "Before balancing -> class %s: %d, class %s: %d",
            maj_cls, counts.max(), min_cls, counts.min(),
        )

        # ---- SMOTE: synthesise minority samples ----
        X_min = X[y == min_cls]
        n_neighbors = min(self.k + 1, len(X_min))
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, n_jobs=-1).fit(X_min)
        _, indices = nbrs.kneighbors(X_min)

        synthetic = []
        for _ in range(n_to_generate):
            idx = rng.integers(len(X_min))
            candidate_pool = indices[idx, 1:] if indices.shape[1] > 1 else indices[idx]
            pick = candidate_pool[rng.integers(len(candidate_pool))]
            gap = rng.random()
            synthetic.append(X_min[idx] + gap * (X_min[pick] - X_min[idx]))

        if synthetic:
            X_res = np.vstack([X, np.array(synthetic)])
            y_res = np.concatenate([y, np.full(len(synthetic), min_cls)])
        else:
            X_res, y_res = X, y

        # ---- Tomek Links: remove borderline majority samples ----
        X_maj_all = X_res[y_res == maj_cls]
        X_min_all = X_res[y_res == min_cls]
        maj_idx = np.where(y_res == maj_cls)[0]

        nn_of_min = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(X_maj_all)
        nn_of_min = nn_of_min.kneighbors(X_min_all)[1].ravel()
        nn_of_maj = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(X_min_all)
        nn_of_maj = nn_of_maj.kneighbors(X_maj_all)[1].ravel()

        remove = {
            maj_idx[mj]
            for mi, mj in enumerate(nn_of_min)
            if nn_of_maj[mj] == mi
        }
        keep = [i for i in range(len(X_res)) if i not in remove]
        X_bal, y_bal = X_res[keep], y_res[keep]

        logger.info(
            "After balancing  -> class %s: %d, class %s: %d",
            maj_cls, int((y_bal == maj_cls).sum()),
            min_cls, int((y_bal == min_cls).sum()),
        )
        return X_bal, y_bal
