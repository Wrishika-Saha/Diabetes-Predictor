"""
feature_selection.py
=====================
Grey Wolf Optimizer (GWO) — Mirjalili et al., 2014.

In this project GWO is used as a metaheuristic *hyperparameter* search
over each model's parameter space (the search bounds defined in
`models.build_model_registry`), playing the same "intelligently narrow
down the configuration space" role that feature-selection wrappers play
in other pipelines — hence this module's name.

Wolf hierarchy:
    alpha = best solution found so far
    beta  = second best
    delta = third best
    omega = every other wolf, which moves toward alpha/beta/delta

Key equations:
    a        = 2 - 2*(t/T)                 hunting coefficient, 2 -> 0
    A        = 2*a*r1 - a
    C        = 2*r2
    D_leader = |C * X_leader - X_wolf|
    X_new    = X_leader - A * D_leader
    X(t+1)   = (X_alpha + X_beta + X_delta) / 3
"""

from __future__ import annotations

from typing import Any, Callable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score

from src.utils import GWO_MAX_ITER, GWO_N_WOLVES, RANDOM_STATE, get_logger

logger = get_logger(__name__)


class GreyWolfOptimizer:
    """Metaheuristic optimizer that searches a bounded parameter space to
    minimise classification error on a held-out validation split.

    Args:
        n_wolves: Size of the wolf pack (population size).
        max_iter: Number of hunting iterations.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        n_wolves: int = GWO_N_WOLVES,
        max_iter: int = GWO_MAX_ITER,
        random_state: int = RANDOM_STATE,
    ):
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.rng = np.random.default_rng(random_state)

    def optimize(
        self,
        model_factory: Callable[[Sequence[float]], Any],
        lb: Sequence[float],
        ub: Sequence[float],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[np.ndarray, float, List[float]]:
        """Run GWO to find the parameter vector minimising validation error.

        Returns:
            best_params: The alpha wolf's final position (best hyperparameters).
            best_val_accuracy: Validation accuracy of the best solution found
                (i.e. 1 - error, so higher is better — NOT an error rate).
            history: Best accuracy at each iteration (for convergence plots).
        """
        lb_arr, ub_arr = np.array(lb, dtype=float), np.array(ub, dtype=float)
        n_dims = len(lb_arr)

        def objective(params: np.ndarray) -> float:
            try:
                model = model_factory(params)
                model.fit(X_tr, y_tr)
                return 1.0 - accuracy_score(y_val, model.predict(X_val))
            except Exception as exc:  # noqa: BLE001 - any bad param combo -> worst fitness
                logger.debug("GWO objective failed for params=%s: %s", params, exc)
                return 1.0

        # Initialise wolf pack positions randomly within bounds
        pos = self.rng.uniform(lb_arr, ub_arr, (self.n_wolves, n_dims))
        fitness = np.array([objective(p) for p in pos])

        # Rank wolves to identify alpha, beta, delta
        sorted_idx = np.argsort(fitness)
        alpha_pos, alpha_score = pos[sorted_idx[0]].copy(), fitness[sorted_idx[0]]
        beta_pos, beta_score = pos[sorted_idx[1]].copy(), fitness[sorted_idx[1]]
        delta_pos, delta_score = pos[sorted_idx[2]].copy(), fitness[sorted_idx[2]]

        history = [1.0 - alpha_score]

        for t in range(self.max_iter):
            a = 2.0 - 2.0 * (t / self.max_iter)  # linearly decreases 2 -> 0

            for i in range(self.n_wolves):
                new_pos = np.zeros(n_dims)
                for leader in (alpha_pos, beta_pos, delta_pos):
                    r1, r2 = self.rng.random(n_dims), self.rng.random(n_dims)
                    A = 2 * a * r1 - a
                    C = 2 * r2
                    D = np.abs(C * leader - pos[i])
                    new_pos += leader - A * D
                pos[i] = np.clip(new_pos / 3.0, lb_arr, ub_arr)

                f = objective(pos[i])
                fitness[i] = f

                # Update hierarchy if this wolf outranks the current leaders
                if f < alpha_score:
                    delta_pos, delta_score = beta_pos.copy(), beta_score
                    beta_pos, beta_score = alpha_pos.copy(), alpha_score
                    alpha_pos, alpha_score = pos[i].copy(), f
                elif f < beta_score:
                    delta_pos, delta_score = beta_pos.copy(), beta_score
                    beta_pos, beta_score = pos[i].copy(), f
                elif f < delta_score:
                    delta_pos, delta_score = pos[i].copy(), f

            history.append(1.0 - alpha_score)
            logger.debug("Iter %d/%d best_acc=%.4f", t + 1, self.max_iter, 1 - alpha_score)

        return alpha_pos, 1.0 - alpha_score, history
