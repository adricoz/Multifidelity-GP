"""
Expensive output constraints and several points per iteration for the EGO of this package.

The merit of the package (acquisition.py: augmented EI x cost ratio x information ratio, per fidelity level)
handles one output and one point at a time, with constraints known beforehand only. A design problem also has
constraints that are outputs of the simulation, as costly and as noisy as the objective, and several workers to feed.
This module adds both without changing the classes it builds on:

- ConstrainedAcquisition: each constraint g_j (satisfied when g_j >= 0) has its own multifidelity model and data,
  observed at the same points and levels as the objective. The merit of a point at a level is the package's merit
  times the probability that every constraint holds there (Schonlau 1998), read on the highest-fidelity surrogate
  with its predictive variance (noise included: a noisy constraint is never certain near its limit). The effective
  best solution (Eq. 19) is looked for among the evaluated points that are probably feasible; while there is none,
  every point counts as an improvement and the search is led by the probability of feasibility.
- ConstrainedBatchEGO.ask_batch(q): q points and levels, chosen one after the other; after each choice every
  model is conditioned on its own prediction there (kriging believer, hyperparameters kept) and the effective
  best takes the chosen points into account, so that the merit drops around them and the next choice goes
  elsewhere. The models are put back as they were afterwards.

An evaluation that fails is one more constraint: an output worth +1 where the simulation gave a result and -1 where
it did not, modelled like the others (the caller builds it; see the test).
"""
import numpy as np
from scipy.stats import norm

from src.acquisition import AcquisitionFunction
from src.optimizer import EGOOptimizer
from src.surrogate_models import scale_to_unit


class ConstrainedAcquisition(AcquisitionFunction):
    """The merit of AcquisitionFunction times the probability of feasibility.

    Args (beyond AcquisitionFunction's):
    - constraints: list of (MultifidelityModel, ExperimentData), one per output constraint g_j >= 0, with the
      bounds and costs of the objective's data.
    - p_min: an evaluated point is a candidate for the effective best when its probability of feasibility is at
      least p_min.
    """

    def __init__(self, model, data, constraints, feasibility=None, p_min: float = 0.5):
        super().__init__(model, data, feasibility)
        self.constraints = list(constraints)
        self.p_min = float(p_min)

    def probability(self, x: np.ndarray) -> np.ndarray:
        """Probability (m,) that every constraint holds at the points x (m, d)."""
        p = np.ones(len(np.atleast_2d(x)))
        for model, _ in self.constraints:
            mean, variance, _ = model.predict_batch(np.atleast_2d(x))
            p *= norm.cdf(mean / np.sqrt(np.maximum(variance, 1e-18)))
        return p

    def update(self, believed=None) -> None:
        """Effective best solution (Eq. 19) among the evaluated points that are probably feasible, and the points
        `believed` (m, d) already chosen in the current batch: without them a believed point that beats the best
        leaves the target where it was, and the next choices climb the same slope with a growing merit (replay of
        24/11 on 161 real shapes: 0.18, 0.37, 0.45, 0.48... along one batch)."""
        x_all = np.vstack([self.data.get_training_data(l)[0] for l in range(1, self.model.num_levels + 1)]
                          + ([] if believed is None else [np.atleast_2d(believed)]))
        f_hat, sigma2_hat, _ = self.model.predict_batch(x_all)
        effective = f_hat + np.sqrt(np.maximum(sigma2_hat, 0.0))
        likely = self.probability(x_all) >= self.p_min
        if likely.any():
            i_best = int(np.flatnonzero(likely)[np.argmin(effective[likely])])
            self.x_best, self.f_best = x_all[i_best], float(f_hat[i_best])
        else:                                   # no feasible point known yet: everything improves on the worst
            self.x_best, self.f_best = None, float(np.max(effective))

    def evaluate_merits_batch(self, x: np.ndarray) -> np.ndarray:
        return super().evaluate_merits_batch(x) * self.probability(x)[:, None]


class ConstrainedBatchEGO(EGOOptimizer):
    """EGOOptimizer whose acquisition is a ConstrainedAcquisition, asked for several points at once."""

    def ask_batch(self, q: int) -> list[tuple[np.ndarray, int, float]]:
        """q (x, level, merit), by the kriging believer. The caller evaluates them and adds each result to the
        data of the objective (tell) and of every constraint (add_observation)."""
        models = [self.model] + [m for m, _ in self.acquisition.constraints]
        self.model.fit(self.data)
        for model, data in self.acquisition.constraints:
            model.fit(data)
        self.acquisition.update()
        fitted = [[(gp.x_train, gp.y_train) for gp in m.gps] for m in models]
        picks = []
        try:
            for _ in range(q):
                x, level, merit = self._find_next_point()
                picks.append((x, level, merit))
                xs = scale_to_unit(np.atleast_2d(x), self.model.input_bounds)
                for m in models:                # each model believes its own prediction at the chosen level
                    gp = m.gps[level - 1]
                    gp.condition(np.vstack([gp.x_train, xs]), np.append(gp.y_train, gp.predict_batch(xs)[0]))
                self.acquisition.update(believed=np.array([p[0] for p in picks]))
        finally:
            for m, state in zip(models, fitted):
                for gp, (x_train, y_train) in zip(m.gps, state):
                    gp.condition(x_train, y_train)
        return picks
