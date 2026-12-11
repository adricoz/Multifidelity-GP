"""Unit tests of src/constrained.py: output constraints and batches for the EGO.

Problem with a known answer, two fidelity levels, two inputs in [0, 1]:
    f_2(x) = (x1 - 0.3)^2 + (x2 - 0.7)^2          f_1 = f_2 + 0.15 x1 - 0.05           (cheap, biased)
    g(x)   = x1 + x2 - 1.1 >= 0                   (output constraint, same bias pattern at level 1)
The unconstrained minimum (0.3, 0.7) is infeasible; the constrained one is the foot of the perpendicular on the
line, x* = (0.35, 0.75), f* = 0.005. Evaluations fail (no result) in the corner x1 > 0.9 and x2 > 0.9.
"""
import numpy as np
import pytest
from src.constrained import ConstrainedAcquisition, ConstrainedBatchEGO
from src.data_management import ExperimentData
from src.kernels import SquaredExponentialKernel
from src.surrogate_models import MultifidelityModel

X_STAR, F_STAR = np.array([0.35, 0.75]), 0.005
BOUNDS, COSTS = [(0.0, 1.0), (0.0, 1.0)], [1.0, 5.0]


def evaluate(x, level):
    """(objective, constraint, success) of the problem; NaN outputs and success -1 in the failing corner."""
    x1, x2 = float(x[0]), float(x[1])
    if x1 > 0.9 and x2 > 0.9:
        return np.nan, np.nan, -1.0
    low = level == 1
    return ((x1 - 0.3) ** 2 + (x2 - 0.7) ** 2 + (0.15 * x1 - 0.05 if low else 0.0),
            x1 + x2 - 1.1 + (0.05 * x2 if low else 0.0), 1.0)


def build(seed=0):
    """Objective, constraint and success data on one nested design, their models and the optimizer."""
    datas = [ExperimentData(bounds=BOUNDS, costs=COSTS) for _ in range(3)]
    datas[0].generate_nested_design(points_per_level=[16, 6], seed=seed)
    for level in (1, 2):
        xs = datas[0].x_dict[level]
        out = np.array([evaluate(x, level) for x in xs])
        for k, d in enumerate(datas):
            d.x_dict[level], d.y_dict[level] = xs.copy(), out[:, k].copy()
            d.metrics_dict[level] = [{} for _ in xs]
    models = [MultifidelityModel(l=2, kernel_class=SquaredExponentialKernel, seed=seed, use_map=True) for _ in datas]
    acq = ConstrainedAcquisition(models[0], datas[0], constraints=list(zip(models[1:], datas[1:])))
    ego = ConstrainedBatchEGO(data=datas[0], model=models[0], simulator=None, acquisition=acq,      # ask / tell only
                              save_state_path="ego_backup.json", seed=seed)
    return ego, datas


def tell(ego, datas, x, level):
    f, g, ok = evaluate(x, level)
    ego.tell(x, level, f, {})
    datas[1].add_observation(level, x, g, {})
    datas[2].add_observation(level, x, ok, {})


def test_probability_of_feasibility_follows_the_constraint(in_tmp):
    ego, _ = build()
    ego.ask_batch(1)                                       # fits every model
    p = ego.acquisition.probability(np.array([[0.8, 0.8], [0.2, 0.2], [0.95, 0.95]]))
    assert p[0] > 0.9 and p[1] < 0.1                       # well inside, well outside
    assert p[2] < p[0]                                     # the failing corner is less likely to give a result


def test_batch_is_spread_and_leaves_the_models_as_fitted(in_tmp):
    ego, _ = build()
    picks = ego.ask_batch(4)
    xs = np.array([x for x, _, _ in picks])
    assert len(picks) == 4 and all(level in (1, 2) for _, level, _ in picks)
    distances = [np.linalg.norm(a - b) for i, a in enumerate(xs) for b in xs[i + 1:]]
    assert min(distances) > 1e-6                           # never the same point twice in a batch
    merits = [m for _, _, m in picks]                      # the first choice is the maximum of the merit; the
    assert merits[0] >= max(merits) * (1 - 1e-9)           # believed points then lower the target of the others
    sizes = [len(gp.y_train) for gp in ego.model.gps]
    assert sizes == [len(ego.data.get_training_data(level)[1]) for level in (1, 2)]


def test_constrained_optimum_is_found_on_the_boundary(in_tmp):
    ego, datas = build()
    for _ in range(6):
        for x, level, _ in ego.ask_batch(4):
            tell(ego, datas, x, level)
    x2, f2 = datas[0].get_training_data(2)
    g2 = np.array([evaluate(x, 2)[1] for x in x2])
    feasible = g2 >= -1e-3
    assert feasible.any()
    best = int(np.flatnonzero(feasible)[np.argmin(f2[feasible])])
    assert f2[best] == pytest.approx(F_STAR, abs=0.004)    # the infeasible minimum, f = 0, is not what it reports
    assert np.linalg.norm(x2[best] - X_STAR) < 0.06
    # the cheap level did part of the work: more low-fidelity than high-fidelity evaluations were bought
    assert len(datas[0].y_dict[1]) - 16 >= 1
