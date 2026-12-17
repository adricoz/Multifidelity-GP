"""
GP edge cases of the co-kriging COSA uses (TorsorCoKriging), audit 2026-12-17.

1. gain_variance equals the variance of the gain built from the joint posterior covariance
   (an independent formula, sequential_design.joint_posterior_covariance).
2. The variance reduction promised by choose() equals the one obtained after conditioning (believe).
3. Degenerate data (constant output, duplicated point, 1 or 2 HF points, outputs x 1e-9 and x 1e9)
   give finite means and variances, no exception.
4. Calibration on 5 seeds: a smooth truth is covered (|z| <= 2 nearly everywhere); a truth with a jump
   of 0.5 is covered only ~30 % of the time near the jump: a KNOWN limitation (stationary kernel).

Measured on 2026-12-17 (tolerances set from these, with margin):
1. relative difference 5e-11 (audit script) -> asserted < 1e-8;
2. promised = obtained to 1e-12 - 2e-11 (4 seeds) -> asserted < 1e-8;
3. all six cases finite, smallest variance 4e-24 (outputs x 1e-9);
4. smooth: |z| <= 2 on 100 % of the domain for each of the 5 seeds -> asserted >= 95 % (the nominal
   share of a calibrated Gaussian); jump: 87-91 % of the domain, 19-37 % near the jump (mean 30 %)
   -> asserted < 60 % near the jump: this RECORDS the limitation, it is not a wish.
"""
import copy

import numpy as np
import pytest

from src.sequential_design import joint_posterior_covariance
from src.vpp_optimize import gain_variance
from src.vpp_targeted import TorsorCoKriging, choose

pytestmark = pytest.mark.filterwarnings("ignore")


def smooth(x):
    return np.sin(3 * x[:, 0]) + x[:, 1] ** 2 + 0.3 * x[:, 2]


def jump(x):
    return smooth(x) + 0.5 * (x[:, 0] > 0.55)


def make(rng, n_low=40, n_high=10, f=smooth, d=3, scale=1.0, dup=False, n_models=2):
    """2-level TorsorCoKriging on f (HF = 1.2 f + 0.1 x0, nested design); outputs scale (y, 2 y^2, 0 x 5)."""
    x1 = rng.random((n_low, d))
    x2 = x1[:n_high]
    y1, y2 = f(x1), 1.2 * f(x2) + 0.1 * x2[:, 0]
    if dup:
        x1, y1 = np.vstack([x1, x1[-1:]]), np.append(y1, y1[-1])
    surrogate = TorsorCoKriging([(0.0, 1.0)] * d, costs=(1.0, 6.0), n_models=n_models)

    def cols(y):
        return np.column_stack([scale * y, 2 * scale * y ** 2] + [np.zeros(len(y))] * 5)

    surrogate.add(1, x1, cols(y1))
    surrogate.add(2, x2, cols(y2))
    surrogate.fit()
    return surrogate


def test_gain_variance_matches_joint_covariance():
    rng = np.random.default_rng(0)
    surrogate = make(rng)
    z, attitudes, b = rng.random((6, 1)), rng.random((4, 2)), rng.normal(size=(4, 2))
    variance = gain_variance(surrogate.models, z, attitudes, b)
    ref = np.zeros(6)
    for model, bk in zip(surrogate.models, b.T):
        for i in range(6):
            x = np.vstack([np.column_stack([np.repeat(z[i][None], 4, 0), attitudes]),
                           np.column_stack([np.repeat(z[0][None], 4, 0), attitudes])])
            levels = np.full(8, 2)
            w = np.concatenate([bk, -bk])
            ref[i] += w @ joint_posterior_covariance(model, x, levels, x, levels) @ w
    assert np.max(np.abs(variance[1:] - ref[1:]) / ref[1:]) < 1e-8


def test_choose_promised_reduction_is_obtained():
    rng = np.random.default_rng(0)
    surrogate = make(rng)
    x_int, x_cand, functionals = rng.random((30, 3)), rng.random((50, 3)), rng.normal(size=(2, 30, 2))
    top = np.full(30, 2)

    def total(sur):
        """Sum over outputs and functionals of the posterior variance of F . f(x_int)."""
        out = 0.0
        for k, model in enumerate(sur.models):
            c = joint_posterior_covariance(model, x_int, top, x_int, top)
            out += sum(functionals[f, :, k] @ c @ functionals[f, :, k] for f in range(2))
        return out

    before = total(surrogate)
    chosen = choose(surrogate, functionals, x_cand, np.ones((50, 2), bool), x_int, np.inf)
    promised = chosen["gains"][chosen["index"], chosen["level"] - 1]
    after = copy.deepcopy(surrogate)
    after.believe(chosen["x"], list(range(1, chosen["level"] + 1)))
    obtained = before - total(after)
    assert promised > 0.0
    assert abs(promised - obtained) / promised < 1e-8


DEGENERATE = {
    "constant output": {"f": lambda x: np.zeros(len(x))},
    "duplicated LF point": {"dup": True},
    "1 HF point": {"n_high": 1},
    "2 HF points": {"n_high": 2},
    "outputs x 1e-9": {"scale": 1e-9},
    "outputs x 1e9": {"scale": 1e9},
}


@pytest.mark.parametrize("case", DEGENERATE)
def test_degenerate_data_stay_finite(case):
    rng = np.random.default_rng(1)
    surrogate = make(rng, **DEGENERATE[case])
    x_test = rng.random((200, 3))
    assert np.isfinite(surrogate.predict(x_test)).all()
    assert np.isfinite(surrogate.variances(x_test)).all()


def coverage(f, seed):
    """Share of |z| <= 2 on the domain and within 0.05 of the jump position x0 = 0.55 (HF truth)."""
    rng = np.random.default_rng(10 + seed)
    surrogate = make(rng, n_low=120, n_high=30, f=f, n_models=1)
    x_test = rng.random((2000, 3))
    truth = 1.2 * f(x_test) + 0.1 * x_test[:, 0]
    z = (surrogate.predict(x_test)[:, 0] - truth) / np.sqrt(surrogate.variances(x_test)[:, 0])
    near = np.abs(x_test[:, 0] - 0.55) < 0.05
    return np.mean(np.abs(z) <= 2), np.mean(np.abs(z[near]) <= 2)


def test_calibration_smooth_truth():
    assert min(coverage(smooth, seed)[0] for seed in range(5)) >= 0.95


def test_calibration_near_a_jump_is_a_known_limitation():
    # records a limitation (stationary kernel, transition-like jump), NOT a target: if this fails,
    # the model got better near jumps; update the number in the module docstring
    assert np.mean([coverage(jump, seed)[1] for seed in range(5)]) < 0.6
