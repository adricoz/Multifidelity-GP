"""
Test of the screening sigma of COSA (2026-12-11, VPPSectionOptimizer.first_order_scores with
vpp_optimize.gain_variance): the exact posterior variance of the predicted gain, covariances
between the conditions and between the candidate and the incumbent included.
Checked against a brute-force computation with the full posterior covariance matrix
(sequential_design.joint_posterior_covariance). Same check for the infill gain of a linear
functional (sequential_design.batched_imse_gains with functionals). numpy / scipy / mfego only.
"""
from types import SimpleNamespace

import numpy as np

import copy

from src.sequential_design import (append_observations, batched_imse_gains,
                                   joint_posterior_covariance)
from src.vpp_optimize import VPPSectionOptimizer
from src.vpp_targeted import TorsorCoKriging


def small_surrogate(seed=0):
    """2 levels, inputs (2 scores, cant, rake, yaw) in [0, 1]^5, 6 smooth outputs (+ Cpmin)."""
    rng = np.random.default_rng(seed)
    surrogate = TorsorCoKriging([(0.0, 1.0)] * 5, costs=(1.0, 10.0), seed=seed)
    directions = rng.standard_normal((5, 7))
    x_low = rng.random((40, 5))
    x_high = x_low[:12]
    surrogate.add(1, x_low, np.sin(x_low @ directions))
    surrogate.add(2, x_high, 1.1 * np.sin(x_high @ directions) + 0.1 * x_high[:, :1])
    surrogate.fit()
    return surrogate


def test_screening_sigma_is_the_exact_variance_of_the_gain():
    rng = np.random.default_rng(1)
    surrogate = small_surrogate()
    n_conditions = 4
    attitudes = rng.random((n_conditions, 3))
    states = [{"success": True, "Cant_Eff": a[0], "Rake_Eff": a[1], "Yaw_Eff": a[2]}
              for a in attitudes]
    states[2]["success"] = False                     # an unsolved condition is left out
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    derivatives = rng.standard_normal((n_conditions, 6))
    fake = SimpleNamespace(surrogate=surrogate, incumbent_states=states,
                           condition_weights=weights, derivatives=derivatives,
                           vpp=SimpleNamespace(fsi=None),
                           problem=SimpleNamespace(stiffness_ratios=lambda z: np.ones(len(z))))
    candidates = rng.random((40, 2))                 # row 0 = the incumbent
    gain, sigma = VPPSectionOptimizer.first_order_scores(fake, candidates)

    # brute force: Var[a^T f] = a^T K a, K the posterior covariance at the points of the candidate
    # AND of the incumbent, a = [b ; -b] with b_ck = w_c d_ck / sum_c w_c (solved conditions)
    solved = np.array([s["success"] for s in states])
    b = weights[solved, None] * derivatives[solved] / weights[solved].sum()
    expected = []
    for z in candidates:
        x = np.vstack([np.column_stack([np.repeat(s[None], solved.sum(), 0), attitudes[solved]])
                       for s in (z, candidates[0])])
        levels = np.full(len(x), 2)
        variance = 0.0
        for k, model in enumerate(surrogate.models[:6]):
            a = np.concatenate([b[:, k], -b[:, k]])
            variance += a @ joint_posterior_covariance(model, x, levels, x, levels) @ a
        expected.append(np.sqrt(max(variance, 0.0)))
    expected = np.array(expected)

    assert np.allclose(sigma[1:], expected[1:], rtol=1e-6, atol=0.0)
    assert sigma[0] < 1e-6 * sigma[1:].max()          # the incumbent against itself: no uncertainty
    assert gain[0] == 0.0


def test_infill_gain_is_the_exact_variance_reduction_of_the_functionals():
    """G_l(x) = sum_f (Var[phi_f^T Z_L(x_int)] now - after observing x at the missing levels
    <= l), the observed values believed (append_observations), noise included."""
    rng = np.random.default_rng(2)
    model = small_surrogate().models[0]
    x_int = rng.random((15, 5))
    phi = rng.standard_normal((3, 15))                   # signed, as gain_functionals
    x_cand = rng.random((4, 5))
    missing = np.array([[True, True], [False, True], [True, True], [False, True]])
    gains = batched_imse_gains(model, x_cand, x_int, missing, functionals=phi)

    top = np.full(len(x_int), model.num_levels)
    def variance(m):
        k = joint_posterior_covariance(m, x_int, top, x_int, top)
        return np.trace(phi @ k @ phi.T)
    before = variance(model)
    for m, x in enumerate(x_cand):
        for l in (1, 2):
            levels = np.flatnonzero(missing[m, :l]) + 1
            if len(levels) == 0:
                assert gains[m, l - 1] == 0.0
                continue
            after = copy.deepcopy(model)
            append_observations(after, np.repeat(x[None], len(levels), 0), levels)
            assert np.isclose(gains[m, l - 1], before - variance(after), rtol=1e-6)

    # one functional per point, phi_i = sqrt(omega_i) e_i: the old diagonal criterion
    omega = rng.random(15)
    assert np.allclose(batched_imse_gains(model, x_cand, x_int, missing,
                                          functionals=np.diag(np.sqrt(omega))),
                       batched_imse_gains(model, x_cand, x_int, missing, int_weights=omega))
