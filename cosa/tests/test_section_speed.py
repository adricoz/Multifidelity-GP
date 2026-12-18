"""
Tests of src/section_speed.py (lot D, the speed model induced by the effort model): the generalised variance of the
gain against vpp_optimize.gain_variance and a brute-force posterior covariance, the expected improvement against a
numerical integral, the Sobol candidates (deterministic, resumable), the effective length scales and the halving rule.
"""
import numpy as np
from scipy import integrate

from src.section_speed import (effort_lengthscales, expected_improvement, far_sections, gain_covariance,
                               nearest_data_distance, section_lengthscales, sobol_sections)
from src.sequential_design import joint_posterior_covariance
from src.vpp_optimize import gain_variance
from test_gain_variance import small_surrogate

N_C = 3


def case(seed=3, n=12):
    """small_surrogate (2 scores + 3 attitudes, 2 levels, 6 efforts), sections with their own attitudes and
    sensitivities, an incumbent with its own."""
    rng = np.random.default_rng(seed)
    surrogate = small_surrogate()
    return (surrogate.models[:6], rng.random((n, 2)), rng.random((n, N_C, 3)), rng.standard_normal((n, N_C, 6)),
            rng.random(N_C) + 0.2, rng.random(2), rng.random((N_C, 3)), rng.standard_normal((N_C, 6)))


def test_equals_gain_variance_with_the_incumbent_attitudes():
    models, z, _, _, w, z0, a0, d0 = case()
    n = len(z)
    sigma = gain_covariance(models, z, np.repeat(a0[None], n, 0), np.repeat(d0[None], n, 0), w, z0, a0, d0)
    reference = np.sqrt(gain_variance(models, np.vstack([z0, z]), a0, w[:, None] * d0)[1:]) / w.sum()
    assert np.allclose(sigma, reference, rtol=1e-10, atol=1e-14)


def test_brute_force_covariance_and_incumbent():
    models, z, a, d, w, z0, a0, d0 = case()
    n = len(z)
    cov = gain_covariance(models, z, a, d, w, z0, a0, d0, full=True)
    # brute force: e_i = A_i^T f over the points of every section and of the incumbent, per effort
    expected = np.zeros((n, n))
    x = np.vstack([np.column_stack([np.repeat(zi[None], N_C, 0), ai]) for zi, ai in zip(z, a)]
                  + [np.column_stack([np.repeat(z0[None], N_C, 0), a0])])
    for k, model in enumerate(models):
        levels = np.full(len(x), model.num_levels)
        big = joint_posterior_covariance(model, x, levels, x, levels)
        operator = np.zeros((n, len(x)))
        for i in range(n):
            operator[i, i * N_C:(i + 1) * N_C] = w * d[i, :, k] / w.sum()
            operator[i, n * N_C:] = -w * d0[:, k] / w.sum()
        expected += operator @ big @ operator.T
    assert np.allclose(cov, expected, rtol=1e-8, atol=1e-12 * np.abs(expected).max())
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > -1e-10 * np.abs(cov).max()
    sigma = gain_covariance(models, z, a, d, w, z0, a0, d0)
    assert np.allclose(sigma, np.sqrt(np.diag(cov)), rtol=1e-8)
    # the incumbent against itself, at its own attitudes: no uncertainty
    self_sigma = gain_covariance(models, z0[None], a0[None], d0[None], w, z0, a0, d0)
    assert self_sigma[0] < 1e-6 * sigma.max()


def test_rejects_non_finite():
    models, z, a, d, w, z0, a0, d0 = case()
    a[2, 1, 0] = np.nan
    try:
        gain_covariance(models, z, a, d, w, z0, a0, d0)
    except ValueError:
        return
    raise AssertionError("a NaN attitude must be refused")


def test_expected_improvement():
    for mu, sigma in [(0.3, 1.0), (-1.2, 0.5), (0.0, 2.0), (2.0, 0.1)]:
        reference = integrate.quad(lambda g: max(g, 0.0) * np.exp(-0.5 * ((g - mu) / sigma) ** 2)
                                   / (sigma * np.sqrt(2.0 * np.pi)), mu - 12 * sigma, mu + 12 * sigma,
                                   points=[0.0], epsabs=1e-12)[0]
        assert np.isclose(expected_improvement(mu, sigma), reference, rtol=1e-8, atol=1e-12)
    assert np.allclose(expected_improvement([0.4, -0.4, 0.0], 0.0), [0.4, 0.0, 0.0])
    assert expected_improvement(np.array([0.1, 0.2]), np.array([0.0, 1.0])).shape == (2,)


def test_sobol_sections_deterministic_and_resumable():
    lower, upper = np.zeros(3), np.array([1.0, 2.0, 1.0])

    def admissible(z):
        return z[:, 0] + z[:, 2] < 1.0               # a half of the box
    a, ia, next_a = sobol_sections(admissible, lower, upper, 50, chunk=64)
    b, ib, _ = sobol_sections(admissible, lower, upper, 50, chunk=1024)
    assert np.array_equal(a, b) and np.array_equal(ia, ib)          # chunking changes nothing
    assert admissible(a).all() and np.all(np.diff(ia) > 0)
    first, i1, nxt = sobol_sections(admissible, lower, upper, 20, chunk=64)
    rest, i2, _ = sobol_sections(admissible, lower, upper, 30, start=nxt, chunk=64)
    assert np.array_equal(np.vstack([first, rest]), a) and np.array_equal(np.concatenate([i1, i2]), ia)
    assert next_a == ia[-1] + 1
    # the indices are positions in the plain sequence
    from scipy.stats import qmc
    plain = lower + qmc.Sobol(3, scramble=True, seed=0).random(int(ia[-1]) + 1) * (upper - lower)
    assert np.allclose(plain[ia], a)
    # the trust region
    center, radius = np.array([0.3, 0.5, 0.2]), 0.25
    c, ic, nc = sobol_sections(admissible, lower, upper, 25, center=center, radius=radius, chunk=128)
    assert np.all(np.linalg.norm(c - center, axis=1) <= radius) and admissible(c).all()
    c2, _, _ = sobol_sections(admissible, lower, upper, 10, start=ic[15], center=center, radius=radius)
    assert np.array_equal(c2, c[15:25])
    assert nc == ic[-1] + 1


def test_halving_rule():
    mask, scale = far_sections([0.2, 1.5, 0.9], 1.0)
    assert scale == 1.0 and mask.tolist() == [False, True, False]
    mask, scale = far_sections([0.2, 0.6, 0.9], 1.0)                 # none beyond 1: halve once
    assert scale == 0.5 and mask.tolist() == [False, True, True]
    mask, scale = far_sections([0.2, 0.3], 1.0)                      # twice
    assert scale == 0.25 and mask.tolist() == [False, True]
    mask, scale = far_sections([1.0, 0.5], 1.0)                      # within = distance <= scale
    assert scale == 0.5 and mask.tolist() == [True, False]
    mask, scale = far_sections([0.0, 0.0], 1.0, min_scale=0.125)     # every candidate is a data section
    assert scale == 0.125 and not mask.any()


def test_lengthscales_and_distance():
    models = small_surrogate().models[:6]
    table = effort_lengthscales(models, range(2))
    assert np.allclose(table, [m.gps[-1].kernel.lengthscale[:2] for m in models])
    prior = effort_lengthscales(models, range(2), source="prior")
    assert prior.shape == (6, 2) and np.all(prior > 0)
    # prior mixture, one level only: the effective length is the length scale itself
    one = small_surrogate().models[0]
    one.gps[1].kernel.signal_variance = 0.0
    assert np.allclose(effort_lengthscales([one], [0, 1], "prior")[0], one.gps[0].kernel.lengthscale[:2], rtol=1e-8)
    # two levels with the same length: that length again; with different lengths, in between
    two = small_surrogate().models[1]
    two.gps[1].kernel.lengthscale = two.gps[0].kernel.lengthscale.copy()
    assert np.allclose(effort_lengthscales([two], [0, 1], "prior")[0], two.gps[0].kernel.lengthscale[:2], rtol=1e-8)
    two.gps[1].kernel.lengthscale = 3.0 * two.gps[0].kernel.lengthscale
    mixed = effort_lengthscales([two], [0, 1], "prior")[0]
    assert np.all(mixed > two.gps[0].kernel.lengthscale[:2]) and np.all(mixed < two.gps[1].kernel.lengthscale[:2])
    assert np.allclose(section_lengthscales(table), table.min(0))
    assert np.allclose(section_lengthscales(table, "weighted", np.eye(6)[2]), table[2])
    lengths = np.array([0.5, 0.25])
    distance = nearest_data_distance([[1.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]], lengths, [0, 0], [2, 4])
    assert np.allclose(distance, [np.hypot(0.0, 1.0 / (4 * 0.25)), 0.0])
