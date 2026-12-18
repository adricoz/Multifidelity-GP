"""
The speed model induced by the effort model (lot D of cosa_study/01_ameliorations_cosa/plan_boucle_v2.md; the
reference text is note_classement_exploration.md next to it). Nothing in COSA imports this module yet.

The effort model F(z, a) (one co-kriging per effort, L fidelity levels) and the VPP give, for a section z, a speed per
wind condition c: V_c(z) solved on the model's mean, at the equilibrium attitude a_c(z), with the exact sensitivities
d_c(z) = dV_c/dF (one per effort). With weights w_c, J(z) = sum_c w_c V_c(z) / sum_c w_c and the gain over an
incumbent z0 is G(z) = J(z) - J(z0). To first order (multiplier / envelope theorem) the error of G is
    e(z) = sum_c w_c [ d_c(z) . eps(z, a_c(z)) - d_c(z0) . eps(z0, a_c(z0)) ] / sum_c w_c,
eps = F - mean the error of the model at the level the VPP reads (the top level): a linear functional of the Gaussian
model error, whose covariance follows from the joint posterior covariance of each co-kriging (the efforts' models are
independent, so their contributions add).

Contents
- gain_covariance: standard deviation (or full covariance) of the gains, each section at ITS OWN attitudes and
  sensitivities; equal to vpp_optimize.gain_variance when every section uses the incumbent's.
- expected_improvement: closed form, exact at sigma = 0.
- effort_lengthscales, section_lengthscales, effort_prior_std, nearest_data_distance, far_sections: the "far" set of
  the plan (no section with code data within one correlation distance; halved when no far section is left).
- sobol_sections: the admissible points of ONE scrambled Sobol sequence, in sequence order, resumable; optionally in a
  ball (the trust region).
"""
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import norm, qmc

from src.sequential_design import level_weights, to_unit, whitened_data_covariance


# 1/3 ---------------------------------------------------------------------------------------------------------------
# The uncertainty of the gain, and the expected improvement
# -------------------------------------------------------------------------------------------------------------------
def gain_covariance(models, sections, attitudes, sensitivities, weights, incumbent, incumbent_attitudes,
                    incumbent_sensitivities, full=False, chunk=32) -> np.ndarray:
    """
    Posterior standard deviation (n,) of the gains G_i = J(z_i) - J(z0), or their covariance (n, n) if full.

    models: the co-krigings of the efforts (mfego CoKriging, any number K, any number of levels: the top one is
    used); sections (n, k) scores; attitudes (n, C, 3) and sensitivities (n, C, K) of each section at its own
    equilibria; weights (C,); incumbent (k,), incumbent_attitudes (C, 3), incumbent_sensitivities (C, K).
    With X_i = the C points (z_i, a_ic), b_ick = w_c d_ick / sum_c w_c and c_k(., .) the prior covariance of model k:
        Cov(G_i, G_j) = sum_k  b_i^T c(X_i, X_j) b_j - b_i^T c(X_i, X_0) b_0 - b_0^T c(X_0, X_j) b_j
                               + b_0^T c(X_0, X_0) b_0 - (W_i b_i - W_0 b_0)^T (W_j b_j - W_0 b_0),
    W = L^-1 c(D, .) (sequential_design.whitened_data_covariance): the prior covariance minus what the data
    explain. Every pair of conditions and the pair (section, incumbent) is kept. All inputs must be finite (a
    section without equilibrium at some condition has no J: leave it out).
    """
    sections = np.atleast_2d(np.asarray(sections, dtype=float))
    attitudes = np.asarray(attitudes, dtype=float)
    sensitivities = np.asarray(sensitivities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    a0, d0 = np.asarray(incumbent_attitudes, dtype=float), np.asarray(incumbent_sensitivities, dtype=float)
    n, n_c, n_k = len(sections), len(weights), len(models)
    if attitudes.shape[:2] != (n, n_c) or sensitivities.shape != (n, n_c, n_k) or d0.shape != (n_c, n_k) \
            or len(a0) != n_c:
        raise ValueError("gain_covariance: shapes (n, C, 3), (n, C, K), (C, 3), (C, K) expected")
    if not all(np.all(np.isfinite(v)) for v in (sections, attitudes, sensitivities, weights, a0, d0, incumbent)):
        raise ValueError("gain_covariance: non-finite input (a condition without equilibrium?)")
    total = weights.sum()
    b = weights[None, :, None] * sensitivities / total                        # (n, C, K)
    b0 = weights[:, None] * d0 / total                                        # (C, K)
    x0 = np.column_stack([np.repeat(np.asarray(incumbent, dtype=float)[None], n_c, axis=0), a0])
    x = np.concatenate([np.repeat(sections[:, None, :], n_c, axis=1), attitudes], axis=2).reshape(n * n_c, -1)
    out = np.zeros((n, n)) if full else np.zeros(n)
    for k, model in enumerate(models):
        top = model.num_levels
        lev0, lev = np.full(n_c, top), np.full(n * n_c, top)
        u0, u = to_unit(model, x0), to_unit(model, x)
        bk, b0k = b[:, :, k], b0[:, k]
        # pylint: disable=protected-access
        p00 = b0k @ model._covariance(u0, lev0, u0, lev0) @ b0k
        p_i0 = np.einsum("ic,ic->i", (model._covariance(u, lev, u0, lev0) @ b0k).reshape(n, n_c), bk)
        g = np.einsum("dic,ic->di", whitened_data_covariance(model, x, lev).reshape(-1, n, n_c), bk) \
            - (whitened_data_covariance(model, x0, lev0) @ b0k)[:, None]       # (n_data, n)
        for start in range(0, n, chunk):
            rows = slice(start, min(start + chunk, n))
            m = rows.stop - rows.start
            ur, lr = u[rows.start * n_c:rows.stop * n_c], lev[rows.start * n_c:rows.stop * n_c]
            if full:
                prior = model._covariance(ur, lr, u, lev).reshape(m, n_c, n, n_c)
                out[rows] += np.einsum("ic,icjd,jd->ij", bk[rows], prior, bk) - p_i0[rows, None] - p_i0[None, :] \
                    + p00 - g[:, rows].T @ g
            else:
                prior = model._covariance(ur, lr, ur, lr).reshape(m, n_c, m, n_c)[np.arange(m), :, np.arange(m)]
                out[rows] += np.einsum("ic,icd,id->i", bk[rows], prior, bk[rows]) - 2.0 * p_i0[rows] + p00 \
                    - np.sum(g[:, rows] ** 2, axis=0)
    if full:
        return 0.5 * (out + out.T)
    return np.sqrt(np.maximum(out, 0.0))                 # round-off can give -1e-20


def expected_improvement(mu, sigma) -> np.ndarray:
    """E[max(G, 0)] for G ~ N(mu, sigma^2): mu Phi(mu / sigma) + sigma phi(mu / sigma); max(mu, 0) at sigma = 0."""
    mu, sigma = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
    mu, sigma, shape = mu.ravel(), sigma.ravel(), mu.shape
    out = np.maximum(mu, 0.0)
    positive = sigma > 0.0
    u = mu[positive] / sigma[positive]
    out[positive] = mu[positive] * norm.cdf(u) + sigma[positive] * norm.pdf(u)
    return out.reshape(shape)


# 2/3 ---------------------------------------------------------------------------------------------------------------
# The correlation distance in section space, and the far set
# -------------------------------------------------------------------------------------------------------------------
def _decaying_part(gp, dim, h) -> float:
    """Decaying part of the kernel of gp along one input, at a distance h (unit cube): (k(0, h e) - bias) / signal
    (signal > 0)."""
    e = np.zeros((1, len(gp.kernel.lengthscale)))
    shifted = e.copy()
    shifted[0, dim] = h
    k = gp.kernel.get_cross_covariance_matrix(e, shifted)[0, 0]
    return (k - gp.kernel.bias_variance) / gp.kernel.signal_variance


def _level_variances(model) -> np.ndarray:
    """Prior variance (L,) of P_j delta_j in the top level (decaying parts, raw units): P_j^2 y_std_j^2 signal_j."""
    p = level_weights(model)
    return np.array([p[j] ** 2 * gp.y_std ** 2 * gp.kernel.signal_variance for j, gp in enumerate(model.gps)])


def effort_lengthscales(models, dims, source="correction") -> np.ndarray:
    """
    Length (K, len(dims)) of each co-kriging along each input of dims, unit-cube units. Two sources:
    - "correction" (default): the length scales of the GP of the top-level correction delta_L, the part of the top
      level that only top-level code data inform (where the cheap level is dense, the posterior uncertainty of the
      top level is that of delta_L);
    - "prior": an effective length of the whole top level Z_L = sum_j P_j delta_j, whose prior correlation along an
      input is the mixture rho(h) = sum_j v_j r_j(h) / sum_j v_j (v_j = _level_variances, r_j the kernel of level j,
      bias parts left out): the h where rho(h) equals the kernel's value at one length scale (with one level, that
      level's length scale exactly). On the run of 2026-12-18 it is dominated by the very smooth cheap level.
    The lengths are combined in quadrature afterwards (nearest_data_distance), as one kernel.
    """
    out = np.zeros((len(models), len(dims)))
    for k, model in enumerate(models):
        if source == "correction":
            out[k] = np.asarray(model.gps[-1].kernel.lengthscale, dtype=float)[list(dims)]
            continue
        if source != "prior":
            raise ValueError(f"effort_lengthscales: unknown source {source!r}")
        v = _level_variances(model)
        gps = [gp for gp, vj in zip(model.gps, v) if vj > 0.0]      # a level without signal adds nothing
        v = v[v > 0.0] / v.sum()
        for i, dim in enumerate(dims):
            lengths = np.array([gp.kernel.lengthscale[dim] for gp in gps])
            target = _decaying_part(gps[0], dim, lengths[0])            # the kernel's value at r = 1

            def gap(h, dim=dim, target=target, gps=gps, v=v):
                return sum(vj * _decaying_part(gp, dim, h) for vj, gp in zip(v, gps)) - target
            out[k, i] = brentq(gap, 0.0, 100.0 * lengths.max(), xtol=1e-10 * lengths.min())
    return out


def section_lengthscales(table, method="min", effort_weights=None) -> np.ndarray:
    """
    ONE length per section input from the table (K, k) of effort_lengthscales (an open choice: section 6 of
    note_classement_exploration.md):
    "min" the shortest over the efforts (default: within one length of a data section for EVERY effort's model);
    "geomean" the geometric mean over the efforts; "weighted" the geometric mean weighted by effort_weights (K,),
    e.g. each effort's share of the speed uncertainty, sum_c w_c |d_ck| times effort_prior_std.
    """
    table = np.asarray(table, dtype=float)
    if method == "min":
        return table.min(axis=0)
    if method == "geomean":
        return np.exp(np.log(table).mean(axis=0))
    if method == "weighted":
        w = np.asarray(effort_weights, dtype=float)
        return np.exp(w @ np.log(table) / w.sum())
    raise ValueError(f"section_lengthscales: unknown method {method!r}")


def effort_prior_std(models, source="correction") -> np.ndarray:
    """Prior standard deviation (K,) of the part of each co-kriging named by source (effort_lengthscales), raw
    units: delta_L ("correction") or the whole top level ("prior"), decaying parts."""
    return np.array([np.sqrt(_level_variances(m)[-1] if source == "correction" else _level_variances(m).sum())
                     for m in models])


def nearest_data_distance(sections, data_sections, lengthscales, lower, upper) -> np.ndarray:
    """Distance (n,) of each section to the nearest data section, in correlation lengths:
    sqrt(sum_i ((z_i - z'_i) / ((upper_i - lower_i) l_i))^2), lower / upper the model's input box of the scores."""
    scale = (np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)) * np.asarray(lengthscales, dtype=float)
    tree = cKDTree(np.atleast_2d(data_sections) / scale)
    return tree.query(np.atleast_2d(sections) / scale)[0]


def far_sections(distances, scale, min_scale=2.0 ** -10) -> tuple:
    """
    The far set of the plan and the scale to use: far = no data section within `scale` (distance > scale). When no
    far section is left the scale is halved, again until one is found or the scale would go below min_scale (then
    an empty mask). Returns (mask (n,), scale used).
    """
    distances, scale = np.asarray(distances, dtype=float), float(scale)
    while not np.any(distances > scale):
        if scale / 2.0 < min_scale:
            return np.zeros(len(distances), dtype=bool), scale
        scale /= 2.0
    return distances > scale, scale


# 3/3 ---------------------------------------------------------------------------------------------------------------
# Deterministic candidates
# -------------------------------------------------------------------------------------------------------------------
def sobol_sections(admissible, lower, upper, n, start=0, seed=0, center=None, radius=None, chunk=4096) -> tuple:
    """
    The next n admissible points of ONE scrambled Sobol sequence (scipy, seed) over the box [lower, upper], from the
    index `start` of the sequence; with center and radius, the sequence is over the box intersected with the cube of
    the ball, and only the points within `radius` (Euclidean, scores) are kept: the trust region.
    admissible(scores (m, k)) -> booleans. Returns (sections (n, k), their indices in the sequence (n,), the index
    to start from next time). Same (seed, box, start): same points (resumable).
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if center is not None:
        center = np.asarray(center, dtype=float)
        lower, upper = np.maximum(lower, center - radius), np.minimum(upper, center + radius)
    sampler = qmc.Sobol(len(lower), scramble=True, seed=seed)
    if start > 0:                                        # scipy 1.14: fast_forward(0) raises
        sampler.fast_forward(int(start))
    found, indices, index = [], [], int(start)
    while len(indices) < n:
        with warnings.catch_warnings():                  # balance warning: the prefix property is what is used
            warnings.simplefilter("ignore", UserWarning)
            z = lower + sampler.random(chunk) * (upper - lower)
        keep = np.asarray(admissible(z), dtype=bool)
        if center is not None:
            keep &= np.linalg.norm(z - center, axis=1) <= radius
        for i in np.flatnonzero(keep)[:n - len(indices)]:
            found.append(z[i])
            indices.append(index + int(i))
        if len(indices) == n:
            return np.array(found), np.array(indices), indices[-1] + 1
        index += chunk
    return np.zeros((0, len(lower))), np.zeros(0, dtype=int), int(start)
