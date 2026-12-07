"""CasADi helpers of the fsiad port: exact re-implementations of the numpy/scipy pieces of bdfoil_v1 with their
discrete decisions FROZEN at a numeric reference point (exact on the active piece, no approximation).

Conventions: an array of n 3-vectors is an SX of shape (n, 3); a 1-D array of n values is an SX of shape (n, 1).
Numeric constants are passed through ``dm(...)`` before being combined with SX (never numpy op SX: numpy would take
the operator and build an object array).
"""
from __future__ import annotations

import casadi as ca
import numpy as np

SX = ca.SX


def dm(a) -> ca.DM:
    """numpy -> DM, a 1-D array as a column."""
    a = np.asarray(a, dtype=float)
    return ca.DM(a.reshape(-1, 1) if a.ndim <= 1 else a)


def col(x) -> SX:
    """Any SX/DM/numpy 1-D quantity as an (n, 1) SX column."""
    if isinstance(x, (ca.SX, ca.MX)):
        return x if x.size2() == 1 else ca.vec(x)
    return SX(dm(x))


def cross(a, b) -> SX:
    """Row-wise cross product of (n, 3) arrays (one of them may be (1, 3), broadcast)."""
    a, b = _bcast(a, b)
    return ca.horzcat(a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                      a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                      a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def dot(a, b) -> SX:
    """Row-wise dot product (n, 1)."""
    a, b = _bcast(a, b)
    return ca.sum2(a * b)


def norm(a) -> SX:
    """Row-wise Euclidean norm (n, 1)."""
    return ca.sqrt(ca.sum2(a * a))


def _bcast(a, b):
    a = a if isinstance(a, (ca.SX, ca.MX)) else SX(dm(np.atleast_2d(a)))
    b = b if isinstance(b, (ca.SX, ca.MX)) else SX(dm(np.atleast_2d(b)))
    if a.size1() == 1 and b.size1() > 1:
        a = ca.repmat(a, b.size1(), 1)
    elif b.size1() == 1 and a.size1() > 1:
        b = ca.repmat(b, a.size1(), 1)
    return a, b


def scale_rows(v, a) -> SX:
    """(n, 1) * (n, 3) row scaling."""
    return ca.repmat(col(v), 1, a.size2() if isinstance(a, (ca.SX, ca.MX)) else np.shape(a)[1]) * a


# ------------------------------------------------------------------ np.interp, frozen
def interp_freeze(x, xp) -> np.ndarray:
    """Segment code of np.interp(x, xp, .) for each query x: k (0 <= k <= len(xp) - 2) inside or on a node (the
    segment whose left node is the largest xp <= x; the last segment at x == xp[-1]), -1 below xp[0], -2 above xp[-1]."""
    x = np.atleast_1d(np.asarray(x, float))
    xp = np.asarray(xp, float)
    k = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, xp.size - 2)
    code = k.copy()
    code[x < xp[0]] = -1
    code[x > xp[-1]] = -2
    return code


def interp_eval(x, xp, fp, code) -> SX:
    """np.interp(x, xp, fp) with frozen segment codes; x (m,), xp (n,) and fp (n,) SX or numeric."""
    x, xp, fp = col(x), col(xp), col(fp)
    out = []
    for i, k in enumerate(np.asarray(code, int)):
        if k == -1:
            out.append(fp[0])
        elif k == -2:
            out.append(fp[-1])
        else:
            slope = (fp[k + 1] - fp[k]) / (xp[k + 1] - xp[k])
            out.append(slope * (x[i] - xp[k]) + fp[k])
    return ca.vertcat(*out)


# ------------------------------------------------------------------ scipy PchipInterpolator, frozen
class PchipBranches:
    """The discrete decisions of scipy's PchipInterpolator on numeric (x, y) data, y (n,) or (n, k):
    interior slope code 0 = zero (sign change or flat side), 1 = weighted harmonic mean; end code 0 = zero,
    1 = three-point estimate, 2 = 3 m0 (scipy _edge_case). With 2 points the slope is the chord (code 'linear')."""

    def __init__(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        y = y[:, None] if y.ndim == 1 else y
        self.n, self.k = y.shape
        if self.n == 2:
            self.interior = self.ends = None
            return
        h = np.diff(x)[:, None]
        m = np.diff(y, axis=0) / h
        sm = np.sign(m)
        cond = (sm[1:] != sm[:-1]) | (m[1:] == 0) | (m[:-1] == 0)
        self.interior = np.where(cond, 0, 1)                                  # (n-2, k)
        self.ends = np.stack([self._edge(h[0], h[1], m[0], m[1]), self._edge(h[-1], h[-2], m[-1], m[-2])])

    @staticmethod
    def _edge(h0, h1, m0, m1):
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        mask = np.sign(d) != np.sign(m0)
        mask2 = (np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3.0 * np.abs(m0))
        return np.where(mask, 0, np.where(mask2, 2, 1))


def pchip_slopes(x, y, br: PchipBranches) -> SX:
    """Node slopes (n, k) of scipy's PCHIP with the frozen branches ``br``; x (n,), y (n, k) SX."""
    x = col(x)
    y = y if isinstance(y, (ca.SX, ca.MX)) else SX(dm(y))
    n, k = br.n, br.k
    h = x[1:] - x[:-1]
    m = (y[1:, :] - y[:-1, :]) / ca.repmat(h, 1, k)
    if n == 2:
        return ca.vertcat(m, m)
    rows = []
    for j in range(k):
        dj = [None] * n
        for i in range(1, n - 1):
            if br.interior[i - 1, j] == 0:
                dj[i] = SX(0.0)
            else:
                w1 = 2 * h[i] + h[i - 1]
                w2 = h[i] + 2 * h[i - 1]
                dj[i] = 1.0 / ((w1 / m[i - 1, j] + w2 / m[i, j]) / (w1 + w2))
        for end, (a, b, c) in ((0, (0, 1, 0)), (1, (n - 2, n - 3, n - 1))):
            code = br.ends[end, j]
            h0, h1, m0, m1 = h[a], h[b], m[a, j], m[b, j]
            dj[c] = SX(0.0) if code == 0 else (((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1) if code == 1 else 3.0 * m0)
        rows.append(ca.vertcat(*dj))
    return ca.horzcat(*rows)


def pchip_interval(x, t) -> np.ndarray:
    """scipy PPoly interval of each query t (extrapolation by the end pieces)."""
    x = np.asarray(x, float)
    return np.clip(np.searchsorted(x, np.atleast_1d(np.asarray(t, float)), side="right") - 1, 0, x.size - 2)


def pchip_eval(x, y, d, t, idx, nu: int = 0) -> SX:
    """Cubic Hermite (scipy CubicHermiteSpline -> PPoly) of data (x, y, slopes d) at t (m,) in the frozen intervals
    ``idx``; ``nu`` = 0 value, 1 first derivative. Returns (m, k)."""
    x, t = col(x), col(t)
    y = y if isinstance(y, (ca.SX, ca.MX)) else SX(dm(y))
    rows = []
    for q, i in enumerate(np.asarray(idx, int)):
        h = x[i + 1] - x[i]
        m = (y[i + 1, :] - y[i, :]) / h
        c0, c1 = y[i, :], d[i, :]
        c2 = (3 * m - 2 * d[i, :] - d[i + 1, :]) / h
        c3 = (d[i, :] + d[i + 1, :] - 2 * m) / (h * h)
        s = t[q] - x[i]
        rows.append(((c3 * s + c2) * s + c1) * s + c0 if nu == 0 else (3 * c3 * s + 2 * c2) * s + c1)
    return ca.vertcat(*rows)


class Pchip:
    """A frozen PCHIP: branches from numeric (x, y) data at the reference; call with SX data and queries."""

    def __init__(self, x_ref, y_ref, t_ref=None):
        self.br = PchipBranches(x_ref, y_ref)
        self.x_ref = np.asarray(x_ref, float)
        self.idx = None if t_ref is None else pchip_interval(self.x_ref, t_ref)

    def slopes(self, x, y) -> SX:
        return pchip_slopes(x, y, self.br)

    def __call__(self, x, y, t, idx=None, nu: int = 0, d=None) -> SX:
        d = self.slopes(x, y) if d is None else d
        return pchip_eval(x, y, d, t, self.idx if idx is None else idx, nu)


# ------------------------------------------------------------------ rotations, roots
def rot_axis(axis: str, ang) -> SX:
    c, s = ca.cos(ang), ca.sin(ang)
    if axis == "x":
        return ca.vertcat(ca.horzcat(1, 0, 0), ca.horzcat(0, c, -s), ca.horzcat(0, s, c))
    if axis == "y":
        return ca.vertcat(ca.horzcat(c, 0, s), ca.horzcat(0, 1, 0), ca.horzcat(-s, 0, c))
    return ca.vertcat(ca.horzcat(c, -s, 0), ca.horzcat(s, c, 0), ca.horzcat(0, 0, 1))


def rodrigues_increment(theta, r, theta_ref) -> SX:
    """(R(theta) - I) r row-wise (bdfoil_v1 interface.rotation_increment). Rows whose REFERENCE theta is exactly 0 use
    theta x r + theta x (theta x r) / 2: same value (0) and same first derivative as Rodrigues there (the closed form
    is 0/0 at theta = 0)."""
    out = []
    zero = np.linalg.norm(np.asarray(theta_ref, float), axis=1) == 0.0
    for i in range(theta.size1()):
        th, ri = theta[i, :], r[i, :]
        if zero[i]:
            tr = cross(th, ri)
            out.append(tr + 0.5 * cross(th, tr))
        else:
            a = ca.sqrt(ca.dot(th, th))
            k = th / a
            kr = cross(k, ri)
            out.append(ca.sin(a) * kr + (1 - ca.cos(a)) * cross(k, kr))
    return ca.vertcat(*out)


def newton_root(f, s_ref: float, steps: int = 4) -> SX:
    """Root s of the scalar SX function f(s) (a callable) near the numeric reference root ``s_ref``: ``steps`` Newton
    steps from s_ref. At the reference point the value is the root to machine precision and its derivative with respect
    to every parameter of f is the implicit-function one, -f_p / f_s; near it, Newton's quadratic convergence keeps it
    exact to machine precision. Replaces brentq / bisection (exact roots of the same equation)."""
    s = SX(s_ref)
    for _ in range(steps):
        sym = SX.sym("s")
        fs = f(sym)
        g = ca.Function("g", [sym], [fs, ca.jacobian(fs, sym)])
        val, der = g(s)
        s = s - val / der
    return s


def fn(name, inputs: dict, outputs: dict) -> ca.Function:
    """ca.Function with named inputs/outputs from dicts of SX."""
    return ca.Function(name, list(inputs.values()), list(outputs.values()), list(inputs), list(outputs))
