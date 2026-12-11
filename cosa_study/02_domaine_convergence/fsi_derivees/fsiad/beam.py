"""CasADi (SX) port of the bdStructure 3D frame stiffness assembly: symbolic global stiffness K,
support rotation lam and reduced free-DOF matrix Kr, exact derivatives by construction.

Element k joins node k and node k+1. Port of bdStructure element3d.local_stiffness_3d,
model3d.local_axes and solver3d assembly, with every size read from the reference object.
"""
from __future__ import annotations

import casadi as ca
import numpy as np

from . import cas
from .cas import SX, dm

# Local DOF index sets (element3d.py)
_AX = [0, 6]          # u_i, u_j
_TOR = [3, 9]         # theta_x i, j
_BZ = [1, 5, 7, 11]   # bending about z-hat
_BY = [2, 4, 8, 10]   # bending about y-hat
_BY_SIGN = cas.dm(np.array([1.0, -1.0, 1.0, -1.0]))  # theta_y = -w'


def _local_k(EA, EIy, EIz, GJ, L) -> SX:
    """Local 12x12 stiffness of one element (symbolic in EA, EIy, EIz, GJ, L)."""
    L2 = L * L
    kb = ca.vertcat(
        ca.horzcat(12.0 / L2 / L, 6.0 / L2, -12.0 / L2 / L, 6.0 / L2),
        ca.horzcat(6.0 / L2, 4.0 / L, -6.0 / L2, 2.0 / L),
        ca.horzcat(-12.0 / L2 / L, -6.0 / L2, 12.0 / L2 / L, -6.0 / L2),
        ca.horzcat(6.0 / L2, 2.0 / L, -6.0 / L2, 4.0 / L),
    )
    k = SX(12, 12)
    for a, b in ((_AX, EA), (_TOR, GJ)):
        k[a[0], a[0]] += b / L
        k[a[0], a[1]] -= b / L
        k[a[1], a[0]] -= b / L
        k[a[1], a[1]] += b / L
    for i, ii in enumerate(_BZ):
        for j, jj in enumerate(_BZ):
            k[ii, jj] += EIz * kb[i, j]
    for i, ii in enumerate(_BY):
        for j, jj in enumerate(_BY):
            k[ii, jj] += EIy * _BY_SIGN[i] * _BY_SIGN[j] * kb[i, j]
    return k


def _rotation(xi, xj, v) -> SX:
    """3x3 rotation with rows ex, ey, ez (model3d.local_axes); rows are symbolic."""
    def _row(a) -> SX:
        a = a if isinstance(a, (ca.SX, ca.MX)) else SX(dm(np.atleast_2d(np.asarray(a, float))))
        return a if a.size1() == 1 else a.T

    xi, xj, v = _row(xi), _row(xj), _row(v)
    d = xj - xi
    L = cas.norm(d)[0]
    ex = d / L
    yv = v - cas.dot(v, ex) * ex
    ey = yv / cas.norm(yv)[0]
    ez = cas.cross(ex, ey)
    return ca.vertcat(ex, ey, ez)


def _element_ke(xi, xj, v, EA, EIy, EIz, GJ) -> SX:
    """Element stiffness in global axes, T^T k_loc T with T = blockdiag(R, R, R, R)."""
    R = _rotation(xi, xj, v)
    L = cas.norm(xj - xi)[0]
    kloc = _local_k(EA, EIy, EIz, GJ, L)
    T = SX(12, 12)
    for b in range(4):
        T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
    return T.T @ kloc @ T


class BeamModel:
    """3D frame stiffness (bdStructure solver3d assembly) as an exact SX expression.

    Parameters
    ----------
    ref : dict
        With ``ref['setup'].fibre.X`` (n_nodes, 3) node coordinates,
        ``ref['setup'].supports`` (each with ``.node``), ``ref['setup'].system.free``
        and ``ref['setup'].system.prescribed`` (numpy).
    """

    def __init__(self, ref: dict):
        setup = ref["setup"]
        self.setup = setup
        X = np.asarray(setup.fibre.X, dtype=float)
        self.n_nodes = int(X.shape[0])
        self.n_el = self.n_nodes - 1
        self.ndof = 6 * self.n_nodes
        free = np.asarray(setup.system.free, dtype=int)
        prescribed = np.asarray(setup.system.prescribed, dtype=float)
        if np.any(prescribed != 0.0):
            raise NotImplementedError("nonzero prescribed values are not supported")
        self.free = free
        self.n_free = int(free.size)
        self.n_sup = len(setup.supports)
        self.sup_nodes = [int(s.node) for s in setup.supports]
        sp = ca.Sparsity(self.ndof, self.n_free, list(range(self.n_free + 1)), free.tolist())
        self.E = ca.DM(sp, ca.DM([1.0] * self.n_free))

    def function(self) -> ca.Function:
        """SXFunction 'beam': inputs X, ref, props, axes; outputs K, lam, Kr."""
        n, ne, ndof = self.n_nodes, self.n_el, self.ndof
        X = SX.sym("X", n, 3)
        ref = SX.sym("ref", ne, 3)
        props = SX.sym("props", ne, 4)
        axes = SX.sym("axes", 3 * self.n_sup, 3)

        # global stiffness, sparse start
        K = SX(ndof, ndof)
        for k in range(ne):
            xi = X[k, :]
            xj = X[k + 1, :]
            ke = _element_ke(xi, xj, ref[k, :],
                             props[k, 0], props[k, 1], props[k, 2], props[k, 3])
            dofs = list(range(6 * k, 6 * k + 6)) + list(range(6 * (k + 1), 6 * (k + 1) + 6))
            K[dofs, dofs] = K[dofs, dofs] + ke

        # support rotation (solver3d.py lines 114-123)
        lam = SX.eye(ndof)                      # sparse identity: the products with K stay sparse
        for i, node in enumerate(self.sup_nodes):
            Rs = axes[3 * i:3 * i + 3, :]
            a = 6 * node
            lam[a:a + 3, a:a + 3] = Rs
            lam[a + 3:a + 6, a + 3:a + 6] = Rs

        E = self.E
        K_r = lam @ K @ lam.T
        Kr = K_r[self.free, :][:, self.free]
        return cas.fn("beam", {"X": X, "ref": ref, "props": props, "axes": axes},
                      {"K": K, "lam": lam, "Kr": Kr})

    @staticmethod
    def _col(x):
        """(n,) or (n, 1) numeric/SX as a column, keeping the type (DM in -> DM, SX in -> SX)."""
        if isinstance(x, (ca.SX, ca.MX)):
            return x if x.size2() == 1 else ca.vec(x)
        return cas.dm(np.asarray(x, float).reshape(-1, 1))

    @staticmethod
    def _mat(A, B, C):
        """A @ B @ C; DM result for numeric inputs, SX/MX otherwise."""
        r = ca.mtimes(ca.mtimes(A, B), C)
        return r if isinstance(r, (ca.SX, ca.MX)) else cas.dm(np.asarray(r.full()))

    def expand(self, lam, u_free):
        """lam^T E u_free: global-axis displacements from the free DOFs (DM or SX in/out)."""
        lam = lam if isinstance(lam, (ca.SX, ca.MX)) else cas.dm(lam)
        return self._mat(lam.T, self.E, self._col(u_free))

    def reduce(self, lam, F):
        """E^T lam F: free part of the rotated load vector (DM or SX in/out)."""
        lam = lam if isinstance(lam, (ca.SX, ca.MX)) else cas.dm(lam)
        return self._mat(self.E.T, lam, self._col(F))
