"""Module 5 of the fsiad port: the coupled residual of the FSI and the exact derivative of the foil coefficients.

Unknowns of the converged state: z = (G, uf), the circulation of the lifting line (n_p) and the free displacements of
the beam in the rotated system (n_free). Parameters: P, the polar cells (fsiad.polars), and s, the section properties
per station (n_st, 7) = [EA, EI1, EI2, GJ, beta, xs, ys]. Two residuals, zero at the converged state:

    Rf(G, uf, P, s) = the lifting-line residual of fsiad.aero on the planform deformed by u = lam(s)^T E uf
    Rs(G, uf, P, s) = Kr(s) uf - E^T lam(s) Fg(G, uf, P, s)      (bdStructure: Kr u_free = (lam F)_free)

and the outputs Y(G, uf, P, s), the 6 coefficients. Implicit-function theorem at R = 0:

    dY/dP = Y_P - Y_z R_z^-1 R_P         dY/ds = Y_s - Y_z R_z^-1 R_s

so that dY/dw = dY/dP P_w + dY/ds s_w (the polar part and the structure part). Nothing here uses finite differences;
every block is a CasADi Jacobian of the composed function, with the frozen decisions of the three modules.
"""
from __future__ import annotations

import casadi as ca
import numpy as np

from .aero import AeroModel
from .beam import BeamModel
from .interface import StructureModel

SX = ca.SX


def solve_scaled(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    """X with A X = B by LU on the row- and column-equilibrated matrix (the residuals mix a dimensionless lifting-line
    equation and beam equations in newtons; the unknowns mix circulations, metres and radians). Returns X and the
    condition number of the equilibrated matrix."""
    r = 1.0 / np.abs(A).max(axis=1)
    Ar = A * r[:, None]
    c = 1.0 / np.abs(Ar).max(axis=0)
    As = Ar * c[None, :]
    X = np.linalg.solve(As, B * r[:, None]) * c[:, None]
    return X, float(np.linalg.cond(As))


class CoupledModel:
    """The coupled residual and its Jacobians at the reference state ``ref`` (reference.load_state)."""

    def __init__(self, ref: dict):
        self.ref = ref
        self.aero = AeroModel(ref)
        self.struct = StructureModel(ref)
        self.beam = BeamModel(ref)
        self.n_p, self.n_pol = int(self.aero.n_p), int(self.aero.n_pol)
        self.n_st, self.n_strip = int(self.struct.n_st), int(self.struct.n_strip)
        self.n_free, self.ndof = int(self.beam.n_free), int(self.beam.ndof)
        self.n_z = self.n_p + self.n_free
        self._jac = None

    # ------------------------------------------------------------------ the reference point
    def reference(self) -> dict:
        """Numeric (G, uf, P, s) of the reference state; ``constrained_max`` = the largest rotated displacement on a
        blocked degree of freedom (zero for a state solved by bdStructure)."""
        ai, si = self.aero.reference_inputs(), self.struct.reference_inputs()
        zero = np.zeros((self.n_strip, 3))
        geo = self.struct.function()(sprops=si["sprops"], u=si["u"], Ps=zero, F=zero, M=zero)
        lam = self.beam.function()(X=geo["X"], ref=geo["ref"], props=geo["props"], axes=geo["axes"])["lam"]
        ur = np.asarray(ca.mtimes(lam, ca.DM(si["u"]))).ravel()
        blocked = np.setdiff1d(np.arange(self.ndof), self.beam.free)
        return {"G": np.asarray(ai["G"], float).reshape(-1, 1), "uf": ur[self.beam.free].reshape(-1, 1),
                "P": np.asarray(ai["P"], float).reshape(-1, 1), "s": np.asarray(si["sprops"], float),
                "constrained_max": float(np.abs(ur[blocked]).max()) if blocked.size else 0.0}

    # ------------------------------------------------------------------ the composed expressions
    def _expressions(self) -> dict:
        fa, fi, fb = self.aero.function(), self.struct.function(), self.beam.function()
        G, uf = SX.sym("G", self.n_p), SX.sym("uf", self.n_free)
        P, s = SX.sym("P", self.n_pol), SX.sym("s", self.n_st, 7)
        zero = SX.zeros(self.n_strip, 3)
        geo = fi(sprops=s, u=SX.zeros(self.ndof, 1), Ps=zero, F=zero, M=zero)        # beam geometry: follows s only
        b = fb(X=geo["X"], ref=geo["ref"], props=geo["props"], axes=geo["axes"])
        u = self.beam.expand(b["lam"], uf)                                           # global displacements
        d = fi(sprops=s, u=u, Ps=zero, F=zero, M=zero)                               # deformed planform
        a = fa(le=d["le"], twist=d["twist"], G=G, P=P)                               # flow on the deformed planform
        ld = fi(sprops=s, u=u, Ps=a["Ps"], F=a["F"], M=a["M"])                       # nodal loads of that flow
        Rs = ca.mtimes(b["Kr"], uf) - self.beam.reduce(b["lam"], ld["Fg"])
        return {"G": G, "uf": uf, "P": P, "s": s, "R": ca.vertcat(a["R"], Rs), "Y": a["Y"]}

    def jacobian_function(self) -> ca.Function:
        """(G, uf, P, s) -> R (n_z), Y (6), J = d(R, Y)/d(G, uf, P, vec(s)); vec(s) is column-major: every station's EA,
        then every EI1, ... The columns of J are ordered [G, uf, P, vec(s)]."""
        if self._jac is None:
            e = self._expressions()
            x = ca.vertcat(e["G"], e["uf"], e["P"], ca.vec(e["s"]))
            out = ca.vertcat(e["R"], e["Y"])
            self._jac = ca.Function("coupled_jac", [e["G"], e["uf"], e["P"], e["s"]], [e["R"], e["Y"], ca.jacobian(out, x)],
                                    ["G", "uf", "P", "s"], ["R", "Y", "J"])
        return self._jac

    # ------------------------------------------------------------------ numbers
    def evaluate(self, point: dict | None = None) -> dict:
        """R, Y and the six Jacobian blocks at ``point`` (default: the reference)."""
        p = self.reference() if point is None else point
        R, Y, J = (np.asarray(v.full() if hasattr(v, "full") else v, float)
                   for v in self.jacobian_function()(p["G"], p["uf"], p["P"], p["s"]))
        nz, npol, ns = self.n_z, self.n_pol, 7 * self.n_st
        Jr, Jy = J[:nz], J[nz:]
        cut = (slice(0, nz), slice(nz, nz + npol), slice(nz + npol, nz + npol + ns))
        return {"R": R.ravel(), "Y": Y.ravel(), "R_z": Jr[:, cut[0]], "R_P": Jr[:, cut[1]], "R_s": Jr[:, cut[2]],
                "Y_z": Jy[:, cut[0]], "Y_P": Jy[:, cut[1]], "Y_s": Jy[:, cut[2]]}

    def polish(self, point: dict, steps: int = 2) -> tuple[dict, list[float]]:
        """Newton steps on z from ``point`` (the reference is a fixed point of bdfoil_v1's loop at its own tolerance):
        returns the polished point and the residual norms max|R| before each step and after the last."""
        p = dict(point)
        history = []
        for _ in range(steps):
            e = self.evaluate(p)
            history.append(float(np.abs(e["R"]).max()))
            dz, _ = solve_scaled(e["R_z"], -e["R"][:, None])
            p["G"] = p["G"] + dz[: self.n_p]
            p["uf"] = p["uf"] + dz[self.n_p:]
        history.append(float(np.abs(self.evaluate(p)["R"]).max()))
        return p, history

    def derivative(self, e: dict, P_w: np.ndarray | None = None, s_w: np.ndarray | None = None) -> dict:
        """The implicit-function derivatives from the blocks ``e`` (evaluate): dY_dP (6, n_pol), dY_ds (6, 7 n_st) and,
        when the parameter Jacobians are given, the polar part dY_dP P_w and the structure part dY_ds s_w (6, n_w).
        ``s_w`` rows follow vec(s) (column-major)."""
        X, cond = solve_scaled(e["R_z"], np.hstack([e["R_P"], e["R_s"]]))
        dY_dP = e["Y_P"] - e["Y_z"] @ X[:, : self.n_pol]
        dY_ds = e["Y_s"] - e["Y_z"] @ X[:, self.n_pol:]
        out = {"dY_dP": dY_dP, "dY_ds": dY_ds, "cond_R_z_scaled": cond}
        if P_w is not None:
            out["polar_part"] = dY_dP @ np.asarray(P_w, float)
        if s_w is not None:
            out["structure_part"] = dY_ds @ np.asarray(s_w, float)
        return out
