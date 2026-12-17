"""
The new VPP of MDS (SymSolver: exact CasADi Jacobian, one equilibrium per wind, cold start, exact
sensitivities) as an opt-in backend of VPPSectionOptimizer (2026-12-17; run_real_vpp.py --vpp exact).

The new VPP reads the foil as a Chebyshev response-surface FILE. For each section, the foil model
F(cant, rake, yaw, V) = predict(z, attitude)[:6] + FSI correction(attitude, V, stiffness ratio) is
interpolated at first-kind Chebyshev nodes on the box of the production RS (anisotropic: degree n on
the three angles, degree m in speed; m = 2 is exact for the FSI term, quadratic in V), written as a
file, and solved by cosa_study/02_domaine_convergence/results/lhs_run/vpp_v3.SectionVPP. Procedure
and measurements: cosa_study/01_ameliorations_cosa/surface_par_section.ipynb (degree 10 x 2: about
4 s per section for 49 conditions). The interpolation is a known bias (small, measured there).
Without FSI (fsi=None, decision of 2026-12-17 until a CasADi FSI model replaces it) the surface is
the rigid foil: predict only, degree 0 in speed (vpp_v3.section_rs_file's "order 0 in speed").

The solver bounds equal the box of the surface (checked at each build): an equilibrium cannot
leave it. dV/dC is exact (envelope theorem, vpp_v3.SectionVPP.gradient), in kt per unit of each
of the 6 coefficients of predict, the convention of IntensSYVPP.speed_sensitivities
(tests/test_vpp_exact.py checks it against centred differences of this VPP).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as cheb

# the validated wrapper of the new VPP, used by exact_ascent.py and the notebook: imported, not
# copied, so that there is one version of it (appended: its folder must not shadow cosa modules)
LHS_RUN = Path(__file__).resolve().parents[2] / "cosa_study" / "02_domaine_convergence" / "results" / "lhs_run"
if str(LHS_RUN) not in sys.path:
    sys.path.append(str(LHS_RUN))
import vpp_v3  # noqa: E402  pylint: disable=wrong-import-position

SOLVE_VARS = ["Speed [kts]", "Leeway [°]", "Heel [°]", "Trim [°]", "CC_Dspl [kg]",
              "Rudder_Angle [°]", "Flat [-]"]           # = mds.solve.polar.SOLVE_VARS (checked at build)
N_EFFORTS = 6                                           # Fx, Fy, Fz, Mx, My, Mz: what the equations read


def nodes(n):
    """The n + 1 first-kind Chebyshev nodes on [-1, 1] (zeros of T_{n+1})."""
    return np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * (n + 1)))


def grid_points(box, n, m):
    """((n+1)^3 (m+1), 4) node points of box (4, 2): degree n on the 3 angles, m in speed; speed fastest."""
    u, s = nodes(n), nodes(m)
    unit = np.array(np.meshgrid(u, u, u, s, indexing="ij")).reshape(4, -1).T
    return box[:, 0] + (unit + 1) / 2 * (box[:, 1] - box[:, 0])


def fit(values):
    """Chebyshev coefficients (same tensor shape) of the polynomial equal to `values` at the nodes,
    one direction after the other (the 4-D Vandermonde matrix is a Kronecker product)."""
    c = values
    for axis in range(4):
        n = c.shape[axis] - 1
        moved = np.moveaxis(c, axis, 0)
        solved = np.linalg.solve(cheb.chebvander(nodes(n), n), moved.reshape(n + 1, -1))
        c = np.moveaxis(solved.reshape(moved.shape), 0, axis)
    return c


def write_surface(template, c, box, path):
    """The coefficient tensor c (n1+1, n2+1, n3+1, m+1, >= 6) as a foil RS file in the format of
    `template` (the production FSI RS), orders listed explicitly (anisotropic), on box (4, 2)."""
    d = json.loads(Path(template).read_text(encoding="utf-8"))
    orders = np.indices(c.shape[:4]).reshape(4, -1).T
    coefs = np.zeros((len(d["OutputNames"]), len(orders)))
    coefs[:N_EFFORTS] = c.reshape(len(orders), -1)[:, :N_EFFORTS].T   # outputs after the 6th: unread
    d.update(InputRange=np.asarray(box, dtype=float).tolist(), ChebyOrders=orders.tolist(),
             ChebyCoefs=coefs.tolist(), InputScale=[1.0] * len(d["InputNames"]),
             OutputScale=[1.0] * len(d["OutputNames"]), R2=[1.0] * len(d["OutputNames"]),
             Comment="section surface of COSA (cosa/src/vpp_exact.py)")
    Path(path).write_text(json.dumps(d), encoding="utf-8")
    return Path(path)


class ExactVPP:
    """
    The section-level backend: solve_section(predict, scores, ratio, conditions) -> the state dicts
    of IntensSYVPP.solve (plus speed_on_bound), sensitivities(...) -> exact dV/dC (n, 6).
    fsi: FSICorrection or BdfoilFSI, or None: RIGID foil (speed_degree forced to 0, the efforts do
    not depend on the speed; callers must flag such results as rigid).
    work_dir: where the surface files go, one per process, overwritten at each section.
    """
    exact = True

    def __init__(self, fsi, work_dir, degree=10, speed_degree=2, template=None):
        from src.vpp_coupling import fsi_rs_file  # noqa: PLC0415  (MDS only in .venv-mds)
        self.fsi, self.degree = fsi, int(degree)
        self.speed_degree = 0 if fsi is None else int(speed_degree)
        self.template = Path(template) if template is not None else fsi_rs_file()
        header = json.loads(self.template.read_text(encoding="utf-8"))
        if not header["InputNames"][3].endswith("Speed_kts"):
            raise ValueError(f"{self.template}: inputs cant, rake, yaw, speed expected")
        # angles: the box of the production RS; speed: the solver's bounds (vpp_v3.SPEED_RANGE)
        self.box = np.vstack([np.asarray(header["InputRange"], dtype=float)[:3], vpp_v3.SPEED_RANGE])
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def surface(self, predict, scores, ratio):
        """Coefficients (n+1, n+1, n+1, m+1, 6) of the interpolant of predict (+ FSI) at the nodes."""
        n, m = self.degree, self.speed_degree
        points = grid_points(self.box, n, m)
        attitudes = points[:: m + 1, :3]                 # the co-kriging does not read the speed
        x = np.column_stack([np.repeat(np.atleast_2d(scores), len(attitudes), axis=0), attitudes])
        values = np.repeat(np.asarray(predict(x))[:, :N_EFFORTS], m + 1, axis=0)
        if self.fsi is not None:
            values = values + self.fsi(points[:, :3], points[:, 3], float(ratio))[:, :N_EFFORTS]
        return fit(values.reshape(n + 1, n + 1, n + 1, m + 1, N_EFFORTS))

    def build(self, coefficients):
        """vpp_v3.SectionVPP of a coefficient tensor, its bounds checked against the box."""
        path = write_surface(self.template, coefficients, self.box,
                             self.work_dir / f"section_{os.getpid()}.json")
        vpp = vpp_v3.SectionVPP(path)
        from mds.solve import polar  # noqa: PLC0415
        assert list(polar.SOLVE_VARS) == SOLVE_VARS, polar.SOLVE_VARS
        lb, ub = np.asarray(vpp.sv.lb, dtype=float), np.asarray(vpp.sv.ub, dtype=float)
        bounds = np.column_stack([np.r_[vpp.attitude(lb), lb[0]], np.r_[vpp.attitude(ub), ub[0]]])
        if not np.allclose(bounds, self.box, rtol=0, atol=1e-9):
            raise RuntimeError(f"solver bounds {bounds.tolist()} differ from the surface box "
                               f"{self.box.tolist()}: an equilibrium could leave the surface")
        return vpp

    def solve_section(self, predict, scores, ratio, conditions, with_gradient=False,
                      guesses=None, extra_guesses=None) -> list:
        """States of one section at conditions [(twa, tws)], keys of IntensSYVPP.solve plus
        speed_on_bound (and gradient (6,) with with_gradient, NaN where not solved). guesses and
        extra_guesses are ignored: cold start, one equilibrium per wind."""
        del guesses, extra_guesses
        vpp = self.build(self.surface(predict, scores, ratio))
        upper = float(vpp.sv.ub[0])
        tolerance = 1e-6 * max(1.0, upper - float(vpp.sv.lb[0]))    # as MDS's record (on_bound)
        states = []
        for twa, tws in conditions:
            start = time.perf_counter()
            try:
                row, error = vpp.solve(twa, tws), None
            except Exception as exc:  # pylint: disable=broad-except
                row, error = None, repr(exc)                 # a failed state, as the old solve's
            state = self._state(vpp, row, twa, tws, upper, tolerance)
            state["time_s"] = time.perf_counter() - start
            if error:
                state["error"] = error
            if with_gradient:
                state["gradient"] = np.full(N_EFFORTS, np.nan)
                if state["success"]:
                    state["gradient"] = np.asarray(vpp.gradient(row, twa, tws)[0], dtype=float)
            states.append(state)
        return states

    def sensitivities(self, predict, scores, ratio, conditions) -> np.ndarray:
        """Exact dV/dC_k (n_conditions, 6) [kt per unit coefficient] at the states of the section
        solved with THIS predict (NaN where it has no equilibrium)."""
        states = self.solve_section(predict, scores, ratio, conditions, with_gradient=True)
        return np.array([s["gradient"] for s in states]).reshape(len(conditions), N_EFFORTS)

    @staticmethod
    def _state(vpp, row, twa, tws, upper, tolerance) -> dict:
        x = np.full(len(SOLVE_VARS), np.nan) if row is None else np.asarray(row["state"], dtype=float)
        state = {"success": bool(row is not None and row["converged"]), "twa": float(twa),
                 "tws": float(tws), "unknowns": x.copy(),
                 # norm of the scaled residuals, as the old state (MDS records their RMS)
                 "residual": np.nan if row is None else float(row["scaled_rms"]) * np.sqrt(N_EFFORTS),
                 "Hvol": np.nan if row is None else float(row["hvol_m"])}
        for name, value in zip(SOLVE_VARS, x):
            state[name.split(" [")[0]] = float(value)
        state["speed"] = state["Speed"]
        state["Cant_Eff"], state["Rake_Eff"], state["Yaw_Eff"] = (float(v) for v in vpp.attitude(x))
        state["speed_on_bound"] = bool(state["success"] and x[0] >= upper - tolerance)
        return state
