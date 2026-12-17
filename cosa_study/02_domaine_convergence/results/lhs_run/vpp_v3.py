"""The VPP of the exact ascent on MDS's polar solver with one point per wind (14/12/2026).

Since 10/12 MDS solves an Intens SY polar point with one equilibrium per wind (MDS/doc/THEORY.md 7.11-7.13): hull
split_v3 (surface "with a kink" at lift-off of the windward hull), heel cap 'liftoff_two_step' (the windward hull stays
2 mm under water; the equilibrium at lift-off if it exists, else the capped problem), stationarity 'restart'. Antoine's
"bridge": a foil given as a Chebyshev RS FILE makes an ordinary case, solved in 'exact' mode (CasADi, exact Jacobian).

The foil: the 125 x 6 surface of the chain (cant, rake, yaw; degree 4 on vpp_multipliers.BOX; basis-major, numpy's
chebvander3d order) written in the format of the production RS, with order 0 in speed: the same function, exactly.
Sail, windage and rudders are those of the chain's IntensSYVPP("CFoilFSI") (factory defaults D3, rs_v1, v2); only the
hull changes (split_v1 -> split_v3), and the bounds are MDS's (rudder +-10 deg, speed 7-24 kt).

Gradient of a node's speed with respect to six coefficients q ADDED to the foil (Cx..Cmz, the coef_offset of MDS), by
the envelope theorem: dV/dq = dV/dF . dE/dq, with dV/dF the sensitivity of MDS at the solution (Solver.sensitivity: the
multipliers of the six equations, the cap's row held when it is active) and dE/dq the exact derivative of the
equilibrium torsor E (at O, the axes of the equations) with respect to q, from a CasADi model of the same boat built with
a coef_offset. MDS's guard makes every returned point an optimum of the capped problem (THEORY 7.13), so the theorem
holds at the points of step 1 (posed at lift-off, a square system) as at those of step 2.
"""
import copy
import json
from pathlib import Path

import numpy as np

KT_PER_KN = 1e-3                     # dV/dF of MDS is per kN (per kN.m): E is in N (N.m)
FOIL = "Foil Dyn"
SPEED_RANGE = (6.0, 24.0)            # [kt] speed box of the section's RS = the solver's speed bounds (hull dyn RS 6-24 kt)


def section_rs_file(template_path, C, path):
    """Write the surface C, cheby coefficients basis-major, as a foil RS file in the format of `template_path` (the
    production RS: inputs cant, rake, yaw, speed). C (n^3, >= 6) on (cant, rake, yaw): order 0 in speed (rigid foil);
    C (n^4, >= 6) on (cant, rake, yaw, speed in kt on SPEED_RANGE): the FSI surface. The outputs after the sixth (Cpmin,
    Bending, Twisting) are 0: the equations of MDS do not read them."""
    d = json.loads(Path(template_path).read_text(encoding="utf-8"))
    n3, n4 = round(len(C) ** (1 / 3)), round(len(C) ** (1 / 4))
    if n3 ** 3 == len(C):
        orders = [[i, j, k, 0] for i in range(n3) for j in range(n3) for k in range(n3)]   # = chebvander3d's order
    else:
        assert n4 ** 4 == len(C), "a cube or a 4-cube of Chebyshev orders is expected"
        orders = [[i, j, k, m] for i in range(n4) for j in range(n4) for k in range(n4) for m in range(n4)]
    coefs = np.zeros((len(d["OutputNames"]), len(C)))
    coefs[:6] = np.asarray(C, dtype=float)[:, :6].T
    # the speed box of the production FSI RS ([7, 28] kt) raises MDS's lower speed bound to 7 kt so that its speed
    # polynomial is not extrapolated (Antoine, 10/09); ours spans the solver's bounds [6, 24] kt
    assert d["InputNames"][3].endswith("Speed_kts"), "inputs expected: cant, rake, yaw, speed"
    d["InputRange"] = [r if not name.endswith("Speed_kts") else list(SPEED_RANGE) for name, r in zip(d["InputNames"], d["InputRange"])]
    d.update(ChebyOrders=orders, ChebyCoefs=coefs.tolist(), InputScale=[1.0] * len(d["InputNames"]),
             OutputScale=[1.0] * len(d["OutputNames"]), R2=[1.0] * len(d["OutputNames"]),
             Comment="section surface of the exact ascent (vpp_v3.section_rs_file)")
    Path(path).write_text(json.dumps(d), encoding="utf-8")
    return Path(path)


class SectionVPP:
    """The Intens SY of the chain with the foil RS file `rs_path`, solved by MDS's SymSolver (exact mode, hull split_v3,
    heel cap liftoff_two_step, stationarity restart). solve(twa, tws) -> dict of the point; gradient(row) -> dV/dq."""

    def __init__(self, rs_path, hull="split_v3", heel_cap="liftoff_two_step", stationarity="restart"):
        import casadi as ca  # noqa: PLC0415
        from mds.boats.intenssy import FOIL_CONFIGS  # noqa: PLC0415
        from mds.solve import polar  # noqa: PLC0415
        from mds.solve.polar_sym import SymSolver  # noqa: PLC0415
        from mds.sym.build import build_model  # noqa: PLC0415
        keys = ("dyn", "archi", "surface", "origin", "name", "kind", "span", "comment")   # a dict spec (boxes: from the RS)
        foil = {k: copy.deepcopy(v) for k, v in FOIL_CONFIGS["CFoilFSI"].items() if k in keys}
        foil["dyn"] = str(Path(rs_path).resolve())            # MDS reads a relative path in its project
        self.sv = SymSolver("D3", foil, hull=hull, windage="rs_v1", rudder="v2", boat="IntensSY")
        self.sv.heel_cap, self.sv.stationarity = heel_cap, stationarity
        # dE/dq: the same boat built with a coef_offset on the foil (six parameters after TWA and TWS), then given back
        component = self.sv.by[FOIL]
        component.coef_offset = np.zeros(6)
        try:
            model = build_model(self.sv.system, polar.EQ_SCALE)
        finally:
            component.coef_offset = None
        self._dE_dq = ca.Function("dE_dq", [model.x_sym, model.p_sym],
                                  [ca.diag(ca.DM(polar.EQ_SCALE)) @ ca.jacobian(model.res_sym, model.p_sym[2:8])])
        gv = self.sv.system.global_variables
        self.setting = np.array([float(gv["Foil_Cant [°]"]), float(gv["Foil_Rake [°]"]), float(gv["Foil_Yaw [°]"])])
        self.eq_names = [n.split(".", 1)[1] for n in polar.EQ]

    def attitude(self, x):
        """Foil attitude (cant, rake, yaw) [deg] of the unknowns x = (speed, leeway, heel, trim, dspl, rudder, flat)."""
        return np.array([x[2], x[3], x[1]]) + self.setting

    def solve(self, twa, tws):
        """One point from the state of construction (a cold start: the method gives one point per wind)."""
        self.sv.reset_state()
        return self.sv.solve(float(twa), float(tws), None, retry=True)

    def gradient(self, row, twa, tws):
        """dV/dq (6,) [kt per unit coefficient] at a converged row, and the sensitivity of MDS behind it."""
        x = np.asarray(row["state"], dtype=float)
        s = self.sv.sensitivity(x, float(twa), float(tws))
        dV_dF = np.array([s["dV_dF"][n] for n in self.eq_names])
        dE_dq = np.asarray(self._dE_dq(x, [float(twa), float(tws)] + [0.0] * 6))       # (6 equations, 6 coefficients)
        return KT_PER_KN * dV_dF @ dE_dq, s
