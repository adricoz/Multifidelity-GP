"""Part 3 (b) of chaine_invariance_derivees.ipynb: the exact derivative of the VPP speed with respect to the six force
and moment coefficients of the foil, dV/dq, by the multipliers of the equilibrium (envelope theorem), against centred
finite differences of the solved speed. MC2 (its response surface, rigid), the nodes of profile_v2 with one equilibrium.

The residuals are those of MDS written in CasADi (mds.sym.intenssy.residuals, Antoine's VPP). The foil enters them as
(production surface + offset) x q S; the offset is written here as  S(attitude) - production(attitude, speed) + q,  with
S the response surface of MC2 written in CasADi symbols: the foil coefficients ARE S + q, and CasADi gives the exact
Jacobians d psi / d x and d psi / d q. At a solution x*, the multipliers lambda solve J_free^T lambda = -grad(-V)
(mds.solve.polar.kkt_multipliers) and, by the envelope theorem, dV/dq = -lambda . d psi / d q (exact, first order).
Writes results/vpp_multipliers.csv (one row per node and coefficient).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/vpp_multipliers.py"""
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402

sys.path.insert(0, str(st.ROOT / "cosa"))
import casadi as ca  # noqa: E402
from mds.solve.polar import SPEED_GRAD, kkt_multipliers  # noqa: E402
from mds.sym import intenssy as si  # noqa: E402
from mds.sym.cheby import cheby_eval  # noqa: E402
from src.vpp_coupling import EQ_SCALE, FOIL_OUTPUTS, SENSITIVITY_STEPS, IntensSYVPP  # noqa: E402

PROFILE = "profile_v2"
MC2_FILE = HERE / f"profile_{PROFILE}_mc2.csv"
STARTS_FILE = HERE / f"profile_{PROFILE}_starts.csv"          # nodes with several equilibria: left out (VPP aberration)
BOX = np.array([(0.0, 8.0), (-1.5, 1.5), (-6.0, 6.0)])        # cant, rake, yaw of the response surface [deg]
DEGREE = 4
STEP_FACTORS = (1.0, 0.25)                                    # finite-difference steps: SENSITIVITY_STEPS x these
SOLVE_VARS = list(si.STATE)


def surface_coefficients(name):
    """Chebyshev coefficients (125, 7) of the response surface of a section, from its 125 code runs."""
    from numpy.polynomial import chebyshev as cheb  # noqa: PLC0415
    efforts = np.load(st.EFFORTS / f"{name}.npz")
    unit = 2 * (efforts["attitudes"] - BOX[:, 0]) / (BOX[:, 1] - BOX[:, 0]) - 1
    return np.linalg.solve(cheb.chebvander3d(*unit.T, [DEGREE] * 3), efforts["y"])


def chebyshev_sym(u, degree=DEGREE):
    """T_0(u) ... T_degree(u) as CasADi expressions (recurrence T_{k+1} = 2 u T_k - T_{k-1})."""
    t = [1, u]
    for _ in range(degree - 1):
        t.append(2 * u * t[-1] - t[-2])
    return t


def residual_functions(vpp, coefficients=None):
    """CasADi functions psi(x, p), d psi/dx, d psi/dq; p = (TWA, TWS, q_1..q_6); psi = residuals at O / EQ_SCALE.
    coefficients: the (125, >= 6) Chebyshev coefficients of the foil surface; None makes them parameters too,
    p = (TWA, TWS, q_1..q_6, the (125, 6) coefficients basis-major: numpy's coefficients.ravel()), so that one
    function serves every section (CasADi's reshape fills column by column: (6, 125) then transposed)."""
    system, foil = vpp.system, vpp.foil
    gv = system.global_variables
    n_basis = (DEGREE + 1) ** 3
    x, p = ca.SX.sym("x", len(SOLVE_VARS)), ca.SX.sym("p", 8 + (6 * n_basis if coefficients is None else 0))
    if coefficients is None:
        coefficients = ca.reshape(p[8:], 6, n_basis).T                                     # (125, 6), rows of the basis
    speed, leeway, heel, trim = x[0], x[1], x[2], x[3]
    attitude = [heel + float(gv["Foil_Cant [°]"]), trim + float(gv["Foil_Rake [°]"]), leeway + float(gv["Foil_Yaw [°]"])]
    t = [chebyshev_sym(2 * (a - lo) / (hi - lo) - 1) for a, (lo, hi) in zip(attitude, BOX)]
    basis = [t[0][i] * t[1][j] * t[2][k] for i in range(DEGREE + 1) for j in range(DEGREE + 1) for k in range(DEGREE + 1)]
    ours = [sum(coefficients[m, n] * b for m, b in enumerate(basis)) for n in range(6)]         # S(attitude), 6 coefficients
    # the production surface, as residuals() evaluates it: built BEFORE set_foil, while the foil holds it
    assert foil.surrogate_model is vpp.original_rs, "build the CasADi functions before vpp.set_foil"
    production = cheby_eval(vpp.original_rs, si._foil_inputs(vpp.original_rs, *attitude, speed))   # noqa: SLF001
    offset = [ours[n] - production[n] + p[2 + n] for n in range(6)]
    psi = ca.vertcat(*si.residuals(system, [x[i] for i in range(len(SOLVE_VARS))], p[0], p[1], None, {id(foil): offset}))
    psi = psi / ca.DM(EQ_SCALE)
    return (ca.Function("psi", [x, p], [psi]), ca.Function("dpsi_dx", [x, p], [ca.jacobian(psi, x)]),
            ca.Function("dpsi_dq", [x, p], [ca.jacobian(psi, p[2:8])]))


def solve(f, fx, p, start, lower, upper):
    """max Speed under psi(x, p) = 0 (SLSQP with the exact Jacobian): (x, converged)."""
    fun = lambda x: np.asarray(f(x, p)).ravel()
    jac = lambda x: np.asarray(fx(x, p))
    result = minimize(lambda x: -x[0], start, jac=lambda x: SPEED_GRAD, method="SLSQP", bounds=list(zip(lower, upper)),
                      constraints={"type": "eq", "fun": fun, "jac": jac}, options={"ftol": 1e-12, "maxiter": 500})
    return result.x, bool(result.success) and np.abs(fun(result.x)).max() < 1e-9


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    mc2 = pd.read_csv(MC2_FILE)
    name = mc2["section_file"].iloc[0]
    several = set(pd.read_csv(STARTS_FILE)["node"])
    nodes = mc2[(mc2["converged"] == True) & ~mc2["node"].isin(several)].sort_values(["twa", "tws"])     # noqa: E712
    cwd = os.getcwd()
    os.chdir(st.ROOT / "cosa")
    vpp = IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(cwd)
    coefficients = surface_coefficients(name)
    t0 = time.perf_counter()
    f, fx, fq = residual_functions(vpp, coefficients)
    print(f"CasADi functions built in {time.perf_counter() - t0:.1f} s", flush=True)

    # the check of the construction: the engine of MDS with the same foil gives the same residuals
    from numpy.polynomial import chebyshev as cheb  # noqa: PLC0415
    surface = lambda a: cheb.chebvander3d(*(2 * (np.atleast_2d(a) - BOX[:, 0]) / (BOX[:, 1] - BOX[:, 0]) - 1).T,
                                          [DEGREE] * 3) @ coefficients
    vpp.set_foil(lambda x: surface(x[:, -3:]), np.load(st.EFFORTS / f"{name}.npz")["scores"])

    rows = []
    for _, node in nodes.iterrows():
        twa, tws = float(node["twa"]), float(node["tws"])
        p0 = np.r_[twa, tws, np.zeros(6)]
        start = node[SOLVE_VARS].to_numpy(float)
        vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = twa, tws
        engine = vpp._scaled_residuals(start)                                              # noqa: SLF001  at CG
        torsor = np.asarray(f(start, p0)).ravel() * EQ_SCALE                               # at O
        torsor[3:] -= np.cross(vpp._cg, torsor[:3])                                        # noqa: SLF001  moved to CG
        check = float(np.abs(torsor / EQ_SCALE - engine).max())
        t0 = time.perf_counter()
        x_star, ok = solve(f, fx, p0, start, vpp.lower, vpp.upper)
        base = {"node": node["node"], "twa": twa, "tws": tws, "mode": node["mode"], "weight": node["weight"],
                "engine_vs_casadi_residual": check, "converged": ok, "speed": x_star[0], "speed_profile_file": node["speed"],
                "solve_s": time.perf_counter() - t0}
        if not ok:
            rows.append(base)
            continue
        k = kkt_multipliers(np.asarray(fx(x_star, p0)), SPEED_GRAD, x_star, vpp.lower, vpp.upper)
        exact = -np.asarray(fq(x_star, p0)).T @ k["lam"]                                   # dV/dq_k, kt per unit coefficient
        base.update({"kkt_residual": k["residual"], "unique": k["unique"],
                     "on_bound": ";".join(v for v, b in zip(SOLVE_VARS, k["on_bound"]) if b)})
        for j in range(6):
            row = {**base, "coefficient": FOIL_OUTPUTS[j], "dV_dq_exact": exact[j]}
            for factor in STEP_FACTORS:
                h = SENSITIVITY_STEPS[j] * factor
                speeds = []
                for sign in (1, -1):
                    p = p0.copy()
                    p[2 + j] = sign * h
                    x, ok_h = solve(f, fx, p, x_star, vpp.lower, vpp.upper)
                    speeds.append(x[0] if ok_h else np.nan)
                row[f"dV_dq_fd_step{factor:g}"] = (speeds[0] - speeds[1]) / (2 * h)
                row[f"step{factor:g}"] = h
            rows.append(row)
        print(f"node {node['node']} (TWA {twa:.0f} / TWS {tws:.1f}): speed {x_star[0]:.4f} kt (file {node['speed']:.4f}), "
              f"engine vs CasADi {check:.1e}, kkt residual {k['residual']:.1e}, on bound: {base['on_bound'] or '-'}", flush=True)
        pd.DataFrame(rows).to_csv(st.OUT / "vpp_multipliers.csv", index=False)
    print("done", flush=True)
