"""The exact derivative of the chain NPLLT x NeuralFoil x response surface x VPP (rigid foil, fixed Reynolds number)
with respect to the section, for chaine_invariance_derivees.ipynb, parts 4 to 6. Nothing of bdfoil_v1 or MDS is
modified: their functions are called, and npllt.backend.solve is wrapped IN THIS PROCESS ONLY to keep what it solves.

The links, each exact:
  1. scores z -> Kulfan weights w = w_MC2 + dz B_z (linear); bdfoil_v1 refits w from the .xf (identity to 3e-7);
  2. w -> the polar cells P = NeuralFoil(w) on the alpha grid at the Reynolds nodes: dP/dw by CasADi (NeuralFoil is
     written in aerosandbox.numpy);
  3. P -> the efforts F at one attitude (NP-LLT): R(G, P) = 2|w(G)| G - Cl(alpha(G), P) = 0, so by the implicit
     function theorem dG = J^{-1} (dCl at fixed alpha), J the analytical Jacobian of the Newton
     (kernels.residual_jacobian); then the Kutta-Joukowski forces, the section couples (cm read at cl) and the
     viscous drag (cd read at cl) of bdfoil_v1 THEORY.md §5.7, §7.9, differentiated by hand (piecewise-linear reads
     inside their segments: exact);
  4. F at the 125 attitudes -> the response surface S (linear in them);
  5. S -> the speed at each node: dV/dz = (dV/dq) . dS/dz at the equilibrium attitude (envelope theorem: the attitude
     does not move the first-order speed), dV/dq the multipliers of vpp_multipliers.py.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/chain_derivatives.py [STEP_SCORES ...]"""
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chain_structure import Chain  # noqa: E402
from chain_structure import st  # noqa: E402

BD = np.array([-1.0, -1.0, 1.0])                  # AVL axes (X aft, Y starboard, Z up) -> BD axes (x fore, y port, z up)
OUTPUTS = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]"]
CAPTURE = {}


def spy_on_npllt():
    """Wrap bdfoil_v1's NP-LLT solve (this process only) to keep its inputs and its converged circulation."""
    from bdfoil_v1.solvers.npllt import backend  # noqa: PLC0415
    original = backend.solve

    def solve(geom, tables, refs, *, speed, fluid, settings):
        raw = original(geom, tables, refs, speed=speed, fluid=fluid, settings=settings)
        CAPTURE.clear()
        CAPTURE.update(geom=geom, tables=tables, refs=refs, speed=speed, fluid=fluid, settings=settings, raw=raw)
        return raw
    backend.solve = solve


def _reads(table, x, by):
    """The linear reads of a PolarTable at the panels: per Re node j, weight W (n,), segment s (n,), position t (n,)
    and branch start, for x = alpha [deg] (by "alpha") or x = cl (by "cl"); beyond the branch, t = 0 or 1 at its end."""
    from bdfoil_v1.polartable import _branch, _ln_re_weights  # noqa: PLC0415
    re = CAPTURE["raw"].circulation.re
    k, w, _ = _ln_re_weights(table.re, re)
    out = []
    for j, polar in enumerate(table.polars):
        W = np.where(k == j, 1 - w, 0.0) + np.where(k + 1 == j, w, 0.0) if table.re.size > 1 else np.ones(re.size)
        br = _branch(polar)
        xp = np.asarray(polar.alpha if by == "alpha" else polar.cl, float)[br]
        s = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, xp.size - 2)
        t = np.clip((x - xp[s]) / (xp[s + 1] - xp[s]), 0.0, 1.0)
        out.append((W, s, t, br.start, xp))
    return out


def efforts(dP=None):
    """The 6 coefficients of the captured case (BD axes, foil.py convention) and, if dP is given, their derivative along
    dP = {"cl", "cd", "cm"}: arrays (n_nodes, n_alpha) of changes of the cells of the section's tables (one section)."""
    from bdfoil_v1.solvers.npllt import kernels  # noqa: PLC0415
    from bdfoil_v1.solvers.npllt.solver import section_lift  # noqa: PLC0415
    geom, raw, refs = CAPTURE["geom"], CAPTURE["raw"], CAPTURE["refs"]
    line, circ = geom.line, raw.circulation
    tables = CAPTURE["tables"]
    table = tables[int(line.section_idx[0])]
    assert all(tables[int(k)] is table for k in np.unique(line.section_idx)), "one section along the span"
    n, G, re = line.n, circ.G, circ.re
    w, vn, va, alpha = kernels.induced_state(n, np.array([1.0, 0.0, 0.0]), geom.v_mat, G, line.zeta, line.u_n, line.u_a)
    cl, slope, _, _ = section_lift(tables, line.section_idx, alpha, re)
    q = 0.5 * CAPTURE["fluid"].rho * CAPTURE["speed"] ** 2
    area, zref = line.area, float(geom.stations.zref)
    lever = line.control_points - np.array([0.0, 0.0, zref])
    cross = np.cross(line.u_a, line.u_n)

    def lookup(column, x, dx=None, d=None):
        """polar `column` read at cl = x (post-processing), and its derivative for a change dx of x and d of the cells."""
        value, dvalue = np.zeros(n), np.zeros(n)
        for j, (W, s, t, lo, xp) in enumerate(_reads(table, x, "cl")):
            y = np.asarray(getattr(table.polars[j], column), float)[lo:lo + xp.size]
            value += W * (y[s] + t * (y[s + 1] - y[s]))
            if d is not None:
                dy, dxp = d[column][j, lo:lo + xp.size], d["cl"][j, lo:lo + xp.size]
                inside = (x > xp[0]) & (x < xp[-1])
                dt = np.where(inside, (dx - dxp[s] - t * (dxp[s + 1] - dxp[s])) / (xp[s + 1] - xp[s]), 0.0)
                dvalue += W * (dy[s] + t * (dy[s + 1] - dy[s]) + (y[s + 1] - y[s]) * dt)
        return value, dvalue

    def assemble(G_, w_, cl_, cm_, cd_):
        force = 2.0 * q * (G_ * area)[:, None] * w_                                  # Kutta-Joukowski, AVL axes
        couple = -(cm_ * q * line.c_bar * area)[:, None] * cross
        f_ind, m_ind = force.sum(axis=0), (np.cross(lever, force) + couple).sum(axis=0)
        qs = q * refs.sref
        coef = np.r_[BD * f_ind / qs, BD * m_ind / qs]                                 # induced part, BD axes
        f_vis = -cd_ * area / refs.sref                                               # viscous, along x (BD), at the control point
        r = lever * BD                                                                # BD lever arms
        coef += np.r_[f_vis.sum(), 0.0, 0.0, 0.0, (r[:, 2] * f_vis).sum(), (-r[:, 1] * f_vis).sum()]
        return coef

    cm, _ = lookup("cm", cl)
    cd, _ = lookup("cd", cl)
    values = assemble(G, w, cl, cm, cd)
    values = np.r_[values, (cd * area).sum() / refs.sref]                             # and Cdvisc [-]
    if dP is None:
        return values
    # the implicit function theorem on the Newton of the NP-LLT
    _, J = kernels.residual_jacobian(n, w, G, cl, slope, va, vn, geom.v_mat, line.zeta, line.u_n, line.u_a, 0, line.q_ratio)
    dcl_fixed = np.zeros(n)
    for j, (W, s, t, lo, xp) in enumerate(_reads(table, np.degrees(alpha), "alpha")):
        dc = dP["cl"][j, lo:lo + xp.size]
        dcl_fixed += W * (dc[s] + t * (dc[s + 1] - dc[s]))
    dG = np.linalg.solve(J, dcl_fixed)
    dV = np.einsum("ijk,j->ik", geom.v_mat, dG)
    dalpha = (va * np.einsum("ik,ik->i", dV, line.u_n) - vn * np.einsum("ik,ik->i", dV, line.u_a)) / (va ** 2 + vn ** 2)
    dcl = dcl_fixed + slope * dalpha
    dw = np.cross(dV, line.zeta)
    _, dcm = lookup("cm", cl, dcl, dP)
    _, dcd = lookup("cd", cl, dcl, dP)
    # the coefficients are bilinear in (G, w) and linear in cm, cd: their differential, exactly
    d_coef = assemble(dG, w, cl, dcm, dcd) + assemble(G, dw, cl, np.zeros(n), np.zeros(n))
    return values, np.r_[d_coef, (dcd * area).sum() / refs.sref]


def start_memory_guard(limit=8e9):
    """Shared machine: stop the script if it ever holds more than 8 GB (the SX NeuralFoil of 2026-12-04 took 100)."""
    import threading  # noqa: PLC0415

    import psutil  # noqa: PLC0415

    def guard():
        while True:
            if psutil.Process().memory_info().rss > limit:
                print("MEMORY GUARD: more than 8 GB, stopped", flush=True)
                os._exit(3)
            time.sleep(0.5)
    threading.Thread(target=guard, daemon=True).start()


def neuralfoil_jacobian(weights_seen, polars, wrt_alpha=False, shift=0.0):
    """dP/dw: (3, n_nodes, n_alpha, 16) derivatives of CL, CD, CM of the table cells with respect to the 16 weights, by
    CasADi through NeuralFoil, at the parameters bdfoil_v1 gave it; and the values, to check them against the tables.
    wrt_alpha: also dP/dalpha (3, n_nodes, n_alpha) [per deg]; shift: every cell evaluated at alpha + shift [deg]."""
    import casadi as ca  # noqa: PLC0415
    import neuralfoil as nf  # noqa: PLC0415
    params, spec = weights_seen, polars[0].spec
    # MX graph of ONE point (alpha and Re symbolic), mapped over the cells: the SX expansion of the network for every
    # cell at once took 100 GB of memory (2026-12-04)
    w, a, r = ca.MX.sym("w", 16), ca.MX.sym("alpha"), ca.MX.sym("re")
    out = nf.get_aero_from_kulfan_parameters(
        kulfan_parameters={"upper_weights": w[:8], "lower_weights": w[8:], "leading_edge_weight": params["leading_edge_weight"],
                           "TE_thickness": params["TE_thickness"]},
        alpha=a, Re=r, n_crit=spec.ncrit, xtr_upper=spec.xtr[0], xtr_lower=spec.xtr[1], model_size="xxxlarge")
    y = ca.vertcat(out["CL"], out["CD"], out["CM"])
    alpha = np.concatenate([np.asarray(p.alpha, float) for p in polars])
    re = np.concatenate([np.full(len(p.alpha), p.spec.re) for p in polars])
    f = ca.Function("nf", [w, a, r], [y, ca.jacobian(y, w), ca.jacobian(y, a)]).map(alpha.size)
    w0 = np.r_[params["upper_weights"], params["lower_weights"]]
    value, jac, jac_alpha = (np.asarray(v, float) for v in f(np.tile(w0[:, None], alpha.size), alpha[None, :] + shift, re[None, :]))
    shape = (len(polars), len(polars[0].alpha))
    value = value.reshape(3, *shape)                                          # (3, n_points): CL, CD, CM by point
    jac = jac.reshape(3, alpha.size, 16).reshape(3, *shape, 16)               # horizontal blocks (3, 16) per point
    return (value, jac, jac_alpha.reshape(3, *shape)) if wrt_alpha else (value, jac)


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    start_memory_guard()
    import vpp_multipliers as vm  # noqa: PLC0415
    steps = [float(s) for s in sys.argv[1:]] or [1e-2, 2.5e-3]
    chain = Chain()
    spy_on_npllt()
    data = st.load(45.0)
    mc2 = pd.read_csv(vm.MC2_FILE)
    name = mc2["section_file"].iloc[0]
    w0, z0 = (np.load(st.EFFORTS / f"{name}.npz")[k] for k in ("weights", "scores"))
    efforts_file = np.load(st.EFFORTS / f"{name}.npz")
    grid = efforts_file["attitudes"]
    several = set(pd.read_csv(vm.STARTS_FILE)["node"])
    multipliers = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])
    nodes = mc2[mc2["node"].isin(multipliers["node"])].sort_values(["twa", "tws"]).reset_index(drop=True)
    t0 = time.perf_counter()

    # links 1-2: NeuralFoil at the parameters bdfoil_v1 refitted, and dP/dz
    out, sha = chain.run(w0, grid[0])
    polars = list(chain.tables(sha).values())
    fit = next(f for f in chain.nfp._FITS.values() if f.sha256 == sha)                         # noqa: SLF001
    values_nf, dP_dw = neuralfoil_jacobian(fit.parameters, polars)
    tables_now = np.array([[np.asarray(getattr(p, c), float) for p in polars] for c in ("cl", "cd", "cm")])
    dP_dz = np.einsum("cjak,zk->zcja", dP_dw, data.B_z)                                     # (10, 3, n_nodes, n_alpha)
    print(f"NeuralFoil in CasADi against the tables of bdfoil_v1: {np.abs(values_nf - tables_now).max():.1e} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)

    # link 3 at the 125 attitudes of the surface; the check of the reconstruction against the code
    Y, dY, check = np.zeros((len(grid), 6)), np.zeros((len(grid), 6, 10)), []
    for a, attitude in enumerate(grid):
        out, _ = chain.run(w0, attitude)
        for k in range(10):
            dP = dict(zip(("cl", "cd", "cm"), dP_dz[k]))
            values, d = efforts(dP)
            dY[a, :, k] = d[:6]
        Y[a] = values[:6]
        check.append(max(abs(values[i] - out[key]) for i, key in enumerate(OUTPUTS + ["Cdvisc [-]"])))
    print(f"125 attitudes: reconstruction of the 6 coefficients + Cdvisc against the code {max(check):.1e}; "
          f"against the stored efforts {np.abs(Y - efforts_file['y'][:, :6]).max():.1e} ({time.perf_counter() - t0:.0f} s)", flush=True)

    # link 4: the surface, and link 5: the speed at each node and the gain on the single-equilibrium nodes
    from numpy.polynomial import chebyshev as cheb  # noqa: PLC0415
    unit = lambda a: 2 * (np.atleast_2d(a) - vm.BOX[:, 0]) / (vm.BOX[:, 1] - vm.BOX[:, 0]) - 1
    vander = cheb.chebvander3d(*unit(grid).T, [vm.DEGREE] * 3)
    dC = np.linalg.solve(vander, dY.reshape(len(grid), -1)).reshape(len(grid), 6, 10)      # d coefficients / dz
    rows = []
    for _, node in nodes.iterrows():
        basis = cheb.chebvander3d(*unit(node[["cant", "rake", "yaw"]].to_numpy(float)).T, [vm.DEGREE] * 3)[0]
        dS = np.einsum("m,mcz->cz", basis, dC)                                            # (6, 10) dS/dz at the equilibrium
        dVdq = multipliers[multipliers["node"] == node["node"]].set_index("coefficient").loc[vm.FOIL_OUTPUTS[:6], "dV_dq_exact"].to_numpy()
        rows.append({"node": node["node"], "twa": node["twa"], "tws": node["tws"], "weight": node["weight"],
                     **{f"dV_dz{k}": float(dVdq @ dS[:, k]) for k in range(10)}})
    exact = pd.DataFrame(rows)
    gradient = (exact[[f"dV_dz{k}" for k in range(10)]].to_numpy() * exact[["weight"]].to_numpy()).sum(axis=0)
    exact.to_csv(st.OUT / "chain_gradient_nodes.csv", index=False)
    import json  # noqa: PLC0415
    (st.OUT / "chain_derivatives_checks.json").write_text(json.dumps({
        "neuralfoil_casadi_vs_tables": float(np.abs(values_nf - tables_now).max()),
        "reconstruction_vs_code": float(max(check)), "code_vs_stored_efforts": float(np.abs(Y - efforts_file["y"][:, :6]).max()),
        "gradient": gradient.tolist()}, indent=1))
    print("exact gradient of the gain (single-equilibrium nodes) [kt per score unit]:", np.round(gradient, 5), flush=True)

    # the check: centred finite differences of the WHOLE chain (125 code runs per section, surface, VPP at the nodes)
    os.chdir(st.ROOT / "cosa")
    vpp = vm.IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(HERE.parents[1])
    f, fx, _ = vm.residual_functions(vpp, None)

    def gain(z):
        w = data.weights[0] + (z - data.scores[0]) @ data.B_z
        y = np.array([chain.codes.evaluate(w, a, 1)[0][:6] for a in grid])
        coefficients = np.linalg.solve(vander, y)
        speeds = []
        for _, node in nodes.iterrows():
            p = np.r_[node["twa"], node["tws"], np.zeros(6), coefficients[:, :6].ravel()]    # basis-major: vm.residual_functions
            x, ok = vm.solve(f, fx, p, node[vm.SOLVE_VARS].to_numpy(float), vpp.lower, vpp.upper)
            speeds.append(x[0] if ok else np.nan)
        return np.array(speeds)

    base_speeds = gain(z0)
    fd_rows = []
    for h in steps:
        for k in range(10):
            e = np.zeros(10)
            e[k] = h
            plus, minus = gain(z0 + e), gain(z0 - e)
            fd_rows.append({"step": h, "score": k, "exact": gradient[k], "fd": float(np.nansum(nodes["weight"] * (plus - minus)) / (2 * h)),
                            "nodes_failed": int(np.isnan(plus - minus).sum()),
                            **{f"node{int(n)}": float((p - m) / (2 * h)) for n, p, m in zip(nodes["node"], plus, minus)}})
            pd.DataFrame(fd_rows).to_csv(st.OUT / "chain_gradient_fd.csv", index=False)
            print(f"step {h:g}, score {k}: exact {gradient[k]:+.6f}, finite differences {fd_rows[-1]['fd']:+.6f} kt "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit (seen 2026-12-04)
