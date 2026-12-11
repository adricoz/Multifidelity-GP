"""Part 6 of chaine_invariance_derivees.ipynb: the exact gradient of the gain with respect to the 16 Kulfan weights at
MC2, and the steepest section change measured GEOMETRICALLY (no dependence on the PCA nor on the parametrisation):
  g_w = J^T (d gain / dP), J = dP/dw (NeuralFoil by CasADi), d gain / dP the map of polar_sensitivity.py;
  the size of a section change = the rms displacement of its two faces, |dw|^2 = dw^T M dw with
  M = (G (+) G) / 2, G_ij = int_0^1 C(x)^2 B_i(x) B_j(x) dx (class function and Bernstein polynomials of cosa's
  section_pca), exact by Gauss-Legendre (the integrand is a polynomial of degree 17);
  the steepest direction d = M^-1 g_w / s, s = sqrt(g_w^T M^-1 g_w) the gain rate along it;
  its split between alpha0 (the thin-airfoil zero-lift angle of outils_sections, linear in w: gradient a exact) and
  the rest (alpha0 fixed), in the same metric.
Check: centred finite differences of the WHOLE chain (code at the 125 attitudes, surface, VPP at the nodes) along d.
No constraint here (next step). Writes results/section_direction.json and results/section_direction.npz.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/section_direction.py"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev as cheb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
import vpp_multipliers as vm  # noqa: E402
from chain_structure import Chain, st  # noqa: E402
from src.section_pca import bernstein_matrix, class_function, surface_matrix  # noqa: E402  (cosa, on st's path)

CHORD_MM = 700.0                           # chord of the C-foil sections [mm]
STEPS_MM = (0.1, 0.025)                    # finite-difference steps along d [mm rms]


def metric(n_weights=8):
    """M (16, 16): dw^T M dw = mean over the two faces of int_0^1 dy(x)^2 dx [chord^2], exact (Gauss-Legendre 12 points
    integrate polynomials up to degree 23; C^2 B_i B_j has degree 17)."""
    t, q = np.polynomial.legendre.leggauss(12)
    x, q = (t + 1) / 2, q / 2
    shape = class_function(x)[:, None] * bernstein_matrix(x, n_weights)
    g = shape.T @ (q[:, None] * shape)
    zero = np.zeros_like(g)
    return np.block([[g, zero], [zero, g]]) / 2


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    cd.start_memory_guard()
    t0 = time.perf_counter()
    data = st.load(45.0)
    mc2 = pd.read_csv(vm.MC2_FILE)
    name = mc2["section_file"].iloc[0]
    efforts_file = np.load(st.EFFORTS / f"{name}.npz")
    w0, grid = efforts_file["weights"], efforts_file["attitudes"]
    multipliers = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])
    nodes = mc2[mc2["node"].isin(multipliers["node"])].sort_values(["twa", "tws"]).reset_index(drop=True)

    # the metric, checked against a fine trapezoid on the grid of outils_sections
    M = metric()
    probe = np.random.default_rng(0).normal(size=16) * 0.01
    up, lo = (s - s0 for s, s0 in zip(st.shape_of(w0 + probe)[:2], st.shape_of(w0)[:2]))
    from scipy.integrate import trapezoid  # noqa: PLC0415
    fine = (trapezoid(up[0] ** 2, st.X) + trapezoid(lo[0] ** 2, st.X)) / 2
    metric_gap = abs(probe @ M @ probe - fine) / fine
    print(f"metric: Gauss-Legendre against a 2001-point trapezoid, relative gap {metric_gap:.1e}", flush=True)

    # g_w = J^T (d gain / dP): the map of polar_sensitivity.py and dP/dw by CasADi at the parameters bdfoil_v1 refitted
    chain = Chain()
    cd.spy_on_npllt()
    _, sha = chain.run(w0, grid[0])
    keys = list(chain.tables(sha))
    polars = [chain.nfp._MEMO[k][0] for k in keys]                                            # noqa: SLF001
    fit = next(f for f in chain.nfp._FITS.values() if f.sha256 == sha)                         # noqa: SLF001
    _, dP_dw = cd.neuralfoil_jacobian(fit.parameters, polars)                                   # (3, n_re, n_alpha, 16)
    sens = pd.read_csv(st.OUT / "polar_sensitivity.csv")
    n_cells = int(np.prod(dP_dw.shape[:3]))
    assert np.allclose(sens["alpha"].to_numpy()[:n_cells].reshape(dP_dw.shape[:3])[0, 0], np.asarray(polars[0].alpha, float))
    d_gain_dP = (sens["weight"].to_numpy()[::n_cells] @ sens["dV_dP"].to_numpy().reshape(-1, n_cells)).reshape(dP_dw.shape[:3])
    g = np.einsum("cja,cjak->k", d_gain_dP, dP_dw)                                            # kt per unit weight
    chain_gradient = np.array(json.loads((st.OUT / "chain_derivatives_checks.json").read_text())["gradient"])
    scores_gap = float(np.abs(data.B_z @ g - chain_gradient).max() / np.abs(chain_gradient).max())
    print(f"check: B_z g_w against the gradient in the scores of part 4: {scores_gap:.1e} (relative)", flush=True)

    # alpha0 of outils_sections is linear in w: its gradient is exact
    a = st.alpha0_of(w0 + np.eye(16)) - st.alpha0_of(w0)[0]                                  # deg per unit weight
    linearity_gap = float(np.abs((st.alpha0_of(w0 + 2 * np.eye(16)) - st.alpha0_of(w0)[0]) - 2 * a).max())

    # steepest direction in the geometric metric, and its split between alpha0 and the rest
    Mi = np.linalg.inv(M)
    s, r_a = np.sqrt(g @ Mi @ g), np.sqrt(a @ Mi @ a)                                       # per chord rms
    cos = float(g @ Mi @ a / (s * r_a))
    d, d_a = Mi @ g / s, Mi @ a / r_a                                                       # unit rms displacement (1 chord)
    g_perp = g - (g @ Mi @ a) / (a @ Mi @ a) * a
    d_perp = Mi @ g_perp / np.sqrt(g_perp @ Mi @ g_perp)
    per_mm = 1.0 / CHORD_MM
    out = {"metric_gap": metric_gap, "scores_gap": scores_gap, "alpha0_linearity_gap": linearity_gap,
           "gradient_w": g.tolist(), "alpha0_gradient_w": a.tolist(),
           "steepest_kt_per_mm": s * per_mm, "alpha0_max_deg_per_mm": r_a * per_mm, "cosine_gain_alpha0": cos,
           "gain_along_alpha0_kt_per_mm": s * cos * per_mm, "gain_at_fixed_alpha0_kt_per_mm": s * np.sqrt(1 - cos ** 2) * per_mm,
           "alpha0_along_steepest_deg_per_mm": float(a @ d) * per_mm}
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1), flush=True)

    # the shapes (mm per mm rms) and the polar changes (per mm) of the three directions
    A, _ = surface_matrix(st.X, 8, st.TE_THICKNESS)
    directions = {"steepest": d, "alpha0": d_a, "fixed_alpha0": d_perp}
    np.savez(st.OUT / "section_direction.npz", x=st.X, mc2=st.shape_of(w0)[0][0], mc2_lower=st.shape_of(w0)[1][0],
             alpha=np.asarray(polars[0].alpha, float), re_nodes=np.array([p.spec.re for p in polars]), M=M,
             **{f"shape_{k}": (A @ v) for k, v in directions.items()},                  # (upper, lower) mm per mm rms
             **{f"polar_{k}": np.einsum("cjak,k->cja", dP_dw, v * per_mm) for k, v in directions.items()})
    (st.OUT / "section_direction.json").write_text(json.dumps(out, indent=1))

    # check: finite differences of the whole chain along d
    os.chdir(st.ROOT / "cosa")
    vpp = vm.IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(HERE.parents[1])
    f, fx, _ = vm.residual_functions(vpp, None)
    unit = lambda x: 2 * (np.atleast_2d(x) - vm.BOX[:, 0]) / (vm.BOX[:, 1] - vm.BOX[:, 0]) - 1
    vander = cheb.chebvander3d(*unit(grid).T, [vm.DEGREE] * 3)

    def gain(w):
        """Weighted gain of the single-equilibrium nodes for the section w: code at the 125 attitudes, surface, VPP."""
        y = np.array([chain.codes.evaluate(w, x, 1)[0][:6] for x in grid])
        coefficients = np.linalg.solve(vander, y)
        speeds = []
        for _, node in nodes.iterrows():
            p = np.r_[node["twa"], node["tws"], np.zeros(6), coefficients.ravel()]           # basis-major: vm.residual_functions
            x, ok = vm.solve(f, fx, p, node[vm.SOLVE_VARS].to_numpy(float), vpp.lower, vpp.upper)
            speeds.append(x[0] if ok else np.nan)
        return float(nodes["weight"].to_numpy() @ np.array(speeds))

    out["fd_kt_per_mm"] = {}
    for h in STEPS_MM:
        step = h * per_mm * d
        out["fd_kt_per_mm"][f"{h:g}"] = (gain(w0 + step) - gain(w0 - step)) / (2 * h)
        print(f"step {h:g} mm: exact {s * per_mm:+.6f}, finite differences {out['fd_kt_per_mm'][f'{h:g}']:+.6f} kt per mm "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
        (st.OUT / "section_direction.json").write_text(json.dumps(out, indent=1))
    print("done", flush=True)
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
