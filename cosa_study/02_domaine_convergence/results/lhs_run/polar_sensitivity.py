"""Part 5 of chaine_invariance_derivees.ipynb: the exact sensitivity of the speed to each cell of MC2's polar tables,
dV/dP, at its equilibria on the single-equilibrium nodes of profile_v2, and the exact derivative of the speed when the
whole polar slides in alpha (alpha0 moves by s, the shape does not: cd(cl) and cm(cl) unchanged).
The links are those of chain_derivatives.py: NP-LLT by the implicit function theorem at the 125 attitudes of the
surface, the surface (linear), the VPP by its multipliers (vpp_multipliers.py). Nothing of bdfoil_v1 or MDS is modified.
Two checks:
  1. the map contracted with dP/dz_k (NeuralFoil by CasADi) gives back the gradient of chain_gradient_nodes.csv;
  2. the slide: centred finite differences of the whole chain, the cells replaced IN MEMORY by NeuralFoil at alpha_i - s
     (no .xf file, so no rounding noise), the code at the 125 attitudes, the surface and the VPP at every node.
Writes results/polar_neuralfoil.npz (dP/dz, dP/dalpha), results/polar_sensitivity.csv (one row per node and cell),
results/polar_sensitivity_efforts.npz (dF/dP at the 125 attitudes) and results/polar_slide.json.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/polar_sensitivity.py [--neuralfoil-only]"""
import ctypes
import dataclasses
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

COLUMNS = ("cl", "cd", "cm")
STEPS = (1e-2, 2.5e-3)                     # slides of the polar for the finite differences [deg]

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    cd.start_memory_guard()
    chain = Chain()
    cd.spy_on_npllt()
    data = st.load(45.0)
    mc2 = pd.read_csv(vm.MC2_FILE)
    name = mc2["section_file"].iloc[0]
    efforts_file = np.load(st.EFFORTS / f"{name}.npz")
    w0, grid = efforts_file["weights"], efforts_file["attitudes"]
    multipliers = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])
    nodes = mc2[mc2["node"].isin(multipliers["node"])].sort_values(["twa", "tws"]).reset_index(drop=True)
    t0 = time.perf_counter()

    # NeuralFoil: dP/dz and dP/dalpha by CasADi, at the parameters bdfoil_v1 refitted
    _, sha = chain.run(w0, grid[0])
    keys = list(chain.tables(sha))
    polars = [chain.nfp._MEMO[k][0] for k in keys]                                            # noqa: SLF001
    fit = next(f for f in chain.nfp._FITS.values() if f.sha256 == sha)                         # noqa: SLF001
    _, dP_dw, dP_dalpha = cd.neuralfoil_jacobian(fit.parameters, polars, wrt_alpha=True)
    dP_dz = np.einsum("cjak,zk->zcja", dP_dw, data.B_z)                                       # (10, 3, n_re, n_alpha)
    shape = dP_dalpha.shape
    n_cells = int(np.prod(shape))
    np.savez(st.OUT / "polar_neuralfoil.npz", dP_dz=dP_dz, dP_dalpha=dP_dalpha, alpha=np.asarray(polars[0].alpha, float),
             re_nodes=np.array([p.spec.re for p in polars]), columns=np.array(COLUMNS))
    if "--neuralfoil-only" in sys.argv:                                                     # these derivatives alone (~1 min)
        os._exit(0)

    # NP-LLT at the 125 attitudes: the efforts are linear in dP, so dF/dP is read one unit cell at a time
    dY = np.zeros((len(grid), 6, n_cells))
    for a, attitude in enumerate(grid):
        chain.run(w0, attitude)
        for m in range(n_cells):
            unit = np.zeros(n_cells)
            unit[m] = 1.0
            dY[a, :, m] = cd.efforts(dict(zip(COLUMNS, unit.reshape(shape))))[1][:6]
        if a in (0, len(grid) - 1):
            print(f"attitude {a + 1}/{len(grid)} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    alpha_grid = np.asarray(polars[0].alpha, float)
    re_nodes = np.array([p.spec.re for p in polars])
    np.savez(st.OUT / "polar_sensitivity_efforts.npz", dF_dP=dY, attitudes=grid, alpha=alpha_grid, re_nodes=re_nodes,
             columns=np.array(COLUMNS), outputs=np.array(cd.OUTPUTS))

    # the surface (linear) and the VPP (multipliers) at each node's equilibrium
    unit = lambda x: 2 * (np.atleast_2d(x) - vm.BOX[:, 0]) / (vm.BOX[:, 1] - vm.BOX[:, 0]) - 1
    vander = cheb.chebvander3d(*unit(grid).T, [vm.DEGREE] * 3)
    dC = np.linalg.solve(vander, dY.reshape(len(grid), -1)).reshape(len(grid), 6, n_cells)
    dV_dP = np.zeros((len(nodes), n_cells))
    for i, node in nodes.iterrows():
        basis = cheb.chebvander3d(*unit(node[["cant", "rake", "yaw"]].to_numpy(float)).T, [vm.DEGREE] * 3)[0]
        dVdq = multipliers[multipliers["node"] == node["node"]].set_index("coefficient").loc[vm.FOIL_OUTPUTS[:6], "dV_dq_exact"].to_numpy()
        dV_dP[i] = dVdq @ np.einsum("m,mcp->cp", basis, dC)
    c_i, j_i, a_i = np.unravel_index(np.arange(n_cells), shape)
    cells = pd.DataFrame({"column": np.array(COLUMNS)[c_i], "re_node": re_nodes[j_i], "alpha": alpha_grid[a_i]})
    pd.concat([cells.assign(node=n["node"], twa=n["twa"], tws=n["tws"], weight=n["weight"], dV_dP=dV_dP[i])
               for i, n in nodes.iterrows()]).to_csv(st.OUT / "polar_sensitivity.csv", index=False)

    # check 1: the map along dP/dz_k gives back the gradient of chain_derivatives.py
    stored = pd.read_csv(st.OUT / "chain_gradient_nodes.csv").set_index("node").loc[nodes["node"], [f"dV_dz{k}" for k in range(10)]].to_numpy()
    reassembly_gap = float(np.abs(dV_dP @ dP_dz.reshape(10, -1).T - stored).max() / np.abs(stored).max())
    print(f"check 1, the map along dP/dz against the chain gradient: {reassembly_gap:.1e} (relative)", flush=True)

    # the slide: P(alpha) -> P(alpha - s), so alpha0 -> alpha0 + s and dP/ds = -dP/dalpha
    dV_ds = -dV_dP @ dP_dalpha.ravel()
    weight = nodes["weight"].to_numpy()

    # check 2: finite differences of the whole chain along the slide
    os.chdir(st.ROOT / "cosa")
    vpp = vm.IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(HERE.parents[1])
    f, fx, _ = vm.residual_functions(vpp, None)
    originals = {k: chain.nfp._MEMO[k] for k in keys}                                          # noqa: SLF001

    def speeds(s):
        """Speeds at the nodes with every cell P(alpha_i) replaced by NeuralFoil at alpha_i - s (s = 0: the tables)."""
        moved = cd.neuralfoil_jacobian(fit.parameters, polars, shift=-s)[0] if s else None
        try:
            if moved is not None:
                for j, key in enumerate(keys):
                    polar = originals[key][0]
                    chain.nfp._MEMO[key] = (dataclasses.replace(polar, **{c: moved[n, j] for n, c in enumerate(COLUMNS)}),   # noqa: SLF001
                                            *originals[key][1:])
            y = np.array([[chain.run(w0, x)[0][k] for k in cd.OUTPUTS] for x in grid])
        finally:
            chain.nfp._MEMO.update(originals)                                                 # noqa: SLF001
        coefficients = np.linalg.solve(vander, y)
        out = []
        for _, node in nodes.iterrows():
            p = np.r_[node["twa"], node["tws"], np.zeros(6), coefficients.ravel()]          # basis-major: vm.residual_functions
            x, ok = vm.solve(f, fx, p, node[vm.SOLVE_VARS].to_numpy(float), vpp.lower, vpp.upper)
            out.append(x[0] if ok else np.nan)
        return np.array(out)

    base = speeds(0.0)
    speed_gap = float(np.nanmax(np.abs(base - multipliers.drop_duplicates("node").set_index("node").loc[nodes["node"], "speed"].to_numpy())))
    print(f"speeds with the tables against vpp_multipliers.csv: {speed_gap:.1e} kt ({time.perf_counter() - t0:.0f} s)", flush=True)
    fd = {}
    for h in STEPS:
        plus, minus = speeds(h), speeds(-h)
        fd[h] = (plus - minus) / (2 * h)
        print(f"slide, step {h:g} deg: exact {weight @ dV_ds:+.6f}, finite differences {np.nansum(weight * fd[h]):+.6f} kt per deg "
              f"(nodes failed {int(np.isnan(fd[h]).sum())}) ({time.perf_counter() - t0:.0f} s)", flush=True)
    (st.OUT / "polar_slide.json").write_text(json.dumps({
        "reassembly_gap": reassembly_gap, "speed_gap": speed_gap, "nodes": nodes["node"].tolist(), "weight": weight.tolist(),
        "dV_dalpha0_exact": dV_ds.tolist(), "gain_dalpha0_exact": float(weight @ dV_ds),
        "fd": {f"{h:g}": v.tolist() for h, v in fd.items()}, "gain_fd": {f"{h:g}": float(np.nansum(weight * v)) for h, v in fd.items()},
        "seconds": time.perf_counter() - t0}, indent=1))
    print("done", flush=True)
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
