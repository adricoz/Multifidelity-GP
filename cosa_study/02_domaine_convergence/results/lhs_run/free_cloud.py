"""A cloud of random sections of the FREE parametrisation of free_ascent.py (no crossing, Ixx/v = MC2's, no other rule),
with their profile gain on the objective of exact_ascent.py (36 single-equilibrium nodes, against MC2), to fit the gain
against alpha0 on sections drawn without the Kulfan box.

Drawing: the points of a Sobol sequence in the Kulfan box of the section domain, used only as a sampling range; each point
gives camber weights c and thickness weights tau (weights = P (c, tau)); kept if its thickness shape is >= 0 on the chord
(no crossing), then its thickness amplitude is set so that Ixx/v equals MC2's (Parametrisation.amplitude). Every kept
section therefore satisfies exactly the two conditions of the free parametrisation, and only them.
Workers share the candidates (candidate i goes to worker i mod PARTS); each stops after TARGET sections whose VPP
converges at every node. Writes RUN_ROOT/part<k>.csv (one row per candidate tried, failures included).
STRATIFIED: drawing in the Kulfan box puts alpha0 around MC2's (-4 deg; only 1 % of the candidates above -2 deg, where the
optimum is), so the gain cannot be fitted near its top. With a number n, the candidates are taken in the order of the
sequence, at most n per 1-degree bin of alpha0 from -7 to -1 deg: alpha0 is then spread evenly (stratified sampling).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/free_cloud.py RUN_ROOT PART PARTS [TARGET] [STRATIFIED]"""
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import free_ascent as fa  # noqa: E402

ea, st = fa.ea, fa.st
root, part, parts = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3])
target = int(sys.argv[4]) if len(sys.argv) > 4 else 34
per_bin = int(sys.argv[5]) if len(sys.argv) > 5 else 0
BINS = np.arange(-7.0, -0.5, 1.0)                                      # stratification bins of alpha0 [deg]
filled = np.zeros(len(BINS) - 1, int)
root.mkdir(parents=True, exist_ok=True)
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine

data, nodes, grid = fa.problem()
par, dom, w0, weight = fa.Parametrisation(data), data.family.domain, data.weights[0], nodes["weight"].to_numpy()
evaluate = ea.Evaluator(nodes, grid)
V0 = evaluate(w0, evaluate.first, gradient=False)["V"]
x = np.linspace(0, 1, 2001)
shape_value = fa.bernstein(x, 7)                                       # thickness shape S(x) = sum tau_i b_i(x)
confidence = lambda w: float(np.min(st.neuralfoil_polar(w, alphas=np.arange(-4.0, 3.01, 0.5))["analysis_confidence"]))
points = qmc.Sobol(d=16, scramble=False).random(4096)
rows, kept, candidate = [], 0, -1
for index, u in enumerate(points):
    if kept >= target:
        break
    c, tau = np.split(np.linalg.solve(fa.P, dom.box_lower + u * (dom.box_upper - dom.box_lower)), 2)
    if (shape_value @ tau).min() < 0:                                  # the faces would cross: not a section of the family
        continue
    try:
        k = par.amplitude(c, tau)
    except ArithmeticError:                                            # no thickness amplitude gives MC2's Ixx/v
        continue
    if per_bin:
        b = np.searchsorted(BINS, st.alpha0_of(fa.P @ np.r_[c, tau])[0]) - 1    # alpha0 does not depend on the thickness amplitude
        if b < 0 or b >= len(filled) or filled[b] >= per_bin:
            continue
        filled[b] += 1
    candidate += 1
    if candidate % parts != part:
        continue
    w = fa.P @ np.r_[c, k * tau]
    row = {"sobol_index": index, "amplitude": k, "alpha0": float(st.alpha0_of(w)[0]), "ixxv_ratio": ea.stiffness(w)[0] / par.s0,
           "thickness_max_mm": ea.CHORD_MM * st.shape_of(w)[3][0].max(), "nf_confidence_min": confidence(w), **{f"w{j}": v for j, v in enumerate(w)}}
    t0 = time.time()
    try:
        res = evaluate(w, evaluate.first, gradient=False)
        row.update(vpp_ok=res["ok"], nodes_failed=int(np.isnan(res["V"]).sum()), out_of_box=res["out_of_box"],
                   gain=float(weight @ (res["V"] - V0)) if res["ok"] else np.nan, error="")
    except Exception as error:                                         # noqa: BLE001  the chain refuses the section (e.g. stall): recorded, not hidden
        row.update(vpp_ok=False, nodes_failed=len(nodes), out_of_box=0, gain=np.nan, error=f"{type(error).__name__}: {str(error)[:200]}")
    row["seconds"] = time.time() - t0
    kept += bool(row["vpp_ok"] and row["out_of_box"] == 0)
    rows.append(row)
    pd.DataFrame(rows).to_csv(root / f"part{part}.csv", index=False)
    print(f"Sobol {index}: alpha0 {row['alpha0']:+.2f} deg, t max {row['thickness_max_mm']:.0f} mm, gain {row['gain']:+.4f} kt "
          f"({'ok' if row['vpp_ok'] else row['error'] or 'VPP failed'}), {kept}/{target} kept", flush=True)
sys.stdout.flush()
os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
