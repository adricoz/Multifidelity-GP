"""Start sections for the multi-start ascents of robustesse_optimum.ipynb. Two ways of proposing them:

farthest (first study, 09/12): feasible sections of the LHS cloud spread as far as possible from one another and from
  the sections already used (MC2, the optimum of 04/12, the two starts of 08/12). Greedy farthest point in mm rms.
sobol (gradient-based multi-start of Chernukhin & Zingg, AIAA J. 51(6), 2013): the points of a Sobol sequence in the
  Kulfan box, in order; those outside the constraints are skipped, so the starts are uniform over the feasible domain
  and the sequence can be continued later (FIRST = index of the first point to try).

In both, a start is kept only if it respects the linear rules, Ixx / v, the NeuralFoil confidence guard, the cavitation
rule, and if its VPP converges at every node from MC2's equilibria with no equilibrium out of the response-surface box
(exact_ascent.py needs them). Writes RUN_ROOT/starts.csv (column start_arg: what to give to exact_ascent.py --start),
RUN_ROOT/starts.log and, for sobol, RUN_ROOT/starts/<name>.json.
Usage, from the folder 02_domaine_convergence:
  python results/lhs_run/robust_starts.py RUN_ROOT [N] [farthest|sobol] [CONFIDENCE] [FIRST]"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_ascent as ea  # noqa: E402

st, vm = ea.st, ea.vm
USED = ["k2278a9a1a31c", "k6e9625ec0c2c"]                     # the starts of 08/12 (highest and lowest alpha0)
OPTIMUM = st.OUT / "exact_ascent_2026-12-04" / "best.json"
MAX_TRIED = 150                               # candidates sent to the costly checks (cavitation, VPP)
ALPHAS = np.arange(-4.0, 3.01, 0.5)           # incidences of the confidence guard: those of exact_ascent.py

root = Path(sys.argv[1]).resolve()
n_starts = int(sys.argv[2]) if len(sys.argv) > 2 else 8
mode = sys.argv[3] if len(sys.argv) > 3 else "farthest"
guard = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
first = int(sys.argv[5]) if len(sys.argv) > 5 else 0
root.mkdir(parents=True, exist_ok=True)


def log(text):
    print(text, flush=True)
    with open(root / "starts.log", "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


data = st.load(45.0)
W, dom, names = data.weights, data.family.domain, list(data.names)
s0 = ea.stiffness(W[0])[0]
M = ea.metric()
distance = lambda a, b: ea.CHORD_MM * np.sqrt(np.einsum("...i,ij,...j", a - b, M, a - b))      # mm rms
optimum = np.array(json.loads(OPTIMUM.read_text())["weights"])
confidence = lambda w: float(np.min(st.neuralfoil_polar(w, alphas=ALPHAS)["analysis_confidence"]))
cheap = lambda w: (dom.g @ w - dom.h).min() >= -1e-9 and ea.stiffness(w)[0] / s0 >= ea.STIFFNESS_MIN and confidence(w) >= guard


def pressure(w):
    polar = st.xfoil_polar(w, alpha=(-8.0, 14.0, 0.5))
    if polar is None or len(polar) < 20 or polar["cl"].max() < max(ea.CAV_LIFTS) or polar["cl"].min() > min(ea.CAV_LIFTS):
        return np.full(len(ea.CAV_LIFTS), np.nan)
    return st.at_lift(polar["alpha"].to_numpy(), polar["cl"].to_numpy(), polar["cpmin"].to_numpy(), ea.CAV_LIFTS)


limit = np.minimum(pressure(W[0]), -ea.CAV_K * np.array(ea.CAV_LIFTS))
mc2 = pd.read_csv(vm.MC2_FILE)
single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
evaluate = ea.Evaluator(nodes, np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")["attitudes"])
V0 = evaluate(W[0], evaluate.first, gradient=False)["V"]
rows = []


def costly(name, w, start_arg, head):
    """Cavitation, then the VPP at every node: keeps the start (a row of starts.csv) or says why not."""
    cav = float(np.min(pressure(w) - limit))
    if not np.isfinite(cav) or cav < -ea.CAV_SLACK:
        log(f"{head}: cavitation margin {cav:+.3f} -> refused")
        return False
    res = evaluate(w, evaluate.first, gradient=False)
    if not res["ok"] or res["out_of_box"]:
        log(f"{head}: {int(np.isnan(res['V']).sum())} nodes not converged, {res['out_of_box']} equilibria out of the surface box -> refused")
        return False
    gain = float(nodes["weight"].to_numpy() @ (res["V"] - V0))
    log(f"{head}: gain {gain:+.4f} kt -> KEPT")
    rows.append({"section": name, "start_arg": start_arg, "alpha0": float(st.alpha0_of(w)[0]), "ixxv_ratio": ea.stiffness(w)[0] / s0, "gain": gain,
                 "cav_margin": cav, "confidence": confidence(w), "from_mc2_mm": float(distance(w, W[0])), "from_optimum_mm": float(distance(w, optimum))})
    pd.DataFrame(rows).to_csv(root / "starts.csv", index=False)
    return True


tried = 0
if mode == "sobol":
    (root / "starts").mkdir(exist_ok=True)
    points = qmc.Sobol(d=16, scramble=False).random(first + 8192)
    log(f"Sobol points in the Kulfan box from index {first}; confidence guard {guard:g}; {n_starts} starts wanted")
    for k in range(first, len(points)):
        if len(rows) == n_starts or tried == MAX_TRIED:
            break
        w = dom.box_lower + points[k] * (dom.box_upper - dom.box_lower)
        if not cheap(w):                                                   # outside the rules, Ixx / v or the guard: skipped, no costly check
            continue
        tried += 1
        file = root / "starts" / f"sobol{k:05d}.json"
        file.write_text(json.dumps({"weights": w.tolist(), "sobol_index": k}))
        if not costly(file.stem, w, str(file.relative_to(Path.cwd())), f"Sobol point {k}: alpha0 {st.alpha0_of(w)[0]:+.2f} deg, Ixx/v {ea.stiffness(w)[0] / s0:.3f}, "
                      f"confidence {confidence(w):.2f}"):
            file.unlink()
    log(f"last Sobol index tried: {k - 1}")
else:
    a0 = data.alpha0
    feasible = np.array([i for i in range(len(W)) if cheap(W[i])])
    log(f"{len(W)} sections in the cloud, {len(feasible)} inside the rules with Ixx/v >= {ea.STIFFNESS_MIN:g} and confidence >= {guard:g}; {n_starts} starts wanted")
    chosen = [W[0], optimum] + [W[names.index(n)] for n in USED]
    nearest = np.min([distance(W[feasible], c) for c in chosen], axis=0)      # of every feasible section to the chosen ones
    while len(rows) < n_starts and tried < MAX_TRIED:
        tried += 1
        k = int(np.argmax(nearest))
        i, gap = feasible[k], float(nearest[k])
        nearest[k] = -np.inf                                               # never proposed twice
        if costly(names[i], W[i], names[i], f"{names[i]} alpha0 {a0[i]:+.2f} deg, {gap:.1f} mm rms from the nearest chosen section"):
            nearest = np.minimum(nearest, distance(W[feasible], W[i]))
assert len(rows) == n_starts, f"only {len(rows)} starts found in {tried} candidates"
log("done")
sys.stdout.flush()
os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
