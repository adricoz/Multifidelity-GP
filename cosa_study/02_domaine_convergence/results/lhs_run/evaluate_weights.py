"""Real gain of one section given by its 16 Kulfan weights, on the objective of exact_ascent.py (the chain NPLLT x
NeuralFoil -> response surface -> VPP at the single-equilibrium nodes, against MC2), with its cavitation margin.
Reads {"weights": [...]} in a JSON file and adds "gain", "cav_margin", "nodes_not_converged", "out_of_box" to it.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/evaluate_weights.py FILE.json"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_ascent as ea  # noqa: E402

st, vm = ea.st, ea.vm
file = Path(sys.argv[1])
record = json.loads(file.read_text())
w = np.array(record["weights"])
data = st.load(45.0)
w0 = data.weights[0]


def pressure(w):
    polar = st.xfoil_polar(w, alpha=(-8.0, 14.0, 0.5))
    if polar is None or len(polar) < 20 or polar["cl"].max() < max(ea.CAV_LIFTS) or polar["cl"].min() > min(ea.CAV_LIFTS):
        return np.full(len(ea.CAV_LIFTS), np.nan)
    return st.at_lift(polar["alpha"].to_numpy(), polar["cl"].to_numpy(), polar["cpmin"].to_numpy(), ea.CAV_LIFTS)


mc2 = pd.read_csv(vm.MC2_FILE)
single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
evaluate = ea.Evaluator(nodes, np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")["attitudes"])
V0 = evaluate(w0, evaluate.first, gradient=False)["V"]
res = evaluate(w, evaluate.first, gradient=False)
record.update(gain=float(nodes["weight"].to_numpy() @ (res["V"] - V0)) if res["ok"] else None, nodes_not_converged=int(np.isnan(res["V"]).sum()),
              out_of_box=int(res["out_of_box"]),
              cav_margin=float(np.min(pressure(w) - np.minimum(pressure(w0), -ea.CAV_K * np.array(ea.CAV_LIFTS)))))
file.write_text(json.dumps(record))
print({k: v for k, v in record.items() if k != "weights"}, flush=True)
os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
