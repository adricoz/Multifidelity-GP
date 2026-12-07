"""The exact gradient of the gain at every accepted section of an exact ascent (exact_ascent.py did not store it), and its
projection on the cone of feasible directions (kkt_certificate.feasible), for ascent_figure.py.
One part of the sections per process: python results/lhs_run/ascent_gradients.py RUN PART N_PARTS -> RUN/gradients_PART.npz
(from the folder 02_domaine_convergence)."""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
from exact_ascent import Evaluator  # noqa: E402
from kkt_certificate import feasible, problem  # noqa: E402


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    cd.start_memory_guard()
    run, part, parts = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3])
    ev = pd.read_csv(run / "evaluations.csv")
    ev = ev[ev["kind"].isin(["start", "candidate"]) & (ev["accepted"] == True)]   # noqa: E712
    ids = ev["id"].to_numpy()[part::parts]
    P = problem()
    speeds = pd.read_csv(run / "nodes.csv").set_index(["id", "node"])["speed"]
    evaluate = Evaluator(P.nodes, P.grid)
    out = dict(ids=ids, g=[], r=[], speed_gap=[], active=[])
    for i in ids:
        w = ev.loc[ev["id"] == i, [f"w{j}" for j in range(16)]].to_numpy(float)[0]
        res = evaluate(w, evaluate.first)
        g = P.weight @ res["dV"] @ P.W                                      # kt per mm
        lin, _, on_stiff, _, _, lam, r = feasible(P, w, g)
        names = [f"{n} #{k}" for n, k in zip(P.domain.row_names[lin], lin)] + (["Ixx/v"] if on_stiff else [])
        gap = float(np.abs(res["V"] - speeds.loc[i].loc[P.nodes["node"]].to_numpy()).max())
        out["g"].append(g), out["r"].append(r), out["speed_gap"].append(gap)
        out["active"].append("; ".join(f"{n} ({v:.3g})" for n, v in zip(names, lam)))
        print(f"id {i}: |g| {np.linalg.norm(g):.4e}, |r| {np.linalg.norm(r):.4e} kt/mm, speeds vs run {gap:.1e} kt, active: {out['active'][-1]}",
              flush=True)
    np.savez(run / f"gradients_{part}.npz", **{k: np.array(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
