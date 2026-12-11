"""Starts of the VPP for the rule "fastest" of night_worker.py, taken from equilibria already computed.
A node of the profile needs several starts when the sections of a run folder (the night search: thousands of sections)
show it: at least one section with de-powered sails (Flat < 1) or several separate groups of heel at this node. For
each such node, N_STARTS real equilibria are kept, spread over the heels seen (quantiles): they cover every equilibrium
branch observed. The other nodes keep the single start (the equilibrium of MC2).
Writes results/lhs_run/profile_<profile>_starts.csv: node, heel, u0..u6 (the 7 unknowns of the VPP).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/branch_starts.py [RUN_FOLDER] [PROFILE]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_STARTS = 4                      # starts kept per node, spread over the heels seen
HEEL_GAP = 1.0                    # two groups of heel are separate when no section lies in a gap this wide [deg]
N_UNKNOWNS = 7

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "night_search_2026-12-02"
    profile = sys.argv[2] if len(sys.argv) > 2 else "profile_v2"
    rows = pd.concat([pd.read_csv(f) for f in run_dir.glob("nodes_w*.csv")])
    rows = rows[rows["converged"] == True]                                                    # noqa: E712
    unknowns = list(rows.columns[rows.columns.get_loc("yaw") + 1:][:N_UNKNOWNS])              # the 7 unknowns, in the order of the solver
    kept = []
    for node, d in rows.groupby("node"):
        d = d.sort_values("cant")
        if (d["Flat [-]"] < 0.999).any() or (np.diff(d["cant"]) > HEEL_GAP).any():
            pick = d.iloc[np.unique(np.round(np.linspace(0, len(d) - 1, N_STARTS)).astype(int))]
            kept.append(pd.DataFrame(pick[unknowns].to_numpy(), columns=[f"u{j}" for j in range(N_UNKNOWNS)]).assign(node=node, heel=pick["cant"].to_numpy()))
    table = pd.concat(kept)[["node", "heel", *[f"u{j}" for j in range(N_UNKNOWNS)]]]
    table.to_csv(here / f"profile_{profile}_starts.csv", index=False)
    print(f"{table['node'].nunique()} nodes with several starts of {rows['node'].nunique()}: {sorted(table['node'].unique())}")
    print(table.groupby("node")["heel"].apply(lambda h: list(np.round(h, 2))).to_string())
