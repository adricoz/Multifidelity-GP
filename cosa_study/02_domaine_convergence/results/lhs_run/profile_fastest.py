"""The profile file of the random sections and MC2 with the equilibrium rule "fastest" of night_worker.py.
results/profile_<profile>_nf_llt.csv was computed with one VPP start per node. This script computes the same sections
(MC2 and the random sections of that file) by the chain with the rule "fastest" and writes
results/profile_<profile>_nf_llt_fastest.csv, in the same format: one row per (section, node). It is the starting
data of night_search.py --rule fastest: the reference speeds of MC2, the initial sections, the fits of the law.
The aero efforts of these sections are in the cache: only the VPP runs (about 10 s per section).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/profile_fastest.py [PROFILE]"""
import ctypes
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402
import profile_vpp as pv  # noqa: E402

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    profile_name = sys.argv[1] if len(sys.argv) > 1 else "profile_v2"
    data = st.load(45.0)
    single = pd.read_csv(st.OUT / f"profile_{profile_name}_{st.CODE}.csv")
    names = list(single["section_file"].unique())                           # MC2 and the random sections
    run_dir = st.OUT / f"profile_{profile_name}_fastest"
    workers = pv.start_workers(run_dir, profile_name, "fastest")
    try:
        errors = pv.evaluate(run_dir, [{"id": name, "z": list(map(float, data.scores[data.row_of[name]]))} for name in names], workers)
    finally:
        pv.stop_workers(run_dir, workers)
    rows = pd.concat([pd.read_csv(f) for f in run_dir.glob("nodes_w*.csv")]).drop_duplicates(["section_file", "node"], keep="last")
    rows = rows.merge(single.drop_duplicates("node")[["node", "weight", "mode"]], on="node").drop(columns="id")
    rows = rows[["section_file", "node", "twa", "tws", "weight", "mode", *[c for c in rows.columns if c not in ("section_file", "node", "twa", "tws", "weight", "mode")]]]
    rows.to_csv(st.OUT / f"profile_{profile_name}_{st.CODE}_fastest.csv", index=False)
    mc2_single = single[single["section_file"] == data.names[0]].set_index("node")["speed"]
    mc2_fastest = rows[(rows["section_file"] == data.names[0]) & (rows["converged"] == True)].set_index("node")["speed"]       # noqa: E712
    faster = (mc2_fastest - mc2_single).dropna()
    print(f"{rows['section_file'].nunique()} sections, {len(rows)} rows, {int((rows['converged'] == True).sum())} equilibria; errors: "
          f"{sum(e is not None for e in errors.values())}; MC2 faster than with one start at the nodes {faster[faster > 1e-4].round(3).to_dict()}", flush=True)
