"""Best sections of the recent COSA runs, put through the chain of the study (same as part 17: NPLLT x NeuralFoil, rigid,
TWA 45, fixed start, TWS up to 15 kt), and compared with MC2, the hypercube (part 17) and the path (part 16).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/compare_cosa_bests.py"""
import ctypes
import json
from pathlib import Path

import nbformat

RUNS = ["2026-11-26_1349_free_upwind_bdfoilfsi", "2026-11-26_2036_free_downwind_bdfoilfsi",
        "2026-11-25_1957_ixxv095_rigidcodes_fsi_k10"]
COMPARE_TWS = 14.0

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal, shared machine
    here = Path(__file__).resolve().parent
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    env = {"__name__": "__main__", "display": lambda obj: print(getattr(obj, "to_string", lambda: obj)(), flush=True)}

    def cell(start, until=None):
        found = [s for s in cells if s.startswith(start)]
        assert len(found) == 1, start
        return found[0] if until is None else found[0].split(until)[0]

    def run(text):
        exec(compile(text, "<cell>", "exec"), env)   # noqa: S102

    run(cell("import os")); run(cell("family, pca")); run(cell("X = 0.5")); run(cell("def to_box")); run(cell("LEVELS =")); run(cell("DEGREES"))
    run("vpp = IntensSYVPP('CFoilFSI', with_hvol=False)")
    run(cell("def solve_from", "vpp.system.global_variables"))
    run("SWEEP_TWA = 45.0\nsweep = pd.read_csv(OUT / f'sweep_twa{SWEEP_TWA:.0f}_{CODE}_n{N_NODES}.csv')")
    run(cell("# --- parameters ---\nLINE_TWS", "# --- many other sections"))    # part 12: defines converged
    run(cell("# --- parameters ---\nSPEED_TWS_MAX", "# --- 1. the distribution"))   # MC2 and sweep_section
    env["RUNS"], env["COMPARE_TWS"], env["json"] = RUNS, COMPARE_TWS, json
    run('''
pool = _process_pool(N_WORKERS, _init_worker, (str(OUT / "work"), LEVELS))
rows = []
for run_name in RUNS:
    best = json.loads((ROOT / "cosa" / "runs" / run_name / "results" / "best_section.json").read_text())
    w = np.array(best["kulfan_upper"] + best["kulfan_lower"], float)
    z = pca.encode(w[None], len(z_current))[0]
    shape = section_properties(w).iloc[0]
    rows.append(sweep_section(z, w, SPEED_TWS).assign(
        run=run_name, in_domain=bool(family.contains(w[None])[0]), thickness_pct=shape["thickness_pct"],
        ixx_v_fibre_vs_mc2=shape["ixx_v_fibre"] / reference["ixx_v_fibre"], **{f"z{j}": v for j, v in enumerate(z)}))
    print(run_name, "done", flush=True)
pool.shutdown()
bests = pd.concat(rows, ignore_index=True)
bests.to_csv(OUT / f"cosa_bests_twa{SWEEP_TWA:.0f}_{CODE}_n{N_NODES}.csv", index=False)

# --- comparison: speed vs MC2 at every wind speed, rank in the hypercube and the path at COMPARE_TWS ---
bests["vs MC2 [kt]"] = bests["speed"] - bests["tws"].map(mc2_by_tws["speed"])
display(bests.pivot(index="tws", columns="run", values="vs MC2 [kt]").round(3))
lhs = pd.read_csv(OUT / f"lhs_twa{SWEEP_TWA:.0f}_{CODE}_n{N_NODES}.csv")
lhs_t = lhs[(lhs["tws"] == COMPARE_TWS) & (lhs["converged"] == True)]["speed"]
path = pd.read_csv(OUT / f"path_twa{SWEEP_TWA:.0f}_tws{COMPARE_TWS:g}_{CODE}_n{N_NODES}.csv")
path_best = path[(path["tws"] == COMPARE_TWS) & (path["converged"] == True)]["speed"].max()
mc2_t = mc2_by_tws.loc[COMPARE_TWS, "speed"]
print(f"TWS {COMPARE_TWS:g}: MC2 {mc2_t:.3f} kt | hypercube best {lhs_t.max():.3f} (median {lhs_t.median():.3f}, "
      f"{len(lhs_t)} sections) | path best {path_best:.3f}")
for name, d in bests[bests["tws"] == COMPARE_TWS].groupby("run"):
    s = d["speed"].iloc[0]
    print(f"  {name}: {s:.3f} kt ({s - mc2_t:+.3f} vs MC2), better than {(lhs_t < s).mean() * 100:.1f} % of the hypercube, "
          f"in domain {d['in_domain'].iloc[0]}, t/c {d['thickness_pct'].iloc[0]:.2f} %, "
          f"Ixx/v fibre {d['ixx_v_fibre_vs_mc2'].iloc[0]:.3f} x MC2, z = {d[[f'z{j}' for j in range(len(z_current))]].iloc[0].round(2).tolist()}")
''')
    print("done", flush=True)
