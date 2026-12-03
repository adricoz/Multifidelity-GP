"""Check of the proposed optima (found at TWA 45 / TWS 14) at another wind angle, every wind speed: MC2, the best of the
path (part 16), the best predicted by the degree-2 formula (part 17), the 10 best of the hypercube, the COSA upwind best,
and 20 hypercube sections spread over the ranking (does the ordering hold?). Same chain as part 17 (efforts from the
cache, response surface, VPP from its fixed start).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/verify_other_twa.py [TWA]   (default 40)"""
import ctypes
import sys
from pathlib import Path

import nbformat

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal, shared machine
    here = Path(__file__).resolve().parent
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    env = {"__name__": "__main__", "display": lambda obj: print(getattr(obj, "to_string", lambda: obj)(), flush=True),
           "NEW_TWA": float(sys.argv[1]) if len(sys.argv) > 1 else 40.0}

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
    run(cell("# --- parameters ---\nLINE_TWS", "# --- many other sections"))
    run(cell("# --- parameters ---\nSPEED_TWS_MAX", "# --- 1. the distribution"))
    run('''
from scipy.stats import spearmanr
BASE_TWS = 14.0
ALL_TWS = np.round(np.arange(6.0, 18.01, 0.5), 3)
lhs = pd.read_csv(OUT / f"lhs_twa45_{CODE}_n{N_NODES}.csv")
base = lhs[(lhs["tws"] == BASE_TWS) & (lhs["converged"] == True)].drop_duplicates("section_file").sort_values("speed", ascending=False)
path = pd.read_csv(OUT / f"path_twa45_tws{BASE_TWS:g}_{CODE}_n{N_NODES}.csv")
path = path[(path["tws"] == BASE_TWS) & (path["converged"] == True)]
cosa = pd.read_csv(OUT / f"cosa_bests_twa45_{CODE}_n{N_NODES}.csv")
candidates = {"MC2": section_name(current),
              "path best (part 16)": path.loc[path["speed"].idxmax(), "section_file"],
              "degree-2 best (part 17)": pd.read_csv(OUT / f"lhs_best_twa45_tws{BASE_TWS:g}_{CODE}.csv")["section_file"].iloc[0],
              "COSA upwind best": cosa.loc[cosa["run"].str.contains("free_upwind"), "section_file"].iloc[0]}
candidates.update({f"hypercube #{k + 1}": name for k, name in enumerate(base["section_file"].iloc[:10])})
spread = base["section_file"].iloc[np.linspace(10, len(base) - 1, 20).astype(int)]
candidates.update({f"hypercube rank {base.index.get_loc(i) + 1}": name for i, name in spread.items()})

SWEEP_TWA = NEW_TWA
file = OUT / f"verify_twa{SWEEP_TWA:.0f}_{CODE}_n{N_NODES}.csv"
done = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["section_file"])
rows = [done]
for label, name in candidates.items():
    if name in set(done["section_file"]):
        continue
    if label == "MC2":
        z, w = z_current, current
    else:
        saved = np.load(EFFORTS / f"{name}.npz")
        z, w = saved["scores"], saved["weights"]
    rows.append(sweep_section(z, w, ALL_TWS))
    pd.concat(rows, ignore_index=True).to_csv(file, index=False)      # written after every section
    print(label, "done", flush=True)
runs = pd.concat(rows, ignore_index=True).astype({"tws": float})
runs = runs[runs["converged"] == True].drop_duplicates(["section_file", "tws"])
speed = runs.pivot(index="tws", columns="section_file", values="speed")
labels = {name: label for label, name in candidates.items()}
vs_mc2 = speed.sub(speed[section_name(current)], axis=0).rename(columns=labels)
print(f"\\nboat speed minus MC2 [kt] at TWA {SWEEP_TWA:g} (above 15 kt of wind: two VPP equilibria possible, single start)")
display(vs_mc2[[c for c in candidates if c != "MC2" and not c.startswith("hypercube rank")]].round(3))
order45 = base.set_index("section_file")["speed"]
names = [n for n in candidates.values() if n in order45.index and n in speed.columns]
print(f"\\nSpearman between the speed at TWA 45 / TWS {BASE_TWS:g} and the speed at TWA {SWEEP_TWA:g}, on the {len(names)} hypercube sections:")
print({tws: round(spearmanr(order45[names], speed.loc[tws, names]).statistic, 3) for tws in speed.index})
''')
    print("done", flush=True)
