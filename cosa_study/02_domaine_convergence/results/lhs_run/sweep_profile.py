"""VPP equilibria of MC2 and of a SUBSET of the hypercube sections at every node (TWA, TWS) of a COSA operating profile
(cosa/profiles/<name>.json). The aero efforts are read from the cache; only the VPP runs.
MC2 first, robustly at every node (fixed start + continuation up and down the wind speeds, the fastest converged one
kept); then each section from the equilibrium of MC2 at the same node (same branch for every section), from the fixed
start when that fails. Writes results/profile_<name>_nf_llt.csv: one row per (section, node), with the VPP unknowns.
Usage, from the folder 02_domaine_convergence:
    python results/lhs_run/sweep_profile.py NAME [N_SECTIONS]     MC2, then N_PROCESSES copies of itself, then the merge
    python results/lhs_run/sweep_profile.py NAME N_SECTIONS k n   (internal) k = 'mc2' or the rank of the process"""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import pandas as pd

N_PROCESSES = 6                   # shared machine: a few processes, below normal priority
N_SECTIONS = 120                  # sections of the hypercube computed (drawn at random, seed 0)

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    here = Path(__file__).resolve().parent
    out = here.parent
    name = sys.argv[1]
    n_sections = int(sys.argv[2]) if len(sys.argv) > 2 else N_SECTIONS
    final = out / f"profile_{name}_nf_llt.csv"
    mc2_part = here / f"profile_{name}_mc2.csv"
    parts = [here / f"profile_{name}_part{k}.csv" for k in range(N_PROCESSES)]
    if len(sys.argv) <= 3:                                     # the launcher
        def launch(k):
            return subprocess.Popen([sys.executable, __file__, name, str(n_sections), str(k), str(N_PROCESSES)],
                                    stdout=open(here / f"profile_{name}_{k}.log", "w"), stderr=subprocess.STDOUT)
        codes = [launch("mc2").wait()]
        codes += [job.wait() for job in [launch(k) for k in range(N_PROCESSES)]]
        every = pd.concat([pd.read_csv(p) for p in [mc2_part, *parts] if p.exists() and p.stat().st_size > 10], ignore_index=True)
        every.to_csv(final, index=False)
        print("exit codes", codes, "|", every["section_file"].nunique(), "sections,", len(every), "rows, converged",
              int((every["converged"] == True).sum()), "->", final.name, flush=True)
        sys.exit(max(codes))

    k, n = sys.argv[3], int(sys.argv[4])
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    profile = json.loads((out.parents[2] / "cosa" / "profiles" / f"{name}.json").read_text(encoding="utf-8"))
    env = {"__name__": "__main__", "display": lambda obj: None, "NODES": profile["nodes"], "K": k, "N": n, "N_SECTIONS": n_sections,
           "MC2_PART": str(mc2_part), "PART": str(mc2_part if k == "mc2" else parts[int(k)])}

    def cell(start, until=None):
        found = [s for s in cells if s.startswith(start)]
        assert len(found) == 1, start
        return found[0] if until is None else found[0].split(until)[0]

    def run(text):
        exec(compile(text, "<cell>", "exec"), env)   # noqa: S102

    run(cell("import os").replace("N_WORKERS = 8", "N_WORKERS = 1"))     # the aero code is not needed: efforts are cached
    run(cell("family, pca")); run(cell("X = 0.5")); run(cell("def to_box")); run(cell("LEVELS =")); run(cell("DEGREES"))
    run("vpp = IntensSYVPP('CFoilFSI', with_hvol=False)")
    run(cell("def solve_from", "vpp.system.global_variables"))
    run('''
nodes = pd.DataFrame(NODES).reset_index().rename(columns={"index": "node"})
mc2_name = pd.read_csv(OUT / f"mc2_twa45_{CODE}.csv")["section_file"].iloc[0]


def set_foil(name):
    y_w = np.load(EFFORTS / f"{name}.npz")["y"]
    if np.isnan(y_w).any():
        return False
    vpp.set_foil(lambda x, surface=fit_surface(y_w): surface(x[:, -3:]), np.load(EFFORTS / f"{name}.npz")["scores"])
    return True


def solve_at(twa, tws, start):
    vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = float(twa), float(tws)
    return solve_from(start)


def row_of(name, node, u, found):
    return {"section_file": name, "node": node["node"], "twa": node["twa"], "tws": node["tws"], "weight": node["weight"],
            "mode": node["mode"], "converged": bool(found), "speed": u[0], "cant": u[2], "rake": u[3], "yaw": u[1],
            **dict(zip(SOLVE_VARS, u))}


rows = []
if K == "mc2":                                             # MC2 at every node: the fastest of three starts
    set_foil(mc2_name)
    for twa, group in nodes.groupby("twa"):
        best = {}
        for ascending in (True, False):
            previous = None
            for _, node in group.sort_values("tws", ascending=ascending).iterrows():
                for start in (vpp.initial_guess, previous):
                    if start is None:
                        continue
                    u, found = solve_at(twa, node["tws"], start)
                    if found and (node["node"] not in best or u[0] > best[node["node"]][0]):
                        best[node["node"]] = u
                previous = best.get(node["node"])
        for _, node in group.iterrows():
            u = best.get(node["node"])
            rows.append(row_of(mc2_name, node, u if u is not None else np.full(len(SOLVE_VARS), np.nan), u is not None))
        print(f"MC2: TWA {twa:g} done", flush=True)
    pd.DataFrame(rows).to_csv(PART, index=False)
else:
    mc2 = pd.read_csv(MC2_PART).set_index("node")
    names = [n for n in pd.read_csv(OUT / f"lhs_twa45_{CODE}_n{N_NODES}.csv")["section_file"].unique()
             if not np.isnan(np.load(EFFORTS / f"{n}.npz")["y"]).any()]
    names = list(np.random.default_rng(0).choice(names, N_SECTIONS, replace=False))[int(K)::N]
    done = pd.read_csv(PART) if os.path.exists(PART) and os.path.getsize(PART) > 10 else pd.DataFrame(columns=["section_file"])
    rows = done.to_dict("records")
    for i, name in enumerate(names):
        if name in set(done["section_file"]):
            continue
        set_foil(name)
        for _, node in nodes.iterrows():
            start = mc2.loc[node["node"], SOLVE_VARS].to_numpy(float)
            u, found = solve_at(node["twa"], node["tws"], start) if np.isfinite(start).all() else (start, False)
            if not found:
                u, found = solve_at(node["twa"], node["tws"], vpp.initial_guess)
            rows.append(row_of(name, node, u, found))
        if i % 5 == 4 or i == len(names) - 1:
            pd.DataFrame(rows).to_csv(PART, index=False)     # resumable
            print(f"process {K}: {i + 1} of {len(names)} sections", flush=True)
pool.shutdown()
''')
    print("done", flush=True)
