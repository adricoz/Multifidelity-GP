"""Second pass on the hypercube at another wind angle (after sweep_hypercube_twa.py): the VPP, started from its fixed
guess, sometimes stops on an equilibrium with the sails de-powered (Flat < 1) where a full-power one exists, or does not
converge. Each such (section, wind speed) is solved again by CONTINUATION: from the equilibrium of the same section at
the wind speed just above (once it is at full power), else from the equilibrium of MC2 at the same wind speed. The new
equilibrium replaces the old one when it converged and is faster (or the old one had not converged).
Usage, from the folder 02_domaine_convergence:
    python results/lhs_run/fix_branch_twa.py TWA            runs N_PROCESSES copies of itself, then rewrites the file
    python results/lhs_run/fix_branch_twa.py TWA k n        (internal) sections k, k + n, ... of those to solve again"""
import ctypes
import subprocess
import sys
from pathlib import Path

import nbformat
import pandas as pd

N_PROCESSES = 6                   # shared machine: a few processes, below normal priority
FULL_POWER = 0.999                # Flat above this = sails at full power

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    here = Path(__file__).resolve().parent
    out = here.parent
    twa = float(sys.argv[1])
    final = out / f"lhs_twa{twa:.0f}_nf_llt_n5.csv"
    parts = [here / f"lhs_twa{twa:.0f}_fix{k}.csv" for k in range(N_PROCESSES)]
    if len(sys.argv) == 2:                                     # the launcher
        before = pd.read_csv(final)
        if not (here / f"lhs_twa{twa:.0f}_first_pass.csv").exists():
            before.to_csv(here / f"lhs_twa{twa:.0f}_first_pass.csv", index=False)      # the first pass is kept
        jobs = [subprocess.Popen([sys.executable, __file__, sys.argv[1], str(k), str(N_PROCESSES)],
                                 stdout=open(here / f"fix_twa{twa:.0f}_{k}.log", "w"), stderr=subprocess.STDOUT)
                for k in range(N_PROCESSES)]
        codes = [job.wait() for job in jobs]
        fixed = pd.concat([before.iloc[:0], *[pd.read_csv(p) for p in parts if p.exists() and p.stat().st_size > 10]], ignore_index=True)
        after = pd.concat([before, fixed], ignore_index=True).drop_duplicates(["section_file", "tws"], keep="last")
        after.sort_values(["section_file", "tws"]).to_csv(final, index=False)
        flat = [c for c in after.columns if "flat" in c.lower()][0]
        print("exit codes", codes, "|", len(fixed), "equilibria replaced | still de-powered:",
              int((after[flat] < FULL_POWER).sum()), "| not converged:", int((after["converged"] != True).sum()), flush=True)
        sys.exit(max(codes))

    k, n = int(sys.argv[2]), int(sys.argv[3])
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    env = {"__name__": "__main__", "display": lambda obj: None, "NEW_TWA": twa, "PART": str(parts[k]), "K": k, "N": n,
           "FINAL": str(final), "FULL_POWER": FULL_POWER}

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
flat = [c for c in SOLVE_VARS if "flat" in c.lower()][0]
every = pd.read_csv(FINAL)
mc2 = pd.read_csv(OUT / f"mc2_twa{NEW_TWA:.0f}_{CODE}.csv").set_index("tws")
bad = (every["converged"] != True) | (every[flat] < FULL_POWER)
names = sorted(every.loc[bad, "section_file"].unique())[K::N]
replaced = []
for i, name in enumerate(names):
    y_w = np.load(EFFORTS / f"{name}.npz")["y"]
    if not np.isnan(y_w).any():
        vpp.set_foil(lambda x, surface=fit_surface(y_w): surface(x[:, -3:]), np.load(EFFORTS / f"{name}.npz")["scores"])
        mine = every[every["section_file"] == name].set_index("tws").sort_index(ascending=False)
        above = None                                         # the full-power equilibrium of this section at the wind speed above
        for tws, old in mine.iterrows():
            old_ok = old["converged"] == True
            if old_ok and old[flat] >= FULL_POWER:
                above = old[SOLVE_VARS].to_numpy(float)
                continue
            start = above if above is not None else mc2.loc[tws, SOLVE_VARS].to_numpy(float)
            vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = NEW_TWA, float(tws)
            u, found = solve_from(start)
            if found and (not old_ok or u[0] > old["speed"]):
                replaced.append({"section_file": name, "tws": tws, "converged": True, "speed": u[0], "cant": u[2], "rake": u[3],
                                 "yaw": u[1], **dict(zip(SOLVE_VARS, u))})
                above = u if u[SOLVE_VARS.index(flat)] >= FULL_POWER else above
            elif old_ok:
                above = None                                 # a de-powered equilibrium kept: not a start for the next one
    if i % 10 == 9 or i == len(names) - 1:
        pd.DataFrame(replaced).to_csv(PART, index=False)
        print(f"process {K}: {i + 1} of {len(names)} sections, {len(replaced)} equilibria replaced", flush=True)
pool.shutdown()
''')
    print("done", flush=True)
