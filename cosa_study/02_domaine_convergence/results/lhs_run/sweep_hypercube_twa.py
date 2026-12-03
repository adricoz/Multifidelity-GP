"""The hypercube of part 17 (and MC2) at ANOTHER wind angle: VPP equilibria of every section already computed at TWA 45,
at every wind speed up to 15 kt. The aero efforts are read from the cache (they do not depend on the wind), only the
VPP runs. Also records the 7 unknowns of the VPP (the sail de-power `Flat` tells the regime with two equilibria).
Writes results/lhs_twa<TWA>_nf_llt_n5.csv and results/mc2_twa<TWA>_nf_llt.csv (same columns as at TWA 45, plus unknowns).
Usage, from the folder 02_domaine_convergence:
    python results/lhs_run/sweep_hypercube_twa.py TWA            runs N_PROCESSES copies of itself, then merges
    python results/lhs_run/sweep_hypercube_twa.py TWA k n        (internal) sections k, k + n, k + 2n, ... of the list"""
import ctypes
import subprocess
import sys
from pathlib import Path

import nbformat
import pandas as pd

N_PROCESSES = 6                   # shared machine: a few processes, below normal priority

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    here = Path(__file__).resolve().parent
    out = here.parent
    twa = float(sys.argv[1])
    final = out / f"lhs_twa{twa:.0f}_nf_llt_n5.csv"
    parts = [out / "lhs_run" / f"lhs_twa{twa:.0f}_part{k}.csv" for k in range(N_PROCESSES)]
    if len(sys.argv) == 2:                                     # the launcher
        jobs = [subprocess.Popen([sys.executable, __file__, sys.argv[1], str(k), str(N_PROCESSES)],
                                 stdout=open(here / f"sweep_twa{twa:.0f}_{k}.log", "w"), stderr=subprocess.STDOUT)
                for k in range(N_PROCESSES)]
        codes = [job.wait() for job in jobs]
        every = pd.concat([pd.read_csv(p) for p in parts if p.exists()], ignore_index=True)
        mc2_name = pd.read_csv(out / "mc2_twa45_nf_llt.csv")["section_file"].iloc[0]
        every[every["section_file"] == mc2_name].to_csv(out / f"mc2_twa{twa:.0f}_nf_llt.csv", index=False)
        every[every["section_file"] != mc2_name].to_csv(final, index=False)
        print("exit codes", codes, "|", every["section_file"].nunique(), "sections,", len(every), "rows ->", final.name, flush=True)
        sys.exit(max(codes))

    k, n = int(sys.argv[2]), int(sys.argv[3])
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    env = {"__name__": "__main__", "display": lambda obj: None, "NEW_TWA": twa, "PART": str(parts[k]), "K": k, "N": n}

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
    run("SWEEP_TWA = 45.0\nsweep = pd.read_csv(OUT / f'sweep_twa{SWEEP_TWA:.0f}_{CODE}_n{N_NODES}.csv')")
    run(cell("# --- parameters ---\nLINE_TWS", "# --- many other sections"))
    run(cell("# --- parameters ---\nSPEED_TWS_MAX", "# --- 1. the distribution")       # SPEED_TWS
        .replace("mc2_sweep.to_csv(", "dict(path="))           # several processes: none rewrites the MC2 file of TWA 45
    run('''
names = [pd.read_csv(OUT / f"mc2_twa45_{CODE}.csv")["section_file"].iloc[0],
         *pd.read_csv(OUT / f"lhs_twa45_{CODE}_n{N_NODES}.csv")["section_file"].unique()][K::N]
done = pd.read_csv(PART) if os.path.exists(PART) else pd.DataFrame(columns=["section_file"])
for i, name in enumerate(names):
    if name in set(done["section_file"]):
        continue
    y_w = np.load(EFFORTS / f"{name}.npz")["y"]
    if np.isnan(y_w).any():
        rows = [{"section_file": name, "tws": tws, "converged": False} for tws in SPEED_TWS]
    else:
        vpp.set_foil(lambda x, surface=fit_surface(y_w): surface(x[:, -3:]), np.load(EFFORTS / f"{name}.npz")["scores"])
        rows = []
        for tws in SPEED_TWS:
            vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = NEW_TWA, float(tws)
            u, found = solve_from(vpp.initial_guess)
            rows.append({"section_file": name, "tws": tws, "converged": found, "speed": u[0], "cant": u[2], "rake": u[3],
                         "yaw": u[1], **dict(zip(SOLVE_VARS, u))})
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    if i % 10 == 9 or i == len(names) - 1:
        done.to_csv(PART, index=False)                     # resumable: an interruption loses at most 10 sections
        print(f"process {K}: {i + 1} of {len(names)} sections", flush=True)
pool.shutdown()
''')
    print("done", flush=True)
