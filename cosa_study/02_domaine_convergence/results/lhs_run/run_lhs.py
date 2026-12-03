"""Night computation of part 17 of convergence_attitude.ipynb (Latin hypercube of sections), WITHOUT the notebook kernel.
Reads the code cells of a FROZEN copy of the notebook (next to this file), runs the cells needed by part 17 and the
compute cell of part 17 with LHS_COMPUTE = True. Results: the same files as the notebook (results/lhs_*.csv).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/run_lhs.py [N_LHS]  (default: the notebook's)"""
import ctypes
import sys
from pathlib import Path

import nbformat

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

    run(cell("import os"))                                            # part 1: settings
    run(cell("family, pca"))                                          # part 2: sections
    run(cell("def to_box"))                                           # part 3: nodes
    run(cell("LEVELS ="))                                             # part 3: aero code, efforts
    run(cell("DEGREES"))                                              # part 3: response surface
    run("vpp = IntensSYVPP('CFoilFSI', with_hvol=False)")             # part 4: the VPP
    run(cell("def solve_from", "vpp.system.global_variables"))        # part 8: one solver run
    run("SWEEP_TWA = 45.0\nsweep = pd.read_csv(OUT / f'sweep_twa{SWEEP_TWA:.0f}_{CODE}_n{N_NODES}.csv')")   # part 10 file
    run(cell("# --- parameters ---\nLINE_TWS", "# --- many other sections"))    # part 12: the line
    run(cell("# --- parameters ---\nSPEED_TWS_MAX", "# --- 1. the distribution"))   # part 14: MC2, sweep_section
    compute = cell("from scipy.stats import qmc").replace("LHS_COMPUTE = False", "LHS_COMPUTE = True")
    if len(sys.argv) > 1:
        compute = compute.replace("N_LHS = 1000", f"N_LHS = {int(sys.argv[1])}")
    run(compute)                                                      # part 17: the hypercube, computed
    env["pool"].shutdown()
    print("done", flush=True)
