"""Computes with the VPP the sections asked in a request file (columns id, z0..z9), at the wind angle written in the
file name (..._twa45_...) and every wind speed up to 15 kt, with the chain of the hypercube (NPLLT x NeuralFoil, rigid, response surface, fixed start).
Writes <request file with 'requests' replaced by 'verify'>, one row per (id, wind speed); a section already there with
the same scores is not computed again.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/verify_sections.py results/<requests>.csv"""
import ctypes
import re
import sys
from pathlib import Path

import nbformat

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal, shared machine
    here = Path(__file__).resolve().parent
    request_file = Path(sys.argv[1]).resolve()
    assert "requests" in request_file.name, "the request file must have 'requests' in its name"
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    env = {"__name__": "__main__", "display": lambda obj: print(getattr(obj, "to_string", lambda: obj)(), flush=True),
           "REQUESTS": str(request_file), "VERIFY": str(request_file.with_name(request_file.name.replace("requests", "verify")))}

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
    run(cell("# --- parameters ---\nSPEED_TWS_MAX", "# --- 1. the distribution")       # sweep_section, SPEED_TWS
        .replace("mc2_sweep.to_csv(", "dict(path="))           # the MC2 file of TWA 45 is not rewritten
    twa = float(re.search(r"twa(\d+)", request_file.name).group(1))                    # the wind angle is in the file name
    run(f"SWEEP_TWA = {twa}")
    run('''
FULL_POWER = 0.999                                         # Flat above this = sails at full power
i_flat = [k for k, name in enumerate(SOLVE_VARS) if "flat" in name.lower()][0]
mc2_file = OUT / f"mc2_twa{SWEEP_TWA:.0f}_{CODE}.csv"
mc2_start = pd.read_csv(mc2_file).set_index("tws") if mc2_file.exists() else pd.DataFrame()
if SOLVE_VARS[i_flat] not in mc2_start.columns:
    mc2_start = pd.DataFrame()                             # the MC2 file of TWA 45 has no VPP unknowns: no such start


def sweep_section(z, w, tws_values):
    \'\'\'Equilibria of one section at SWEEP_TWA for several wind speeds (replaces the one of the notebook): from the fixed
    start, then, when that gives no equilibrium or one with the sails de-powered, by CONTINUATION from the full-power
    equilibrium of the wind speed above and from the one of MC2 at the same wind speed; the fastest converged one is kept.\'\'\'
    file = EFFORTS / f"{section_name(w)}.npz"
    if not file.exists():
        np.savez(file, attitudes=attitudes, y=run_code(w, attitudes), scores=z, weights=w)
    y_w = np.load(file)["y"]
    if np.isnan(y_w).any():
        return pd.DataFrame({"section_file": file.stem, "tws": tws_values, "converged": False})
    vpp.set_foil(lambda x, surface=fit_surface(y_w): surface(x[:, -3:]), z)
    rows, above = [], None
    for tws in sorted(tws_values, reverse=True):
        vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = SWEEP_TWA, float(tws)
        u, found = solve_from(vpp.initial_guess)
        for start in (above, mc2_start.loc[tws, SOLVE_VARS].to_numpy(float) if tws in mc2_start.index else None):
            if start is not None and not (found and u[i_flat] >= FULL_POWER):
                other, other_found = solve_from(start)
                if other_found and (not found or other[0] > u[0]):
                    u, found = other, True
        above = u if found and u[i_flat] >= FULL_POWER else None
        rows.append({"section_file": file.stem, "tws": tws, "converged": found, "speed": u[0], "cant": u[2], "rake": u[3],
                     "yaw": u[1], **dict(zip(SOLVE_VARS, u))})
    return pd.DataFrame(rows).sort_values("tws")


SCORES = [f"z{j}" for j in range(len(z_current))]
requests = pd.read_csv(REQUESTS)
done = pd.read_csv(VERIFY) if os.path.exists(VERIFY) else pd.DataFrame(columns=["id", *SCORES])
for k, row in requests.iterrows():
    z = row[SCORES].to_numpy(float)
    old = done[done["id"] == row["id"]]
    if len(old) and np.allclose(old[SCORES].iloc[0].to_numpy(float), z, atol=1e-9):
        continue
    w = problem.weights(z)[0]                              # a section outside the domain is computed too, and flagged
    done = pd.concat([done[done["id"] != row["id"]],
                      sweep_section(z, w, SPEED_TWS).assign(id=row["id"], in_domain=bool(family.contains(w[None])[0]),
                                                            **dict(zip(SCORES, z)))], ignore_index=True)
    done.to_csv(VERIFY, index=False)                       # written after every section: an interruption loses nothing
    print(f"{k + 1} of {len(requests)}: {row['id']} done", flush=True)
pool.shutdown()
''')
    print("done", flush=True)
