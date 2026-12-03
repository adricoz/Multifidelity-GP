"""Worker of night_search.py: computes with the VPP the boat speed of sections at every node of a COSA profile.
Waits for jobs in <run folder>/queue (job_<id>.json: {"id", "z": 10 scores}), writes done_<id>.json
({"id", "speeds": one per node or null, "error"}), and appends every equilibrium to <run folder>/nodes_w<k>.csv.
Aero efforts: NPLLT x NeuralFoil at the 125 attitudes (kept in the cache of the study), then the response surface;
VPP, rule "single" (default): from the equilibrium of MC2 at the same node, from the fixed start when that fails.
Rule "fastest": at the nodes listed in profile_<profile>_starts.csv (branch_starts.py: the nodes where several
equilibria were seen), the FASTEST converged equilibrium among the starts: MC2's equilibrium and the starts of the file.
Stops on <run folder>/queue/STOP.
Usage: python results/lhs_run/night_worker.py RUN_FOLDER k N_AERO_PROCESSES PROFILE_NAME [single|fastest]"""
import ctypes
import json
import sys
import time
from pathlib import Path

import nbformat

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal, shared machine
    here = Path(__file__).resolve().parent
    run_dir, k, n_aero, profile = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    cells = [c.source for c in nbformat.read(here / "convergence_attitude_frozen.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    env = {"__name__": "__main__", "display": lambda obj: None, "QUEUE": run_dir / "queue", "K": k, "json": json, "time": time,
           "NODE_FILE": str(run_dir / f"nodes_w{k}.csv"), "MC2_FILE": str(here / f"profile_{profile}_mc2.csv"),
           "RULE": sys.argv[5] if len(sys.argv) > 5 else "single", "STARTS_FILE": str(here / f"profile_{profile}_starts.csv")}

    def cell(start, until=None):
        found = [s for s in cells if s.startswith(start)]
        assert len(found) == 1, start
        return found[0] if until is None else found[0].split(until)[0]

    def run(text):
        exec(compile(text, "<cell>", "exec"), env)   # noqa: S102

    run(cell("import os").replace("N_WORKERS = 8", f"N_WORKERS = {n_aero}"))
    run(cell("family, pca")); run(cell("X = 0.5")); run(cell("def to_box")); run(cell("LEVELS =")); run(cell("DEGREES"))
    run("vpp = IntensSYVPP('CFoilFSI', with_hvol=False)")
    run(cell("def solve_from", "vpp.system.global_variables"))
    run('''
mc2 = pd.read_csv(MC2_FILE).sort_values("node").reset_index(drop=True)          # MC2 at every node: the starts of the VPP


def solve_at(twa, tws, start):
    vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = float(twa), float(tws)
    return solve_from(start)


EXTRA = {}                                       # rule "fastest": other starts at the nodes that need them (branch_starts.py)
if RULE == "fastest":
    EXTRA = {node: d[[f"u{j}" for j in range(len(SOLVE_VARS))]].to_numpy(float) for node, d in pd.read_csv(STARTS_FILE).groupby("node")}


def equilibria():
    """{node: the unknowns of the equilibrium kept} for the foil set: the fastest converged one among the starts (the
    equilibrium of MC2, then the other starts of the node); the fixed start only when none converged."""
    best = {}
    for _, node in mc2.iterrows():
        for start in [node[SOLVE_VARS].to_numpy(float), *EXTRA.get(node["node"], []), None]:
            if start is None and node["node"] in best:
                continue
            start = vpp.initial_guess if start is None else start
            if not np.isfinite(np.asarray(start, float)).all():
                continue
            u, found = solve_at(node["twa"], node["tws"], start)
            if found and (node["node"] not in best or u[0] > best[node["node"]][0]):
                best[node["node"]] = u
    return best


def evaluate(job):
    z = np.array(job["z"], float)
    w = np.array(job["w"], float) if "w" in job else problem.weights(z)[0]   # "w": Kulfan weights given directly (a section outside the PCA)
    file = EFFORTS / f"{section_name(w)}.npz"
    if not file.exists():
        np.savez(file, attitudes=attitudes, y=run_code(w, attitudes), scores=z, weights=w)
    y_w = np.load(file)["y"]
    if np.isnan(y_w).any():
        return {"id": job["id"], "speeds": None, "error": "aero code failed at some attitudes"}
    vpp.set_foil(lambda x, surface=fit_surface(y_w): surface(x[:, -3:]), z)
    rows, speeds, best = [], [], equilibria()
    for _, node in mc2.iterrows():
        found = node["node"] in best
        u = best[node["node"]] if found else np.full(len(SOLVE_VARS), np.nan)
        speeds.append(float(u[0]) if found else None)
        rows.append({"id": job["id"], "section_file": file.stem, "node": node["node"], "twa": node["twa"], "tws": node["tws"],
                     "converged": bool(found), "speed": u[0], "cant": u[2], "rake": u[3], "yaw": u[1], **dict(zip(SOLVE_VARS, u))})
    pd.DataFrame(rows).to_csv(NODE_FILE, mode="a", index=False, header=not os.path.exists(NODE_FILE))
    return {"id": job["id"], "speeds": speeds, "error": None}


print(f"worker {K} ready", flush=True)
while not (QUEUE / "STOP").exists():
    claimed = None
    for job_file in sorted(QUEUE.glob("job_*.json")):
        try:
            claimed = job_file.rename(job_file.with_suffix(f".w{K}"))            # atomic: one worker gets it
            break
        except OSError:
            continue
    if claimed is None:
        time.sleep(1.0)
        continue
    try:
        job = json.loads(claimed.read_text())
    except OSError:                                                              # another worker took it in the same instant (seen once, 2026-12-03)
        continue
    started = time.time()
    try:
        result = evaluate(job)
    except Exception as error:                                                   # noqa: BLE001
        result = {"id": job["id"], "speeds": None, "error": repr(error)[:300]}
        try:
            pool.shutdown()
        except Exception:                                                        # noqa: BLE001
            pass
        pool = _process_pool(N_WORKERS, _init_worker, (str(OUT / "work"), LEVELS))   # a broken aero pool is rebuilt
    temporary = QUEUE / f"tmp_{job['id']}.w{K}"
    temporary.write_text(json.dumps(result))
    temporary.rename(QUEUE / f"done_{job['id']}.json")
    claimed.unlink()
    print(f"worker {K}: {job['id']} in {time.time() - started:.0f} s" + (f" ERROR {result['error']}" if result["error"] else ""), flush=True)
pool.shutdown()
''')
    print("worker stopped", flush=True)
