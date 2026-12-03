"""Profile speeds of requested sections by the full chain: NPLLT x NeuralFoil, rigid, VPP at every node of a COSA profile
(the workers night_worker.py). No law, no surrogate of the speed.
Functions used by the other scripts: start_workers, evaluate, stop_workers, node_speeds, gains.
As a script: a request csv with a column id and the 10 scores z0..z9 (or the 16 Kulfan weights w0..w15: a section
outside the PCA) -> results/<request name>/ (queue, nodes_w*.csv: every equilibrium) and
results/<request name>_gains.csv: id, gain = sum_c w_c (V_c - V_c(MC2)) over the nodes where MC2 has an equilibrium
[kt], weight converged, nodes at the speed bound of the VPP. Sections already computed are not computed again.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/profile_vpp.py REQUEST.csv [PROFILE] [single|fastest]"""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402

N_WORKERS, N_AERO = 4, 3                          # shared machine: 12 processes, below normal priority
SPEED_BOUND = 23.999                              # the speed unknown of the VPP is bounded at 24 kt


def start_workers(run_dir, profile_name, rule="single"):
    """Starts the VPP workers on the queue of a run folder (rule: how the equilibrium is chosen, see night_worker.py)."""
    queue = Path(run_dir) / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    for left in queue.glob("*"):
        left.unlink()
    return [subprocess.Popen([sys.executable, str(HERE / "night_worker.py"), str(run_dir), str(k), str(N_AERO), profile_name, rule],
                             stdout=open(Path(run_dir) / f"worker_{k}.log", "a"), stderr=subprocess.STDOUT) for k in range(N_WORKERS)]


def evaluate(run_dir, jobs, workers):
    """Gives jobs ({"id", "z"} or {"id", "z", "w"}) to the workers and waits for them. Returns {id: error text or None}."""
    queue = Path(run_dir) / "queue"
    for job in jobs:
        (queue / f"tmp_{job['id']}.job").write_text(json.dumps(job))
        (queue / f"tmp_{job['id']}.job").rename(queue / f"job_{job['id']}.json")
    errors = {}
    while len(errors) < len(jobs):
        assert any(p.poll() is None for p in workers), "every worker stopped: see worker_*.log"
        for job in jobs:
            done = queue / f"done_{job['id']}.json"
            if job["id"] not in errors and done.exists():
                errors[job["id"]] = json.loads(done.read_text())["error"]
                done.unlink()
        time.sleep(1.0)
    return errors


def stop_workers(run_dir, workers):
    (Path(run_dir) / "queue" / "STOP").write_text("")
    for p in workers:
        p.wait()


def node_speeds(run_dir):
    """Speed [kt] of every section of a run folder at every node: DataFrame (id x node), NaN = no equilibrium; and
    the same table for the heel (cant) [deg]."""
    rows = pd.concat([pd.read_csv(f) for f in Path(run_dir).glob("nodes_w*.csv")]).astype({"id": str})
    rows = rows[rows["converged"] == True].drop_duplicates(["id", "node"], keep="last")                            # noqa: E712
    return rows.pivot(index="id", columns="node", values="speed"), rows.pivot(index="id", columns="node", values="cant")


def profile_weights(profile_name):
    """Weight of every node of the profile (Series node -> weight, sum 1 over the nodes where MC2 has an equilibrium),
    and the speed of MC2 at these nodes in the profile file (rule "single" + continuation)."""
    data = st.load(45.0)
    profile = pd.read_csv(st.OUT / f"profile_{profile_name}_{st.CODE}.csv")
    mc2 = profile[(profile["section_file"] == data.names[0]) & (profile["converged"] == True)].set_index("node")   # noqa: E712
    return mc2["weight"] / mc2["weight"].sum(), mc2["speed"]


def gains(run_dir, profile_name, reference=None):
    """Profile gain over MC2 of every section of a run folder. reference: id of MC2 computed in the SAME run (same
    rule for the equilibrium); None: the speeds of MC2 of the profile file."""
    weight, mc2_speed = profile_weights(profile_name)
    speed, _ = node_speeds(run_dir)
    speed = speed.reindex(columns=weight.index)
    base = speed.loc[reference] if reference is not None else mc2_speed
    gap, found = speed - base, speed.notna() & base.notna()
    table = pd.DataFrame({"gain": (gap.fillna(0.0) * weight).sum(axis=1) / (found * weight).sum(axis=1),
                          "weight_converged": (found * weight).sum(axis=1), "nodes_at_bound": (speed >= SPEED_BOUND).sum(axis=1)})
    return table.reset_index()


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    request_file = Path(sys.argv[1]).resolve()
    profile_name = sys.argv[2] if len(sys.argv) > 2 else "profile_v2"
    rule = sys.argv[3] if len(sys.argv) > 3 else "single"
    run_dir = request_file.with_suffix("")
    run_dir.mkdir(exist_ok=True)
    request = pd.read_csv(request_file).astype({"id": str})
    data = st.load(45.0)
    done = set(node_speeds(run_dir)[0].index) if list(run_dir.glob("nodes_w*.csv")) else set()
    jobs = []
    for _, row in request[~request["id"].isin(done)].iterrows():
        job = {"id": row["id"]}
        if "w0" in request.columns:                  # scores of the nearest section of the PCA subspace: a label only
            w = row[[f"w{j}" for j in range(16)]].to_numpy(float)
            job["w"], job["z"] = list(w), list(data.scores[0] + np.linalg.lstsq(data.B_z.T, w - data.weights[0], rcond=None)[0])
        else:
            job["z"] = list(row[st.SCORE_NAMES].to_numpy(float))
        jobs.append(job)
    start = time.time()
    if jobs:
        workers = start_workers(run_dir, profile_name, rule)
        evaluate(run_dir, jobs, workers)
        stop_workers(run_dir, workers)
    table = request[["id"]].merge(gains(run_dir, profile_name, "mc2" if rule == "fastest" else None), how="left")
    table.to_csv(request_file.with_name(request_file.stem + "_gains.csv"), index=False)
    print(f"{len(jobs)} sections computed in {time.time() - start:.0f} s, {int(table['gain'].notna().sum())} of {len(table)} with a gain "
          f"-> {request_file.stem}_gains.csv", flush=True)
