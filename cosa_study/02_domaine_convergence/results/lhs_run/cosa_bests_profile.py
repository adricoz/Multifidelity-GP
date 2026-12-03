"""Best sections of the COSA runs through the chain of the night search: NPLLT x NeuralFoil, rigid, VPP at every node of
the profile started from the equilibrium of MC2 (same treatment as the sections of night_search.py, same workers).
Compared with the best section of the night search: gain of the profile mean speed over MC2, by mode, and geometry
(alpha0, thickness, camber, Ixx/v, cavitation rule of the night search).
Writes results/cosa_bests_<profile>/ (queue, nodes_w*.csv) and results/cosa_bests_<profile>_nf_llt.csv.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/cosa_bests_profile.py"""
import ctypes
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402

# --- parameters ---
PROFILE = "profile_v2"
NIGHT = "night_search_2026-12-02"                 # the night search compared
FIRST_RUN = "2026-10-29"                          # COSA runs from this date on (the profile exists since then)
MIN_CONDITIONS = 16                               # runs on a profile or on one of its modes, not the two-condition tests
SKIPPED = ("smoke", "test", "tets", "essai")
N_WORKERS, N_AERO = 4, 3                          # shared machine: 12 processes, below normal priority
CAV_LIFTS, CAV_K, CAV_SLACK = [0.2, 0.45, 0.8], 9.2, 0.02     # the cavitation rule of night_search.py

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    run_dir = st.OUT / f"cosa_bests_{PROFILE}"
    queue = run_dir / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    data = st.load(45.0)
    sections = {}                                  # label -> Kulfan weights
    for folder in sorted((st.ROOT / "cosa" / "runs").iterdir()):
        file = folder / "results" / "best_section.json"
        if file.exists() and folder.name >= FIRST_RUN and not any(s in folder.name for s in SKIPPED):
            best = json.loads(file.read_text(encoding="utf-8"))
            if len(best.get("speeds_by_condition", {})) >= MIN_CONDITIONS:
                sections[folder.name] = np.array(best["kulfan_upper"] + best["kulfan_lower"], float)
    labels = list(sections)
    w = np.array([sections[k] for k in labels])
    # scores of the nearest section of the PCA subspace, and what is left outside it
    dz = np.linalg.lstsq(data.B_z.T, (w - data.weights[0]).T, rcond=None)[0].T
    outside = np.linalg.norm(w - data.weights[0] - dz @ data.B_z, axis=1) / np.linalg.norm(w - data.weights[0], axis=1)

    # --- the VPP at every node, by the workers of the night search ---
    (queue / "STOP").unlink(missing_ok=True)
    todo = [k for k in range(len(labels)) if not (queue / f"done_c{k:02d}.json").exists()]
    for k in todo:
        (queue / f"job_c{k:02d}.json").write_text(json.dumps({"id": f"c{k:02d}", "z": list(data.scores[0] + dz[k]), "w": list(w[k])}))
    workers = [subprocess.Popen([sys.executable, str(HERE / "night_worker.py"), str(run_dir), str(k), str(N_AERO), PROFILE],
                                stdout=open(run_dir / f"worker_{k}.log", "w"), stderr=subprocess.STDOUT) for k in range(N_WORKERS)] if todo else []
    while todo and not all((queue / f"done_c{k:02d}.json").exists() for k in todo):
        assert any(p.poll() is None for p in workers), "every worker stopped before the end: see worker_*.log"
        time.sleep(5.0)
    (queue / "STOP").write_text("")
    for p in workers:
        p.wait()

    # --- gains over MC2 on the nodes where MC2 has an equilibrium: these sections and the best of the night search ---
    profile = pd.read_csv(st.OUT / f"profile_{PROFILE}_{st.CODE}.csv")
    mc2 = profile[(profile["section_file"] == data.names[0]) & (profile["converged"] == True)].set_index("node")   # noqa: E712
    weight = mc2["weight"] / mc2["weight"].sum()
    night = json.loads((st.OUT / NIGHT / "best.json").read_text())
    nodes = pd.concat([pd.read_csv(f).assign(label=lambda t: t["id"].map(dict((f"c{k:02d}", n) for k, n in enumerate(labels))))
                       for f in run_dir.glob("nodes_w*.csv")])
    night_nodes = pd.concat([pd.read_csv(f) for f in (st.OUT / NIGHT).glob("nodes_w*.csv")])
    nodes = pd.concat([nodes, night_nodes[night_nodes["id"] == night["id"]].assign(label="night search")])
    labels, w = [*labels, "night search"], np.vstack([w, night["kulfan_upper"] + night["kulfan_lower"]])
    outside = np.r_[outside, 0.0]

    def cpmin(weights):
        polar = st.xfoil_polar(weights, alpha=(-8.0, 14.0, 0.5))
        if polar is None or len(polar) < 20 or polar["cl"].max() < max(CAV_LIFTS) or polar["cl"].min() > min(CAV_LIFTS):
            return np.full(len(CAV_LIFTS), np.nan)
        return st.at_lift(polar["alpha"].to_numpy(), polar["cl"].to_numpy(), polar["cpmin"].to_numpy(), CAV_LIFTS)

    with ThreadPoolExecutor(6) as pool:
        cp = np.array(list(pool.map(cpmin, [data.weights[0], *w])))
    margin = (cp[1:] - np.minimum(cp[0], -CAV_K * np.array(CAV_LIFTS))).min(axis=1)
    shape = st.shape_of(w)
    ixx0, ixxv0 = (v[0] for v in st.stiffness(data.weights[0]))
    ixx, ixxv = st.stiffness(w)
    rows = []
    for k, label in enumerate(labels):
        d = nodes[(nodes["label"] == label) & (nodes["converged"] == True)].drop_duplicates("node").set_index("node")   # noqa: E712
        gain = (d["speed"] - mc2["speed"]).dropna()
        by_mode = {f"gain {mode} [kt]": float((gain[g.index.intersection(gain.index)] * weight[g.index.intersection(gain.index)]).sum()
                                               / weight[g.index].sum()) for mode, g in mc2.groupby("mode")}
        rows.append({"section": label, "id": d["id"].iloc[0], "gain profile [kt]": float((gain * weight[gain.index]).sum()), "nodes": len(gain), **by_mode,
                     "nodes at 24 kt": int((d["speed"] >= 23.999).sum()), "alpha0 [deg]": st.alpha0_of(w[k])[0],
                     "thickness [%]": 100 * shape[3][k].max(), "camber [%]": 100 * np.abs(shape[2][k]).max(),
                     "Ixx/v vs MC2": ixxv[k] / ixxv0, "Ixx vs MC2": ixx[k] / ixx0, "in the section domain": bool(data.family.contains(w[k:k + 1])[0]),
                     "cavitation margin": margin[k], "share outside the PCA": outside[k],
                     **{f"z{j}": v for j, v in enumerate(np.r_[dz, [np.array(night["scores"]) - data.scores[0]]][k] + data.scores[0])}})
    table = pd.DataFrame(rows).sort_values("gain profile [kt]", ascending=False)
    table.to_csv(st.OUT / f"cosa_bests_{PROFILE}_{st.CODE}.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.drop(columns=[f"z{j}" for j in range(10)]).round(3).to_string(index=False))
