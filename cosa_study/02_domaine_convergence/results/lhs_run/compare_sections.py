"""The best section of the exact ascent against MC2, the other searches of this folder and COSA, all computed on the
SAME objective (exact_ascent.py: gain on the single-equilibrium nodes of profile_v2, chain NPLLT x NeuralFoil, rigid),
in one PNG: sections at true scale, camber line, thickness. Writes RUN/sections_compared.png and .csv.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/compare_sections.py RUN"""
import ctypes
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_ascent as ea  # noqa: E402
import vpp_multipliers as vm  # noqa: E402
from chain_structure import st  # noqa: E402

COSA = {"COSA best (11/09, Ixx/v >= 0.90)": "2026-11-09_1325_xtr010_from5_rigid_convex_k10",
        "COSA best with Ixx/v >= 0.95 (11/11)": "2026-11-11_1245_ixxv095_rigid_xtr003_k10_cfd3d"}
EXACT = {"exact ascent, step in mm rms (04/12)": "exact_ascent_2026-12-04",          # the other exact ascents: shown when RUN is not theirs
         "exact ascent, step in weight norm (08/12)": "exact_ascent_weights_2026-12-08"}


def kulfan(file):
    best = json.loads(Path(file).read_text(encoding="utf-8"))
    return np.array(best["kulfan_upper"] + best["kulfan_lower"], float)


def candidate_sections(run, data):
    """label -> (Kulfan weights, colour, line style): MC2, the best of the exact ascent RUN, of the other searches, of COSA."""
    old = pd.concat([pd.read_csv(f) for f in glob.glob(str(st.OUT / "coupled_ascent_2026-12-03*" / "evaluations.csv"))])
    old = old[np.isfinite(old["gain"]) & (old["cav_margin"] >= -ea.CAV_SLACK)].sort_values("gain").iloc[-1]
    return {
        "MC2": (data.weights[0], "grey", "-"),
        "exact ascent (now)": (np.array(json.loads((run / "best.json").read_text())["weights"]), "#257de0", "-"),
        **{label: (np.array(json.loads((st.OUT / name / "best.json").read_text())["weights"]), "#84b9f3", "-.")
           for label, name in EXACT.items() if (st.OUT / name).resolve() != run},
        "ascent 03/12 (finite differences)": (data.weights[0] + (old[[f"z{j}" for j in range(10)]].to_numpy(float) - data.scores[0]) @ data.B_z,
                                              "#f47230", "--"),
        "night search 02/12": (kulfan(st.OUT / "night_search_2026-12-02" / "best.json"), "#00b894", "--"),
        "EGO in the alpha0 band 03/12": (kulfan(st.OUT / "band_ego_2026-12-03_combo" / "best.json"), "#f2a600", "--"),
        **{label: (kulfan(st.ROOT / "cosa" / "runs" / name / "results" / "best_section.json"), colour, ":")
           for (label, name), colour in zip(COSA.items(), ["#008a17", "#6a4ce2"])}}


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    run = Path(sys.argv[1]).resolve()
    data = st.load(45.0)
    sections = candidate_sections(run, data)

    mc2 = pd.read_csv(vm.MC2_FILE)
    single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
    nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
    evaluate = ea.Evaluator(nodes, np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")["attitudes"])
    s0 = ea.stiffness(data.weights[0])[0]
    rows, V0 = [], None
    for label, (w, _, _) in sections.items():
        res = evaluate(w, evaluate.first, gradient=False)
        V0 = res["V"] if V0 is None else V0
        rows.append({"section": label, "gain [kt]": float(nodes["weight"].to_numpy() @ (res["V"] - V0)) if res["ok"] else np.nan,
                     "alpha0 [deg]": st.alpha0_of(w)[0], "t/c [%]": 100 * st.shape_of(w)[3].max(), "Ixx/v vs MC2": ea.stiffness(w)[0] / s0,
                     "in the section domain": bool(data.family.contains(w[None])[0]), "vpp ok": res["ok"]})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(run / "sections_compared.csv", index=False)

    fig = plt.figure(figsize=(12, 9.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.3, bottom=0.3, top=0.95)
    top, camber_ax, thick_ax = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for (label, (w, colour, style)), row in zip(sections.items(), rows):
        up, lo, camber, thick = (a[0] for a in st.shape_of(w))
        lw = 2.6 if label.startswith("exact") else 1.6
        text = (f"{label}: gain {row['gain [kt]']:+.3f} kt, alpha0 {row['alpha0 [deg]']:.2f} deg, t/c {row['t/c [%]']:.1f} %, "
                f"Ixx/v {row['Ixx/v vs MC2']:.2f}")
        top.plot(np.r_[st.X, st.X[::-1]], np.r_[up, lo[::-1]], style, color=colour, lw=lw, label=text)
        camber_ax.plot(st.X, 100 * camber, style, color=colour, lw=lw)
        thick_ax.plot(st.X, 100 * thick, style, color=colour, lw=lw)
    top.set_aspect("equal")
    top.set_title("Sections at true scale (gains on the SAME objective: single-equilibrium nodes of profile_v2, rigid)")
    fig.legend(*top.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.02), frameon=False, fontsize=9)
    for ax, name in ((top, "y / c"), (camber_ax, "camber line [% chord]"), (thick_ax, "thickness [% chord]")):
        ax.set_xlabel("x / c")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    fig.savefig(run / "sections_compared.png", dpi=130, bbox_inches="tight")
    print(run / "sections_compared.png", flush=True)
    sys.stdout.flush()
    os._exit(0)
