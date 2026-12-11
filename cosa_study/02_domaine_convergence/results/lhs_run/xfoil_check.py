"""Quick check with XFOIL of the sections of compare_sections.py (MC2, the exact ascent RUN, the other searches, COSA):
1. their 2-D polars, NeuralFoil against XFOIL, flow of the chain (Re 5e6, ncrit 1, transition forced at 10 %);
2. their gain with the chain NPLLT x XFOIL (cosa level "xfoil_llt": the same lifting line with XFOIL tables) at the
   125 attitudes -> response surface -> VPP at the single-equilibrium nodes, against MC2 with the same chain.
Writes RUN/xfoil_check.csv, RUN/xfoil_polars.csv and RUN/xfoil_check.png.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/xfoil_check.py RUN"""
import ctypes
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev as cheb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vpp_multipliers as vm  # noqa: E402
from chain_structure import st  # noqa: E402
from compare_sections import candidate_sections  # noqa: E402

ALPHAS = np.arange(-6.0, 8.01, 0.5)
SHOWN = ("MC2", "exact ascent (now)", "night search 02/12")    # the polars drawn (all are written)

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    run = Path(sys.argv[1]).resolve()
    t0 = time.perf_counter()
    data = st.load(45.0)
    sections = candidate_sections(run, data)

    # 1. the 2-D polars
    polars = []
    for label, (w, _, _) in sections.items():
        nf = st.neuralfoil_polar(w, alphas=ALPHAS)
        xf = st.xfoil_polar(w, alpha=(ALPHAS[0], ALPHAS[-1], 0.5))
        polars.append(pd.DataFrame({"section": label, "code": "NeuralFoil", "alpha": ALPHAS,
                                    **{c.lower(): np.asarray(nf[c]).ravel() for c in ("CL", "CD", "CM")}}))
        if xf is not None:
            polars.append(xf[["alpha", "cl", "cd", "cm", "cpmin"]].assign(section=label, code="XFOIL"))
    polars = pd.concat(polars)
    polars.to_csv(run / "xfoil_polars.csv", index=False)
    print(f"2-D polars done ({time.perf_counter() - t0:.0f} s)", flush=True)

    # 2. the gain with NPLLT x XFOIL
    sys.path[:0] = [str(st.ROOT), str(st.ROOT / "cosa")]
    cwd = os.getcwd()
    os.chdir(st.ROOT / "cosa")
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    codes = FoilCodes(str(st.OUT / "work_xfoil"), levels=[CODE_LEVELS["xfoil_llt"][0]])
    vpp = vm.IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(cwd)
    f, fx, _ = vm.residual_functions(vpp, None)
    mc2 = pd.read_csv(vm.MC2_FILE)
    single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
    nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
    grid = np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")["attitudes"]
    unit = lambda a: 2 * (np.atleast_2d(a) - vm.BOX[:, 0]) / (vm.BOX[:, 1] - vm.BOX[:, 0]) - 1
    vander = cheb.chebvander3d(*unit(grid).T, [vm.DEGREE] * 3)
    speeds, rows = {}, []
    for label, (w, _, _) in sections.items():
        out = [codes.evaluate(w, a, 1) for a in grid]
        errors = [info["error"] for _, info in out if info.get("error")]
        y = np.array([np.asarray(v, float)[:6] for v, _ in out])
        if errors or not np.isfinite(y).all():
            rows.append({"section": label, "xfoil_runs_failed": len(errors), "first_error": errors[0] if errors else "NaN"})
            print(f"{label}: {len(errors)} failed runs ({time.perf_counter() - t0:.0f} s)", flush=True)
            continue
        coefficients = np.linalg.solve(vander, y)
        v = []
        for _, node in nodes.iterrows():
            p = np.r_[node["twa"], node["tws"], np.zeros(6), coefficients.ravel()]
            x, ok = vm.solve(f, fx, p, node[vm.SOLVE_VARS].to_numpy(float), vpp.lower, vpp.upper)
            v.append(x[0] if ok else np.nan)
        speeds[label] = np.array(v)
        both = np.isfinite(speeds[label]) & np.isfinite(speeds.get("MC2", speeds[label]))
        gain = float(nodes["weight"].to_numpy()[both] @ (speeds[label] - speeds.get("MC2", speeds[label]))[both])
        rows.append({"section": label, "gain_xfoil [kt]": gain, "nodes": int(both.sum()), "xfoil_runs_failed": 0,
                     "fallback_runs": sum(bool(info.get("fallback")) for _, info in out)})
        print(f"{label}: gain with NPLLT x XFOIL {gain:+.4f} kt on {both.sum()} nodes ({time.perf_counter() - t0:.0f} s)", flush=True)
    table = pd.DataFrame(rows).merge(pd.read_csv(run / "sections_compared.csv")[["section", "gain [kt]"]]
                                     .rename(columns={"gain [kt]": "gain_neuralfoil [kt]"}), on="section", how="left")
    table.to_csv(run / "xfoil_check.csv", index=False)
    print(table.to_string(index=False), flush=True)

    # the figure: polars of three sections (NeuralFoil solid, XFOIL dashed) and the gains with both chains
    fig = plt.figure(figsize=(13, 8))
    grid_spec = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.45, wspace=0.28)
    for k, c in enumerate(("cl", "cd", "cm")):
        ax = fig.add_subplot(grid_spec[0, k])
        for label in SHOWN:
            colour = sections[label][1]
            for code, style in (("NeuralFoil", "-"), ("XFOIL", "--")):
                d = polars[(polars["section"] == label) & (polars["code"] == code)]
                ax.plot(d["alpha"], d[c], style, color=colour, lw=1.8, label=f"{label}, {code}")
        ax.set_title(c.upper())
        ax.set_xlabel("alpha [deg]")
        ax.grid(alpha=0.3)
        if k == 1:
            ax.set_ylim(0.004, 0.016)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.53), ncol=3, frameon=False, fontsize=8.5)
    ax = fig.add_subplot(grid_spec[1, :])
    shown = table[table["section"] != "MC2"]
    x = np.arange(len(shown))
    ax.bar(x - 0.2, shown["gain_neuralfoil [kt]"], 0.4, color="#257de0", label="NPLLT x NeuralFoil (the chain of the searches)")
    ax.bar(x + 0.2, shown["gain_xfoil [kt]"], 0.4, color="#f47230", label="NPLLT x XFOIL")
    ax.set_xticks(x, shown["section"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("gain against MC2 [kt]")
    ax.axhline(0, color="grey", lw=1)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    ax.set_title("Gain on the single-equilibrium nodes, each chain against its own MC2")
    fig.savefig(run / "xfoil_check.png", dpi=130, bbox_inches="tight")
    print(run / "xfoil_check.png", flush=True)
    sys.stdout.flush()
    os._exit(0)
