"""One figure of the best section of an exact ascent run (best.json), at true scale, against MC2 and the best section
of the coupled ascents of 03/12 (as computed at the end of the run, else read from its evaluations). Writes
RUN/section_found.png. Usage, from the folder 02_domaine_convergence:  python results/lhs_run/plot_found_section.py RUN"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import outils_sections as st  # noqa: E402

run = Path(sys.argv[1]).resolve()
best = json.loads((run / "best.json").read_text())
data = st.load(45.0)
old = pd.concat([pd.read_csv(f) for f in glob.glob(str(st.OUT / "coupled_ascent_2026-12-03*" / "evaluations.csv"))])
old = old[np.isfinite(old["gain"]) & (old["cav_margin"] >= -0.02)].sort_values("gain").iloc[-1]
w_old = data.weights[0] + (old[[f"z{j}" for j in range(10)]].to_numpy(float) - data.scores[0]) @ data.B_z
sections = [("MC2", data.weights[0], "grey", "-"),
            ("best of 03/12 (+0.220 kt on this objective)", w_old, "#f47230", "--"),
            (f"exact ascent, iteration {best['iteration']} (+{best['gain']:.3f} kt)", np.array(best["weights"]), "#257de0", "-")]
fig, ax = plt.subplots(figsize=(11, 3.4))
for label, w, colour, style in sections:
    up, lo, _, thick = (a[0] for a in st.shape_of(w))
    ax.plot(np.r_[st.X, st.X[::-1]], np.r_[up, lo[::-1]], style, color=colour, lw=2,
            label=f"{label}: alpha0 {st.alpha0_of(w)[0]:.2f} deg, t/c {100 * thick.max():.1f} %")
ax.set_aspect("equal")
ax.set_xlabel("x / c")
ax.set_ylabel("y / c")
ax.grid(alpha=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=False, fontsize=9)
ax.set_title("Section found by the exact-gradient ascent (true scale), all wind conditions with one equilibrium")
fig.savefig(run / "section_found.png", dpi=130, bbox_inches="tight")
print(run / "section_found.png")
