"""Gain against alpha0 on the free cloud (free_cloud.py) and on the LHS cloud of the Kulfan box, each fitted by a parabola:
share of the gain explained (leave-one-out R2), top of the parabola, spread around it. Adds the free ascents and the
optimum of 04/12. Writes RUN_ROOT/gain_vs_alpha0.html and prints the numbers.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/free_cloud_fit.py RUN_ROOT"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import outils_sections as st  # noqa: E402

BLUE, ORANGE, DARK, GREY = "#2a78d6", "#c2410c", "#1f2933", "#9aa5b1"
root = Path(sys.argv[1])


def parabola(x, y):
    """Least-squares parabola: coefficients, R2, leave-one-out R2, top, spread of the residuals (as the meeting page)."""
    A = np.column_stack([np.ones(len(x)), x, x ** 2])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    h = np.diag(A @ np.linalg.inv(A.T @ A) @ A.T)
    r = y - A @ c
    return c, 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum(), 1 - ((r / (1 - h)) ** 2).mean() / y.var(), -c[1] / (2 * c[2]), r.std()


free = pd.concat([pd.read_csv(f) for f in sorted(root.glob("part*.csv"))])
ok = free[(free["vpp_ok"] == True) & (free["out_of_box"] == 0)]                       # noqa: E712
nodes0 = pd.read_csv(st.OUT / "exact_ascent_2026-12-04" / "nodes.csv").query("id == 0").set_index("node")
prof = pd.read_csv(st.OUT / "profile_profile_v2_nf_llt.csv")
data = st.load(45.0)
prof = prof[prof["node"].isin(nodes0.index) & (prof["converged"] == True) & (prof["section_file"] != data.names[0])].copy()   # noqa: E712
prof = prof[prof.groupby("section_file")["node"].transform("nunique") == len(nodes0)]
prof["part"] = prof["weight"] * (prof["speed"] - prof["node"].map(nodes0["speed"]))
box = prof.groupby("section_file")["part"].sum()
box_a0 = st.alpha0_of(np.array([np.load(st.EFFORTS / f"{n}.npz")["weights"] for n in box.index]))
clouds = {f"free parametrisation ({len(ok)} sections)": (ok["alpha0"].to_numpy(), ok["gain"].to_numpy(), BLUE),
          f"Kulfan box, LHS cloud ({len(box)} sections)": (box_a0, box.to_numpy(), GREY)}
print(f"free cloud: {len(free)} sections computed, {len(ok)} with the VPP converged at every node, {int(free['error'].fillna('').str.len().gt(0).sum())} refused by the chain")
fig = go.Figure()
for label, (a0, g, colour) in clouds.items():
    c, r2, loo, top, spread = parabola(a0, g)
    print(f"{label}: alpha0 {a0.min():.2f} to {a0.max():.2f} deg; parabola explains {100 * r2:.1f} % ({100 * loo:.1f} % leave-one-out), top at alpha0 = {top:.2f} deg "
          f"(gain {np.polyval(c[::-1], top):+.3f} kt), spread around it {spread:.3f} kt; best section {g.max():+.4f} kt at alpha0 {a0[np.argmax(g)]:.2f}")
    grid = np.linspace(a0.min(), a0.max(), 120)
    fig.add_scatter(x=a0, y=g, mode="markers", marker=dict(size=7, color=colour, opacity=0.75), name=label, legendgroup=label,
                    hovertemplate="alpha0 %{x:.2f} deg<br>gain %{y:+.4f} kt<extra></extra>")
    fig.add_scatter(x=grid, y=np.polyval(c[::-1], grid), mode="lines", line=dict(color=colour, width=2), legendgroup=label, showlegend=False,
                    hoverinfo="skip")
for folder, label in ((st.OUT / "free_ascent_2026-12-09_combined", "free ascent from MC2"), (st.OUT / "free_ascent_2026-12-10_from_optimum", "free ascent from the optimum of 04/12")):
    if (folder / "evaluations.csv").exists():
        ev = pd.read_csv(folder / "evaluations.csv")
        path = ev[ev["kind"].isin(["start", "candidate"]) & (ev["accepted"] == True)]                                   # noqa: E712
        fig.add_scatter(x=path["alpha0"], y=path["gain"], mode="lines+markers", line=dict(color=ORANGE, width=2), marker=dict(size=4), name=label,
                        hovertemplate=label + "<br>alpha0 %{x:.2f} deg<br>gain %{y:+.4f} kt<extra></extra>")
ref = json.loads((st.OUT / "exact_ascent_2026-12-04" / "best.json").read_text())
fig.add_scatter(x=[st.alpha0_of(np.array(ref["weights"]))[0]], y=[ref["gain"]], mode="markers", marker=dict(size=13, color=DARK, symbol="diamond"),
                name="optimum of 04/12 (Kulfan box)")
fig.update_xaxes(title_text="zero-lift angle alpha0 [deg]")
fig.update_yaxes(title_text="mean gain over MC2 on the profile [kt]")
fig.update_layout(template="plotly_white", height=560, legend=dict(orientation="h", y=-0.18),
                  title="Gain against alpha0: random sections of the free parametrisation and of the Kulfan box, each with its fitted parabola")
fig.write_html(root / "gain_vs_alpha0.html", include_plotlyjs="cdn")
print("written", root / "gain_vs_alpha0.html")
