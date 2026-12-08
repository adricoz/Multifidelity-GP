"""Meeting page (French): from the cloud of VPP equilibria to the exact gradient of the chain, the constrained ascent,
its checks and how to read the speed gaps. One self-contained HTML (plotly.js, MathJax and the GIF inside: works offline).
Reads only stored results (no chain call). Needs MATHJAX (tex-svg.js of MathJax 3, a single file) given on the command line.
Usage, from the folder 02_domaine_convergence:
  python results/lhs_run/build_reunion_html.py PATH/TO/tex-svg.js   ->  reunion_gradient_exact.html"""
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.polynomial import chebyshev as cheb
from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))
import outils_sections as st  # noqa: E402
from src.section_pca import bernstein_matrix, class_function  # noqa: E402  (cosa, on st's path)

RUN = st.OUT / "exact_ascent_weights_2026-12-08"          # the ascent of the page: ordinary gradient ascent on the 16 weights
STARTS = {"Bout haut du nuage": st.OUT / "exact_ascent_weights_from_high_2026-12-08",     # the ascent of the page from other sections of
          "Bout bas du nuage": st.OUT / "exact_ascent_weights_from_low_2026-12-08"}       # the LHS cloud (launch_exact_ascent_starts.ps1)
RUN_RMS = st.OUT / "exact_ascent_2026-12-04"              # the same ascent with the step measured in mm rms (annex C)
BOX = np.array([(0.0, 8.0), (-1.5, 1.5), (-6.0, 6.0)])   # cant, rake, yaw box of the response surface [deg] (= vpp_multipliers.BOX)
CHORD_MM = 700.0                                         # chord of the C-foil sections [mm] (= section_direction.CHORD_MM)
ANNEX_NODE = 32                                        # the equilibrium shown in the annex (MC2)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b9b9b9"            # categorical slots 1-2 (validated), context grey
BLUE_LIGHT, BLUE_DARK, RED = "#84b9f3", "#1757ac", "#ec4647"
SEQUENTIAL = [[0.0, "#9dc8f7"], [0.5, "#338ced"], [1.0, "#0e3d7e"]]      # one hue, light -> dark
DIVERGING = [[0.0, RED], [0.5, "#efefef"], [1.0, BLUE]]                  # loss - nothing - gain
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
OTHERS = {"exact ascent, step in mm rms (04/12)": "Montée à gradient exact, pas en mm rms (04/12)",
          "ascent 03/12 (finite differences)": "Montée par différences finies (03/12)",
          "night search 02/12": "EGO de nuit, section épaisse (02/12)",
          "EGO in the alpha0 band 03/12": "EGO dans la bande d'α0 (03/12)",
          "COSA best (11/09, Ixx/v >= 0.90)": "COSA du 09/11 (Ixx/v ≥ 0,90)",
          "COSA best with Ixx/v >= 0.95 (11/11)": "COSA du 11/11 (Ixx/v ≥ 0,95)"}


def fr(x, digits=2, sign=False):
    return f"{x:{'+' if sign else ''}.{digits}f}".replace(".", ",").replace("-", "−")


def sci(x, digits=1):
    """French scientific notation in plain text: 5,4·10⁻⁴."""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return f"{mantissa.replace('.', ',')}·10{str(int(exponent)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def style(fig, height, x_title, y_title, legend=False):
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=28 if legend else 12, b=54), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family=FONT, size=13, color=INK2), showlegend=legend, hovermode="closest",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=INK2, size=12)),
                      hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK, family=FONT, size=12)))
    for axis, title in ((fig.update_xaxes, x_title), (fig.update_yaxes, y_title)):
        axis(title_text=title, title_font=dict(color=INK2, size=13), gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=AXIS,
             ticks="outside", tickcolor=AXIS, ticklen=4, tickfont=dict(color=INK2, size=12))
    return fig


def div(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False, "responsive": True})


def note(fig, x, y, text, ax=0, ay=-28, anchor="center"):
    fig.add_annotation(x=x, y=y, text=text, showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=AXIS, ax=ax, ay=ay,
                       font=dict(color=INK, size=12, family=FONT), xanchor=anchor, bgcolor="rgba(255,255,255,0.85)")


def parabola(x, y):
    """Least-squares parabola: coefficients, R2, leave-one-out R2, top."""
    A = np.column_stack([np.ones(len(x)), x, x ** 2])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    h = np.diag(A @ np.linalg.inv(A.T @ A) @ A.T)
    r2 = 1 - ((y - A @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    loo = 1 - (((y - A @ c) / (1 - h)) ** 2).mean() / y.var()
    return c, r2, loo, -c[1] / (2 * c[2])


def ascent_path(run):
    """The accepted sections of an exact ascent, in order, with the true distance from MC2 [mm rms] and the elapsed minutes."""
    ev = pd.read_csv(run / "evaluations.csv")
    path = ev[ev["kind"].isin(["start", "candidate"]) & (ev["accepted"] == True)].sort_values("iteration").reset_index(drop=True)  # noqa: E712
    if "rms_mm" in path:                                   # --metric weights: distance_mm is in units of the weight norm
        path["distance_mm"] = path["rms_mm"]
    stamps = pd.to_datetime([line[:19] for line in (run / "ascent.log").read_text(encoding="utf-8").splitlines() if " start: " in line or " iteration " in line])
    log = (run / "ascent.log").read_text(encoding="utf-8")
    path.attrs["end"] = "convergée" if "-> converged" in log else "limite de temps" if " end: " in log else "interrompue"
    return path, (stamps[-1] - stamps[0]).total_seconds() / 60


def section_distances(x, upper, lower, n):
    """Five distances between two sections of n Kulfan weights per face: {French label: M}, |dw|^2 = dw^T M dw.
    x (p,): fine chordwise grid, upper / lower (p,): the reference section, which the last two distances need."""
    faces = lambda gu, gl: np.block([[gu, np.zeros_like(gu)], [np.zeros_like(gu), gl]]) / 2          # noqa: E731

    def gram(weight, xs=x, measure=None):
        s = class_function(xs)[:, None] * bernstein_matrix(xs, n)
        return np.trapz(s[:, :, None] * s[:, None, :] * weight[:, None, None], xs if measure is None else measure, axis=0)

    g_x = gram(np.ones_like(x))
    theta = np.linspace(0, np.pi, 4001)                                    # x = (1 - cos theta) / 2: the two edges weigh more
    g_theta = gram(np.ones_like(theta), (1 - np.cos(theta)) / 2, theta) / np.pi
    cos_u, cos_l = (1 / np.sqrt(1 + np.gradient(y, x) ** 2) for y in (upper, lower))         # dn = dy cos(phi), ds = dx / cos(phi)
    g_thick = gram(1 / (upper - lower)[1:-1] ** 2, x[1:-1])                # interior points: 0 / 0 at the leading edge
    return {"<b>mm rms</b>&nbsp;: rms de $\\delta y$, uniforme en $x$ (la montée du 04/12)": faces(g_x, g_x),
            "rms du déplacement <b>normal</b> à la surface, le long de l'arc":
                faces(gram(cos_u) / np.trapz(1 / cos_u, x), gram(cos_l) / np.trapz(1 / cos_l, x)),
            "rms de $\\delta y$, uniforme en $\\theta$ avec $x = (1-\\cos\\theta)/2$&nbsp;: les deux bords pèsent plus": faces(g_theta, g_theta),
            f"<b>Celle de la page</b>&nbsp;: somme des carrés des {2 * n} changements de poids": np.eye(2 * n),
            "rms de $\\delta y$ / épaisseur locale de MC2 (sans dimension)&nbsp;: 1 mm compte plus là où la section est mince":
                faces(g_thick, g_thick)}


def main():
    mathjax = Path(sys.argv[1]).read_text(encoding="utf-8")
    data = st.load(45.0)
    a0_mc2 = float(data.alpha0[0])
    N = {}                                                      # the numbers quoted in the text

    # --- figure 1: the cloud of equilibria, wind 6 to 15 kt every knot ----------------------------------------------
    f1, labels3d = go.Figure(), []
    for tws in map(float, range(6, 16)):
        rows, dv, d = st.speeds_at(data, tws)
        f1.add_scatter3d(x=d["cant"], y=d["rake"], z=d["yaw"], mode="markers", name=f"vent {tws:g} nœuds",
                         marker=dict(size=2.6, color=data.alpha0[rows], colorscale=SEQUENTIAL, cmin=-6.8, cmax=-1.3, showscale=tws == 15.0,
                                     colorbar=dict(title=dict(text="α0 [°]", font=dict(color=INK2)), len=0.6, thickness=12, tickfont=dict(color=INK2))),
                         customdata=np.column_stack([data.alpha0[rows], d["speed"]]),
                         hovertemplate=f"vent {tws:g} nœuds<br>α0 %{{customdata[0]:.2f}}°<br>cant %{{x:.2f}}°, rake %{{y:.2f}}°, yaw %{{z:.2f}}°"
                                       "<br>vitesse %{customdata[1]:.2f} nœuds<extra></extra>")
        if tws % 2 == 0 or tws == 15.0:                         # one label in two: the low-wind clouds are close in cant
            labels3d.append(dict(x=float(d["cant"].mean()), y=float(d["rake"].max()), z=float(d["yaw"].max()) + 0.15, text=f"{tws:g} nœuds",
                                 showarrow=False, yshift=12, font=dict(color=INK, size=12, family=FONT)))
        m = data.mc2_runs.loc[tws]
        f1.add_scatter3d(x=[m["cant"]], y=[m["rake"]], z=[m["yaw"]], mode="markers", marker=dict(size=5, color=INK, symbol="diamond"),
                         hovertemplate=f"MC2, vent {tws:g} nœuds<extra></extra>")
    axis3 = dict(backgroundcolor="white", gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK2, size=11),
                 title_font=dict(color=INK2, size=12))
    f1.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white", showlegend=False, font=dict(family=FONT, color=INK2),
                     scene=dict(xaxis=dict(title="cant [°]", **axis3), yaxis=dict(title="rake [°]", **axis3), zaxis=dict(title="yaw [°]", **axis3),
                                aspectmode="manual", aspectratio=dict(x=1.5, y=0.9, z=1.1), annotations=labels3d,
                                camera=dict(eye=dict(x=1.75, y=-2.0, z=0.6), center=dict(x=0, y=0, z=-0.12))),
                     hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK, family=FONT, size=12)))

    # --- figure 1b: Spearman between two wind speeds, on the pair of wind speeds whose orders differ the most -------
    yaws = {}
    for tws in sorted(data.runs["tws"].unique()):
        rows_t, _, d_t = st.speeds_at(data, tws)
        yaws[tws] = pd.Series(d_t["yaw"].to_numpy(), index=[data.names[r] for r in rows_t])
    pairs = [(t1, t2) for i, t1 in enumerate(yaws) for t2 in list(yaws)[i + 1:]]
    t1, t2 = min(pairs, key=lambda p: yaws[p[0]].corr(yaws[p[1]], method="spearman"))
    ranks = pd.concat([yaws[t1], yaws[t2]], axis=1, join="inner").rank()
    d_rank = (ranks.iloc[:, 0] - ranks.iloc[:, 1]).to_numpy()
    n_r = len(ranks)
    rho_r = 1 - 6 * (d_rank ** 2).sum() / (n_r * (n_r ** 2 - 1))
    assert ranks.nunique().min() == n_r, "ties in the yaws: the formula of the page is no longer exact"
    assert abs(rho_r - yaws[t1].corr(yaws[t2], method="spearman")) < 1e-12
    N.update(rk_t1=fr(t1, 0), rk_t2=fr(t2, 0), rk_n=f"{n_r:d}", rk_rho=fr(rho_r, 5), rk_med=f"{np.median(np.abs(d_rank)):.0f}",
             rk_rms=fr(np.sqrt((d_rank ** 2).mean()), 1), rk_max=f"{np.abs(d_rank).max():.0f}",
             rk_10=f"{100 * (np.abs(d_rank) <= 10).mean():.0f}", rk_random=f"{np.sqrt((n_r ** 2 - 1) / 6):.0f}", rk_speeds=str(len(yaws)))
    f1b = go.Figure()
    f1b.add_scatter(x=[1, n_r], y=[1, n_r], mode="lines", line=dict(color=AXIS, width=1), hoverinfo="skip")
    f1b.add_scatter(x=ranks.iloc[:, 0], y=ranks.iloc[:, 1], mode="markers", marker=dict(size=4, color=BLUE, opacity=0.6),
                    customdata=np.abs(d_rank), hovertemplate=f"rang à {t1:g} nœuds %{{x:.0f}}<br>rang à {t2:g} nœuds %{{y:.0f}}"
                                                              "<br>déplacement %{customdata:.0f} places<extra></extra>")
    style(f1b, 420, f"rang du yaw d'équilibre à {t1:g} nœuds", f"rang du yaw d'équilibre à {t2:g} nœuds")
    f1b.update_xaxes(range=[0, n_r + 5]).update_yaxes(range=[0, n_r + 5])

    # --- figure 2: one condition (TWA 45, 14 kt): yaw and speed against alpha0 --------------------------------------
    rows, dv, d = st.speeds_at(data, 14.0)
    a0, yaw = data.alpha0[rows], d["yaw"].to_numpy()
    line = np.polyfit(a0, yaw, 1)
    N["r2_yaw"] = 100 * (1 - ((yaw - np.polyval(line, a0)) ** 2).sum() / ((yaw - yaw.mean()) ** 2).sum())
    N["yaw_sd"], N["yaw_res_sd"] = yaw.std(), (yaw - np.polyval(line, a0)).std()
    assert abs(1 - N["r2_yaw"] / 100 - (N["yaw_res_sd"] / N["yaw_sd"]) ** 2) < 1e-12      # annex B: residual = sqrt(1 - R2) x spread
    assert abs(100 * np.corrcoef(a0, yaw)[0, 1] ** 2 - N["r2_yaw"]) < 1e-9               # annex B: one straight line, R2 = r^2
    N["slope_yaw"] = line[0]
    grid = np.linspace(a0.min(), a0.max(), 80)
    mc2_14 = data.mc2_runs.loc[14.0]
    f2a = go.Figure()
    f2a.add_scatter(x=a0, y=yaw, mode="markers", marker=dict(size=5, color=GREY, opacity=0.55), name="1 000 sections",
                    hovertemplate="α0 %{x:.2f}°<br>yaw d'équilibre %{y:.2f}°<extra></extra>")
    f2a.add_scatter(x=grid, y=np.polyval(line, grid), mode="lines", line=dict(color=BLUE, width=2), name="droite ajustée", hoverinfo="skip")
    f2a.add_scatter(x=[a0_mc2], y=[mc2_14["yaw"]], mode="markers", marker=dict(size=11, color=INK, symbol="diamond", line=dict(color="white", width=2)),
                    name="MC2", hovertemplate="MC2<br>α0 %{x:.2f}°<br>yaw %{y:.2f}°<extra></extra>")
    note(f2a, a0_mc2, mc2_14["yaw"], "MC2", ax=-30, ay=-26)
    style(f2a, 360, "α0 [°]", "yaw d'équilibre [°]", legend=True)
    # the Fourier modes of the camber line (K) and of the thickness (B): which one, alone, follows the yaw?
    modes = st.modes_of(data.weights[rows])
    mode_names = {**{f"K{n}": f"Cambrure, mode {n}" for n in range(1, 6)}, **{f"B{n}": f"Épaisseur, mode {n}" for n in range(1, 6)}}
    mode_names["K1"] = "Cambrure, mode 1 (= α0)"

    def explained(columns):
        A = np.column_stack([np.ones(len(yaw)), modes[columns].to_numpy()])
        return 100 * (1 - ((yaw - A @ np.linalg.lstsq(A, yaw, rcond=None)[0]) ** 2).sum() / ((yaw - yaw.mean()) ** 2).sum())

    alone = {k: explained([k]) for k in mode_names}
    N.update(r2_k3=alone["K3"], k3_adds=explained(["K1", "K3"]) - alone["K1"], r2_all=explained(list(mode_names)), n14=len(yaw), yaw_extent=float(np.ptp(yaw)),
             cant_extent=float(np.ptp(d["cant"])), rake_extent=float(np.ptp(d["rake"])))
    keys = list(mode_names)[::-1]
    f2m = go.Figure(go.Bar(x=[alone[k] for k in keys], y=[mode_names[k] for k in keys], orientation="h", width=0.55,
                           marker=dict(color=[BLUE if k == "K1" else GREY for k in keys], cornerradius=4),
                           hovertemplate="%{y}<br>%{x:.1f} % du yaw expliqués<extra></extra>"))
    for k in ("K1", "K3"):
        f2m.add_annotation(x=alone[k], y=mode_names[k], text=f"{fr(alone[k], 0)} %", showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=INK, size=12, family=FONT))
    style(f2m, 340, "part du yaw d'équilibre expliquée par le mode seul [%]", None)
    f2m.update_layout(margin=dict(l=190, r=30, t=10, b=54))
    f2m.update_xaxes(range=[0, 105])
    f2m.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=12.5))
    c14, r2_14, _, top14 = parabola(a0, dv)
    N["top14"], N["r2_v14"], N["best14"] = top14, 100 * r2_14, dv.max()
    f2b = go.Figure()
    f2b.add_scatter(x=a0, y=dv, mode="markers", marker=dict(size=5, color=GREY, opacity=0.55), name="1 000 sections",
                    hovertemplate="α0 %{x:.2f}°<br>vitesse vs MC2 %{y:+.3f} nœud<extra></extra>")
    f2b.add_scatter(x=grid, y=np.polyval(c14[::-1], grid), mode="lines", line=dict(color=BLUE, width=2), name="parabole ajustée", hoverinfo="skip")
    f2b.add_scatter(x=[a0_mc2], y=[0.0], mode="markers", marker=dict(size=11, color=INK, symbol="diamond", line=dict(color="white", width=2)),
                    name="MC2", hovertemplate="MC2<extra></extra>")
    note(f2b, a0_mc2, 0.0, "MC2", ax=34, ay=-22)
    style(f2b, 360, "α0 [°]", "vitesse par rapport à MC2 [nœud]", legend=True)
    # does the alpha0 order hold at every wind speed, upwind (TWA 45) and on the beam (TWA 90)? Spearman = rank correlation
    f2r, R = go.Figure(), {}
    for twa, color, name, shift in ((45.0, BLUE, "au près, TWA 45°", -16), (90.0, ORANGE, "au travers, TWA 90°", 16)):
        dt = data if twa == 45.0 else st.load(twa)
        speeds, yaw_at, rho, r2, slope = sorted(dt.runs["tws"].unique()), {}, [], [], []
        for tws in speeds:
            rows_t, _, d_t = st.speeds_at(dt, tws)
            y = yaw_at[tws] = pd.Series(d_t["yaw"].to_numpy(), index=[dt.names[r] for r in rows_t])
            a = pd.Series(dt.alpha0[rows_t], index=y.index)
            rho.append(a.corr(y, method="spearman"))
            r2.append(100 * a.corr(y) ** 2)
            slope.append(np.polyfit(a, y, 1)[0])
        order = min(yaw_at[t1].corr(yaw_at[t2], method="spearman") for i, t1 in enumerate(speeds) for t2 in speeds[i + 1:])
        R[twa] = dict(rho=rho, slope=slope, order=order, yaw14=yaw_at[14.0], n=min(len(y) for y in yaw_at.values()))
        f2r.add_scatter(x=speeds, y=rho, mode="lines+markers", name=name, line=dict(color=color, width=2),
                        marker=dict(size=8, color=color, line=dict(color="white", width=2)), customdata=np.column_stack([r2, slope]),
                        hovertemplate=f"{name}<br>vent %{{x:g}} nœuds<br>corrélation de rang %{{y:.4f}}<br>R² de la droite %{{customdata[0]:.1f}} %"
                                      "<br>pente %{customdata[1]:.2f} °/°<extra></extra>")
        f2r.add_annotation(x=speeds[-1], y=rho[-1], text=name, showarrow=False, xanchor="right", yshift=shift, font=dict(color=INK, size=12, family=FONT))
    style(f2r, 330, "vitesse du vent réel TWS [nœud]", "corrélation de rang α0 ↔ yaw", legend=True)
    f2r.update_yaxes(range=[0.9, 1.0], dtick=0.02)
    floor3 = lambda x: np.floor(1000 * x) / 1000                                         # noqa: E731  (quoted as a lower bound)
    N.update(n_rank=min(r["n"] for r in R.values()), order45=floor3(R[45.0]["order"]), order_min=floor3(min(r["order"] for r in R.values())),
             order_twa=R[45.0]["yaw14"].corr(R[90.0]["yaw14"], method="spearman"),
             **{f"{k}{t:.0f}_{e}": f(R[t][k]) for t in R for k in ("rho", "slope") for e, f in (("lo", min), ("hi", max))})

    # --- figure 3: the whole profile (the 36 conditions of the ascent's objective) ----------------------------------
    nodes = pd.read_csv(RUN / "nodes.csv")
    start = nodes[nodes["id"] == 0].set_index("node")
    (path, minutes), (path_rms, minutes_rms) = ascent_path(RUN), ascent_path(RUN_RMS)
    starts = {label: ascent_path(folder) for label, folder in STARTS.items() if (folder / "evaluations.csv").exists()}
    ev_all = pd.read_csv(RUN / "evaluations.csv")
    ev_all = ev_all[ev_all["iteration"] > 0]                                # every candidate of the ascent, accepted or not
    last = nodes[nodes["id"] == int(path["id"].iloc[-1])].set_index("node").loc[start.index]
    prof = pd.read_csv(st.OUT / "profile_profile_v2_nf_llt.csv")
    prof = prof[prof["node"].isin(start.index) & (prof["converged"] == True) & (prof["section_file"] != data.names[0])].copy()  # noqa: E712
    prof = prof[prof.groupby("section_file")["node"].transform("nunique") == len(start)]
    prof["part"] = prof["weight"] * (prof["speed"] - prof["node"].map(start["speed"]))
    cloud = prof.groupby("section_file")["part"].sum()
    cloud_a0 = st.alpha0_of(np.array([np.load(st.EFFORTS / f"{n}.npz")["weights"] for n in cloud.index]))
    c36, r2_36, loo36, top36 = parabola(cloud_a0, cloud.to_numpy())
    N.update(n_cloud=len(cloud), r2_cloud=100 * loo36, r2_cloud_fit=100 * r2_36, top_cloud=top36, spread=float(np.std(cloud.to_numpy() - np.polyval(c36[::-1], cloud_a0))),
             best_cloud=float(cloud.max()), weight_sum=float(start["weight"].sum()), n_nodes=len(start))
    grid = np.linspace(cloud_a0.min(), cloud_a0.max(), 80)

    def profile_figure(with_path):
        fig = go.Figure()
        fig.add_scatter(x=cloud_a0, y=cloud, mode="markers", marker=dict(size=7, color=GREY, opacity=0.7), name=f"{len(cloud)} sections au hasard",
                        hovertemplate="section au hasard<br>α0 %{x:.2f}°<br>gain moyen %{y:+.3f} nœud<extra></extra>")
        fig.add_scatter(x=grid, y=np.polyval(c36[::-1], grid), mode="lines", line=dict(color=GREY if with_path else BLUE, width=2),
                        name="parabole ajustée", hoverinfo="skip")
        if with_path:
            fig.add_scatter(x=path_rms["alpha0"], y=path_rms["gain"], mode="lines", line=dict(color=BLUE_LIGHT, width=2, dash="dot"),
                            name="même montée, pas mesuré en mm rms", customdata=path_rms["iteration"],
                            hovertemplate="pas en mm rms, itération %{customdata}<br>α0 %{x:.2f}°<br>gain %{y:+.4f} nœud<extra></extra>")
            for k, (label, (p, _)) in enumerate(starts.items()):
                fig.add_scatter(x=p["alpha0"], y=p["gain"], mode="lines+markers", line=dict(color=BLUE_DARK, width=2, dash="dash"),
                                marker=dict(size=5, color=BLUE_DARK), name="même montée, autres départs", legendgroup="starts", showlegend=k == 0,
                                customdata=p["iteration"],
                                hovertemplate=label + ", itération %{customdata}<br>α0 %{x:.2f}°<br>gain %{y:+.4f} nœud<extra></extra>")
                note(fig, p["alpha0"][0], p["gain"][0], "autre départ", ax=40, ay=30)
            fig.add_scatter(x=path["alpha0"], y=path["gain"], mode="lines+markers", line=dict(color=BLUE, width=2), name="montée à gradient exact",
                            marker=dict(size=7, color=BLUE, line=dict(color="white", width=1)), customdata=path["iteration"],
                            hovertemplate="itération %{customdata}<br>α0 %{x:.2f}°<br>gain %{y:+.4f} nœud<extra></extra>")
            compared = pd.read_csv(RUN / "sections_compared.csv").set_index("section").loc[list(OTHERS)]
            fig.add_scatter(x=compared["alpha0 [deg]"], y=compared["gain [kt]"], mode="markers", name="autres recherches, même objectif",
                            marker=dict(size=10, color=ORANGE, symbol="diamond", line=dict(color="white", width=2)), text=list(OTHERS.values()),
                            hovertemplate="%{text}<br>α0 %{x:.2f}°<br>gain %{y:+.4f} nœud<extra></extra>")
            note(fig, path["alpha0"].iloc[-1], path["gain"].iloc[-1], f"arrivée : {fr(path['gain'].iloc[-1], 3, True)} nœud", ax=70, ay=-18)
            note(fig, path["alpha0"][1], path["gain"][1], f"1er pas : {fr(path['distance_mm'][1], 1)} mm", ax=46, ay=34)
        else:
            note(fig, top36, float(np.polyval(c36[::-1], top36)), f"sommet : {fr(top36, 1)}°", ay=-30)
        fig.add_scatter(x=[a0_mc2], y=[0.0], mode="markers", marker=dict(size=11, color=INK, symbol="diamond", line=dict(color="white", width=2)),
                        name="MC2", hovertemplate="MC2<br>α0 %{x:.2f}°<extra></extra>")
        note(fig, a0_mc2, 0.0, "MC2", ax=-28, ay=-22)
        return style(fig, 420, "α0 [°]", "gain moyen sur le profil [nœud]", legend=True)

    f3, f5 = profile_figure(False), profile_figure(True)

    # --- figure 6: the slopes along the ascent -----------------------------------------------------------------------
    grads = [np.load(f) for f in sorted(RUN.glob("gradients_*.npz"))]
    found = {int(i): (g, r) for p in grads for i, g, r in zip(p["ids"], p["g"], p["r"])}
    g_norm = np.array([np.linalg.norm(found[i][0]) for i in path["id"]])
    r_norm = np.array([np.linalg.norm(found[i][1]) for i in path["id"]])
    f6 = go.Figure()
    for values, colour, name in ((g_norm, BLUE, "gradient (sans contrainte)"), (r_norm, ORANGE, "pente admissible (contraintes retirées)")):
        f6.add_scatter(x=path["iteration"], y=values, mode="lines+markers", line=dict(color=colour, width=2), marker=dict(size=6, color=colour),
                       name=name, hovertemplate="itération %{x}<br>%{y:.2e} nœud/mm<extra>" + name + "</extra>")
    last_it = int(path["iteration"].iloc[-1])
    note(f6, last_it, np.log10(g_norm[-1]), f"{fr(g_norm[-1], 3)} : bloqué par les contraintes", ax=-90, ay=-22)
    note(f6, last_it, np.log10(r_norm[-1]), f"{sci(r_norm[-1])} : {fr(100 * r_norm[-1] / g_norm[0], 1)} % du départ", ax=-70, ay=26)
    style(f6, 300, "itération", "pente [nœud par mm]", legend=True)
    f6.update_yaxes(type="log", dtick=1)
    N.update(g0=g_norm[0], g_end=g_norm[-1], r_end=r_norm[-1], gain=float(path["gain"].iloc[-1]), gain5=float(path["gain"][5]),
             a0_end=float(path["alpha0"].iloc[-1]), a0_5=float(path["alpha0"][5]), iterations=int(path["iteration"].iloc[-1]),
             distance=float(path["distance_mm"].iloc[-1]))

    # --- section 6: the first step of the ascent, as exact_ascent.py built it -----------------------------------------
    weight_cols = [f"w{j}" for j in range(16)]
    first, w_mc2 = path.iloc[1], path.iloc[0][weight_cols].to_numpy(float)
    w1 = first[weight_cols].to_numpy(float)
    unit = np.linalg.norm(w1 - w_mc2) / float(first["step_mm"])          # weight norm of one length unit of the run (exact_ascent.WEIGHT_UNIT)
    sd = json.loads((st.OUT / "section_direction.json").read_text())     # the exact gradient at MC2 (section_direction.py)
    g_norm_w = float(np.linalg.norm(sd["gradient_w"]))                   # kt per unit weight
    domain = data.family.domain
    margin = (domain.g @ w1 - domain.h) / np.linalg.norm(domain.g, axis=1)
    active = pd.Series(np.asarray(domain.row_names)[margin < 1e-9]).value_counts()
    at_bound = np.where(np.minimum(w1 - domain.box_lower, domain.box_upper - w1) < 1e-9)[0]
    assert len(at_bound) == active.get("kulfan_box", 0), "the box of the domain is not the bounds read here"
    rule_names = {"kulfan_box": "bornes de la boîte de Kulfan", "crossing": "règles de non-croisement", "leading_edge": "règles de bord d'attaque"}
    faces_fr = [", ".join(str(j % 8 + 1) for j in at_bound if (j < 8) == upper) for upper in (True, False)]
    stiff_active = bool(first["ixxv_ratio"] - 1 < 1e-6)
    active_fr = [f"{n} {rule_names[k]}" + (f" (extrados&nbsp;: poids {faces_fr[0] or 'aucun'}&nbsp;; intrados&nbsp;: poids {faces_fr[1] or 'aucun'})"
                                            if k == "kulfan_box" else "") for k, n in active.items()] + ["la raideur $I_{xx}/v$"] * stiff_active
    radii = unit * path["radius_mm"].dropna().to_numpy()
    N.update(step1_radius=unit * float(first["radius_mm"]), step1_pred=float(first["predicted"]), step1_real=float(first["gain"]), step1_rho=float(first["rho"]),
             step1_free=7 / 8 * g_norm_w * unit * float(first["radius_mm"]),      # B0 = |g| / (4 t0) I: m(t0 g / |g|) = 7/8 |g| t0
             step1_a0=float(first["alpha0"]) - a0_mc2, step1_mm=float(first["distance_mm"]), g_norm_w=g_norm_w, radius_max=float(radii.max()),
             radius_steps=int(np.argmax(radii)) + 1, eta0=unit * float(first["radius_mm"]) / g_norm_w, refused=int((ev_all["accepted"] == False).sum()),  # noqa: E712
             step1_active=" et ".join(active_fr) or "aucune")

    # --- annex C: the same exact gradient at MC2 (section_direction.py), measured with five distances ----------------
    geo = np.load(st.OUT / "section_direction.npz")
    g_w, a_w = np.array(sd["gradient_w"]), np.array(sd["alpha0_gradient_w"])        # kt, deg per unit Kulfan weight
    assert abs(np.sqrt(g_w @ np.linalg.solve(geo["M"], g_w)) / CHORD_MM - sd["steepest_kt_per_mm"]) < 1e-12
    distances = section_distances(geo["x"], geo["mc2"], geo["mc2_lower"], len(g_w) // 2)
    assert np.abs(next(iter(distances.values())) - geo["M"]).max() < 1e-6, "the first distance is not the mm rms of the 04/12 ascent"
    page_label = next(k for k in distances if "Celle de la page" in k)
    distances = {page_label: distances[page_label], **distances}            # the page's distance first
    M_page = distances[page_label]
    assert abs(sd["steepest_kt_per_mm"] - N["g0"]) < 1e-6, "section_direction.json is not the gradient of the ascent's start"
    steep_page, dist_rows, shares = np.linalg.solve(M_page, g_w), "", []
    for label, M in distances.items():
        steep, a_dir = np.linalg.solve(M, g_w), np.linalg.solve(M, a_w)
        shares.append(100 * (g_w @ a_dir) ** 2 / ((g_w @ steep) * (a_w @ a_dir)))    # squared cosine of the two gradients
        same = 100 * steep @ M_page @ steep_page / np.sqrt((steep @ M_page @ steep) * (steep_page @ M_page @ steep_page))
        dist_rows += f"<tr><td>{label}</td><td>{fr(shares[-1], 0)} %</td><td>{fr(same, 1 if same > 95 else 0)} %</td></tr>"
    assert abs(shares[1] - 100 * sd["cosine_gain_alpha0"] ** 2) < 1e-3
    N.update(a0_share=shares[0], a0_share_rms=shares[1], a0_share_lo=min(shares), a0_share_hi=max(shares),
             slope_a0=sd["gain_along_alpha0_kt_per_mm"], slope_rest=sd["gain_at_fixed_alpha0_kt_per_mm"])
    # annex C.1: the steepest deformation itself, in mm of face displacement per mm rms
    steep = geo["shape_steepest"].reshape(2, -1)                             # (upper, lower) on the grid x
    peak = np.abs(steep).argmax(axis=1)
    assert np.prod(steep[[0, 1], peak]) > 0 and np.ptp(geo["x"][peak]) < 0.02, "the two faces no longer move together at one place"
    fc = go.Figure()
    for y, colour, name in zip(steep, (BLUE, ORANGE), ("extrados", "intrados")):
        fc.add_scatter(x=100 * geo["x"][::10], y=y[::10], mode="lines", line=dict(color=colour, width=2), name=name,
                       hovertemplate=name + "<br>%{x:.0f} % de la corde<br>%{y:+.2f} mm<extra></extra>")
    style(fc, 300, "position sur la corde [%]", "déplacement de la face [mm]", legend=True)
    N.update(steep_up=float(np.abs(steep[0]).max()), steep_lo=float(np.abs(steep[1]).max()), steep_x=float(100 * geo["x"][peak].mean()),
             steep_front=float(np.abs(steep[:, geo["x"] <= 0.7]).max()), a0_rise=N["a0_end"] - a0_mc2,
             **{f"n_{k}": int(n) for k, n in pd.Series(np.asarray(domain.row_names)).value_counts().items()})
    assert {"n_kulfan_box", "n_crossing", "n_leading_edge"} <= set(N) and len(domain.row_names) == N["n_kulfan_box"] + N["n_crossing"] + N["n_leading_edge"]

    # --- figure 7: NeuralFoil -> XFOIL, one row per section ---------------------------------------------------------
    xf = pd.read_csv(RUN / "xfoil_check.csv").set_index("section")
    labels = {"exact ascent (now)": "Montée à gradient exact (08/12)", **OTHERS}
    xf = xf.loc[list(labels)].sort_values("gain_xfoil [kt]")
    f7 = go.Figure()
    for name, row in xf.iterrows():
        f7.add_scatter(x=[row["gain_neuralfoil [kt]"], row["gain_xfoil [kt]"]], y=[labels[name]] * 2, mode="lines", line=dict(color=AXIS, width=2),
                       showlegend=False, hoverinfo="skip")
    for column, colour, name in (("gain_neuralfoil [kt]", BLUE_LIGHT, "NeuralFoil"), ("gain_xfoil [kt]", BLUE_DARK, "XFOIL")):
        f7.add_scatter(x=xf[column], y=[labels[n] for n in xf.index], mode="markers", name=name,
                       marker=dict(size=12, color=colour, line=dict(color="white", width=2)),
                       hovertemplate="%{y}<br>" + name + " : %{x:+.4f} nœud<extra></extra>")
    for name, row in xf.iterrows():
        right = max(row["gain_neuralfoil [kt]"], row["gain_xfoil [kt]"])
        f7.add_annotation(x=right, y=labels[name], text=f"XFOIL {fr(row['gain_xfoil [kt]'], 3, True)}", showarrow=False, xanchor="left", xshift=12,
                          font=dict(color=INK, size=12, family=FONT))
    style(f7, 330, "gain moyen sur le profil [nœud], chaque code contre sa propre MC2", None, legend=True)
    f7.update_layout(margin=dict(l=290, r=30, t=28, b=54))
    f7.update_xaxes(range=[0.18, 0.243])
    f7.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=12.5))
    N.update(xf_exact=float(xf.loc["exact ascent (now)", "gain_xfoil [kt]"]), xf_night=float(xf.loc["night search 02/12", "gain_xfoil [kt]"]),
             nf_night=float(xf.loc["night search 02/12", "gain_neuralfoil [kt]"]))

    # --- section 7 a: the KKT certificate of the final section (kkt_certificate.py RUN) ---------------------------------
    kkt = json.loads((RUN / "kkt_certificate.json").read_text())
    lam = kkt["lambda"]
    kinds = pd.Series([k.split(" #")[0] for k in lam]).value_counts()
    stiff_lam = next((v for k, v in lam.items() if k.startswith("Ixx/v")), None)
    blocking = ["$I_{xx}/v$"] * (stiff_lam is not None) + [f"<b>{n} {rule_names[k]}</b>" for k, n in kinds.items() if k in rule_names]
    fd = kkt["fd_slope_along_r_kt_per_mm"]
    steps_fd = sorted(fd, key=float, reverse=True)
    r_exact = float(np.linalg.norm(found[int(path["id"].iloc[-1])][1]))
    N.update(kkt_blocking=" et ".join(blocking), kkt_box_price=float(pd.read_csv(RUN / "kkt_active.csv")["gain_if_10pct_wider_kt"].sum()),
             kkt_stiff_price=0.01 * stiff_lam if stiff_lam is not None else 0.0, kkt_r=r_exact,
             kkt_fd_ratio=(fd[steps_fd[0]] - r_exact) / (fd[steps_fd[1]] - r_exact))

    # --- annex C: the two ascents side by side (same problem, the step measured two ways) ------------------------------
    xf_all = pd.read_csv(RUN / "xfoil_check.csv").set_index("section")["gain_xfoil [kt]"]
    w_end, w_end_rms = path.iloc[-1][weight_cols].to_numpy(float), path_rms.iloc[-1][weight_cols].to_numpy(float)
    gap = w_end - w_end_rms
    faces_gap = [CHORD_MM * (a[0] - b[0]) for a, b in zip(st.shape_of(w_end)[:2], st.shape_of(w_end_rms)[:2])]
    cmp_rows = ""
    for label, pth, mins, key in (("<b>Somme des carrés des poids</b> (la page)", path, minutes, "exact ascent (now)"),
                                  ("mm rms (04/12)", path_rms, minutes_rms, "exact ascent, step in mm rms (04/12)")):
        cmp_rows += (f"<tr><td>{label}</td><td>{fr(pth['gain'][1], 3, True)}</td><td>{fr(pth['gain'][5], 3, True)}</td><td>{fr(pth['gain'].iloc[-1], 4, True)}</td>"
                     f"<td>{int(pth['iteration'].iloc[-1])}</td><td>{fr(mins, 0)}&nbsp;min</td><td>{fr(pth['alpha0'].iloc[-1], 2)}°</td>"
                     f"<td>{fr(pth['distance_mm'].iloc[-1], 1)} mm</td><td>{fr(xf_all[key], 3, True)}</td></tr>")
    # section 7 d: the same ascent from other sections of the cloud
    tc = lambda w: 100 * float(st.shape_of(w)[3].max())                                                 # noqa: E731

    def start_row(label, p, mins):
        w_last = p.iloc[-1][weight_cols].to_numpy(float)
        away = w_end - w_last
        far = "—" if p is path else f"{fr(CHORD_MM * np.sqrt(away @ geo['M'] @ away), 1)} mm"
        return (f"<tr><td>{label}</td><td>{fr(p['alpha0'][0], 2)}°</td><td>{fr(p['gain'][0], 3, True)}</td><td>{fr(p['gain'].iloc[-1], 4, True)}</td>"
                f"<td>{fr(p['alpha0'].iloc[-1], 2)}°</td><td>{fr(tc(w_last), 1)} %</td><td>{fr(p['ixxv_ratio'].iloc[-1], 3)}</td>"
                f"<td>{int(p['iteration'].iloc[-1])}</td><td>{fr(mins, 0)}&nbsp;min</td><td>{p.attrs['end']}</td><td>{far}</td></tr>")

    hi_rows = start_row("<b>MC2</b> (la page)", path, minutes) + "".join(start_row(label, p, m) for label, (p, m) in starts.items())
    finals = [float(p["gain"].iloc[-1]) for p, _ in starts.values()] + [float(path["gain"].iloc[-1])]
    rms_mm = lambda dw: float(CHORD_MM * np.sqrt(dw @ geo["M"] @ dw))                                    # noqa: E731
    at_bounds = lambda w: set(np.where(np.minimum(w - domain.box_lower, domain.box_upper - w) < 1e-9)[0])   # noqa: E731
    ends = {"la page": w_end, "mm rms": w_end_rms, **{label: p.iloc[-1][weight_cols].to_numpy(float) for label, (p, _) in starts.items()}}
    starts_txt = (f"Les {len(starts) + 1} montées arrivent au même niveau&nbsp;: {fr(max(finals) - min(finals), 4)} nœud entre le meilleur et le moins "
                  f"bon gain final, et {fr(min(p['alpha0'].iloc[-1] for p in [path] + [q for q, _ in starts.values()]), 2)}° à "
                  f"{fr(max(p['alpha0'].iloc[-1] for p in [path] + [q for q, _ in starts.values()]), 2)}° pour $\\alpha_0$.")
    for label, (p, _) in starts.items():
        if p.attrs["end"] == "convergée":
            same = at_bounds(ends[label]) == at_bounds(w_end_rms)
            starts_txt += (f" La montée «&nbsp;{label.lower()}&nbsp;» a convergé&nbsp;: sa section finale est à {fr(rms_mm(ends[label] - w_end_rms), 1)} mm rms de "
                           f"celle de la montée en mm rms du 04/12 (annexe C.3), à {fr(abs(p['gain'].iloc[-1] - path_rms['gain'].iloc[-1]), 5)} nœud près"
                           + (", avec les mêmes bornes de la boîte de Kulfan actives" if same else "") + ".")
    far = max(rms_mm(a - c) for a in ends.values() for c in ends.values())
    starts_txt += (f" Des départs et des mesures du pas différents mènent donc à la même section&nbsp;: les {len(ends)} sections finales sont à "
                   f"{fr(far, 1)} mm rms au plus les unes des autres.")
    N.update(starts_spread=max(finals) - min(finals), starts_n=len(starts) + 1, starts_far=far)
    N.update(cmp_dist=float(CHORD_MM * np.sqrt(gap @ geo["M"] @ gap)), cmp_max=float(max(np.abs(f).max() for f in faces_gap)),
             cmp_gain_gap=float(path["gain"].iloc[-1] - path_rms["gain"].iloc[-1]), minutes=minutes)

    # --- figure 8: where the final section gains and loses -----------------------------------------------------------
    dv_node = (last["speed"] - start["speed"]).to_numpy()
    part = start["weight"].to_numpy() * dv_node
    big = dv_node > 0.6
    N.update(n_big=int(big.sum()), part_big=float(part[big].sum()), weight_big=float(start["weight"].to_numpy()[big].sum()), dv_max=float(dv_node.max()),
             dv_min=float(dv_node.min()), part_neg=float(part[part < 0].sum()), part_pos=float(part[part > 0].sum()), big_low=float(dv_node[big].min()),
             **{f"big_{c}_{e}": float(f(start[c].to_numpy()[big])) for c in ("twa", "tws") for e, f in (("lo", np.min), ("hi", np.max))})
    f8 = go.Figure()
    f8.add_scatter(x=start["twa"], y=start["tws"], mode="markers",
                   marker=dict(size=70 * np.sqrt(start["weight"] / start["weight"].max()) / 2.6, color=dv_node, colorscale=DIVERGING, cmin=-2, cmax=2,
                               line=dict(color=AXIS, width=1),
                               colorbar=dict(title=dict(text="écart de vitesse<br>avec MC2 [nœud]", font=dict(color=INK2, size=12)), thickness=12, len=0.8,
                                             tickfont=dict(color=INK2))),
                   customdata=np.column_stack([dv_node, start["weight"], part, start["speed"], last["speed"]]),
                   hovertemplate="TWA %{x:.0f}°, vent %{y:.1f} nœuds<br><b>%{customdata[0]:+.2f} nœud</b> (%{customdata[3]:.2f} → %{customdata[4]:.2f})"
                                 "<br>poids %{customdata[1]:.3f}, part du gain moyen %{customdata[2]:+.4f} nœud<extra></extra>")
    k_max, k_min = int(np.argmax(dv_node)), int(np.argmin(dv_node))
    note(f8, start["twa"].iloc[k_max], start["tws"].iloc[k_max], f"{fr(dv_node[k_max], 1, True)} nœud", ax=58, ay=-4)
    note(f8, start["twa"].iloc[k_min], start["tws"].iloc[k_min], f"{fr(dv_node[k_min], 1, True)} nœud", ax=-8, ay=-30)
    style(f8, 400, "angle du vent réel TWA [°]", "vitesse du vent réel TWS [nœud]")

    # --- annex: the weights of the response surface at one equilibrium (MC2, one node of the objective) ----------------
    mc2_nodes = pd.read_csv(HERE / "profile_profile_v2_mc2.csv").set_index("node")
    assert ANNEX_NODE in start.index, "the example is one of the objective's nodes"
    example = mc2_nodes.loc[ANNEX_NODE]
    surface = np.load(st.EFFORTS / f"{mc2_nodes['section_file'].iloc[0]}.npz")
    grid, Y = surface["attitudes"], surface["y"][:, :6]
    x_star = example[["cant", "rake", "yaw"]].to_numpy(float)
    u_grid, u_star = (2 * (v - BOX[:, 0]) / (BOX[:, 1] - BOX[:, 0]) - 1 for v in (grid, x_star))
    roots = np.sort(np.cos((2 * np.arange(5) + 1) * np.pi / 10))                          # roots of T_5, increasing
    node_of = np.abs(u_grid[:, :, None] - roots).argmin(axis=2)                           # (125, 3): grid index per angle
    assert np.abs(u_grid - roots[node_of]).max() < 1e-9, "the grid is the roots of T_5 in BOX"
    T = lambda m, u: np.cos(m * np.arccos(u))                                             # noqa: E731  T_m on [-1, 1]
    ell = np.array([[(1 + 2 * sum(T(m, r) * T(m, u) for m in range(1, 5))) / 5 for r in roots] for u in u_star])   # (3, 5)
    beta = ell[0, node_of[:, 0]] * ell[1, node_of[:, 1]] * ell[2, node_of[:, 2]]
    q_poly = cheb.chebvander3d(*u_star[:, None], [4] * 3)[0] @ np.linalg.solve(cheb.chebvander3d(*u_grid.T, [4] * 3), Y)
    N.update(ann_gap=float(np.abs(beta @ Y - q_poly).max()), ann_beta_sum=float(beta.sum()))
    values = [BOX[k, 0] + (roots + 1) / 2 * (BOX[k, 1] - BOX[k, 0]) for k in range(3)]
    ell_rows = "".join(f'<tr><td class="k">{name}</td><td>{fr(x_star[k], 2)}°</td>'
                       + "".join(f"<td>{fr(values[k][i], 2)}° : {'<b>' if i == ell[k].argmax() else ''}{fr(ell[k][i], 3)}{'</b>' if i == ell[k].argmax() else ''}</td>"
                                 for i in range(5)) + "</tr>" for k, name in enumerate(("cant", "rake", "yaw")))
    beta_rows = "".join(f"<tr><td>({fr(grid[a, 0], 2)}° ; {fr(grid[a, 1], 2)}° ; {fr(grid[a, 2], 2)}°)</td><td>{fr(beta[a], 3)}</td></tr>"
                        for a in np.argsort(-np.abs(beta))[:4])

    # --- the page ------------------------------------------------------------------------------------------------------
    payload = {       # inserted after the numbers of the text, the libraries last
        "FIG1": div(f1), "FIG1B": div(f1b), "FIG2M": div(f2m), "FIG2A": div(f2a), "FIG2B": div(f2b), "FIG2R": div(f2r), "FIG3": div(f3), "FIG5": div(f5), "FIG6": div(f6), "FIG7": div(f7), "FIG8": div(f8), "FIGC": div(fc),
        "GIF": base64.b64encode((RUN / "section_evolution_fr.gif").read_bytes()).decode(),      # section_video.py RUN fr
        "PLOTLY": get_plotlyjs().replace("</script", "<\\/script"), "MATHJAX": mathjax.replace("</script", "<\\/script")}
    tokens = {
        "r2_k3": fr(N["r2_k3"], 0), "k3_adds": fr(N["k3_adds"], 0), "r2_all": fr(N["r2_all"], 1), "n14": str(N["n14"]), "yaw_extent": fr(N["yaw_extent"], 1),
        "cant_extent": fr(N["cant_extent"], 1), "rake_extent": fr(N["rake_extent"], 1),
        "n_rank": str(N["n_rank"]), "order45": fr(N["order45"], 3), "order_min": fr(N["order_min"], 3), "order_twa": fr(N["order_twa"], 3),
        **{f"{k}{t}_{e}": fr(N[f"{k}{t}_{e}"], 3 if k == "rho" else 2) for t in (45, 90) for k in ("rho", "slope") for e in ("lo", "hi")},
        "yaw_sd": fr(N["yaw_sd"], 2), "yaw_res_sd": fr(N["yaw_res_sd"], 2), "res_share": fr(100 * N["yaw_res_sd"] / N["yaw_sd"], 0),
        "r2_cloud_fit": fr(N["r2_cloud_fit"], 0), "r2_yaw": fr(N["r2_yaw"], 0), "slope_yaw": fr(N["slope_yaw"], 2), "top14": fr(N["top14"], 1), "best14": fr(N["best14"], 2, True),
        "a0_mc2": fr(a0_mc2, 2), "n_cloud": str(N["n_cloud"]), "r2_cloud": fr(N["r2_cloud"], 0), "top_cloud": fr(N["top_cloud"], 1),
        "spread": fr(N["spread"], 2), "best_cloud": fr(N["best_cloud"], 2, True), "weight_sum": fr(N["weight_sum"], 2), "n_nodes": str(N["n_nodes"]),
        "gain": fr(N["gain"], 3, True), "gain4": fr(N["gain"], 4, True), "gain5": fr(N["gain5"], 2, True),
        "share5": fr(100 * N["gain5"] / N["gain"], 0), "a0_end": fr(N["a0_end"], 2), "a0_5": fr(N["a0_5"], 1), "iterations": str(N["iterations"]),
        "distance": fr(N["distance"], 0), "g0": fr(N["g0"], 3), "g_end": fr(N["g_end"], 3), "r_share": fr(100 * N["r_end"] / N["g0"], 1),
        "xf_exact": fr(N["xf_exact"], 3, True), "xf_night": fr(N["xf_night"], 3, True), "nf_night": fr(N["nf_night"], 3, True),
        "xf_drop": fr(N["nf_night"] - N["xf_night"], 3), "n_big": str(N["n_big"]), "part_big": fr(N["part_big"], 2), "share_big": fr(100 * N["part_big"] / N["gain"], 0),
        "weight_big": fr(100 * N["weight_big"], 0), "dv_max": fr(N["dv_max"], 1, True), "dv_min": fr(abs(N["dv_min"]), 1), "big_low": fr(N["big_low"], 1, True),
        "part_neg": fr(N["part_neg"], 2, True), "part_pos": fr(N["part_pos"], 2, True),
        "ann_node": str(ANNEX_NODE), "ann_twa": fr(example["twa"], 1), "ann_tws": fr(example["tws"], 2), "ann_speed": fr(example["speed"], 2),
        "ann_gap": f"{N['ann_gap']:.0e}".replace("e-", "·10<sup>−").replace("e+", "·10<sup>") + "</sup>",
        "ann_ell_rows": ell_rows, "ann_beta_rows": beta_rows, **{k: v for k, v in N.items() if k.startswith("rk_")},
        "step1_radius": fr(N["step1_radius"], 2), "step1_mm": fr(N["step1_mm"], 1), "g_norm_w": fr(N["g_norm_w"], 2), "radius_max": fr(N["radius_max"], 2),
        "radius_steps": str(N["radius_steps"]), "eta0": fr(N["eta0"], 4), "refused_txt": (f"aucun des {len(ev_all)} candidats n'est refusé" if N["refused"] == 0 else f"{N['refused']} candidats sur {len(ev_all)} sont refusés"), "minutes": fr(N["minutes"], 0),
        "n_candidates": str(len(ev_all)), "a0_share_rms": fr(N["a0_share_rms"], 0), "a0_rest_rms": fr(100 - N["a0_share_rms"], 0),
        "rms_step1_real": fr(path_rms["gain"][1], 3, True), "rms_step1_a0": fr(path_rms["alpha0"][1] - a0_mc2, 2, True),
        "rms_distance": fr(path_rms["distance_mm"].iloc[-1], 0), "rms_gain": fr(path_rms["gain"].iloc[-1], 3, True),
        "rms_a0_rise": fr(path_rms["alpha0"].iloc[-1] - a0_mc2, 2, True),
        "kkt_blocking": N["kkt_blocking"], "kkt_box_price": fr(N["kkt_box_price"], 4, True), "kkt_stiff_price": fr(N["kkt_stiff_price"], 4, True),
        "kkt_r": sci(N["kkt_r"], 2), "kkt_fd_steps": " / ".join(k.replace(".", ",") for k in steps_fd),
        "kkt_fd_values": " / ".join(sci(abs(fd[k]), 2) if fd[k] > 0 else "−" + sci(abs(fd[k]), 2) for k in steps_fd), "kkt_fd_ratio": fr(N["kkt_fd_ratio"], 0),
        "hi_rows": hi_rows, "starts_n": str(N["starts_n"]),
        "starts_txt": starts_txt,
        "cmp_rows": cmp_rows, "cmp_dist": fr(N["cmp_dist"], 1), "cmp_max": fr(N["cmp_max"], 1), "cmp_gain_gap": fr(abs(N["cmp_gain_gap"]), 4),
        "big_twa_lo": fr(N["big_twa_lo"], 0), "big_twa_hi": fr(N["big_twa_hi"], 0), "big_tws_lo": fr(N["big_tws_lo"], 1), "big_tws_hi": fr(N["big_tws_hi"], 1), "step1_pred": fr(N["step1_pred"], 3, True), "step1_real": fr(N["step1_real"], 3, True),
        "step1_free": fr(N["step1_free"], 3, True), "step1_rho": fr(N["step1_rho"], 2), "step1_a0": fr(N["step1_a0"], 2, True),
        "step1_active": N["step1_active"], "steep_a0": fr(sd["alpha0_along_steepest_deg_per_mm"], 1, True),
        "steep_up": fr(N["steep_up"], 1), "steep_lo": fr(N["steep_lo"], 1), "steep_x": fr(N["steep_x"], 0), "steep_front": fr(np.ceil(10 * N["steep_front"]) / 10, 1),
        "a0_rise": fr(N["a0_rise"], 2, True), "n_box": str(N["n_kulfan_box"]), "n_cross": f"{N['n_crossing']:,}".replace(",", " "), "n_le": f"{N['n_leading_edge']:,}".replace(",", " "),
        "dist_rows": dist_rows, "a0_share": fr(N["a0_share"], 0), "a0_share_lo": fr(N["a0_share_lo"], 0), "a0_share_hi": fr(N["a0_share_hi"], 0),
        "a0_rest": fr(100 - N["a0_share"], 0), **{k + "_m": fr(N[k], 3).replace(",", "{,}") for k in ("g0", "slope_a0", "slope_rest")},   # inside an equation
        "chord": fr(CHORD_MM, 0), "mm_pct": fr(100 / CHORD_MM, 2), "distance_pct": fr(100 * N["distance"] / CHORD_MM, 1),
    }
    html = (HERE / "reunion_template.html").read_text(encoding="utf-8")
    for key, value in tokens.items():
        html = html.replace("[[" + key + "]]", value)
    left = set(re.findall(r"\[\[(\w+)\]\]", html)) - set(payload)
    assert not left, f"tokens without a value: {left}"
    for key, value in payload.items():
        html = html.replace("[[" + key + "]]", value)
    out = STUDY / "reunion_gradient_exact.html"
    out.write_text(html, encoding="utf-8")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in N.items()}, indent=1))
    print(f"written {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
