"""Figure of an exact ascent in the plane (alpha0, gain), with the direction of the exact gradient at every accepted
section, and under the mouse the hovered section (true proportions, MC2 in red) and its difference with MC2 in mm.

Arrows: the first-order change of (alpha0, gain) for a move of ARROW_MM mm rms along the direction:
  grey = the gradient (steepest ascent, no constraint): (ARROW_MM a.g/|g|, ARROW_MM |g|);
  red  = the feasible direction r (gradient minus what the active constraints block, kkt_certificate.feasible):
         (ARROW_MM a.r/|r|, ARROW_MM |r|);
with a the gradient of the thin-airfoil alpha0 (linear in the weights: exact), all in the variables u [mm rms].
Needs RUN/gradients_*.npz (ascent_gradients.py). Writes RUN/ascent_alpha0_gain.html (plotly.js inside: works offline).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/ascent_figure.py RUN"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_sections import candidate_sections  # noqa: E402
from exact_ascent import CHORD_MM, st, stiffness  # noqa: E402
from kkt_certificate import problem  # noqa: E402

ARROW_MM = 0.25                       # length of the move the arrows stand for [mm rms]
PICK = slice(None, None, 25)          # 81 of the 2001 chordwise points (cosine spacing kept)

HOVER_JS = """
const gd = document.getElementById('{plot_id}');
const S = SECTIONS, X = XS, REF = MC2_OUTLINE, H = HALF;
let D = 1;                                                // scale of the difference plot of the hovered section [mm]
const box = document.createElement('div');
box.style.cssText = 'position:fixed;display:none;pointer-events:none;z-index:1000;background:white;color:black;' +
                    'border:1px solid #888;padding:4px;font:12px sans-serif;width:350px';   // fixed width: stays left of the mouse
document.body.appendChild(box);
gd.addEventListener('mousemove', function (e) {          // left of the mouse: plotly's label is on the right
  box.style.left = Math.max(5, e.clientX - 370) + 'px';
  box.style.top = Math.max(5, Math.min(e.clientY - 120, window.innerHeight - box.offsetHeight - 5)) + 'px';
});
const W = 340, HD = 150;
const poly = function (xy) { return xy.map(function (q) { return q[0] + ',' + (-q[1]); }).join(' '); };
const xd = function (x) { return 34 + (W - 40) * x; };
const yd = function (v) { return 8 + (HD - 16) * (1 - v / D) / 2; };
const curve = function (v, colour) {
  return '<polyline fill="none" stroke="' + colour + '" stroke-width="1.6" points="' +
         X.map(function (x, i) { return xd(x) + ',' + yd(v[i]); }).join(' ') + '"/>';
};
const label = function (x, y, text, anchor) {
  return '<text x="' + x + '" y="' + y + '" font-size="10" text-anchor="' + anchor + '">' + text + '</text>';
};
gd.on('plotly_hover', function (ev) {
  const p = ev.points[0];
  const row = p.customdata;
  if (row === undefined || row === null) return;
  const s = S[Array.isArray(row) ? row[0] : row];
  if (s === undefined) return;
  D = s.scale;
  box.innerHTML = '<b>' + s.name + '</b> &nbsp;(grey: this section, red: MC2)<br>' +
    '<svg width="' + W + '" height="' + Math.round(W * 2 * H / 1.04) + '" viewBox="-0.02 ' + (-H) + ' 1.04 ' + (2 * H) + '">' +
    '<polygon points="' + poly(s.outline) + '" fill="#dddddd" stroke="black" stroke-width="0.003"/>' +
    '<polygon points="' + poly(REF) + '" fill="none" stroke="red" stroke-width="0.003"/></svg><br>' +
    'difference with MC2 [mm], chord 700 mm &nbsp;(<span style="color:#1f77b4">upper surface</span>, ' +
    '<span style="color:#ff7f0e">lower surface</span>)<br>' +
    '<svg width="' + W + '" height="' + HD + '">' +
    '<rect x="' + xd(0) + '" y="' + yd(D) + '" width="' + (xd(1) - xd(0)) + '" height="' + (yd(-D) - yd(D)) + '" fill="none" stroke="#bbb"/>' +
    '<line x1="' + xd(0) + '" x2="' + xd(1) + '" y1="' + yd(0) + '" y2="' + yd(0) + '" stroke="#888" stroke-dasharray="3,3"/>' +
    label(30, yd(D) + 4, '+' + D, 'end') + label(30, yd(0) + 4, '0', 'end') + label(30, yd(-D) + 4, '-' + D, 'end') +
    label(xd(0), HD - 1, 'LE', 'start') + label(xd(1), HD - 1, 'TE', 'end') +
    curve(s.ext, '#1f77b4') + curve(s.int, '#ff7f0e') + '</svg><br>' + s.note;
  box.style.display = 'block';
});
gd.on('plotly_unhover', function () { box.style.display = 'none'; });
"""


def nice(v):
    """Smallest of 0.5, 1, 2, 5, 10, 20, 50 ... mm above v: the scale of a difference plot."""
    return next(m * 10.0 ** e for e in range(-1, 4) for m in (1, 2, 5) if m * 10.0 ** e >= v)


def summary(active):
    """'kulfan_box #3 (0.0053); ...; Ixx/v (0.06)' -> 'Ixx/v + 6 kulfan_box': the blocking ones (lambda > 0) only."""
    names = [a.split(" #")[0].split(" (")[0] for a in active.split("; ") if a and not a.endswith("(0)")]
    counts = pd.Series(names).value_counts() if names else pd.Series(dtype=int)
    text = " + ".join(("Ixx/v" if n == "Ixx/v" else f"{c} {n}") for n, c in counts.items())
    return text or "none"


def main():
    run = Path(sys.argv[1]).resolve()
    P = problem()
    ev = pd.read_csv(run / "evaluations.csv")
    path = ev[ev["kind"].isin(["start", "candidate"]) & (ev["accepted"] == True)].sort_values("iteration").reset_index(drop=True)  # noqa: E712
    parts = [np.load(f) for f in sorted(glob.glob(str(run / "gradients_*.npz")))]
    found = {int(i): (g, r, a, gap) for p in parts for i, g, r, a, gap in zip(p["ids"], p["g"], p["r"], p["active"], p["speed_gap"])}
    missing = sorted(set(path["id"]) - set(found))
    assert not missing, f"no gradient for the sections {missing}: run ascent_gradients.py"
    G = np.array([found[i][0] for i in path["id"]])
    R = np.array([found[i][1] for i in path["id"]])
    active = [summary(str(found[i][2])) for i in path["id"]]
    print(f"speeds of the gradient runs vs the ascent: max gap {max(found[i][3] for i in path['id']):.1e} kt")

    # the exact gradient of alpha0 (linear in the weights), in u [deg per mm]
    a_w = np.array([st.alpha0_of(P.w0 + e)[0] - st.alpha0_of(P.w0)[0] for e in np.eye(16)])
    a_u = a_w @ P.W
    U = path[[f"u{j}" for j in range(16)]].to_numpy(float)
    print(f"alpha0 linear in u: gap {np.abs(path['alpha0'].to_numpy() - path['alpha0'].iloc[0] - U @ a_u).max():.1e} deg")

    # the sections: the path, then the other searches (same objective, sections_compared.csv)
    compared = pd.read_csv(run / "sections_compared.csv").set_index("section")
    others = {k: v[0] for k, v in candidate_sections(run, P.data).items() if k not in ("MC2", "exact ascent (now)")}
    W_all = np.vstack([path[[f"w{j}" for j in range(16)]].to_numpy(float), *others.values()])
    up, lo, _, th = st.shape_of(W_all)
    d_up, d_lo = (up - up[0]) * CHORD_MM, (lo - lo[0]) * CHORD_MM        # row 0 = MC2
    dist = np.linalg.norm(CHORD_MM * (W_all - P.w0) @ P.L, axis=1)        # |u| = |c L^T dw|
    ixxv = np.array([stiffness(w)[0] for w in W_all]) / P.s0
    names = [f"iteration {k}" if k else "MC2 (start)" for k in path["iteration"]] + list(others)
    outline = lambda k: np.round(np.column_stack([np.r_[st.X[PICK], st.X[PICK][::-1]], np.r_[up[k][PICK], lo[k][PICK][::-1]]]), 5).tolist()
    sections = [{"name": names[k], "outline": outline(k), "ext": np.round(d_up[k][PICK], 3).tolist(),
                 "int": np.round(d_lo[k][PICK], 3).tolist(), "scale": nice(max(np.abs(d_up[k]).max(), np.abs(d_lo[k]).max())),
                 "note": f"distance to MC2 {dist[k]:.2f} mm rms, largest |difference| {max(np.abs(d_up[k]).max(), np.abs(d_lo[k]).max()):.2f} mm, "
                         f"t/c {100 * th[k].max():.2f} %, Ixx/v {ixxv[k]:.4f} x MC2"} for k in range(len(W_all))]
    n = len(path)

    # numbers along the path
    g_norm, r_norm = np.linalg.norm(G, axis=1), np.linalg.norm(R, axis=1)
    share = (G @ a_u) ** 2 / (g_norm ** 2 * (a_u @ a_u))                  # part of the squared slope along alpha0
    hover = [f"<b>{names[k]}</b><br>gain {path['gain'][k]:+.5f} kt, alpha0 {path['alpha0'][k]:.3f} deg<br>"
             f"distance to MC2 {dist[k]:.2f} mm rms, step {path['step_mm'][k]:.3g} mm<br>"
             f"slope: gradient {g_norm[k]:.4f} kt/mm ({100 * share[k]:.0f} % along alpha0), feasible {r_norm[k]:.2e} kt/mm<br>"
             f"active constraints: {active[k]}" for k in range(n)]

    fig = make_subplots(rows=3, cols=1, row_heights=[0.62, 0.19, 0.19], vertical_spacing=0.07, shared_xaxes=False,
                        subplot_titles=(f"Exact ascent from MC2: gain against alpha0 (arrows: first-order change for {ARROW_MM} mm rms "
                                        "along the direction; grey = gradient, red = feasible direction)",
                                        "Slope [kt per mm rms] against the iteration (log scale)",
                                        "Part of the squared gradient along alpha0 [%] against the iteration"))
    for vec, norm, colour, name in [(G, g_norm, "grey", "gradient (no constraint)"), (R, r_norm, "crimson", "feasible direction")]:
        x, y = [], []
        for k in range(n):
            e = vec[k] / max(norm[k], 1e-300)
            x += [path["alpha0"][k], path["alpha0"][k] + ARROW_MM * a_u @ e, None]
            y += [path["gain"][k], path["gain"][k] + ARROW_MM * G[k] @ e, None]
        fig.add_scatter(x=x, y=y, mode="lines+markers", line=dict(color=colour, width=1.5), name=f"{name}, {ARROW_MM} mm",
                        marker=dict(symbol="arrow", size=[0, 9, 0] * n, angleref="previous", color=colour), hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=path["alpha0"], y=path["gain"], mode="lines+markers", name="ascent (accepted sections)", text=hover,
                    customdata=np.arange(n)[:, None], hovertemplate="%{text}<extra></extra>", line=dict(color="#257de0", width=1.5),
                    marker=dict(size=7, color=path["iteration"], colorscale="Viridis", line=dict(width=0.5, color="black"),
                                colorbar=dict(title="iteration", len=0.55, y=0.72)), row=1, col=1)
    fig.add_scatter(x=[path["alpha0"][0]], y=[0.0], mode="markers", name="MC2", marker=dict(symbol="star", size=14, color="black"),
                    customdata=[[0]], hovertemplate=hover[0] + "<extra></extra>", row=1, col=1)
    symbols = ["diamond", "square", "triangle-up", "cross", "x", "pentagon"]
    for j, label in enumerate(others):
        k = n + j
        row = compared.loc[label]
        fig.add_scatter(x=[row["alpha0 [deg]"]], y=[row["gain [kt]"]], mode="markers", name=label, customdata=[[k]],
                        marker=dict(symbol=symbols[j % len(symbols)], size=11, line=dict(width=1, color="black")),
                        hovertemplate=f"<b>{label}</b><br>gain {row['gain [kt]']:+.5f} kt (same objective), alpha0 {row['alpha0 [deg]']:.3f} deg"
                                      f"<br>distance to MC2 {dist[k]:.2f} mm rms, t/c {100 * th[k].max():.2f} %<extra></extra>", row=1, col=1)
    for values, colour, name in [(g_norm, "grey", "|gradient|"), (r_norm, "crimson", "|feasible direction|")]:
        fig.add_scatter(x=path["iteration"], y=values, mode="lines+markers", line_color=colour, name=name, showlegend=False,
                        customdata=np.arange(n)[:, None], text=hover, hovertemplate=f"{name}: %{{y:.3e}} kt/mm<br>%{{text}}<extra></extra>",
                        row=2, col=1)
    fig.add_scatter(x=path["iteration"], y=100 * share, mode="lines+markers", line_color="grey", showlegend=False,
                    customdata=np.arange(n)[:, None], text=hover, hovertemplate="%{y:.1f} % along alpha0<br>%{text}<extra></extra>",
                    row=3, col=1)
    fig.update_xaxes(title_text="alpha0, thin-airfoil theory [deg]", row=1, col=1)
    fig.update_yaxes(title_text="gain vs MC2 [kt] (36 single-equilibrium nodes)", row=1, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    fig.update_xaxes(title_text="iteration", row=3, col=1)
    fig.update_layout(height=1250, width=1250, hovermode="closest", legend=dict(orientation="h", y=-0.05),
                      title_text=f"{run.name}: NPLLT x NeuralFoil, rigid foil, profile_v2 (single-equilibrium nodes)", title_font_size=14)
    for a in fig.layout.annotations:
        a.font.size = 12

    half = 1.15 * max(np.abs(up).max(), np.abs(lo).max())
    script = HOVER_JS.replace("XS", json.dumps(np.round(st.X[PICK], 5).tolist())).replace("MC2_OUTLINE", json.dumps(outline(0))) \
        .replace("HALF", f"{half:.4f}").replace("SECTIONS", json.dumps(sections))  # data last
    out = run / "ascent_alpha0_gain.html"
    fig.write_html(out, include_plotlyjs=True, post_script=script)
    print(f"written {out} ({out.stat().st_size / 1e6:.1f} MB), {len(sections)} sections")


if __name__ == "__main__":
    main()
