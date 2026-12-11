"""Page (French) of the free ascent (free_ascent.py, no constraint, Ixx/v held by the amplitude), in the style of
reunion_gradient_exact.html: path on the alpha0 cloud, gain / radius / slope along the iterations, the section at every
accepted step (slider + the GIF of section_video.py), where the final section gains. One self-contained HTML (offline).
Several run folders = one ascent continued with --resume: they are merged, in order, into COMBINED (iterations renumbered).
Usage, from the folder 02_domaine_convergence:
  python results/lhs_run/build_free_ascent_html.py RUN [RUN_RESUMED ...]  ->  COMBINED/free_ascent_fr.html"""
import base64
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_reunion_html as br  # noqa: E402  (style, colours, cloud of part 3, the constrained ascent of the page)

st = br.st
BLUE, ORANGE, GREY, RED, INK, INK2 = br.BLUE, br.ORANGE, br.GREY, br.RED, br.INK, br.INK2
fr, style, div, note = br.fr, br.style, br.div, br.note
WCOLS = [f"w{j}" for j in range(16)]
LINE = re.compile(r"^(\S+ \S+) iteration (\d+): radius (\S+) mm, step (\S+) mm")


def merge(runs, out):
    """evaluations / nodes / log of the runs one after the other; a resumed run's start row (= the previous best) is dropped."""
    evs, nds, logs, events, offset, id_offset = [], [], [], [], 0, 0
    for r, run in enumerate(runs):
        ev, nd = pd.read_csv(run / "evaluations.csv"), pd.read_csv(run / "nodes.csv")
        log = (run / "ascent.log").read_text(encoding="utf-8")
        if r > 0:
            drop = ev.loc[ev["kind"] == "start", "id"]
            ev, nd = ev[~ev["id"].isin(drop)], nd[~nd["id"].isin(drop)]
            events.append(("reprise", offset + 0.5))
        for line in log.splitlines():                           # candidates the chain could not compute (not in evaluations.csv)
            m = LINE.match(line)
            if m and "the chain failed" in line:
                events.append(("échec", offset + int(m.group(2)), float(m.group(3))))
        if " end: " not in log:                                  # the run died on the next candidate (SolverFailure before the fix)
            events.append(("échec", offset + int(ev["iteration"].max()) + 1, np.nan))
        ev = ev.assign(iteration=ev["iteration"] + offset, id=ev["id"] + id_offset, run=run.name)
        nd = nd.assign(id=nd["id"] + id_offset)
        evs.append(ev), nds.append(nd), logs.append(log)
        offset = int(max(ev["iteration"].max(), max([e[1] for e in events if e[0] == "échec"] or [0])))
        id_offset = int(ev["id"].max()) + 1
    out.mkdir(parents=True, exist_ok=True)
    ev, nd = pd.concat(evs, ignore_index=True), pd.concat(nds, ignore_index=True)
    ev.to_csv(out / "evaluations.csv", index=False)
    nd.to_csv(out / "nodes.csv", index=False)
    (out / "ascent.log").write_text("".join(logs), encoding="utf-8")
    stamps = pd.to_datetime([line[:19] for log in logs for line in log.splitlines() if " iteration " in line or " start: " in line])
    minutes = sum((pd.to_datetime([l[:19] for l in log.splitlines()][-1]) - pd.to_datetime(log[:19])).total_seconds() / 60 for log in logs)
    return ev, nd, events, minutes, stamps


def main():
    runs = [Path(r).resolve() for r in sys.argv[1:]]
    out = runs[0].parent / (runs[0].name + "_combined") if len(runs) > 1 else runs[0]
    ev, nd, events, minutes, _ = merge(runs, out) if len(runs) > 1 else merge(runs, runs[0].parent / (runs[0].name + "_page"))
    if len(runs) == 1:
        out = runs[0].parent / (runs[0].name + "_page")
    gif = out / "section_evolution_fr.gif"
    subprocess.run([sys.executable, str(HERE / "section_video.py"), str(out), "fr"], check=True)

    data = st.load(45.0)
    a0_mc2 = float(data.alpha0[0])
    path = ev[(ev["kind"] == "start") | (ev["accepted"] == True)].sort_values("iteration").reset_index(drop=True)  # noqa: E712
    cand = ev[ev["kind"] == "candidate"]
    refused = cand[cand["accepted"] != True]  # noqa: E712
    fails = [e for e in events if e[0] == "échec"]
    resumes = [e[1] for e in events if e[0] == "reprise"]
    best = path.loc[path["gain"].idxmax()]

    # --- the cloud of part 3 (the same 36 nodes, gains counted from MC2) -------------------------------------------------
    start = nd[nd["id"] == 0].set_index("node")
    prof = pd.read_csv(st.OUT / "profile_profile_v2_nf_llt.csv")
    prof = prof[prof["node"].isin(start.index) & (prof["converged"] == True) & (prof["section_file"] != data.names[0])].copy()  # noqa: E712
    prof = prof[prof.groupby("section_file")["node"].transform("nunique") == len(start)]
    prof["part"] = prof["weight"] * (prof["speed"] - prof["node"].map(start["speed"]))
    cloud = prof.groupby("section_file")["part"].sum()
    cloud_a0 = st.alpha0_of(np.array([np.load(st.EFFORTS / f"{n}.npz")["weights"] for n in cloud.index]))
    c36 = br.parabola(cloud_a0, cloud.to_numpy())[0]
    constrained = br.ascent_path(br.RUN)[0] if (br.RUN / "evaluations.csv").exists() else None

    # --- figure 1: the path on the cloud ---------------------------------------------------------------------------------
    f1 = go.Figure()
    f1.add_scatter(x=cloud_a0, y=cloud, mode="markers", marker=dict(size=7, color=GREY, opacity=0.6), name=f"{len(cloud)} sections au hasard",
                   hovertemplate="section au hasard<br>α0 %{x:.2f}°<br>gain %{y:+.3f} nœud<extra></extra>")
    grid = np.linspace(min(cloud_a0.min(), path["alpha0"].min()), cloud_a0.max(), 80)
    f1.add_scatter(x=grid, y=np.polyval(c36[::-1], grid), mode="lines", line=dict(color=GREY, width=2), name="parabole ajustée", hoverinfo="skip")
    if constrained is not None:
        f1.add_scatter(x=constrained["alpha0"], y=constrained["gain"], mode="lines+markers", line=dict(color=br.BLUE_LIGHT, width=2, dash="dot"),
                       marker=dict(size=4, color=br.BLUE_LIGHT), name="montée sous contraintes (08/12, la réunion)", customdata=constrained["iteration"],
                       hovertemplate="montée sous contraintes, itération %{customdata}<br>α0 %{x:.2f}°<br>gain %{y:+.4f} nœud<extra></extra>")
    f1.add_scatter(x=path["alpha0"], y=path["gain"], mode="lines+markers", line=dict(color=BLUE, width=2), name="montée libre (09/12)",
                   marker=dict(size=7, color=path["iteration"], colorscale=br.SEQUENTIAL, line=dict(color="white", width=1)), customdata=path["iteration"],
                   hovertemplate="montée libre, itération %{customdata}<br>α0 %{x:.3f}°<br>gain %{y:+.4f} nœud<extra></extra>")
    f1.add_scatter(x=[a0_mc2], y=[0.0], mode="markers", marker=dict(size=11, color=INK, symbol="diamond", line=dict(color="white", width=2)),
                   name="MC2", hovertemplate="MC2<br>α0 %{x:.2f}°<extra></extra>")
    note(f1, best["alpha0"], best["gain"], f"arrivée : {fr(best['gain'], 4, True)} nœud", ax=-80, ay=-24)
    note(f1, a0_mc2, 0.0, "MC2", ax=-28, ay=-22)
    style(f1, 440, "α0 [°]", "gain moyen sur le profil [nœud]", legend=True)

    # --- figure 2: gain, trust radius and slope along the iterations -------------------------------------------------------
    f2 = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.45, 0.28, 0.27])
    f2.add_scatter(x=path["iteration"], y=path["gain"], mode="lines+markers", line=dict(color=BLUE, width=2), marker=dict(size=6, color=BLUE),
                   name="section acceptée", hovertemplate="itération %{x}<br>gain %{y:+.4f} nœud<extra>acceptée</extra>", row=1, col=1)
    f2.add_scatter(x=refused["iteration"], y=refused["gain"].clip(lower=-0.05), mode="markers", marker=dict(size=8, color=ORANGE, symbol="x"),
                   name="candidat refusé (ρ trop petit)", customdata=refused["gain"],
                   hovertemplate="itération %{x}<br>gain %{customdata:+.4f} nœud<extra>refusé</extra>", row=1, col=1)
    if fails:
        y_fail = [float(path.loc[path["iteration"] < it, "gain"].iloc[-1]) for _, it, _ in fails]
        f2.add_scatter(x=[it for _, it, _ in fails], y=y_fail, mode="markers", marker=dict(size=10, color=RED, symbol="triangle-down"),
                       name="échec de la chaîne (décrochage)", hovertemplate="itération %{x}<br>décrochage : la chaîne n'a pas de valeur<extra></extra>", row=1, col=1)
    acc = cand.sort_values("iteration")
    f2.add_scatter(x=acc["iteration"], y=acc["radius_mm"], mode="lines+markers", line=dict(color=INK2, width=1.5, shape="hv"), marker=dict(size=4, color=INK2),
                   name="rayon de confiance", hovertemplate="itération %{x}<br>rayon %{y:.3g} mm<extra></extra>", row=2, col=1)
    f2.add_scatter(x=acc["iteration"], y=acc["step_mm"], mode="markers", marker=dict(size=6, color=np.where(acc["accepted"] == True, BLUE, ORANGE)),  # noqa: E712
                   name="longueur du pas", hovertemplate="itération %{x}<br>pas %{y:.3g} mm<extra></extra>", row=2, col=1)
    slope = (path["gain"].diff() / path["step_mm"]).iloc[1:]
    f2.add_scatter(x=path["iteration"].iloc[1:], y=slope.clip(lower=1e-5), mode="lines+markers", line=dict(color=BLUE, width=1.5), marker=dict(size=5, color=BLUE),
                   name="pente réalisée (gain du pas / longueur)", hovertemplate="itération %{x}<br>%{y:.3g} nœud par mm<extra></extra>", row=3, col=1)
    for x in resumes:
        f2.add_vline(x=x, line=dict(color=INK2, width=1, dash="dash"))
        f2.add_annotation(x=x, y=1, yref="paper", text="reprise (--resume)", showarrow=False, yshift=8, font=dict(color=INK2, size=11))
    style(f2, 640, "", "", legend=True)
    f2.update_xaxes(title_text="itération", row=3, col=1)
    f2.update_yaxes(title_text="gain [nœud]", row=1, col=1)
    f2.update_yaxes(title_text="mm rms", type="log", row=2, col=1)
    f2.update_yaxes(title_text="nœud / mm", type="log", row=3, col=1)

    # --- figure 3: what the section becomes -------------------------------------------------------------------------------
    f3 = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.1,
                       subplot_titles=("épaisseur max et à 95 % de corde [mm]", "α0 [°]", "distance à MC2 [mm rms]", "confiance NeuralFoil (min)"))
    it = path["iteration"]
    for (r, c), series in {(1, 1): [("thickness_max_mm", "max", BLUE), ("thickness_95_mm", "à 95 %", ORANGE)], (1, 2): [("alpha0", "α0", BLUE)],
                           (2, 1): [("rms_mm", "mm rms", BLUE)], (2, 2): [("nf_confidence_min", "confiance", BLUE)]}.items():
        for col, name, colour in series:
            f3.add_scatter(x=it, y=path[col], mode="lines+markers", line=dict(color=colour, width=2), marker=dict(size=5, color=colour), name=name,
                           showlegend=False, hovertemplate=f"itération %{{x}}<br>{name} %{{y:.3f}}<extra></extra>", row=r, col=c)
    for x in resumes:
        f3.add_vline(x=x, line=dict(color=INK2, width=1, dash="dash"))
    style(f3, 520, "", "")
    f3.update_xaxes(title_text="itération", row=2)
    f3.update_annotations(font=dict(size=13, color=INK2))

    # --- figure 4: the section at every accepted step (slider) ------------------------------------------------------------
    up, lo, cam, th = st.shape_of(path[WCOLS].to_numpy(float))
    x, C = st.X * br.CHORD_MM, br.CHORD_MM
    f4 = go.Figure()
    f4.add_scatter(x=np.r_[x, x[::-1]], y=C * np.r_[up[0], lo[0][::-1]], mode="lines", line=dict(color=RED, width=1.5, dash="dash"), name="MC2", hoverinfo="skip")
    for k in range(len(path)):
        f4.add_scatter(x=np.r_[x, x[::-1]], y=C * np.r_[up[k], lo[k][::-1]], mode="lines", fill="toself", fillcolor="rgba(37,125,224,0.15)",
                       line=dict(color=INK, width=1.5), name="section", visible=k == len(path) - 1, hoverinfo="skip")
        f4.add_scatter(x=x, y=C * cam[k], mode="lines", line=dict(color=INK, width=1, dash="dot"), name="ligne de cambrure",
                       visible=k == len(path) - 1, hoverinfo="skip")
    steps = []
    for k, row in path.iterrows():
        vis = [True] + [j // 2 == k for j in range(2 * len(path))]
        steps.append(dict(method="update", label=str(int(row["iteration"])),
                          args=[{"visible": vis}, {"title.text": f"itération {int(row['iteration'])} : gain {fr(row['gain'], 4, True)} nœud, α0 {fr(row['alpha0'], 2)}°, "
                                                                  f"épaisseur max {fr(row['thickness_max_mm'], 1)} mm, {fr(row['rms_mm'], 1)} mm rms de MC2"}]))
    style(f4, 430, "x [mm]", "y [mm]", legend=True)
    f4.update_layout(sliders=[dict(active=len(path) - 1, steps=steps, currentvalue=dict(prefix="itération "), pad=dict(t=40))],
                     title=dict(text=steps[-1]["args"][1]["title.text"], font=dict(size=13, color=INK), x=0.01, y=0.97),
                     margin=dict(t=80), legend=dict(y=1.0, x=1, xanchor="right", yanchor="bottom"))
    f4.update_yaxes(scaleanchor="x", scaleratio=1)

    # --- figure 5: where the final section gains ----------------------------------------------------------------------------
    last = nd[nd["id"] == int(best["id"])].set_index("node").loc[start.index]
    dv = last["speed"] - start["speed"]
    part = start["weight"] * dv
    f5 = go.Figure()
    lim = float(np.abs(dv).max())
    f5.add_scatter(x=start["twa"], y=start["tws"], mode="markers", marker=dict(size=10 + 60 * start["weight"] / start["weight"].max() ** 1, color=dv,
                   colorscale=br.DIVERGING, cmin=-lim, cmax=lim, line=dict(color="white", width=1),
                   colorbar=dict(title=dict(text="écart [nœud]", font=dict(color=INK2)), thickness=12)),
                   customdata=np.column_stack([dv, start["weight"], part, start["speed"]]),
                   hovertemplate="TWA %{x:.0f}°, vent %{y:.1f} nœuds<br>MC2 %{customdata[3]:.2f} nœuds, écart %{customdata[0]:+.3f} nœud"
                                 "<br>poids %{customdata[1]:.3f}, part du gain %{customdata[2]:+.4f}<extra></extra>")
    style(f5, 420, "TWA [°]", "vent [nœud]")

    # --- the page ------------------------------------------------------------------------------------------------------------
    n_acc, n_ref, n_fail = len(path) - 1, len(refused), len(fails)
    tiles = [(fr(best["gain"], 4, True) + " nœud", "gain moyen sur le profil, par rapport à MC2"),
             (f"{int(path['iteration'].iloc[-1])}", f"itérations ({n_acc} acceptées, {n_ref} refusées, {n_fail} échecs de la chaîne)"),
             (fr(best["rms_mm"], 1) + " mm", f"rms de MC2 ({fr(100 * best['rms_mm'] / br.CHORD_MM, 1)} % de la corde)"),
             (fr(best["thickness_max_mm"], 1) + " mm", f"épaisseur max (MC2 {fr(path['thickness_max_mm'][0], 1)} mm), Ixx/v = MC2")]
    tiles_html = "".join(f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in tiles)
    css = (HERE / "reunion_template.html").read_text(encoding="utf-8")
    css = css[css.index("<style>"):css.index("</style>") + 8]
    gain_runs = " ; ".join(f"{name} : {fr(g['gain'].max(), 4, True)} nœud" for name, g in path.groupby("run", sort=False))
    html = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Montée libre à gradient exact</title>{css}
<script>{get_plotlyjs()}</script></head>
<body><main>
<h1>La montée libre à gradient exact (09/12)</h1>
<p class="sub">free_ascent.py : aucune contrainte donnée à l'optimiseur. Les sections sont paramétrées de façon que les faces ne se croisent jamais
(épaisseur t = t<sub>TE</sub>·x + C(x)·k·S(x), avec S ≥ 0) et Ixx/v reste celui de MC2 grâce à l'amplitude $k$. Même chaîne
(NPLLT × NeuralFoil, foil rigide, {len(start)} conditions de profile_v2), même gradient exact, région de confiance avec pas en mm rms.
Dossiers : {", ".join(r.name for r in runs)}.</p>
<div class="tiles">{tiles_html}</div>

<h2><span class="n">1</span>Le chemin de la montée, sur le nuage</h2>
<div class="figure"><h3>Gain moyen en fonction de α0</h3>
<p class="cap">Gris : les sections au hasard de la partie 3 de la réunion, sur le même objectif. Pointillé : la montée sous contraintes du 08/12.
Couleur des points de la montée libre : numéro d'itération.</p>{div(f1)}</div>

<h2><span class="n">2</span>Le déroulé de la montée</h2>
<div class="figure"><h3>Gain, rayon de confiance et pente à chaque itération</h3>
<p class="cap">Croix orange : candidat calculé mais refusé (gain réel trop loin de la prédiction). Triangle rouge : candidat que la chaîne
ne sait pas calculer (des bandes du foil passent le décrochage). Le premier run s'est arrêté sur un échec de ce genre. Le second (après la
correction) refuse le pas et divise le rayon par 4. Pente réalisée : gain du pas accepté divisé par sa longueur.
Meilleur gain par run : {gain_runs}.</p>{div(f2)}</div>

<h2><span class="n">3</span>La section au fil des itérations</h2>
<div class="figure"><h3>La section à chaque pas accepté</h3>
<p class="cap">Faire glisser le curseur. Pointillé rouge : MC2. Vraies proportions, corde {fr(br.CHORD_MM, 0)} mm.</p>{div(f4)}</div>
<div class="figure"><h3>Animation (une image par section acceptée)</h3>
<p class="cap">En bas à gauche, le déplacement des faces par rapport à MC2. En bas à droite, le chemin dans le plan (α0, gain).</p>
<img class="gif" alt="Évolution de la section" src="data:image/gif;base64,{base64.b64encode(gif.read_bytes()).decode()}"></div>
<div class="figure"><h3>Ce que devient la section</h3>
<p class="cap">Ixx/v reste à 1,000000 × MC2 à chaque pas. La confiance de NeuralFoil indique jusqu'où la polaire reste fiable.</p>{div(f3)}</div>

<h2><span class="n">4</span>Où la section trouvée gagne, où elle perd</h2>
<div class="figure"><h3>Écart de vitesse avec MC2, condition par condition (itération {int(best['iteration'])})</h3>
<p class="cap">Taille du point : poids de la condition dans l'objectif. Bleu : plus rapide que MC2, rouge : plus lent.
Somme pondérée = {fr(float(part.sum()), 4, True)} nœud.</p>{div(f5)}</div>

<div class="key"><span class="t">À retenir.</span> <b>{fr(best['gain'], 4, True)} nœud</b> en {int(path['iteration'].iloc[-1])} itérations ({fr(minutes, 0)} min de calcul).
α0 passe de {fr(a0_mc2, 2)}° à {fr(best['alpha0'], 2)}°. La section finit à {fr(best['rms_mm'], 1)} mm rms de MC2, avec {fr(best['thickness_max_mm'], 1)} mm d'épaisseur
max au même Ixx/v. La montée s'arrête parce que le rayon passe sous {fr(0.01, 2)} mm : les pas plus longs font décrocher des bandes du foil.
L'optimum trouvé est donc contre la limite de décrochage, pas à un sommet du gain.</div>
<p class="foot">Généré par results/lhs_run/build_free_ascent_html.py à partir de evaluations.csv, nodes.csv et ascent.log.</p>
</main>
</body></html>"""
    page = out / "free_ascent_fr.html"
    page.write_text(html, encoding="utf-8")
    print(f"written {page} ({page.stat().st_size / 1e6:.1f} MB): {n_acc} accepted, {n_ref} refused, {n_fail} chain failures, best {best['gain']:+.5f} kt")


if __name__ == "__main__":
    main()
