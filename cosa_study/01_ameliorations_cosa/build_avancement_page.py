"""Progress page of the study (30/11 -> 22/12), written for a newcomer: one HTML file, figures with real captions.

usage: python build_avancement_page.py   ->  html/avancement_cosa.html
Nothing is recomputed: every figure is redrawn from data already stored in the executed notebooks' plotly outputs,
in small result files (CSV), or from numbers of dossier_verifications.md (cited next to them).
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
MIME = "application/vnd.plotly.v1+json"

# the same colour for the same method on every figure
C = {"actuelle": "#000000", "ancienne": "#8c564b", "nouvelle": "#d62728", "ego": "#1f77b4", "ego_corr": "#2ca02c",
     "montee": "#ff7f0e", "neutre": "#9e9e9e"}
# categorical colours for things that are not methods
K = {"a": "#253494", "b": "#9467bd", "c": "#17becf", "d": "#bcbd22"}


def nbfig(path, cell, rank=0):
    """The rank-th plotly figure stored in the outputs of one notebook cell, as a dict."""
    with open(path, encoding="utf-8") as f:
        outputs = json.load(f)["cells"][cell]["outputs"]
    return [o["data"][MIME] for o in outputs if MIME in o.get("data", {})][rank]


def style(fig, title, xt=None, yt=None, height=440, legend_rows=1):
    fig.update_layout(template="plotly_white", height=height, title=dict(text=title, x=0.01, font=dict(size=17)),
                      font=dict(family="Segoe UI, Arial, sans-serif", size=14, color="#222"),
                      margin=dict(l=75, r=30, t=70, b=100 + 24 * legend_rows), separators=", ",
                      legend=dict(orientation="h", x=0, y=-0.24, yanchor="top", font=dict(size=13)))
    if xt:
        fig.update_xaxes(title_text=xt)
    if yt:
        fig.update_yaxes(title_text=yt)
    fig.update_xaxes(showline=True, linecolor="#999", gridcolor="#eee")
    fig.update_yaxes(showline=True, linecolor="#999", gridcolor="#eee")
    return fig


def ecdf(values):
    v = np.sort(np.asarray([x for x in values if x is not None], dtype=float))
    return v, np.arange(1, len(v) + 1) / len(v)


# ---------------------------------------------------------------- 1. VPP equilibria
def fig_equilibres():
    d = pd.read_csv(STUDY / "02_domaine_convergence/results/sweep_twa45_nf_llt_n5.csv")
    d = d[(d.converged == True) & (d.tws == 16.0)].copy()
    d["haute"] = d.cant > 7.0
    eq = d.groupby(["section", "haute"])["speed"].max().unstack()      # fastest equilibrium of each branch
    cant = d.groupby(["section", "haute"])["cant"].mean().unstack()
    both = eq.dropna()
    diff = (both[True] - both[False]).abs()
    print(f"  fig 1: {len(both)} of {len(eq)} sections with two equilibria, |dV| max {diff.max():.3f} kt, "
          f"high-heel faster for {(both[True] > both[False]).sum()}")
    fig = go.Figure()
    xs, ys = [], []
    for s in both.index:
        xs += [cant.loc[s, False], cant.loc[s, True], None]
        ys += [both.loc[s, False], both.loc[s, True], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#cfcfcf", width=1),
                             name="les deux équilibres d'une même section", hoverinfo="skip"))
    for haute, name, col in ((False, "équilibre à gîte faible", K["c"]), (True, "équilibre à gîte forte", K["b"])):
        fig.add_trace(go.Scatter(x=cant[haute], y=eq[haute], mode="markers", name=name,
                                 marker=dict(color=col, size=7, line=dict(width=0.5, color="white"))))
    style(fig, "Ancien VPP : une même section peut avoir deux équilibres", "gîte d'équilibre [°]",
          "vitesse du bateau [nd]")
    return fig, diff.max(), len(both)


# ---------------------------------------------------------------- 2. exact gradient ascent
ARRIVEE = {"ends on the optimum of 04/12": ("A", K["a"]), "ends on section B": ("B", K["b"]),
           "ends on section C": ("C", K["c"]), "ends on section D": ("D", K["d"])}


def fig_montees():
    src = nbfig(STUDY / "02_domaine_convergence/robustesse_optimum.ipynb", 3)
    fig, seen = go.Figure(), set()
    for t in src["data"]:
        if t.get("xaxis") != "x" or t.get("yaxis") != "y":
            continue
        lab, col = ARRIVEE[t["name"]]
        fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="lines", line=dict(color=col, width=2),
                                 name=f"s'arrête sur {lab}", legendgroup=lab, showlegend=lab not in seen))
        seen.add(lab)
    fig.add_hline(y=0, line=dict(color="#555", width=1, dash="dot"))
    fig.add_annotation(x=1, xref="paper", y=0, yanchor="bottom", xanchor="right", showarrow=False,
                       text="section actuelle", font=dict(size=12, color="#555"))
    style(fig, "Montée de gradient exacte : 11 départs, 4 sommets voisins", "pas accepté par la montée",
          "gain sur la section actuelle [nd]")
    return fig


def fig_sections():
    src = nbfig(STUDY / "02_domaine_convergence/robustesse_optimum.ipynb", 5, 1)
    names = {"MC2": ("section actuelle", C["neutre"]), "the optimum of 04/12": ("A", K["a"]),
             "section B": ("B", K["b"]), "section C": ("C", K["c"]), "section D": ("D", K["d"])}
    fig = go.Figure()
    for t in src["data"]:
        lab, col = names[t["name"]]
        fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="lines", name=lab,
                                 line=dict(color=col, width=3 if lab == "section actuelle" else 1.8)))
    style(fig, "Les sections où s'arrêtent les montées", "position le long de la corde, x/c",
          "épaisseur y/c (échelle dilatée)", height=380)
    return fig


# ---------------------------------------------------------------- 3. model of the forces
def fig_covariance():
    src = nbfig(HERE / "covariance_conditions.ipynb", 15)
    fig = go.Figure()
    for t, name, col in zip(src["data"][:2], ("candidates proches de la meilleure section", "candidates lointaines"),
                            (K["c"], K["b"])):
        fig.add_trace(go.Scatter(x=np.array(t["x"]) * 1e3, y=np.array(t["y"]) * 1e3, mode="markers", name=name,
                                 marker=dict(color=col, size=6, opacity=0.75)))
    for t, name, dash in zip(src["data"][2:], ("si les conditions étaient indépendantes",
                                               "si les erreurs étaient parfaitement corrélées"), ("solid", "dash")):
        fig.add_trace(go.Scatter(x=np.array(t["x"]) * 1e3, y=np.array(t["y"]) * 1e3, mode="lines", name=name,
                                 line=dict(color="#666", width=1.2, dash=dash)))
    style(fig, "L'incertitude sur le gain était sous-estimée d'un facteur 3",
          "incertitude du gain, conditions supposées indépendantes [mkt]",
          "incertitude, corrélations comprises [mkt]", height=480, legend_rows=2)
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    fig.update_xaxes(type="log", tickvals=ticks)
    fig.update_yaxes(type="log", tickvals=ticks)
    return fig


def fig_delta_v():
    src = nbfig(HERE / "validite_delta_v.ipynb", 22)
    labels = {"local, rayon 0.03": ("tirées à 0,03 de la meilleure", "#a6dcef"),
              "local, rayon 0.1": ("à 0,1", "#5ab4d6"), "local, rayon 0.3": ("à 0,3", "#2c7fb8"),
              "local, rayon 1": ("à 1", "#253494"), "global": ("lointaines (tout le domaine)", K["b"])}
    fig = go.Figure()
    for t in src["data"]:
        lab, col = labels[t["name"]]
        fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="markers", name=lab, marker=dict(color=col, size=7)))
    fig.add_hline(y=1, line=dict(color="#555", width=1.2, dash="dash"))
    fig.add_annotation(x=0, xref="paper", y=0, yref="y", yanchor="bottom", xanchor="left", showarrow=False,
                       text="erreur = incertitude du modèle", font=dict(size=12, color="#555"))
    style(fig, "La formule rapide du gain est fiable près de la meilleure section, pas loin",
          "distance à la meilleure section (en écarts-types de la famille de profils)",
          "erreur de la formule / incertitude", height=470, legend_rows=2)
    fig.update_xaxes(type="log", tickvals=[0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    fig.update_yaxes(type="log", tickvals=[0.01, 0.1, 1, 10, 100])
    return fig


# ---------------------------------------------------------------- 4. fixed point
def fig_point_fixe():
    rounds = nbfig(HERE / "verifications_boucle_cosa.ipynb", 163)
    errors = nbfig(HERE / "verifications_boucle_cosa.ipynb", 165)
    n = np.concatenate([t["x"] for t in rounds["data"] if t["name"] != "sans équilibre"])
    vals, counts = np.unique(n, return_counts=True)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("tours avant convergence", "erreur de vitesse avant / après"))
    fig.add_trace(go.Bar(x=vals, y=counts, marker_color=C["nouvelle"], showlegend=False,
                         text=counts, textposition="outside"), 1, 1)
    before, after = errors["data"][0]["y"], errors["data"][1]["y"]
    for y, name, col in ((before, "modèle seul, sans point fixe", C["neutre"]), (after, "après le point fixe", C["nouvelle"])):
        x, p = ecdf(y)
        fig.add_trace(go.Scatter(x=x * 1e3, y=p * 100, mode="lines", name=name, line=dict(color=col, width=2.5)), 1, 2)
    fig.add_vline(x=2, line=dict(color="#555", dash="dash", width=1), row=1, col=2)
    fig.add_annotation(x=np.log10(2), y=8, xref="x2", yref="y2", text=" 2 mkt", showarrow=False, xanchor="left",
                       font=dict(size=12, color="#555"))
    x_after = np.asarray([v for v in after if v is not None]) * 1e3
    share = (x_after <= 2).mean() * 100
    print(f"  fig 6: rounds {dict(zip(vals.tolist(), counts.tolist()))}; after the fixed point {share:.1f} % <= 2 mkt, "
          f"max {x_after.max():.2f} mkt; model alone median {np.median(ecdf(before)[0]) * 1e3:.2f} mkt")
    style(fig, "Le point fixe VPP ↔ codes converge vite et redonne la vitesse des codes", height=440)
    fig.update_xaxes(title_text="nombre de tours", dtick=1, row=1, col=1)
    fig.update_yaxes(title_text="nombre de cas", range=[0, 2950], row=1, col=1)
    fig.update_xaxes(title_text="erreur de vitesse [mkt]", type="log", range=[-3, 3.3], dtick=1, exponentformat="none",
                     row=1, col=2)
    fig.update_yaxes(title_text="part des cas sous cette erreur [%]", range=[0, 102], row=1, col=2)
    return fig, share


# ---------------------------------------------------------------- 5. real problem
def fig_probleme_reel():
    d = pd.read_csv(HERE / "carte_verite/carte.csv")
    col = "L2_80_10.50_V"
    sobol = d.loc[d.kind == "sobol", col].dropna()
    cur = d.loc[d.id == "current", col].item()
    ref = d.loc[d.id == "best_ref_1cond", col].item()
    v2 = pd.read_csv(HERE / "carte_lot_F/carte.csv").set_index("id").loc["best_v2_1cond", col]
    print(f"  fig 7: {len(sobol)} drawn sections, best {sobol.max():.4f}; current {cur:.4f}; old loop {ref:.4f}; "
          f"new loop {v2:.4f} kt")
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.16,
                        subplot_titles=("vitesse des sections", "temps de calcul des codes"))
    fig.add_trace(go.Histogram(x=sobol, nbinsx=45, marker_color="#d9d9d9", marker_line=dict(color="#aaa", width=0.5),
                               name="sections tirées au hasard", showlegend=False), 1, 1)
    for x, txt, c, dash, y in ((cur, f"section actuelle<br>{cur:.2f} nd".replace(".", ","), C["actuelle"], "dot", 0.95),
                               (sobol.max(), f"meilleure tirée<br>{sobol.max():.2f}".replace(".", ","), "#666", "dash", 0.62),
                               (v2, f"ancienne et<br>nouvelle boucle<br>{v2:.3f}".replace(".", ","), C["nouvelle"], "solid", 0.95)):
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="y domain",
                      line=dict(color=c, width=2.2, dash=dash))
        fig.add_annotation(x=x, y=y, xref="x", yref="y domain", text=txt, showarrow=False, xanchor="right",
                           align="right", font=dict(size=12, color=c), bgcolor="rgba(255,255,255,0.85)")
    # code time [h], dossier_verifications.md sections 7 and 8: 27 359 s, 8 863 s, 9.87 h + 283.2 h
    hours = [("tirage uniforme", 9.87 + 283.2, "#bdbdbd"), ("ancienne boucle", 27359 / 3600, C["ancienne"]),
             ("nouvelle boucle", 8863 / 3600, C["nouvelle"])]
    fig.add_trace(go.Bar(y=[h[0] for h in hours], x=[h[1] for h in hours], orientation="h", showlegend=False,
                         marker_color=[h[2] for h in hours], text=[f"{h[1]:.1f} h".replace(".", ",") if h[1] < 10 else f"{h[1]:.0f} h"
                                                                   for h in hours],
                         textposition="outside", cliponaxis=False), 1, 2)
    style(fig, "Vrai problème, une condition de vent : même vitesse, 3 fois moins de calcul", height=430)
    fig.update_xaxes(title_text="vitesse du bateau, code de niveau 2 [nd]", row=1, col=1)
    fig.update_yaxes(title_text="nombre de sections", row=1, col=1)
    fig.update_xaxes(title_text="heures de calcul (échelle log.)", type="log", range=[0, 3.1],
                     tickvals=[1, 2, 5, 10, 20, 50, 100, 200, 500], row=1, col=2)
    return fig


# ---------------------------------------------------------------- 6. benchmark
def fig_paysages():
    src = nbfig(HERE / "benchmark/benchmark_cosa.ipynb", 8)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("problème à deux bassins", "problème à cinq bassins"))
    for col, idx in ((1, range(0, 4)), (2, range(4, 8))):
        t = [src["data"][i] for i in idx]
        fig.add_trace(go.Contour(x=t[0]["x"], y=t[0]["y"], z=t[0]["z"], colorscale="Viridis", ncontours=25,
                                 line=dict(width=0.3), showscale=col == 2,
                                 colorbar=dict(title=dict(text="vitesse<br>vraie [nd]", side="top"), len=0.9)),
                      1, col)
        for tr, name, mk in ((t[1], "sommet d'un bassin", dict(color="white", size=11, symbol="x", line=dict(color="black", width=1))),
                             (t[2], "meilleur optimum", dict(color="gold", size=18, symbol="star",
                                                             line=dict(color="black", width=1))),
                             (t[3], "départ", dict(color="white", size=12, symbol="circle",
                                                   line=dict(color="black", width=2)))):
            fig.add_trace(go.Scatter(x=tr["x"], y=tr["y"], mode="markers", marker=mk, name=name,
                                     showlegend=col == 1), 1, col)
    style(fig, "Deux des problèmes tests : plusieurs bassins, départ hors du bon", height=470)
    fig.update_xaxes(title_text="coordonnée de forme 1")
    fig.update_yaxes(title_text="coordonnée de forme 2", row=1, col=1)
    return fig


ARMS = {"v1": ("ancienne boucle", C["ancienne"]), "v2": ("nouvelle boucle", C["nouvelle"]),
        "ego": ("EGO sur la vitesse", C["ego"]), "ascent": ("montée de gradient", C["montee"])}


def rgba(hexcol, a):
    h = hexcol.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def fig_perte_temps():
    src = nbfig(HERE / "benchmark/benchmark_cosa.ipynb", 19)
    fig = go.Figure()
    data = src["data"]
    for band, med in zip(data[0::2], data[1::2]):
        arm = med["name"].split(" ")[0]
        if arm not in ARMS:
            continue
        name, col = ARMS[arm]
        fig.add_trace(go.Scatter(x=band["x"], y=band["y"], fill="toself", fillcolor=rgba(col, 0.13),
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=med["x"], y=med["y"], mode="lines", name=name, line=dict(color=col, width=2.5)))
    style(fig, "Problème à deux bassins : l'ancienne boucle reste bloquée, les autres en sortent",
          "temps de calcul des codes dépensé [s]", "perte de vitesse [nd]")
    return fig


def fig_bassins():
    # dossier_verifications.md section 9, reading (a): seeds out of 10 ending in the global basin (EGO on k5: 8 of 8)
    cases = ["deux bassins", "cinq bassins", "bassin étroit", "code rapide<br>trompeur", "zone où le code<br>juste échoue",
             "quatre conditions<br>de vent", "<b>dimension 5</b>"]
    res = {"v1": [1, 7, 0, 0, 1, 0, 3], "v2": [9, 8, 7, 5, 10, 8, 3], "ego": [10, 10, 8, 10, 10, 10, 8],
           "ascent": [10, 10, 9, 0, 10, 9, 8]}
    fig = go.Figure()
    for arm in ("v1", "v2", "ego", "ascent"):
        name, col = ARMS[arm]
        text = [str(v) for v in res[arm]]
        if arm == "ego":
            text[-1] = "8/8"
        fig.add_trace(go.Bar(x=cases, y=res[arm], name=name, marker_color=col, text=text, textposition="outside",
                             cliponaxis=False))
    style(fig, "À budget égal, combien de runs trouvent le bon bassin ?", None, "graines sur 10 dans le bon bassin",
          height=470)
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(range=[0, 11.2], dtick=2)
    return fig


# ---------------------------------------------------------------- 7. why
def fig_zscore():
    src = nbfig(HERE / "benchmark/diagnostic_k5.ipynb", 8)
    succes = {"seed 4", "seed 5", "seed 6"}             # diagnostic_k5.ipynb, conclusion 5
    fig, seen = go.Figure(), set()
    fig.add_hrect(y0=-2, y1=2, fillcolor="#e6e6e6", line_width=0, layer="below")
    fig.add_annotation(x=1, xref="paper", y=-1.8, text="zone d'un modèle honnête (±2)", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=12, color="#555"))
    for t in src["data"]:
        ok = t["name"] in succes
        lab = "graine où la boucle réussit" if ok else "graine où la boucle échoue"
        fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="lines", name=lab, legendgroup=lab,
                                 showlegend=lab not in seen,
                                 line=dict(color="#555" if ok else C["nouvelle"], width=1.6 if ok else 2,
                                           dash="dash" if ok else "solid")))
        seen.add(lab)
    style(fig, "Dimension 5 : au sommet jamais visité, le modèle se trompe et se croit sûr",
          "itération de la nouvelle boucle", "(vrai − prédit) / incertitude annoncée")
    return fig


def fig_apport_sections():
    src = nbfig(HERE / "benchmark/mesure_incertitude.ipynb", 5)
    names = {"FAR": ("sections les plus éloignées de tout calcul", K["c"]),
             "EI": ("sections choisies par le critère (amélioration espérée)", K["b"]),
             "LOOP": ("sections choisies par la nouvelle boucle", C["nouvelle"])}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, shared_yaxes=True,
                        subplot_titles=("dimension 2 (deux bassins)", "dimension 5"))
    for col, ax in ((1, "x9"), (2, "x11")):
        for t in src["data"]:
            if t.get("xaxis") != ax or "niveau 2" not in t["name"]:      # thick lines = sections at levels 1 + 2
                continue
            rule = t["name"].split(" ")[0]
            lab, c = names[rule]
            fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="lines+markers", name=lab, legendgroup=rule,
                                     showlegend=col == 1, line=dict(color=c, width=2.5), marker=dict(size=6)),
                          1, col)
    fig.add_hline(y=1, line=dict(color="#555", width=1, dash="dot"))
    style(fig, "Les sections lointaines améliorent le modèle, celles du critère le dégradent d'abord",
          "nombre de sections ajoutées", None, height=470, legend_rows=2)
    fig.update_yaxes(title_text="erreur du modèle / erreur initiale", row=1, col=1)
    return fig


# ---------------------------------------------------------------- 8. level correction
def fig_correction():
    src = nbfig(HERE / "mesure_correction_niveau.ipynb", 7)
    fig = go.Figure()
    for t, name, col, dash in zip(src["data"][3:6], ("sans correction (code rapide seul)",
                                                     "corrigé par 1 calcul du code juste",
                                                     "corrigé par 2 calculs"),
                                  (C["neutre"], C["ego_corr"], C["ego_corr"]), ("solid", "solid", "dot")):
        fig.add_trace(go.Scatter(x=t["x"], y=np.array(t["y"]) * 100, mode="lines", name=name,
                                 line=dict(color=col, width=2.5, dash=dash)))
    fig.add_vline(x=2, line=dict(color="#555", dash="dash", width=1))
    fig.add_annotation(x=np.log10(2), y=5, text=" 2 mkt", showarrow=False, xanchor="left",
                       font=dict(size=12, color="#555"))
    style(fig, "Un seul calcul du code juste par condition enlève le biais du code rapide",
          "erreur de vitesse par rapport au code juste [mkt]", "sections sous cette erreur [%]",
          legend_rows=2)
    fig.update_xaxes(type="log", dtick=1, exponentformat="none")
    fig.update_yaxes(range=[0, 102])
    return fig


# ---------------------------------------------------------------- 9. expensive top level
def fig_campagne():
    src = nbfig(HERE / "banc_attitudes/campagne_attitudes.ipynb", 6)
    xlab = {"2 niveaux": "sans niveau haut", "T=600 s": "10 min", "T=3600 s": "1 h", "T=10800 s": "3 h"}
    arms = {"v2": ("nouvelle boucle", C["nouvelle"]), "ego": ("EGO sur la vitesse", C["ego"]),
            "ego_corr": ("EGO corrigé", C["ego_corr"]), "ascent": ("montée de gradient", C["montee"])}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, shared_yaxes=True,
                        subplot_titles=("une condition de vent", "quatre conditions de vent"))
    for t in src["data"]:
        col = 1 if t.get("xaxis") == "x" else 2
        name, c = arms[t["name"]]
        fig.add_trace(go.Bar(x=[xlab[x] for x in t["x"]], y=np.array(t["y"]) * 100, name=name, marker_color=c,
                             legendgroup=name, showlegend=col == 1), 1, col)
    style(fig, "Niveau haut coûteux par attitude : l'EGO corrigé reste le meilleur", height=450)
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(title_text="coût d'un calcul du niveau haut, par attitude")
    fig.update_yaxes(title_text="graines dans le bon bassin [%]", range=[0, 105], row=1, col=1)
    return fig


# ---------------------------------------------------------------- 10-11. schematics (no study numbers inside)
def blank(fig, height, xr, yr, xt=None, yt=None, b=None):
    style(fig, None, height=height)
    fig.update_xaxes(range=xr, showticklabels=False, showgrid=False, zeroline=False, title_text=xt,
                     showline=bool(xt))
    fig.update_yaxes(range=yr, showticklabels=False, showgrid=False, zeroline=False, title_text=yt,
                     showline=bool(yt))
    fig.update_layout(margin=dict(t=20) if b is None else dict(t=10, b=b))
    return fig


def arrow(fig, x0, y0, x1, y1, col="#555"):
    fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", text="",
                       showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=1.8, arrowcolor=col)


def schema_hybride():
    fig = go.Figure()
    steps = [(1.1, 3.2, "<b>1. Vitesse prédite</b><br>VPP sur le modèle des efforts<br>+ incertitude du gain<br>"
                        "→ amélioration espérée", False),
             (3.7, 3.2, "<b>2. UNE section</b><br>celle qui maximise<br>l'amélioration espérée<br>sur tout le domaine",
              True),
             (6.3, 3.2, "<b>3. Évaluation</b><br>point fixe VPP ↔ codes,<br>niveau choisi par<br>la règle actuelle",
              False),
             (6.3, 0.9, "<b>4. Comparaison</b><br>avec la meilleure section<br>(règle d'équité actuelle)", False),
             (1.1, 0.9, "<b>5. Mise à jour</b><br>du modèle des efforts", False)]
    for x, y, txt, hot in steps:
        fig.add_shape(type="rect", x0=x - 1.1, x1=x + 1.1, y0=y - 0.8, y1=y + 0.8,
                      line=dict(color=C["nouvelle"] if hot else "#888", width=3 if hot else 1.2),
                      fillcolor="rgba(214,39,40,0.08)" if hot else "#fafafa")
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, font=dict(size=13))
    arrow(fig, 2.2, 3.2, 2.6, 3.2)
    arrow(fig, 4.8, 3.2, 5.2, 3.2)
    arrow(fig, 6.3, 2.4, 6.3, 1.7)
    arrow(fig, 5.2, 0.9, 2.2, 0.9)
    arrow(fig, 1.1, 1.7, 1.1, 2.4)
    fig.add_annotation(x=3.7, y=0.9, yshift=12, text="tant que le budget de codes n'est pas épuisé",
                       showarrow=False, font=dict(size=12, color="#555"))
    # the current batch, in grey
    fig.add_shape(type="rect", x0=8.1, x1=10.4, y0=1.6, y1=3.9, line=dict(color="#bbb", width=1, dash="dot"),
                  fillcolor="#f4f4f4", layer="below")
    fig.add_annotation(x=9.25, y=3.6, text="<b>aujourd'hui, étape 2 :</b><br>9 sections à la fois", showarrow=False,
                       font=dict(size=12, color="#777"))
    rng = np.random.default_rng(3)
    near = np.c_[8.75 + 0.22 * rng.standard_normal(6), 2.5 + 0.22 * rng.standard_normal(6)]
    far = np.array([[9.9, 3.0], [9.7, 1.9], [8.4, 1.85]])
    fig.add_trace(go.Scatter(x=near[:, 0], y=near[:, 1], mode="markers", marker=dict(color="#999", size=8),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=far[:, 0], y=far[:, 1], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(color="white", size=8, line=dict(color="#999", width=1.5))))
    fig.add_annotation(x=9.25, y=1.35, text="6 proches de la meilleure (●)<br>+ 3 lointaines (○)", showarrow=False,
                       font=dict(size=12, color="#777"))
    return blank(fig, 330, [0, 10.5], [0, 4.1], b=10)


SOMMET = {"M_A": ("modèle des efforts de l'algorithme", C["nouvelle"]),
          "M_B": ("modèle des efforts, écart à une section de référence", K["b"]),
          "M_C": ("modèle de la vitesse de l'EGO", C["ego"])}


def fig_sommet():
    # per-state table printed in cell 2 of mesure_modele_sommet.ipynb (dimension 5 = case k5)
    with open(HERE / "benchmark/mesure_modele_sommet.ipynb", encoding="utf-8") as f:
        text = "".join("".join(o["text"]) for o in json.load(f)["cells"][2]["outputs"] if "text" in o)
    rows = [l.split() for l in text.splitlines()[1:] if l.split() and l.split()[0] == "k5"]
    d = pd.DataFrame([(r[1], r[2], r[3], float(r[4]), float(r[5]), float(r[12])) for r in rows],
                     columns=["seed", "it", "model", "err", "sigma", "rank_ei"])
    d["etat"] = "graine " + d.seed + "<br>itér. " + d.it
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.15,
                        subplot_titles=("erreur au sommet ± 2 incertitudes annoncées",
                                        "rang du sommet par amélioration espérée"))
    for k, (m, (name, col)) in enumerate(SOMMET.items()):
        g = d[d.model == m]
        x = np.arange(len(g)) + (k - 1) * 0.22
        fig.add_trace(go.Scatter(x=x, y=g.err, mode="markers", name=name, legendgroup=m,
                                 marker=dict(color=col, size=9),
                                 error_y=dict(type="data", array=2 * g.sigma, color=col, thickness=1.5)), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=np.maximum(g.rank_ei, 1e-3) * 100, mode="markers", showlegend=False,
                                 legendgroup=m, marker=dict(color=col, size=9)), 1, 2)
    labels = d[d.model == "M_A"].etat.tolist()
    fig.add_hline(y=0, line=dict(color="#555", width=1), row=1, col=1)
    fig.add_hline(y=5, line=dict(color="#555", width=1, dash="dash"), row=1, col=2)
    fig.add_annotation(x=1, xref="x2 domain", y=np.log10(5), yref="y2", text="5 % de tête", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=12, color="#555"))
    style(fig, "Au sommet non visité, le modèle de l'EGO ne fait pas mieux que celui des efforts", height=480,
          legend_rows=2)
    fig.update_xaxes(tickvals=list(range(len(labels))), ticktext=labels, tickangle=0, tickfont=dict(size=12))
    fig.update_yaxes(title_text="gain prédit − gain vrai [nd]", row=1, col=1)
    fig.update_yaxes(title_text="sections classées devant [%]", type="log", autorange="reversed",
                     tickvals=[0.1, 1, 5, 10, 50], ticktext=["0,1 (en tête)", "1", "5", "10", "50"], row=1, col=2)
    return fig


def fig_decisions():
    # weekend records, dimension 5, ranges over runs (numbers given by the coordinator from the run records)
    rows = [("décisions successives<br>(modèle remis à jour entre deux)", (14, 35), (280, 570)),
            ("sections calculées<br>par décision", (9, 9), (1, 1)),
            ("sections calculées<br>au niveau haut", (15, 18), (10, 13))]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.1, subplot_titles=[r[0] for r in rows])
    for j, (_, loop, ego) in enumerate(rows, start=1):
        for name, (lo, hi), col in (("nouvelle boucle", loop, C["nouvelle"]), ("EGO sur la vitesse", ego, C["ego"])):
            txt = f"{lo}" if lo == hi else f"{lo} à {hi}"
            fig.add_trace(go.Bar(x=[name], y=[hi], marker_color=col, text=[txt], textposition="outside",
                                 cliponaxis=False, showlegend=False), 1, j)
        fig.update_yaxes(range=[0, 1.18 * max(loop[1], ego[1])], row=1, col=j)
    style(fig, "La différence la plus nette : le nombre de décisions successives", height=400)
    fig.update_layout(margin=dict(b=50, t=115), height=430)
    fig.update_annotations(font=dict(size=13))
    return fig


def schema_correction():
    a = np.linspace(0, 1, 200)
    bas = 0.15 + 0.6 * a + 0.35 * a ** 2
    haut = bas + 0.13 + 0.06 * a
    demande = 0.62
    a_eq = a[np.argmin(np.abs(bas - demande))]
    f_bas, f_haut = np.interp(a_eq, a, bas), np.interp(a_eq, a, haut)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a, y=haut, mode="lines", name="niveau haut (jamais calculé ailleurs qu'en a*)",
                             line=dict(color=C["ego_corr"], width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=a, y=bas, mode="lines", name="effort du foil, niveau bas",
                             line=dict(color="#444", width=2.5)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[demande, demande], mode="lines", name="effort demandé par l'équilibre",
                             line=dict(color="#999", width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=[a_eq], y=[f_bas], mode="markers", showlegend=False,
                             marker=dict(color="#444", size=12)))
    fig.add_trace(go.Scatter(x=[a_eq], y=[f_haut], mode="markers", name="le seul calcul du niveau haut",
                             marker=dict(color=C["ego_corr"], size=13, symbol="diamond")))
    fig.add_shape(type="line", x0=a_eq, x1=a_eq, y0=0, y1=f_bas, line=dict(color="#999", width=1, dash="dot"))
    arrow(fig, a_eq, f_bas, a_eq, f_haut, C["ego_corr"])
    for x, y, txt, xa in ((a_eq, 0.03, "a*", "center"), (a_eq + 0.02, f_bas - 0.07, "① équilibre au niveau bas", "left"),
                          (a_eq + 0.02, f_bas - 0.17, "② sensibilité exacte dV/dC en a*", "left"),
                          (a_eq - 0.02, f_haut + 0.08, "③ ΔF = F<sub>haut</sub>(a*) − F<sub>bas</sub>(a*)",
                           "right")):
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, xanchor=xa, font=dict(size=13))
    fig.add_annotation(x=0.98, y=0.12, xanchor="right", showarrow=False, font=dict(size=14),
                       text="④ V<sub>haut</sub> ≈ V<sub>bas</sub> + dV/dC · ΔF", bordercolor=C["ego_corr"],
                       borderwidth=1.5, borderpad=6, bgcolor="white")
    return blank(fig, 420, [0, 1], [0, 1.35], "attitude du foil", "effort", )


INTRO_BRIQUES = (
    "<p>Idée directrice : garder ce qui fait la spécificité de l'algorithme, un modèle des <b>efforts</b> en (section, "
    "attitude) construit pendant la recherche et lu par le VPP, et corriger ce qu'un EGO fait mieux. La dernière "
    "colonne dit ce qui est <b>mesuré</b>, <b>décidé</b>, ou seulement <b>proposé / en test</b>.</p>")
_ROWS = [
    ("1. Modèle des efforts", "co-krigeage en (section, attitude), plusieurs niveaux",
     "bon près des sections calculées (mesuré)", "aucune", "conservé"),
    ("2. Juger une section", "point fixe VPP ↔ codes au niveau bas : 2 à 6 tours, vitesse des codes à 1,8 mkt près "
     "au niveau haut", "erreur d'interpolation propre de 1,2 mkt",
     "correction au premier ordre par la dernière valeur de code (sous 0,4 mkt)", "mesuré, à intégrer"),
    ("3. Passer au niveau haut", "point fixe complet au niveau haut", "20 à 27 calculs pour 9 conditions de vent",
     "un calcul par condition à l'équilibre du niveau bas + correction au premier ordre (erreur médiane 22,5 → "
     "0,21 mkt, 302 sections)", "mesuré sur la carte de référence, à vérifier sur le code lui-même"),
    ("4. Incertitude sur la vitesse", "déduite du seul modèle des efforts : d<sup>T</sup>Σd (d = sensibilités "
     "exactes du VPP)", "3 à 11 fois trop petite au sommet non visité",
     "terme d'écart sur la vitesse, nul aux sections calculées, croissant loin d'elles, taille estimée sur les erreurs "
     "passées de la boucle : Var(V) = Var(écart) + d<sup>T</sup>Σd",
     "testé, non retenu sous cette forme : bon bassin 3 graines sur 9 finies en dimension 5 (promesse 8 sur 10) ; l'incertitude ajoutée reste trop petite au sommet non visité"),
    ("5. Critère de choix", "amélioration espérée lue sur des candidates tirées, deux familles (proches / lointaines), "
     "nombres réglés à la main", "le maximum exact seul ne suffit pas (4 sur 10) tant que la brique 4 n'est pas "
     "réparée", "un seul critère : l'amélioration espérée de la vitesse, maximisée sur tout le domaine ; aucun "
     "nombre réglé à la main", "décidé, à construire pas à pas"),
    ("6. Garantie d'exploration", "aucune", "l'exploration lointaine s'éteint après la première itération",
     "une section par itération au point admissible le plus éloigné de tout calcul (règle publiée : le plus grand "
     "trou tend vers zéro) ; ces sections réduisent l'erreur vraie du modèle de 20 à 50 % (mesuré)",
     "décidé ; part à fixer par la mesure"),
    ("7. Sections déjà vues", "les sections du plan de départ ne sont jamais reproposées", "—",
     "elles entrent dans l'archive : 3 → 4 graines sur 10 en dimension 5 (mesuré)", "codé, en option"),
    ("8. Choix du niveau de code", "le niveau haut n'est presque jamais demandé",
     "vrai run : 30 itérations de suite au niveau bas, 67 mkt de gain illusoire",
     "trois règles publiées, à classer par la mesure", "à mesurer"),
]
TABLE_BRIQUES = ("<table class='briques'><tr><th>brique</th><th>aujourd'hui</th><th>défaut mesuré</th>"
                 "<th>amélioration</th><th>état</th></tr>"
                 + "".join(f"<tr{' class=hot' if r[0].startswith('<b>') else ''}>"
                           + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in _ROWS) + "</table>"
                 "<p>Trois réparations de la boucle actuelle ont été testées et réfutées en dimension 5 : maximum "
                 "exact du critère (4 graines sur 10), terme d'écart sur la vitesse (3 sur 9), modèle de l'écart des "
                 "efforts à une section de référence (pas mieux). L'étape suivante change donc la façon dont la "
                 "boucle <b>décide</b>, pas son modèle.</p>")
INTRO_EGO = (
    "<p>La meilleure méthode mesurée jusqu'ici sur les problèmes tests. Elle n'a pas de modèle des efforts, seulement "
    "un modèle de la vitesse, mais elle est construite avec les briques de l'algorithme. Pour une section et une "
    "condition de vent :</p><ol>"
    "<li>équilibre au niveau bas par point fixe : attitude a*, vitesse V<sub>bas</sub> ;</li>"
    "<li>sensibilités exactes du VPP dV/dC en a* ;</li>"
    "<li>un seul calcul du niveau haut en a* : ΔF = F<sub>haut</sub>(a*) − F<sub>bas</sub>(a*) ;</li>"
    "<li>correction V<sub>haut</sub> ≈ V<sub>bas</sub> + dV/dC · ΔF ;</li>"
    "<li>cette vitesse entre dans un modèle multi-fidélité de la vitesse ;</li>"
    "<li>l'amélioration espérée, maximisée sur le domaine, choisit la section suivante.</li></ol>")
OUTRO_EGO = (
    "<p><b>Pourquoi il gagne sur les tests :</b> son incertitude porte sur la vitesse elle-même, elle grandit donc "
    "seule loin des sections calculées ; et une vitesse de niveau haut ne coûte qu'un calcul par condition. "
    "<b>Ses limites :</b> un calcul n'informe que la section calculée (rien n'est réutilisé entre attitudes ou "
    "conditions de vent voisines) ; le coût de son propre modèle explose avec le nombre de points (limite atteinte "
    "en dimension 5) ; si le profil de vent change, il repart de zéro, alors que le modèle des efforts reste "
    "valable.</p>")
INTRO_SOMMET = (
    "<p>L'EGO trouve le bon bassin et pas la boucle : son modèle de la vitesse prédit-il mieux le sommet ? Mesure "
    "hors ligne : mêmes données, trois modèles, au sommet non visité.</p>")
ALGO_HYBRIDE = (
    "<p>Un EGO dans sa façon de décider, avec le modèle des efforts et l'évaluation de l'algorithme. Test lancé ce "
    "soir ; promesse écrite avant : bon bassin pour au moins 8 graines sur 10 en dimension 5, et au moins 5 fois plus "
    "de décisions successives que la boucle actuelle.</p><div class='algo'>"
    "<p><b>Données</b> : domaine admissible des sections ; codes à plusieurs niveaux de fidélité et leurs coûts ; VPP "
    "exact et ses sensibilités ; conditions de vent ; budget de temps de codes.</p>"
    "<p><b>Initialisation</b> (inchangée) : plan de départ de calculs de codes répartis en (section, attitude) ; modèle "
    "des efforts (co-krigeage) ajusté ; meilleure section = la section de départ.</p>"
    "<p><b>Répéter jusqu'à épuisement du budget :</b></p><ol>"
    "<li>Pour toute section admissible z : vitesse prédite V(z) = VPP résolu sur la moyenne du modèle des efforts, à "
    "l'attitude d'équilibre propre à z ; incertitude du gain sur la meilleure section = propagation au premier ordre de "
    "la covariance du modèle des efforts par les sensibilités exactes du VPP, covariance avec la meilleure section "
    "comprise ; amélioration espérée EI(z).</li>"
    "<li class='chg'><b>Le changement</b> : la section de l'itération est l'<b>unique</b> section qui maximise EI sur "
    "tout le domaine admissible (aujourd'hui : 9 sections à la fois, 6 tirées près de la meilleure et 3 loin).</li>"
    "<li>L'évaluer : point fixe VPP ↔ codes (équilibre sur le modèle, codes à cette attitude, injection, jusqu'à ce "
    "que l'attitude ne bouge plus), au niveau choisi par la règle de niveau actuelle.</li>"
    "<li>La comparer à la meilleure section par la règle d'équité actuelle ; mettre à jour la meilleure.</li>"
    "<li>Mettre à jour le modèle des efforts avec les nouveaux calculs (paramètres réestimés par la règle actuelle)."
    "</li></ol><p>Aucun arrêt autre que le budget.</p></div>")
APRES_HYBRIDE = (
    "<p><b>Briques à ajouter ensuite, une à la fois, chacune avec sa mesure :</b></p><ul>"
    "<li>un calcul du niveau haut par condition, avec correction au premier ordre, quand une section va devenir la "
    "meilleure (mesuré : 22,5 → 0,21 mkt) ;</li>"
    "<li>une section au point admissible le plus éloigné de tout calcul, part fixée par la mesure ;</li>"
    "<li>un maximiseur déterministe, avec preuve à la limite ;</li><li>la règle de choix du niveau.</li></ul>")



# ---------------------------------------------------------------- page
def main():
    f1, dv_max, n_two = fig_equilibres()
    f6, share = fig_point_fixe()
    dv_txt = f"{dv_max:.2f}".replace(".", ",")
    share_txt = f"{share:.1f}".replace(".", ",")
    groups = [
        ("1. Le VPP : un ou deux équilibres ? (début décembre)",
         "Le VPP rend-il toujours le même équilibre ? 100 sections, 4 départs du solveur chacune, vent à 45°.",
         [(f1, f"Chaque point est un équilibre trouvé par l'ancien VPP pour une section, à 45° et 16 nœuds de vent : "
               f"en abscisse la gîte du bateau, en ordonnée sa vitesse. Un trait gris relie les deux équilibres d'une "
               f"même section. À partir de 15,5 nœuds de vent, presque chaque section a deux équilibres "
               f"({n_two} sur 100 ici), et c'est le point de départ du solveur qui choisit : jusqu'à "
               f"{dv_txt} nd d'écart. D'où un nouveau VPP exact, à équilibre unique, utilisé dans toute la suite.")]),
        ("2. Montée de gradient exacte sur la section (04-09/12)",
         "Gradient exact de la vitesse par rapport aux 16 coefficients de forme, à travers le VPP ; montée sous "
         "contraintes (raideur, cavitation) depuis 11 départs. Niveau 1, ancien VPP.",
         [(fig_montees(), "Chaque courbe est une montée : gain de vitesse sur la section actuelle (moyenne pondérée "
                          "sur un profil de vents), à chaque pas accepté. La couleur dit sur quelle section la montée "
                          "s'arrête. 7 montées sur 11 finissent sur la même section A (+0,226 nd), les autres sur trois "
                          "sections voisines B, C et D : la montée trouve un sommet local, pas forcément le plus haut."),
          (fig_sections(), "Les sections d'arrivée, épaisseur dilatée, contre la section actuelle (gris épais). "
                           "Recalculées avec le code de profil plus juste (XFOIL) : A +0,221 nd, B +0,221, D +0,206. "
                           "C, que le code rapide plaçait en tête (+0,231), retombe à +0,190 : son avance était une "
                           "erreur du code rapide.")]),
        ("3. Le modèle des efforts : incertitude et formule du gain (11-17/12)",
         "Les candidates sont classées par <i>amélioration espérée</i> : gain prédit pondéré par l'incertitude. Deux "
         "contrôles, sur le modèle d'un run de novembre (ancien VPP, foil flexible).",
         [(fig_covariance(), "Chaque point est une section candidate. En abscisse, l'incertitude du gain de vitesse "
                             "telle que l'algorithme la calcule, en traitant les conditions de vent comme "
                             "indépendantes ; en ordonnée, la même incertitude quand on tient compte de la corrélation "
                             "des erreurs du modèle d'une condition à l'autre. Les points sont au-dessus de la "
                             "diagonale : l'incertitude était sous-estimée d'un facteur 3,4 en médiane."),
          (fig_delta_v(), "Le gain d'une candidate est estimé par une formule du premier ordre (variation des efforts "
                          "× sensibilité exacte de la vitesse aux efforts), sans relancer le VPP. Chaque point est une "
                          "candidate : en abscisse sa distance à la meilleure section, en ordonnée l'erreur de la "
                          "formule divisée par l'incertitude du modèle. Jusqu'à une distance d'environ 1, l'erreur "
                          "reste sous l'incertitude ; pour les candidates lointaines elle vaut environ 6 fois "
                          "l'incertitude en médiane.")]),
        ("4. L'audit du 17/12 et la nouvelle boucle : le point fixe VPP ↔ codes",
         "L'audit a montré que les deux garanties de l'algorithme ne tenaient pas (vitesse des codes, exploration). "
         "Cœur de la nouvelle boucle, le <i>point fixe</i> : VPP sur le modèle → codes à l'équilibre trouvé → modèle "
         "mis à jour, jusqu'à ce que l'attitude ne bouge plus.",
         [(f6, f"À gauche : nombre de tours avant que l'attitude d'équilibre ne bouge plus, pour chaque cas (section × "
               f"condition de vent × niveau de code) : 2 tours le plus souvent, 6 au plus. À droite : part des cas "
               f"dont l'erreur de vitesse, mesurée contre une surface de réponse très fine des codes, est sous une "
               f"valeur donnée. Le modèle seul se trompe de quelques mkt (et jusqu'à 1,5 nd) ; après le point fixe, "
               f"{share_txt} % des cas sont sous 2 mkt, et tous ceux du niveau 2 sous 1,8 mkt.")]),
        ("5. Le vrai problème, une condition de vent (18-20/12)",
         "Vent réel à 80°, 10,5 nœuds ; mêmes départ et réglages pour les deux boucles. Juge : 1 185 sections tirées "
         "uniformément, calculées par les deux codes.",
         [(fig_probleme_reel(), "À gauche : histogramme de la vitesse (code de niveau 2) des sections tirées au hasard "
                                "(1 166 sur 1 185 calculées au niveau 2) ; traits verticaux : la section actuelle, la meilleure section tirée, et les "
                                "sections trouvées par l'ancienne et la nouvelle boucle (14,217 nd toutes deux, à "
                                "0,5 mkt près). À droite : temps de calcul des codes dépensé, échelle logarithmique. "
                                "La nouvelle boucle atteint la vitesse de l'ancienne avec 3,1 fois moins de calcul, et "
                                "les deux battent un tirage plus de 100 fois plus coûteux (dont 283 h au niveau 2).")]),
        ("6. Comparaison à coût égal sur des problèmes tests (19-20/12)",
         "Problèmes analytiques qui imitent la chaîne, d'optimum connu, à plusieurs <i>bassins</i> (régions menant "
         "chacune à un sommet local). Même budget de temps de codes pour tous ; 10 <i>graines</i> (tirages du "
         "problème et du départ) par cas.",
         [(fig_paysages(), "Deux des problèmes tests en dimension 2 (deux coordonnées de forme) ; la couleur est la "
                           "vitesse vraie. L'étoile est le meilleur optimum, le rond blanc le départ, les croix les "
                           "sommets des bassins. Le départ est toujours placé hors du bon bassin."),
          (fig_perte_temps(), "Problème à deux bassins : perte de vitesse (vitesse du meilleur optimum moins celle de "
                              "la meilleure section trouvée) en fonction du temps de codes dépensé ; ligne = médiane "
                              "des 10 graines, bande = quartiles. L'ancienne boucle reste dans le mauvais bassin "
                              "(perte 0,1 nd) ; la nouvelle boucle et l'EGO en sortent ; la montée de gradient garde "
                              "le petit biais du code rapide (0,003 nd)."),
          (fig_bassins(), "Nombre de graines sur 10 qui finissent dans le bon bassin, au même budget (4 000 s de "
                          "temps de codes), pour les 7 problèmes tests : 6 en dimension 2, un en dimension 5. La "
                          "nouvelle boucle fait au moins aussi bien que l'ancienne partout ; l'EGO sur la vitesse au "
                          "moins aussi bien que la nouvelle boucle partout. En dimension 5, la nouvelle boucle ne "
                          "trouve le bon bassin que 3 fois sur 10 (EGO : 8 graines calculées sur 8).")]),
        ("7. Pourquoi la nouvelle boucle échoue en dimension 5 (21/12)",
         "La boucle visite les flancs du bon bassin, jamais son sommet. Chercher le maximum exact du critère ne "
         "règle rien (4 graines sur 10 au lieu de 3).",
         [(fig_zscore(), "Au sommet du bon bassin, jamais calculé par la boucle : écart entre le gain vrai et le gain "
                         "prédit par le modèle, divisé par l'incertitude que le modèle annonce, à chaque itération ; "
                         "une courbe par graine. Un modèle honnête resterait dans la bande grise. Dans les graines "
                         "perdues, l'écart vaut 3 à 11 : le modèle sous-estime le sommet et s'en croit sûr, donc le "
                         "critère ne va jamais le voir."),
          (fig_apport_sections(), "Ce que rapporte au modèle chaque section ajoutée, au début d'un run : erreur vraie "
                                  "moyenne de la vitesse prédite (sur 2 000 sections de contrôle), divisée par sa "
                                  "valeur initiale ; moyenne de 3 graines. Sous la ligne pointillée, le modèle "
                                  "s'améliore. Les sections placées le plus loin de tous les calculs l'améliorent ; "
                                  "celles choisies par le critère, ou par la boucle, le dégradent d'abord, surtout en "
                                  "dimension 5.")]),
        ("8. Enlever le biais entre niveaux avec un seul calcul (21/12)",
         "Un seul calcul du code juste par condition de vent, à l'équilibre du code rapide, puis une correction au "
         "premier ordre. Mesuré sur 302 sections de la carte de référence.",
         [(fig_correction(), "Part des sections dont l'erreur de vitesse, par rapport au code juste, est sous une "
                             "valeur donnée, à 80° / 10,5 nœuds (300 sections). Sans correction (gris), l'erreur "
                             "médiane est de 22,5 mkt ; avec un calcul (vert), elle tombe à 0,21 mkt et 99,7 % des "
                             "sections sont sous 2 mkt. Un second calcul (pointillé) ne sert que pour viser bien "
                             "mieux que 1 mkt.")]),
        ("9. Un niveau haut coûteux à chaque attitude, comme la CFD (22/12)",
         "On ajoute aux problèmes tests un niveau haut qui coûte 10 min, 1 h ou 3 h par attitude. L'<i>EGO corrigé</i> "
         "corrige chaque vitesse par un seul calcul du niveau haut (partie 8).",
         [(fig_campagne(), "Part des graines qui finissent dans le bon bassin, selon le coût d'un calcul du niveau "
                           "haut ; à gauche une condition de vent, à droite quatre. La nouvelle boucle, pas encore "
                           "réparée, ne passe jamais devant l'EGO ; l'EGO corrigé trouve le bon bassin dans tous les "
                           "cas. À une condition, 1 à 3 runs de la nouvelle boucle se sont arrêtés sur une erreur et "
                           "ne sont pas comptés.")]),
    ]

    groups += [
        ("10. L'amélioration visée, brique par brique", INTRO_BRIQUES + TABLE_BRIQUES, []),
        ("11. L'EGO corrigé, pas à pas", INTRO_EGO,
         [(schema_correction(), "<b>Schéma, pas un résultat</b> : les étapes 1 à 4, pour une section et une condition "
                                "de vent, sur un axe d'attitude. ① Le point fixe au niveau bas donne l'équilibre a* ; "
                                "② le VPP donne en a* la sensibilité exacte de la vitesse aux efforts ; ③ un seul calcul "
                                "du niveau haut, en a* seulement, mesure le décalage ΔF ; ④ ce décalage, multiplié par "
                                "la sensibilité, corrige la vitesse. La courbe du niveau haut n'est calculée nulle part "
                                "ailleurs.")],
         OUTRO_EGO),
        ("12. Le modèle des efforts prédit aussi bien que celui d'un EGO", INTRO_SOMMET,
         [(fig_sommet(), "Six états sauvegardés de la nouvelle boucle en dimension 5 (graine, itération). Avec les mêmes "
                         "données, trois modèles sont comparés au sommet du bon bassin, jamais visité. À gauche : "
                         "erreur du gain prédit, barre = ± 2 incertitudes annoncées (honnête si la barre touche zéro : "
                         "3, 2 et 3 états sur 6). À droite : rang du sommet par amélioration espérée (dans les 5 % de "
                         "tête : 3, 4 et 5 états sur 6). Les trois se trompent autant (−0,24 à +0,03 nd) : ce n'est pas "
                         "le modèle des efforts qui fait échouer la boucle. Six états seulement : un ou deux d'écart ne "
                         "départagent pas."),
          (fig_decisions(), "Runs du week-end en dimension 5, plage sur les runs. Une décision = un choix de sections avec "
                            "un modèle remis à jour depuis la précédente. La boucle prend 14 à 35 décisions de 9 "
                            "sections (dont 6 proches de la meilleure), l'EGO 280 à 570 décisions d'une section. C'est "
                            "un fait mesuré ; que cela explique l'écart de résultats est une hypothèse, en test "
                            "(partie 13).")]),
        ("13. L'algorithme hybride testé, décrit exactement", ALGO_HYBRIDE,
         [(schema_hybride(), "<b>Schéma, pas un résultat.</b> Les cinq étapes de l'algorithme hybride ; en rouge, la "
                             "seule qui change : une section par itération, celle qui maximise l'amélioration espérée "
                             "sur tout le domaine. En gris, l'étape 2 d'aujourd'hui : 9 sections à la fois.")],
         APRES_HYBRIDE),
    ]

    parts, n = [], 0
    for title, intro, figs, *outro in groups:
        parts.append(f"<h2>{html.escape(title)}</h2><div class='intro'>{intro}</div>")
        for fig, caption in figs:
            n += 1
            payload = fig.to_json().replace("</", "<\\/")
            parts.append(f"<figure><div id='f{n}' class='fig'></div><figcaption><b>Figure {n}</b> — {caption}"
                         f"</figcaption></figure><script>(function(){{var f={payload};Plotly.newPlot('f{n}',f.data,"
                         f"f.layout,{{responsive:true,displaylogo:false,displayModeBar:'hover'}});}})();</script>")
        parts += [f"<div class='intro'>{o}</div>" for o in outro]
    page =PAGE.format(plotly=get_plotlyjs(), body="".join(parts))
    out = HERE / "html" / "avancement_cosa.html"
    out.write_text(page, encoding="utf-8")
    print(f"{n} figures -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


PAGE = """<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Optimisation de la section d'un foil : avancement du 30/11 au 22/12</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1080px;margin:28px auto;padding:0 18px;color:#222;line-height:1.5}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:20px;margin-top:46px;border-bottom:1px solid #ccc;padding-bottom:4px}}
.intro{{color:#333;margin:6px 0 4px}} figure{{margin:18px 0 26px}} .fig{{min-height:0}}
figcaption{{font-size:14.5px;color:#333;background:#f6f6f6;border-left:3px solid #bbb;padding:8px 12px;margin-top:2px}}
.resume{{background:#f3f7fb;border:1px solid #d5e2ef;padding:10px 18px 10px 34px}} .resume li{{margin:3px 0}}
.note{{color:#555;font-size:14px}}
table.briques{{border-collapse:collapse;font-size:13.5px;line-height:1.35;margin:10px 0 6px}}
table.briques th,table.briques td{{border:1px solid #ddd;padding:5px 7px;vertical-align:top;text-align:left}}
table.briques th{{background:#f0f0f0}} table.briques td:last-child{{font-weight:600;width:16%}}
table.briques td:first-child{{width:13%}}
.algo{{border:1px solid #ccc;background:#fbfbfb;padding:4px 16px;font-size:14.5px;margin:10px 0}} .algo p{{margin:6px 0}} .algo li{{margin:4px 0}}
.algo li.chg{{background:#fdf0f0;border-left:3px solid #d62728;padding:2px 6px}} table.briques tr.hot td{{background:#fdf0f0}}
</style><script>{plotly}</script></head><body>
<h1>Optimisation de la section d'un foil : avancement du 30/11 au 22/12</h1>
<p>On cherche la <b>section</b> (le profil) d'un foil de voilier de course qui donne la plus grande vitesse. Le
<b>VPP</b> (programme de prédiction de vitesse) trouve l'attitude du bateau (gîte, assiette, dérive) où les forces
s'équilibrent. Les efforts viennent de codes de deux <b>niveaux de fidélité</b> : rapide et biaisé (niveau 1), plus
lent et plus juste (niveau 2) ; la CFD viendra en troisième. L'algorithme étudié construit pendant la recherche un
modèle statistique des efforts (un <b>co-krigeage</b>, qui combine les niveaux) et lit la vitesse à travers le VPP.
Objectifs fixés le 30/11 : l'améliorer, comprendre où le VPP converge, le comparer à coût égal à un <b>EGO</b>
(optimisation bayésienne qui modélise directement la vitesse). Foil rigide sauf mention ; 1 <b>mkt</b> = un
millième de nœud (nd).</p>
<ul class="resume">
<li>L'ancien VPP rendait parfois deux équilibres pour une section : remplacé par un VPP exact.</li>
<li>Une montée de gradient exacte gagne +0,23 nd ; selon le départ, elle s'arrête sur un de 4 sommets voisins.</li>
<li>Nouvelle boucle après l'audit du 17/12 : même vitesse que l'ancienne sur le vrai problème, 3,1 fois moins de
calcul.</li>
<li>Problèmes tests, coût égal : nouvelle boucle ≥ ancienne, mais EGO ≥ nouvelle boucle ; en dimension 5, bon
bassin 3 fois sur 10.</li>
<li>Au sommet non visité, le modèle des efforts se trompe, mais celui de l'EGO aussi, avec les mêmes données : l'écart viendrait de la façon de décider (hypothèse en test).</li>
<li>Un calcul du code juste par condition enlève le biais entre niveaux (22,5 → 0,21 mkt).</li>
</ul>
{body}
<h2>Où on en est (22/12)</h2>
<ul>
<li><b>Solide :</b> VPP exact, point fixe VPP ↔ codes, correction de niveau par un calcul, carte de référence de
1 187 sections.</li>
<li><b>En cours :</b> l'algorithme hybride (partie 13), test ce soir.</li>
<li><b>Ensuite :</b> ses briques une à une, puis le même banc pour toutes les méthodes : Forrester pour voir à l'œil, Hartmann 6 pour la sortie des bassins, le vrai problème avec un changement de profil de vent.</li>
</ul>
<p class="note">Page générée par <code>build_avancement_page.py</code> à partir des notebooks exécutés de l'étude ;
aucun calcul refait.</p>
</body></html>"""


if __name__ == "__main__":
    main()
