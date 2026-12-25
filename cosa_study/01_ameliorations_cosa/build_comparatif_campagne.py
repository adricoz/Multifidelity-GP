"""Comparison page of the 9-condition campaign (23-25/12): judged speeds and returned sections of every method.

usage: python build_comparatif_campagne.py   ->  html/comparatif_campagne.html
Nothing is recomputed: speeds come from rapport_campagne/campagne.csv (written by rapport_campagne/build_tables.py)
and from each run's results/judge.txt, sections from results/sections/best_section.dat and results/best_section.json.
"""
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from build_avancement_page import C, style          # same colours and layout as the progress page

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "cosa" / "runs"
METHODS = {"v2": ("COSA v2", C["nouvelle"]), "montee": ("montée de gradient", C["montee"]), "ego2": ("EGO 2", "#9467bd"),
           "ego_classique": ("EGO classique", C["ego"]), "ego_corrige": ("EGO corrigé", C["ego_corr"]),
           "ego1": ("EGO 1", C["neutre"])}
CONDITION = re.compile(r"^\s*(\d+)_([\d.]+) \(run condition\): L1 [\d.nan]+ kt, L2 ([\d.]+|nan) kt", re.M)


def by_condition(path):
    """{(heading deg, wind kt): judged level-2 speed} of one judge file."""
    return {(int(a), float(w)): float(v) for a, w, v in CONDITION.findall(path.read_text(encoding="utf-8", errors="replace"))}


def fr(x, nd=4):
    return "–" if not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


runs = pd.read_csv(HERE / "rapport_campagne" / "campagne.csv")
runs = runs[~runs.set_aside & runs.method.isin(METHODS)].sort_values(["method", "seed"])
assert len(runs) == 30, len(runs)
shape, scores, cond = {}, {}, {}
for r in runs.itertuples():
    res = RUNS / r.folder / "results"
    shape[r.folder] = np.loadtxt(res / "sections" / "best_section.dat", skiprows=1)
    best = json.loads((res / "best_section.json").read_text(encoding="utf-8"))
    scores[r.folder] = np.array(best["scores"])
    cond[r.folder] = by_condition(res / "judge.txt")
    if r.method == "ego1" and r.seed == 0:               # this run returns the start section: its file is the start shape
        assert np.allclose(best["scores"], best["start_scores"])
        start_shape, start_scores = shape[r.folder], np.array(best["start_scores"])
start_cond = by_condition(RUNS / "2026-12-23_1853_c9_v2_s0" / "results" / "judge_at_code_3090s.txt")
V0 = float(np.mean(list(start_cond.values())))
assert abs(V0 - 12.4104) < 1e-4 and len(start_cond) == 9, V0
x = start_shape[:, 0]
assert all(np.allclose(s[:, 0], x) for s in shape.values())   # same chordwise points: shapes compare point by point


def label(r):
    v = "non jugée (le niveau 2 échoue)" if not np.isfinite(r.L2) else f"{fr(r.L2)} nd"
    return f"{METHODS[r.method][0]}, graine {r.seed} : {v}"


# ------------------------------------------------------------------------------------------------ 1. judged speeds
def fig_vitesses():
    fig = go.Figure()
    for m, (name, col) in METHODS.items():
        t = runs[runs.method == m]
        ok = t[np.isfinite(t.L2)]
        fig.add_trace(go.Scatter(x=ok.L2, y=[name] * len(ok), mode="markers", name=name, showlegend=False,
                                 marker=dict(color=col, size=11, line=dict(color="white", width=1)),
                                 text=[f"graine {s}" for s in ok.seed], hovertemplate="%{text} : %{x:.4f} nd<extra></extra>"))
        ko = t[~np.isfinite(t.L2)]
        fig.add_trace(go.Scatter(x=[12.575] * len(ko), y=[name] * len(ko), mode="markers+text", showlegend=False,
                                 marker=dict(color=col, size=11, symbol="x"), text=[f"graine {s} : pas de valeur" for s in ko.seed],
                                 textposition="middle right", hoverinfo="skip"))
    fig.add_vline(x=V0, line=dict(color="#000", dash="dash"), annotation_text="section de départ", annotation_position="top")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[12.40, 12.61])
    return style(fig, "Vitesse jugée de la section rendue, par méthode", "vitesse moyenne sur les 9 conditions, jugée au niveau 2 (nd)",
                 height=400, legend_rows=0)


def table_vitesses():
    rows = ["<tr><th>Méthode</th>" + "".join(f"<th>graine {s}</th>" for s in range(5)) + "<th>médiane</th><th>temps machine (min)</th></tr>"]
    for m, (name, _) in METHODS.items():
        t = runs[runs.method == m].sort_values("seed")
        rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{fr(v)}</td>" for v in t.L2) + f"<td>{fr(np.nanmedian(t.L2))}</td>"
                    f"<td>{t.wall_min.min():.0f} à {t.wall_min.max():.0f}</td></tr>")
    return "<table class='tab'>" + "".join(rows) + "</table>"


# -------------------------------------------------------------------------------------- 2. gain by wind condition
def fig_conditions():
    keys = sorted(start_cond)
    names = [f"{a}° / {str(w).replace('.', ',')} nd" for a, w in keys]
    fig = go.Figure()
    for m, (name, col) in METHODS.items():
        t = runs[(runs.method == m) & np.isfinite(runs.L2)]
        gain = np.array([[cond[f][k] - start_cond[k] for k in keys] for f in t.folder])
        fig.add_trace(go.Bar(x=names, y=np.median(gain, axis=0), name=f"{name} ({len(t)} runs jugés)", marker_color=col,
                             hovertemplate="%{x} : %{y:+.3f} nd<extra>" + name + "</extra>"))
    fig.add_hline(y=0, line=dict(color="#000", width=1))
    fig.update_layout(barmode="group")
    return style(fig, "Gain de vitesse par condition de vent (médiane des runs jugés de chaque méthode)",
                 "condition : angle du vent réel / force du vent réel", "vitesse jugée − vitesse de la section de départ (nd)",
                 height=470, legend_rows=2)


# ------------------------------------------------------------------------------------------------- 3. the sections
def fig_formes():
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.5])
    for m, (name, col) in METHODS.items():
        for i, r in enumerate(runs[runs.method == m].itertuples()):
            s = shape[r.folder]
            line = dict(color=col, width=1.3, dash="solid" if np.isfinite(r.L2) else "dot")
            common = dict(mode="lines", line=line, legendgroup=m, text=[label(r)] * len(x), hovertemplate="%{text}<extra></extra>")
            fig.add_trace(go.Scatter(x=x, y=100 * s[:, 1], name=name, showlegend=i == 0, **common), row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=100 * (s[:, 1] - start_shape[:, 1]), showlegend=False, **common), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=100 * start_shape[:, 1], mode="lines", line=dict(color="#000", width=2.5),
                             name="section de départ", hoverinfo="skip"), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="#000", width=2.5), row=2, col=1)
    style(fig, "Les 30 sections rendues, comparées à la section de départ", height=720, legend_rows=2)
    fig.update_xaxes(title_text="position le long de la corde x/c", row=2, col=1)
    fig.update_yaxes(title_text="forme : y/c (%), échelle verticale dilatée", row=1, col=1)
    fig.update_yaxes(title_text="écart à la section de départ (% de corde)", row=2, col=1)
    return fig


def fig_coordonnees():
    dims = list(range(1, len(start_scores) + 1))
    fig = go.Figure()
    for m, (name, col) in METHODS.items():
        for i, r in enumerate(runs[runs.method == m].itertuples()):
            fig.add_trace(go.Scatter(x=dims, y=scores[r.folder], mode="lines+markers", name=name, legendgroup=m, showlegend=i == 0,
                                     line=dict(color=col, width=1.3, dash="solid" if np.isfinite(r.L2) else "dot"),
                                     marker=dict(size=5), text=[label(r)] * len(dims), hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(x=dims, y=start_scores, mode="lines+markers", name="section de départ",
                             line=dict(color="#000", width=2.5), hoverinfo="skip"))
    fig.update_xaxes(dtick=1)
    return style(fig, "Les 30 sections rendues dans l'espace des sections (dimension 10)", "coordonnée de l'espace des sections (1 à 10)",
                 "valeur de la coordonnée", height=480, legend_rows=2)


# --------------------------------------------------------------------------------------------------------- numbers
top = runs[runs.method.isin(["v2", "montee", "ego2", "ego_classique", "ego_corrige"]) & (runs.L2 > 12.53)]
spread = np.array([scores[f] for f in top.folder])
keys = sorted(start_cond)
gain_top = np.median([[cond[f][k] - start_cond[k] for k in keys] for f in top.folder], axis=0)
worst, best_k = int(np.argmin(gain_top)), int(np.argmax(gain_top))
agree = np.max(np.ptp([[cond[f][k] - start_cond[k] for k in keys] for f in top.folder], axis=0))
dim_std = spread.std(axis=0)
dev = 100 * np.array([shape[f][:, 1] - start_shape[:, 1] for f in top.folder])     # % of chord, top runs
common_rms, between_rms = np.sqrt((dev.mean(axis=0) ** 2).mean()), np.sqrt((dev.std(axis=0) ** 2).mean())
same_side = ((np.sign(dev) == np.sign(dev.mean(axis=0))).mean(axis=0) >= 0.9).mean()
assert common_rms > 2 * between_rms, (common_rms, between_rms)

FIGURES = [
    ("1. Les vitesses", "Chaque méthode a tourné 5 fois (5 graines) avec le même budget de calcul. La section rendue par chaque "
     "run est jugée de la même façon : codes de niveau 2 (AVL × XFOIL), puis VPP, sur les 9 conditions de vent.",
     table_vitesses(), fig_vitesses(),
     "Un point par run. En abscisse, la vitesse moyenne jugée (nd) ; le trait pointillé est la section de départ "
     f"({fr(V0)} nd). Croix : le code de niveau 2 échoue sur la section rendue, il n'y a pas de valeur. <b>À regarder</b> : "
     f"{len(top)} runs sur 30 se regroupent entre {fr(top.L2.min())} et {fr(top.L2.max())} nd, toutes méthodes confondues sauf EGO 1 ; "
     "les points bas des EGO classique et corrigé sont les runs dont le budget s'est épuisé avant la recherche."),
    ("2. Le gain par condition de vent", "La vitesse moyenne cache ce qui se passe à chaque allure. On retire ici, condition par "
     "condition, la vitesse de la section de départ.", "", fig_conditions(),
     "Une barre par méthode et par condition : médiane, sur les runs jugés de la méthode, du gain de vitesse (nd). "
     f"<b>À regarder</b> : les méthodes qui atteignent le haut du tableau font le même échange : "
     f"elles gagnent le plus à {keys[best_k][0]}° / {fr(keys[best_k][1], 2)} nd ({gain_top[best_k]:+.2f} nd)".replace(".", ",")
     + f" et perdent à {keys[worst][0]}° / {fr(keys[worst][1], 2)} nd ({gain_top[worst]:+.2f} nd)".replace(".", ",")
     + f". Entre deux runs du haut du tableau, le gain sur une même condition diffère d'au plus {fr(agree, 3)} nd"
     + ". Le gain moyen dépend donc des poids donnés aux allures (ici 1/9 chacune)."),
    ("3. Les sections", "Les méthodes arrivent à la même vitesse : arrivent-elles à la même section ?", "", fig_formes(),
     "En haut : la forme des 30 sections rendues (extrados et intrados, en % de corde, échelle verticale dilatée) et la section de "
     "départ en noir. En bas : l'écart vertical de chaque section à la section de départ, point par point. Une couleur par méthode "
     "(cliquer dans la légende pour masquer une méthode) ; pointillés : section non jugée. "
     f"<b>À regarder</b> : en bas, les {len(top)} sections du haut du tableau s'écartent du départ du même côté sur "
     f"{100 * same_side:.0f} % de la corde. Leur écart commun au départ vaut {fr(common_rms, 2)} % de corde (moyenne "
     f"quadratique), les différences entre elles {fr(between_rms, 2)} %."),
    ("", "", "", fig_coordonnees(),
     "Les mêmes 30 sections, décrites par leurs 10 coordonnées dans l'espace des sections ; en noir, la section de départ. "
     f"<b>À regarder</b> : sur les {len(top)} runs du haut du tableau, les coordonnées {int(np.argsort(dim_std)[0]) + 1} et "
     f"{int(np.argsort(dim_std)[1]) + 1} sont presque les mêmes pour tous (écart-type {fr(np.sort(dim_std)[0], 2)} et "
     f"{fr(np.sort(dim_std)[1], 2)}), alors que les coordonnées {int(np.argsort(dim_std)[-1]) + 1} et "
     f"{int(np.argsort(dim_std)[-2]) + 1} varient beaucoup (écart-type {fr(np.sort(dim_std)[-1], 2)} et "
     f"{fr(np.sort(dim_std)[-2], 2)}) pour une vitesse presque égale : la vitesse est peu sensible à ces directions."),
]

PAGE = """<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Campagne 9 conditions : vitesses et sections de toutes les méthodes</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1080px;margin:28px auto;padding:0 18px;color:#222;line-height:1.5}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:20px;margin-top:46px;border-bottom:1px solid #ccc;padding-bottom:4px}}
.intro{{color:#333;margin:6px 0 4px}} figure{{margin:18px 0 26px}}
figcaption{{font-size:14.5px;color:#333;background:#f6f6f6;border-left:3px solid #bbb;padding:8px 12px;margin-top:2px}}
.resume{{background:#f3f7fb;border:1px solid #d5e2ef;padding:10px 18px 10px 34px}} .resume li{{margin:3px 0}}
table.tab{{border-collapse:collapse;font-size:14px;margin:12px 0}} table.tab th,table.tab td{{border:1px solid #ddd;padding:5px 9px;text-align:right}}
table.tab th{{background:#f0f0f0}} table.tab td:first-child,table.tab th:first-child{{text-align:left}}
</style><script>{plotly}</script></head><body>
<h1>Campagne 9 conditions : vitesses et sections de toutes les méthodes</h1>
<p>Six méthodes cherchent la <b>section</b> (le profil) du foil qui donne la plus grande vitesse moyenne du bateau sur 9
conditions de vent. Toutes partent de la même section, avec le même budget de calcul (6182 s de temps de codes), et chacune
est lancée 5 fois. Cette page compare ce qu'elles rendent : la vitesse, puis la forme. <b>Foil rigide</b> : aucune
déformation du foil sous la charge n'est prise en compte. Le détail du protocole et des coûts est dans
<a href="../rapport_campagne/rapport_campagne.pdf">le rapport de campagne</a>. 1 nd = 1 nœud.</p>
{body}
</body></html>"""


def main():
    parts = []
    for n, (title, intro, table, fig, caption) in enumerate(FIGURES):
        if title:
            parts.append(f"<h2>{html.escape(title)}</h2><div class='intro'>{intro}</div>{table}")
        parts.append(f"<figure><div id='f{n}'></div><figcaption>{caption}</figcaption></figure><script>(function(){{var f="
                     f"{fig.to_json()};Plotly.newPlot('f{n}',f.data,f.layout,{{responsive:true,displaylogo:false,"
                     f"displayModeBar:'hover'}});}})();</script>")
    out = HERE / "html" / "comparatif_campagne.html"
    out.write_text(PAGE.format(plotly=get_plotlyjs(), body="".join(parts)), encoding="utf-8")
    print(f"{len(FIGURES)} figures -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print("top runs", len(top), "speeds", top.L2.min(), top.L2.max(), "agreement by condition", round(agree, 4))
    print("gain by condition (median of top runs)", dict(zip(keys, np.round(gain_top, 3))))
    print("std of the 10 coordinates over the top runs", np.round(dim_std, 2))


if __name__ == "__main__":
    main()
