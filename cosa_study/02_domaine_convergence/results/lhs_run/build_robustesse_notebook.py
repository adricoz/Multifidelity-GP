"""Builds robustesse_optimum.ipynb: is the optimum of the exact ascent robust? Reads the runs of launch_robustness.ps1
(ascents from spread-out start sections, one ascent with the Kulfan box twice as wide).
Usage: python results/lhs_run/build_robustesse_notebook.py [--overwrite]"""
import sys
from pathlib import Path

import nbformat

TARGET = Path(__file__).resolve().parents[2] / "robustesse_optimum.ipynb"
CELLS = []


def md(text):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# L'optimum de la montée de gradient est-il robuste ?

**Le point de départ.** La montée de gradient exacte du 04/12 s'arrête sur une section qui gagne +0,2257 nœud sur MC2.
On a vérifié que c'est bien un optimum *local* : le long des contraintes, il ne reste plus de pente.

**Ce qu'une montée de gradient ne garantit pas.** Elle monte depuis son point de départ jusqu'au premier sommet
qu'elle rencontre. Rien ne dit qu'il n'existe pas un autre sommet, plus haut, ailleurs dans le domaine. Rien ne dit
non plus ce que coûtent vraiment les bornes sur lesquelles l'optimum est posé.

**Deux essais dans ce notebook.**

| | Essai | Question |
|---|---|---|
| 1 | La même montée, depuis des sections de départ très différentes les unes des autres | Arrive-t-on toujours au même sommet ? |
| 2 | La même montée, depuis l'optimum, avec la boîte de Kulfan deux fois plus large | Que coûte vraiment la boîte ? |

**Rappel du problème** (identique à celui de la page de réunion, rien n'est changé sauf le départ ou la boîte) :

- *Objectif* : le gain moyen de vitesse sur MC2 aux 36 nœuds du profil, $G(w) = \sum_c p_c\,(V_c(w) - V_c(\text{MC2}))$.
- *Variables* : les 16 poids de Kulfan $w$ de la section.
- *Contraintes* : les règles du domaine de sections (boîte de Kulfan, faces qui ne se croisent pas, bord d'attaque),
  $I_{xx}/v \ge$ celui de MC2, et le filtre de cavitation (XFOIL).
- *Méthode* : montée de gradient ordinaire sur les poids (`exact_ascent.py --metric weights`), gradient exact.

**Limites à garder en tête** : foil rigide (pas de FSI), polaires NeuralFoil.

## 1. Les sections de départ

On veut des départs **éloignés les uns des autres**, et éloignés de ce qu'on a déjà essayé (MC2, l'optimum, les deux
départs du 08/12). La règle de choix (`robust_starts.py`) :

1. on prend les sections du nuage qui respectent les règles et $I_{xx}/v$ ;
2. on choisit celle qui est **la plus loin de toutes les sections déjà retenues** ;
3. on la garde seulement si elle passe le filtre de cavitation et si le VPP converge aux 36 nœuds ;
4. on recommence.

La distance entre deux sections est le déplacement quadratique moyen des deux faces, en millimètres (corde de 700 mm) :

$$d(a, b) = c\,\sqrt{\tfrac12\int_0^1 \big[(y^{up}_a - y^{up}_b)^2 + (y^{lo}_a - y^{lo}_b)^2\big]\,dx}$$
""")

code(r"""
import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.integrate import trapezoid
import plotly.io as pio
from plotly.subplots import make_subplots

import outils_sections as st

warnings.filterwarnings("ignore")
pio.renderers.default = "plotly_mimetype"

def show(fig):
    # readable titles: main title alone in the top margin, smaller subplot titles under it
    fig.update_annotations(font_size=12)
    fig.update_layout(title=dict(x=0.01, xanchor="left", font_size=15), margin=dict(t=110), template="plotly_white")
    fig.show()

# --- parameters ---
ROOT = st.OUT / "robustness_2026-12-09"                      # the runs of this notebook (launch_robustness.ps1)
REFERENCE = st.OUT / "exact_ascent_2026-12-04"               # the optimum under test: the ascent of 04/12
EARLIER = {"MC2 (08/12, interrupted)": "exact_ascent_weights_2026-12-08",                 # the ascents already made: label -> run folder
           "highest alpha0 of the cloud (08/12)": "exact_ascent_weights_from_high_2026-12-08",
           "lowest alpha0 of the cloud (08/12)": "exact_ascent_weights_from_low_2026-12-08"}
CHORD_MM = 700.0
PALETTE = ["#2a78d6", "#c2410c", "#0f8a6c", "#8e4ec6"]              # one colour per arrival section, in the order found
BLUE, ORANGE, DARK, GREY = PALETTE[0], PALETTE[1], "#1f2933", "#9aa5b1"
SAME_MM = 2.0                                               # two sections closer than this are counted as the same [mm rms]

data = st.load(45.0)
w_mc2 = data.weights[0]
reference = json.loads((REFERENCE / "best.json").read_text())
w_ref, gain_ref = np.array(reference["weights"]), reference["gain"]
faces = lambda w: [v[0] for v in st.shape_of(w)[:2]]         # upper and lower face on the fine grid st.X

def distance(a, b):
    # rms displacement of the two faces between two sections [mm]
    (up_a, lo_a), (up_b, lo_b) = faces(a), faces(b)
    return CHORD_MM * np.sqrt(0.5 * (trapezoid((up_a - up_b) ** 2, st.X) + trapezoid((lo_a - lo_b) ** 2, st.X)))

def read(run):
    # one ascent: the sections kept, in order; its duration; how it ended
    ev = pd.read_csv(run / "evaluations.csv")
    path = ev[ev["kind"].isin(["start", "candidate"]) & (ev["accepted"] == True)].sort_values("iteration").reset_index(drop=True)
    log = (run / "ascent.log").read_text(encoding="utf-8")
    stamps = pd.to_datetime([line[:19] for line in log.splitlines() if " start: " in line or " iteration " in line])
    end = "converged" if "-> converged" in log else "time limit" if " end: " in log else "running or interrupted"
    return dict(path=path, w=path[[f"w{j}" for j in range(16)]].to_numpy(float), end=end,
                minutes=(stamps[-1] - stamps[0]).total_seconds() / 60, chain_calls=int(ev["kind"].isin(["start", "candidate", "reference"]).sum()),
                refused=int((ev["kind"].str.startswith("refused") | ((ev["kind"] == "candidate") & (ev["accepted"] == False))).sum()))

starts = pd.read_csv(ROOT / "starts.csv")
print((ROOT / "starts.log").read_text(encoding="utf-8"))
display(starts.rename(columns={"alpha0": "alpha0 [deg]", "ixxv_ratio": "Ixx/v vs MC2", "gain": "gain [kt]", "cav_margin": "cavitation margin",
                               "nearest_chosen_mm": "nearest chosen [mm]", "from_mc2_mm": "from MC2 [mm]",
                               "from_optimum_mm": "from the optimum [mm]"}).set_index("section").round(3))

fig = make_subplots(rows=1, cols=1)
for k, name in enumerate(starts["section"]):
    up, lo = faces(data.weights[data.row_of[name]])
    fig.add_scatter(x=np.r_[st.X, st.X[::-1]], y=np.r_[up, lo[::-1]], mode="lines", line=dict(color=BLUE, width=1), name="new starts",
                    legendgroup="new", showlegend=k == 0, hovertext=name, hoverinfo="text")
for label, w, colour in (("MC2", w_mc2, GREY), ("optimum of 04/12", w_ref, DARK)):
    up, lo = faces(w)
    fig.add_scatter(x=np.r_[st.X, st.X[::-1]], y=np.r_[up, lo[::-1]], mode="lines", line=dict(color=colour, width=2.5), name=label, hoverinfo="name")
fig.update_xaxes(title_text="x / c")
fig.update_yaxes(title_text="y / c")
fig.update_layout(height=420, title="The start sections, MC2 and the optimum under test (y stretched)", legend=dict(orientation="h", y=-0.2))
show(fig)
""")

md(r"""
**Comment lire.** Le journal dit pourquoi une section proposée est refusée comme départ : cavitation, ou VPP qui ne
converge pas. Le tableau donne les départs retenus : leur gain au départ, et leur distance à MC2 et à l'optimum.
Pour comparaison, l'optimum est à 13 mm de MC2.

## 2. Les montées : arrive-t-on au même sommet ?
""")

code(r"""
runs = {name: read(ROOT / f"start_{name}") for name in starts["section"] if (ROOT / f"start_{name}" / "evaluations.csv").exists()}
earlier = {label: read(st.OUT / folder) for label, folder in EARLIER.items()}
everyone = {**{f"new start {name}": r for name, r in runs.items()}, **earlier}
arrivals = {"the optimum of 04/12": w_ref}                           # the distinct sections the ascents end on: name -> weights
for r in everyone.values():                                          # an ascent ends on a known arrival if it is closer than SAME_MM
    r["to_optimum"] = distance(r["w"][-1], w_ref)
    r["arrival"] = next((name for name, w in arrivals.items() if distance(r["w"][-1], w) < SAME_MM), None)
    if r["arrival"] is None:
        r["arrival"] = f"section {chr(65 + len(arrivals))}" if r["end"] == "converged" else "not converged"
        if r["end"] == "converged":
            arrivals[r["arrival"]] = r["w"][-1]

table = pd.DataFrame([{"start": label, "start gain [kt]": r["path"]["gain"].iloc[0], "final gain [kt]": r["path"]["gain"].iloc[-1],
                       "final - optimum [kt]": r["path"]["gain"].iloc[-1] - gain_ref,
                       "alpha0 start [deg]": r["path"]["alpha0"].iloc[0], "alpha0 final [deg]": r["path"]["alpha0"].iloc[-1],
                       "start to optimum [mm]": distance(r["w"][0], w_ref), "final to optimum [mm]": r["to_optimum"],
                       "NeuralFoil confidence (final)": r["path"]["nf_confidence_min"].iloc[-1],
                       "steps kept": len(r["path"]) - 1, "steps refused": r["refused"], "minutes": r["minutes"], "end": r["end"], "ends on": r["arrival"]}
                      for label, r in everyone.items()]).set_index("start")
display(table.round({"start gain [kt]": 4, "final gain [kt]": 4, "final - optimum [kt]": 4, "alpha0 start [deg]": 2, "alpha0 final [deg]": 2,
                     "start to optimum [mm]": 1, "final to optimum [mm]": 2, "NeuralFoil confidence (final)": 2, "minutes": 0}))

COLOUR = {**dict(zip(arrivals, PALETTE)), "not converged": GREY}

def by_arrival(fig, curve, rows):
    # one curve per ascent, coloured by where it ends; the starts of 08/12 dotted; curve(r) -> list of (x, y), one per row
    seen = set()
    for label, r in everyone.items():
        for row, (x, y) in zip(rows, curve(r)):
            fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=COLOUR[r["arrival"]], width=2, dash="dot" if label in earlier else "solid"),
                            name=f"ends on {r['arrival']}", legendgroup=r["arrival"], showlegend=r["arrival"] not in seen and row == rows[0],
                            hovertext=label, hovertemplate="%{hovertext}<br>%{x:.3g}: %{y:.4f}<extra></extra>", row=row, col=1)
        seen.add(r["arrival"])

fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                    subplot_titles=("Mean gain over MC2 on the profile [kt]", "The same, zoom on the end [kt]", "Zero-lift angle alpha0 [deg]",
                                    "NeuralFoil confidence, lowest over the incidences"))
by_arrival(fig, lambda r: [(r["path"].index, r["path"][c]) for c in ("gain", "gain", "alpha0", "nf_confidence_min")], [1, 2, 3, 4])
for row, level in ((1, gain_ref), (2, gain_ref), (3, st.alpha0_of(w_ref)[0])):
    fig.add_hline(y=level, line=dict(color=DARK, dash="dash", width=1.5), row=row, col=1)
fig.add_annotation(x=1, xref="x domain", y=gain_ref, yref="y", text="optimum of 04/12", showarrow=False, yshift=-10, xanchor="right", font_color=DARK)
fig.update_yaxes(range=[0.21, 0.233], row=2, col=1)
fig.update_xaxes(title_text="step kept by the ascent (0 = its start)", row=4, col=1)
fig.update_layout(height=980, title="Every ascent, step by step (dotted: the starts of 08/12)", legend=dict(orientation="h", y=-0.08), hovermode="closest")
show(fig)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                    subplot_titles=("Upper face: final section minus optimum of 04/12 [mm]", "Lower face: final section minus optimum of 04/12 [mm]"))
up_ref, lo_ref = faces(w_ref)
by_arrival(fig, lambda r: [(st.X, CHORD_MM * (face - ref)) for face, ref in zip(faces(r["w"][-1]), (up_ref, lo_ref))], [1, 2])
fig.update_xaxes(title_text="x / c", row=2, col=1)
fig.update_layout(height=560, title="Where the final sections differ from the optimum under test", legend=dict(orientation="h", y=-0.16), hovermode="closest")
show(fig)

print("distance between the distinct arrival sections [mm rms]:")
display(pd.DataFrame([[distance(a, b) for b in arrivals.values()] for a in arrivals.values()], index=list(arrivals), columns=list(arrivals)).round(1))
""")

md(r"""
**Comment lire.**

- *Le tableau.* `final - optimum` est l'écart de gain entre la section d'arrivée et l'optimum du 04/12 : positif veut
  dire que la montée a trouvé mieux, selon NeuralFoil. `final to optimum` est la distance entre les deux sections, en
  mm. Deux sections à moins de 2 mm sont comptées comme la même (`ends on`) ; les autres sections d'arrivée sont
  nommées B, C, ... dans l'ordre où elles apparaissent.
- *La première figure.* Une courbe par montée, de la couleur de sa section d'arrivée (bleu : l'optimum du 04/12). La ligne
  pointillée horizontale est l'optimum du 04/12. Le dernier panneau est la confiance de NeuralFoil : elle dit si le
  réseau reste dans ce qu'il connaît.
- *La seconde figure.* L'écart de forme, en mm, entre chaque section d'arrivée et l'optimum du 04/12. Une courbe plate
  à zéro veut dire : même section.

Une montée marquée `time limit` n'a pas fini : son gain final est une borne basse.

## 3. Un sommet plus haut : est-il réel ? Vérification avec XFOIL

Le gain est calculé avec les polaires de NeuralFoil, un réseau de neurones. Quand la confiance du réseau baisse, il
peut se tromper en faveur de la section : la montée « exploite » alors son erreur.

Le contrôle : on recalcule le gain de la section avec **les polaires de XFOIL** à la place de celles de NeuralFoil,
tout le reste de la chaîne étant identique (`xfoil_check.py` : NPLLT x XFOIL, surface de réponse, VPP aux 36 nœuds,
gain par rapport à MC2 calculé de la même façon).
""")

code(r"""
checked = {}                                                          # every section recomputed with XFOIL: label -> (NeuralFoil gain, XFOIL gain)
for file in sorted(ROOT.glob("*/xfoil_check.csv")):
    t = pd.read_csv(file).set_index("section")
    for label, row in (("optimum of 04/12", "exact ascent, step in mm rms (04/12)"), ("night search of 02/12 (for reference)", "night search 02/12"),
                       (file.parent.name, "exact ascent (now)")):
        r = runs.get(label.replace("start_", ""))                     # an ascent of part 2: named by the section it ends on
        label = f"{r['arrival']} (ascent from {label[6:]})" if r else {"box2": "Kulfan box x 2 (part 4)"}.get(label, label)
        checked[label] = (t.loc[row, "gain_neuralfoil [kt]"], t.loc[row, "gain_xfoil [kt]"])
xf = pd.DataFrame(checked, index=["gain, NeuralFoil [kt]", "gain, XFOIL [kt]"]).T
xf["XFOIL - NeuralFoil [kt]"] = xf["gain, XFOIL [kt]"] - xf["gain, NeuralFoil [kt]"]
display(xf.round(4))

fig = go.Figure()
for label, row in xf.iterrows():
    fig.add_scatter(x=[row["gain, NeuralFoil [kt]"], row["gain, XFOIL [kt]"]], y=[label, label], mode="lines", line=dict(color=GREY, width=2),
                    showlegend=False, hoverinfo="skip")
for column, colour, symbol in (("gain, NeuralFoil [kt]", BLUE, "circle"), ("gain, XFOIL [kt]", ORANGE, "diamond")):
    fig.add_scatter(x=xf[column], y=xf.index, mode="markers", marker=dict(color=colour, size=12, symbol=symbol, line=dict(color="white", width=2)),
                    name=column, hovertemplate="%{y}<br>%{x:.4f} kt<extra></extra>")
fig.update_xaxes(title_text="mean gain over MC2 on the profile [kt]")
fig.update_layout(height=360, title="The same sections with NeuralFoil polars and with XFOIL polars", legend=dict(orientation="h", y=-0.3))
show(fig)

fig = go.Figure()
for label, w, colour in [("MC2", w_mc2, GREY)] + [(name, w, DARK if name == "the optimum of 04/12" else COLOUR[name]) for name, w in arrivals.items()]:
    up, lo = faces(w)
    fig.add_scatter(x=np.r_[st.X, st.X[::-1]], y=np.r_[up, lo[::-1]], mode="lines", line=dict(color=colour, width=2), name=label, hoverinfo="name")
fig.update_xaxes(title_text="x / c")
fig.update_yaxes(title_text="y / c")
fig.update_layout(height=420, title="The distinct sections the ascents end on (y stretched)", legend=dict(orientation="h", y=-0.2))
show(fig)
""")

md(r"""
**Comment lire.** Pour chaque section, le rond est le gain selon NeuralFoil et le losange le gain selon XFOIL. Un
losange loin à gauche du rond veut dire que NeuralFoil surestime la section. La recherche de nuit du 02/12 est rappelée
pour comparaison : c'est le cas déjà connu d'une section surestimée par NeuralFoil.

## 4. La boîte de Kulfan deux fois plus large

L'optimum du 04/12 touche 6 bornes de la boîte de Kulfan. La boîte est centrée sur MC2 ; sa demi-largeur est fixée
poids par poids. Ici on double cette demi-largeur, **sans toucher aux autres règles**, et on relance la montée depuis
l'optimum.

*Ce qu'on attend.* Les multiplicateurs de Lagrange du 04/12 donnent la pente du gain quand on recule une borne. En
prolongeant en ligne droite jusqu'à une boîte deux fois plus large, on obtient un gain « prédit ». La montée dit ce
qu'il en est vraiment. Sa vérification en XFOIL est dans le tableau de la partie 3 (ligne `Kulfan box x 2`).
""")

code(r"""
box = read(ROOT / "box2")
domain = data.family.domain
half = (domain.box_upper - domain.box_lower) / 2                     # half-width of the Kulfan box, weight by weight
active = pd.read_csv(REFERENCE / "kkt_active.csv")
predicted = 10 * active["gain_if_10pct_wider_kt"].sum()              # first order: 10 x the gain of a box 10 % wider
first, last = box["path"].iloc[0], box["path"].iloc[-1]

print(f"ascent with the box twice as wide: {len(box['path']) - 1} steps kept, {box['refused']} refused, {box['minutes']:.0f} min, {box['end']}")
print(f"gain: {first['gain']:+.4f} -> {last['gain']:+.4f} kt, i.e. {last['gain'] - first['gain']:+.4f} kt; first-order prediction {predicted:+.4f} kt")
display(pd.DataFrame({"optimum of 04/12 (box x 1)": [first["gain"], first["alpha0"], first["ixxv_ratio"], first["cav_margin"], first["nf_confidence_min"], distance(w_ref, w_mc2)],
                      "box x 2": [last["gain"], last["alpha0"], last["ixxv_ratio"], last["cav_margin"], last["nf_confidence_min"], distance(box["w"][-1], w_mc2)]},
                     index=["gain [kt]", "alpha0 [deg]", "Ixx/v vs MC2", "cavitation margin", "NeuralFoil confidence (min)", "distance from MC2 [mm]"]).round(4))
print(f"distance between the two sections: {distance(box['w'][-1], w_ref):.2f} mm rms")

names = [f"up w{j}" for j in range(8)] + [f"lo w{j}" for j in range(8)]
place = (box["w"][-1] - w_mc2) / half
print("weights beyond the old bounds:", ", ".join(f"{n} ({v:+.2f})" for n, v in zip(names, place) if abs(v) > 1 + 1e-6),
      "| on the released bounds:", ", ".join(n for n, v in zip(names, place) if abs(v) > 2 - 1e-6) or "none")
fig = go.Figure()
for label, w, marker in (("optimum of 04/12 (box x 1)", w_ref, dict(color=DARK, size=15, symbol="circle-open", line_width=2)),      # open: both stay visible
                         ("box x 2", box["w"][-1], dict(color=BLUE, size=9, symbol="diamond"))):
    fig.add_scatter(x=names, y=(w - w_mc2) / half, mode="markers", marker=marker, name=label)
for level, text in ((1, "box x 1"), (-1, ""), (2, "box x 2"), (-2, "")):
    fig.add_hline(y=level, line=dict(color=GREY, dash="dot" if abs(level) == 2 else "solid", width=1), annotation_text=text, annotation_position="top left")
fig.update_yaxes(title_text="(w - w_MC2) / half-width of the box", range=[-2.3, 2.3])
fig.update_layout(height=440, title="Position of the 16 weights in the Kulfan box (0 = MC2, +-1 = bounds of the domain, +-2 = bounds released)",
                  legend=dict(orientation="h", y=-0.2))
show(fig)
""")

md(r"""
**Comment lire.**

- *Le tableau.* La colonne de gauche est le départ (l'optimum du 04/12), celle de droite l'arrivée avec la boîte
  élargie.
- *La figure des poids.* Chaque poids est placé dans sa boîte : 0 = MC2, ±1 = les bornes du domaine, ±2 = les bornes
  élargies. Un cercle sur ±1 est une borne active de l'optimum ; un losange au-delà de ±1 est un poids qui a profité de
  la boîte élargie ; un losange sur ±2 touche la nouvelle borne.

## 5. Vue 3D : le gain en fonction des deux premiers modes de Fourier

**Les modes.** Comme dans la page de réunion, on décompose la ligne de cambrure $y_c(x)$ en série de Fourier (série de
Glauert, avec $x/c = (1-\cos\theta)/2$) :

$$K_n = -\frac{1}{\pi}\int_0^{\pi} \frac{dy_c}{dx}\,(\cos n\theta - 1)\,d\theta$$

$K_1$ est l'angle de portance nulle $\alpha_0$. $K_2$ est le mode suivant, un cran plus fin. Les modes $B_n$ font la
même chose pour l'épaisseur.

**Le nuage.** Ce sont les sections tirées au hasard dont le VPP a convergé aux 36 nœuds du profil : leur gain est
calculé sur le même objectif que les montées (toutes les conditions de vent).

**Quels sont les deux modes les plus importants ?** On le mesure sur le nuage : on ajuste le gain par une parabole en
$K_1$, puis on ajoute un second mode et on regarde de combien l'ajustement s'améliore ($R^2$ calculé en retirant chaque
section à son tour, pour ne pas se flatter).
""")

code(r"""
MODES = 5                                                             # modes of camber and of thickness examined
PLACES = ["top center", "top left", "bottom right", "bottom left"]   # label of each arrival section, so that close ones do not overlap
SECOND = "K2"                                                         # the second axis of the 3-D view (the table below justifies it)

# the cloud: random sections whose VPP converged at every node of the objective, gain on that objective
mc2_nodes = pd.read_csv(REFERENCE / "nodes.csv").query("id == 0").set_index("node")
prof = pd.read_csv(st.OUT / "profile_profile_v2_nf_llt.csv")
prof = prof[prof["node"].isin(mc2_nodes.index) & (prof["converged"] == True) & (prof["section_file"] != data.names[0])].copy()
prof = prof[prof.groupby("section_file")["node"].transform("nunique") == len(mc2_nodes)]
prof["part"] = prof["weight"] * (prof["speed"] - prof["node"].map(mc2_nodes["speed"]))
cloud = prof.groupby("section_file")["part"].sum()
cloud_modes = st.modes_of(np.array([np.load(st.EFFORTS / f"{n}.npz")["weights"] for n in cloud.index]), MODES)
gain_cloud, k1 = cloud.to_numpy(), cloud_modes["K1"].to_numpy()

def loo_r2(A, y):
    # share of the variance explained by the least-squares fit y ~ A, each point predicted without itself
    H = A @ np.linalg.pinv(A)
    return 1 - (((y - H @ y) / (1 - np.diag(H))) ** 2).sum() / ((y - y.mean()) ** 2).sum()

quadratic = lambda a, b: np.column_stack([np.ones(len(a)), a, a ** 2, b, b ** 2, a * b])
alone = loo_r2(np.column_stack([np.ones(len(k1)), k1, k1 ** 2]), gain_cloud)
ranking = pd.DataFrame({"R2 with K1 and this mode [%]": {c: 100 * loo_r2(quadratic(k1, cloud_modes[c].to_numpy()), gain_cloud) for c in cloud_modes.columns[1:]}})
ranking["gain over K1 alone [points]"] = ranking["R2 with K1 and this mode [%]"] - 100 * alone
print(f"{len(cloud)} sections in the cloud, gain on the {len(mc2_nodes)} nodes; K1 (alpha0) alone explains {100 * alone:.1f} % of the gain (parabola)")
display(ranking.round(1).T)

# the fitted surface gain(K1, SECOND) of the cloud, the cloud, the ascents
k2 = cloud_modes[SECOND].to_numpy()
coef = np.linalg.lstsq(quadratic(k1, k2), gain_cloud, rcond=None)[0]
for r in everyone.values():
    r["modes"] = st.modes_of(r["w"], MODES)
ga, gb = np.meshgrid(np.linspace(min(k1.min(), min(r["modes"]["K1"].min() for r in everyone.values())), k1.max(), 40), np.linspace(k2.min(), k2.max(), 40))
surface = (quadratic(ga.ravel(), gb.ravel()) @ coef).reshape(ga.shape)

fig = go.Figure()
fig.add_surface(x=ga, y=gb, z=surface, opacity=0.35, showscale=False, colorscale=[[0, GREY], [1, GREY]], name="quadratic fit of the cloud", hoverinfo="skip")
fig.add_scatter3d(x=k1, y=k2, z=gain_cloud, mode="markers", marker=dict(size=3, color=GREY), name=f"{len(cloud)} random sections",
                  hovertemplate="random section<br>K1 %{x:.2f} deg, " + SECOND + " %{y:.2f}<br>gain %{z:+.3f} kt<extra></extra>")
seen = set()
for label, r in everyone.items():
    m, colour = r["modes"], COLOUR[r["arrival"]]
    fig.add_scatter3d(x=m["K1"], y=m[SECOND], z=r["path"]["gain"], mode="lines", line=dict(color=colour, width=5), name=f"ascent ending on {r['arrival']}",
                      legendgroup=r["arrival"], showlegend=r["arrival"] not in seen, hovertext=label,
                      hovertemplate="%{hovertext}<br>K1 %{x:.2f} deg, " + SECOND + " %{y:.2f}<br>gain %{z:+.4f} kt<extra></extra>")
    fig.add_scatter3d(x=m["K1"].iloc[[0]], y=m[SECOND].iloc[[0]], z=r["path"]["gain"].iloc[[0]], mode="markers", marker=dict(size=4, color=colour, symbol="circle-open"),
                      legendgroup=r["arrival"], showlegend=False, hovertext=f"start of {label}", hoverinfo="text")
    seen.add(r["arrival"])
for name, w in arrivals.items():
    m = st.modes_of(w, MODES).iloc[0]
    g = max(r["path"]["gain"].iloc[-1] for r in everyone.values() if r["arrival"] == name)
    fig.add_scatter3d(x=[m["K1"]], y=[m[SECOND]], z=[g], mode="markers+text", marker=dict(size=7, color=COLOUR[name], symbol="diamond"), text=[name.replace("the optimum of 04/12", "optimum")],
                      textposition=PLACES[list(arrivals).index(name) % 4], showlegend=False, hovertemplate=name + "<br>gain %{z:+.4f} kt<extra></extra>")
fig.update_layout(height=760, title=f"Gain against the two Fourier modes K1 (alpha0) and {SECOND}: the cloud, its fitted surface, the ascents",
                  scene=dict(xaxis_title="K1 = alpha0 [deg]", yaxis_title=f"{SECOND} [deg]", zaxis_title="mean gain over MC2 [kt]",
                             camera=dict(eye=dict(x=-1.5, y=-1.6, z=0.9))), legend=dict(orientation="h", y=-0.02))
show(fig)

fig = go.Figure()                                                     # the same, seen from above
fig.add_contour(x=ga[0], y=gb[:, 0], z=surface, colorscale="Greys", reversescale=True, opacity=0.5, showscale=False, hoverinfo="skip",
                contours=dict(coloring="lines", showlabels=True, labelfont_size=10), name="fit")
fig.add_scatter(x=k1, y=k2, mode="markers", marker=dict(size=5, color=GREY), name=f"{len(cloud)} random sections", hoverinfo="skip")
seen = set()
for label, r in everyone.items():
    m, colour = r["modes"], COLOUR[r["arrival"]]
    fig.add_scatter(x=m["K1"], y=m[SECOND], mode="lines", line=dict(color=colour, width=2), name=f"ascent ending on {r['arrival']}", legendgroup=r["arrival"],
                    showlegend=r["arrival"] not in seen, hovertext=label, hovertemplate="%{hovertext}<br>K1 %{x:.2f} deg, " + SECOND + " %{y:.2f} deg<extra></extra>")
    seen.add(r["arrival"])
for name, w in arrivals.items():
    m = st.modes_of(w, MODES).iloc[0]
    fig.add_scatter(x=[m["K1"]], y=[m[SECOND]], mode="markers+text", marker=dict(size=12, color=COLOUR[name], symbol="diamond", line=dict(color="white", width=2)),
                    text=[name.replace("the optimum of 04/12", "optimum")], textposition=PLACES[list(arrivals).index(name) % 4], showlegend=False, hoverinfo="skip")
fig.update_xaxes(title_text="K1 = alpha0 [deg]")
fig.update_yaxes(title_text=f"{SECOND} [deg]")
fig.update_layout(height=560, title=f"The same seen from above: the ascents in the plane (K1, {SECOND}), level lines of the fitted gain [kt]", legend=dict(orientation="h", y=-0.2))
show(fig)

others_sd = pd.DataFrame({name: (st.modes_of(w, MODES).iloc[0] - st.modes_of(w_ref, MODES).iloc[0]) / cloud_modes.std() for name, w in arrivals.items()}).T
print("arrival sections minus the optimum of 04/12, mode by mode, in standard deviations of the cloud:")
display(others_sd.round(2))
""")

md(r"""
**Comment lire.**

- *Le tableau des modes.* $K_1$ seul explique déjà l'essentiel du gain. Le second mode qui ajoute le plus est donné
  par la deuxième ligne ; les modes de cambrure $K_2$ à $K_4$ sont presque à égalité, loin devant les modes
  d'épaisseur. On prend $K_2$, le mode suivant de la série.
- *La vue 3D.* Les points gris sont les sections au hasard, la nappe grise leur ajustement (une surface du second
  degré : c'est un guide pour l'œil, pas un calcul de la chaîne). Chaque ligne colorée est une montée, du cercle (son
  départ) au losange (son arrivée). La figure tourne à la souris.
- *La vue de dessus.* Toutes les montées vont d'abord vers le même $K_1$ (le même $\alpha_0$), puis se séparent le
  long de $K_2$ : les sommets se distinguent par $K_2$, pas par $K_1$.
- *Le dernier tableau.* L'écart de chaque sommet à l'optimum, mode par mode. Un écart de 1 vaut un écart-type du nuage.

La nappe ne monte pas jusqu'aux sommets : le nuage ne contient aucune section aussi bonne que celles trouvées par les
montées, et deux modes ne suffisent pas à décrire une section (il y en a dix).

## 6. Exercice : ajuster le gain par les modes de Fourier et chercher où la dérivée s'annule

**L'idée.** Au lieu de monter pas à pas, on pourrait ajuster une formule simple du gain en fonction des modes de
Fourier, puis chercher par le calcul le point où toutes ses dérivées s'annulent. Si ce point est un maximum, ce serait
l'optimum, sans montée.

**La formule.** Un polynôme du second degré en les modes $m = (K_1 \dots K_8, B_1 \dots B_8)$ : huit modes de cambrure
et huit d'épaisseur, soit autant de nombres que de poids de Kulfan, donc aucune forme n'est perdue.

$$\hat G(m) = c + b^\top m + m^\top Q\, m$$

- $b$ : les 16 pentes ; $Q$ : les courbures (une matrice symétrique 16 × 16).
- Dérivée nulle : $b + 2\,Q\,m^\star = 0$, donc $m^\star = -\tfrac12 Q^{-1} b$.
- $m^\star$ est un **maximum** seulement si la surface se courbe vers le bas dans **toutes** les directions, c'est-à-dire
  si toutes les valeurs propres de $Q$ sont négatives. Une seule valeur propre positive, et $m^\star$ est un col.

**Les données.** Toutes les sections déjà calculées par la chaîne sur cet objectif : le nuage et tous les points des
montées. Aucun nouvel appel de chaîne, sauf un seul à la fin pour contrôler le résultat.
""")

code(r"""
import itertools
from scipy.optimize import minimize

N_FIT = 8                                                             # modes of camber and of thickness in the fit (8 + 8 = the 16 weights)
EVALS = sorted(st.OUT.glob("exact_ascent_*2026-12-0[48]*/evaluations.csv")) + sorted(ROOT.glob("*/evaluations.csv"))   # the ascents of 04/12, 08/12 and of parts 2 and 4
FIT_FILE = ROOT / "fit_optimum.json"                                  # the best section of the fit; evaluate_weights.py adds its real gain

ev = pd.concat([pd.read_csv(f) for f in EVALS])
ev = ev[ev["kind"].isin(["start", "candidate", "reference"]) & np.isfinite(ev["gain"]) & (ev["vpp_ok"] == True) & (ev["out_of_box"] == 0)]
W_fit = np.vstack([np.array([np.load(st.EFFORTS / f"{n}.npz")["weights"] for n in cloud.index]), ev[[f"w{j}" for j in range(16)]].to_numpy(float)])
g_fit = np.r_[cloud.to_numpy(), ev["gain"].to_numpy()]
mode_names = list(st.modes_of(w_mc2, N_FIT).columns)
m0 = st.modes_of(w_mc2, N_FIT).to_numpy()[0]
T = np.array([st.modes_of(w_mc2 + e, N_FIT).to_numpy()[0] - m0 for e in np.eye(16)]).T        # the modes are linear in the weights: m = m0 + T (w - w_MC2)
X = st.modes_of(W_fit, N_FIT).to_numpy()
centre, spread = X.mean(axis=0), X.std(axis=0)
to_z = lambda w: (m0 + T @ (np.asarray(w) - w_mc2) - centre) / spread                      # modes in standard deviations of the data
pairs = list(itertools.combinations_with_replacement(range(2 * N_FIT), 2))
design = lambda Z: np.column_stack([np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])] + [Z[:, i] * Z[:, j] for i, j in pairs])

Z = (X - centre) / spread
A_fit = design(Z)
coef = np.linalg.lstsq(A_fit, g_fit, rcond=None)[0]
c0, b_fit, Q = coef[0], coef[1:2 * N_FIT + 1], np.zeros((2 * N_FIT, 2 * N_FIT))
for k, (i, j) in enumerate(pairs):
    Q[i, j] = Q[j, i] = coef[2 * N_FIT + 1 + k] / (1 if i == j else 2)
fit = lambda z: c0 + b_fit @ z + z @ Q @ z
residual = g_fit - A_fit @ coef
print(f"{len(g_fit)} sections ({len(cloud)} of the cloud, {len(ev)} computed by the {len(EVALS)} ascents), {A_fit.shape[1]} coefficients")
print(f"the fit explains {100 * loo_r2(A_fit, g_fit):.2f} % of the gain (each section predicted without itself); typical error {residual.std():.4f} kt")
print(f"at the optimum of 04/12 the fit gives {fit(to_z(w_ref)):+.4f} kt, the chain {gain_ref:+.4f} kt")

# 1. where every derivative vanishes, and is it a maximum?
eigenvalues, directions = np.linalg.eigh(Q)
z_star = np.linalg.solve(-2 * Q, b_fit)
w_star = w_mc2 + np.linalg.solve(T, centre + spread * z_star - m0)
rules = float((domain.g @ w_star - domain.h).min())
print(f"\ncurvatures of the fit: {(eigenvalues < 0).sum()} directions curve down, {(eigenvalues > 0).sum()} curve up -> the point of zero derivative is "
      + ("a maximum" if (eigenvalues < 0).all() else "a saddle, not a maximum"))
print(f"that point lies {np.abs(z_star).max():.1f} standard deviations of the data away on its worst mode, {distance(w_star, w_ref):.0f} mm rms from the optimum of 04/12, "
      f"{'inside' if rules >= 0 else 'outside'} the rules of the section domain; fitted gain there {fit(z_star):+.3f} kt")

fig = go.Figure(go.Bar(x=[f"direction {k + 1}" for k in range(len(eigenvalues))], y=eigenvalues,
                       marker_color=[BLUE if v < 0 else ORANGE for v in eigenvalues], hovertemplate="%{x}<br>curvature %{y:.4f}<extra></extra>"))
fig.add_hline(y=0, line=dict(color=DARK, width=1))
fig.update_yaxes(title_text="curvature of the fitted gain [kt per (standard deviation)^2]")
fig.update_layout(height=380, title="The 16 curvatures of the fit (blue: curves down, a maximum is possible; orange: curves up, the gain grows without end)")
show(fig)

# 2. mode by mode: the other modes held at the optimum of 04/12, where does the derivative along this mode vanish?
z_ref = to_z(w_ref)
alone = [-(b_fit[i] + 2 * (Q[i] @ z_ref - Q[i, i] * z_ref[i])) / (2 * Q[i, i]) for i in range(2 * N_FIT)]
by_mode = pd.DataFrame({"curvature along the mode": np.diag(Q), "kind of the zero-derivative point": ["maximum" if q < 0 else "minimum" for q in np.diag(Q)],
                        "zero derivative at [deg or %]": centre + spread * np.array(alone), "optimum of 04/12 [deg or %]": centre + spread * z_ref,
                        "data from": X.min(axis=0), "data to": X.max(axis=0)}, index=mode_names)
by_mode["gap [standard deviations]"] = np.array(alone) - z_ref
display(by_mode.round(3))

# 3. the best section of the fit INSIDE the constraints (linear rules, Ixx / v), from MC2
ixxv = lambda w: st.stiffness(w)[1][0] / st.stiffness(w_mc2)[1][0]
grad = lambda w: (T / spread[:, None]).T @ (b_fit + 2 * Q @ to_z(w))
best_fit = minimize(lambda w: -fit(to_z(w)), w_mc2, jac=lambda w: -grad(w), method="SLSQP", options=dict(maxiter=500, ftol=1e-12),
                    constraints=[{"type": "ineq", "fun": lambda w: domain.g @ w - domain.h, "jac": lambda w: domain.g},
                                 {"type": "ineq", "fun": lambda w: ixxv(w) - 1.0}])
w_best = best_fit.x
saved = json.loads(FIT_FILE.read_text()) if FIT_FILE.exists() else {}
if not saved or np.abs(np.array(saved["weights"]) - w_best).max() > 1e-9:                    # a new fit: its real gain is not computed yet
    saved = {"weights": w_best.tolist()}
    FIT_FILE.write_text(json.dumps(saved))
conf = lambda w: float(np.min(st.neuralfoil_polar(w, alphas=np.arange(-4.0, 3.01, 0.5))["analysis_confidence"]))
print(f"best section of the fit inside the constraints ({best_fit.message}):")
display(pd.DataFrame({"best of the fit": [fit(to_z(w_best)), saved.get("gain", np.nan), st.alpha0_of(w_best)[0], ixxv(w_best), conf(w_best), saved.get("cav_margin", np.nan), distance(w_best, w_ref)],
                      "optimum of 04/12": [fit(to_z(w_ref)), gain_ref, st.alpha0_of(w_ref)[0], ixxv(w_ref), conf(w_ref), np.nan, 0.0]},
                     index=["gain by the fit [kt]", "gain by the chain [kt]", "alpha0 [deg]", "Ixx/v vs MC2", "NeuralFoil confidence", "cavitation margin",
                            "distance to the optimum of 04/12 [mm]"]).round(4))
if "gain" not in saved:
    print("gain by the chain not computed yet: python results/lhs_run/evaluate_weights.py", FIT_FILE)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                    subplot_titles=("Upper face: best of the fit minus optimum of 04/12 [mm]", "Lower face: best of the fit minus optimum of 04/12 [mm]"))
for row, (face, ref_face) in enumerate(zip(faces(w_best), faces(w_ref)), start=1):
    fig.add_scatter(x=st.X, y=CHORD_MM * (face - ref_face), mode="lines", line=dict(color=BLUE, width=2), showlegend=False, row=row, col=1)
fig.update_xaxes(title_text="x / c", row=2, col=1)
fig.update_layout(height=460, title="The best section of the fit against the optimum of the ascent")
show(fig)

# 4. zero derivative UNDER the constraints (Lagrange). On the constraints c_i that are active (c_i = 0):
#    grad G + sum_i lambda_i grad c_i = 0, with lambda_i >= 0; it is a maximum if G curves down along the constraints.
from scipy.linalg import null_space
from scipy.optimize import root

d_ixxv = lambda w, h=1e-6: np.array([(ixxv(w + h * e) - ixxv(w - h * e)) / (2 * h) for e in np.eye(16)])
rows_active = active.loc[active["row"] >= 0, "row"].to_numpy(int)           # the rules active at the optimum of 04/12 (its KKT certificate)
N_act, h_act = domain.g[rows_active], domain.h[rows_active]

def lagrange(y):                                                            # unknowns: the 16 weights, one multiplier per active rule, one for Ixx / v
    w, lam, lam_s = y[:16], y[16:-1], y[-1]
    return np.r_[grad(w) + N_act.T @ lam + lam_s * d_ixxv(w), N_act @ w - h_act, ixxv(w) - 1.0]

sol = root(lagrange, np.r_[w_ref, np.zeros(len(rows_active) + 1)], tol=1e-12)
w_kkt, lam_fit, lam_s_fit = sol.x[:16], sol.x[16:-1], sol.x[-1]
H_w = 2 * (T / spread[:, None]).T @ Q @ (T / spread[:, None])               # curvature of the fit in the weights
H_s = np.array([(d_ixxv(w_kkt + 1e-4 * e) - d_ixxv(w_kkt - 1e-4 * e)) / 2e-4 for e in np.eye(16)])
free = null_space(np.vstack([N_act, d_ixxv(w_kkt)]))                        # the directions that stay on the active constraints
along = np.linalg.eigvalsh(free.T @ (H_w + lam_s_fit * (H_s + H_s.T) / 2) @ free)
print(f"zero derivative of the fit on the {len(rows_active)} rules + Ixx/v active at the optimum of 04/12 (system solved to {np.abs(lagrange(sol.x)).max():.0e}):")
print(f"  the point is {distance(w_kkt, w_ref):.1f} mm rms from the optimum of 04/12, fitted gain {fit(to_z(w_kkt)):+.4f} kt, alpha0 {st.alpha0_of(w_kkt)[0]:.2f} deg")
print(f"  it {'respects' if (domain.g @ w_kkt - domain.h).min() >= -1e-9 else 'BREAKS'} the other rules of the domain; along the constraints the fit curves down in "
      f"{(along < 0).sum()} directions and up in {(along > 0).sum()} -> {'a maximum' if (along < 0).all() else 'not a maximum'}")
display(pd.DataFrame({"multiplier of the fit": np.r_[lam_fit, lam_s_fit], "multiplier of the exact gradient (04/12)": active["lambda"].to_numpy()},
                     index=[f"{w} ({b} bound)" for w, b in zip(active["weight"], active["bound"])][:len(rows_active)] + ["Ixx/v >= MC2"]).round(4))
g_exact = -(N_act.T @ active["lambda"].to_numpy()[:-1] + active["lambda"].to_numpy()[-1] * d_ixxv(w_ref))      # exact gradient at the optimum, from its KKT certificate
g_model = grad(w_ref)
print(f"slope at the optimum of 04/12: exact {np.linalg.norm(g_exact):.3f}, fit {np.linalg.norm(g_model):.3f} kt per unit weight; "
      f"angle between the two gradients {np.degrees(np.arccos(g_exact @ g_model / np.linalg.norm(g_exact) / np.linalg.norm(g_model))):.0f} deg")

# every maximum of the fit under the constraints: the same search from many feasible sections
feasible_starts = [w for w in W_fit[:len(cloud)] if (domain.g @ w - domain.h).min() >= 0 and ixxv(w) >= 1][:30] + [w_mc2, w_ref]
ends = [minimize(lambda w: -fit(to_z(w)), w0, jac=lambda w: -grad(w), method="SLSQP", options=dict(maxiter=500, ftol=1e-12),
                 constraints=[{"type": "ineq", "fun": lambda w: domain.g @ w - domain.h, "jac": lambda w: domain.g},
                              {"type": "ineq", "fun": lambda w: ixxv(w) - 1.0}]) for w0 in feasible_starts]
ends = [e.x for e in ends if e.success]
summits = []
for w in ends:
    if not any(distance(w, q) < SAME_MM for q in summits):
        summits.append(w)
print(f"{len(feasible_starts)} searches of the maximum of the fit under the constraints, {len(ends)} converged, {len(summits)} distinct maximum(s):")
for q in summits:
    print(f"  fitted gain {fit(to_z(q)):+.3f} kt, {distance(q, w_ref):.1f} mm rms from the optimum of 04/12, {min(distance(q, x) for x in W_fit[::3]):.1f} mm from the nearest computed section, "
          f"reached by {sum(distance(w, q) < SAME_MM for w in ends)} searches")
""")

md(r"""
**Comment lire.**

- *La qualité de l'ajustement.* Le pourcentage est calculé en prédisant chaque section sans elle : il ne se flatte
  pas. L'erreur typique se compare à l'écart entre les sommets (quelques millièmes de nœud).
- *Les courbures.* Chaque barre est une direction de l'espace des modes. Bleu : le gain ajusté redescend des deux
  côtés, un maximum est possible. Orange : il monte sans fin. S'il reste une seule barre orange, le point où les
  dérivées s'annulent n'est pas un maximum mais un col.
- *Le tableau par mode.* On fige les 15 autres modes à leur valeur de l'optimum du 04/12 et on cherche où la dérivée
  le long du mode s'annule. Si c'est un maximum et que l'optimum est dessus (écart proche de 0), ce mode est « à son
  sommet ». Sinon l'optimum est arrêté ailleurs : par une contrainte.
- *Le tableau du meilleur point.* Le meilleur point de la formule **à l'intérieur des contraintes**, puis son vrai
  gain par la chaîne (un seul appel).
- *La dérivée nulle sous contraintes.* Sur une contrainte active, on ne demande plus que la pente soit nulle, mais
  qu'elle soit exactement compensée par la contrainte : $\nabla \hat G + \sum_i \lambda_i \nabla c_i = 0$, avec
  $c_i = 0$ et $\lambda_i \ge 0$ (condition de Lagrange, ou KKT). Les $\lambda_i$ sont les multiplicateurs : ce
  que rapporterait le recul de la contrainte $i$. On résout ce système pour la formule, sur les contraintes actives
  du vrai optimum, puis on compare ses multiplicateurs à ceux du gradient exact.

**Ce que donne l'exercice.**

1. *La formule est très bonne là où il y a des données.* Elle explique 99,8 % du gain, avec une erreur typique de
   0,002 nœud, et redonne l'optimum du 04/12 à 0,0003 nœud près.
2. *Le point où toutes les dérivées s'annulent n'est pas un maximum.* La surface se courbe vers le bas dans 8
   directions et vers le haut dans 8 autres : c'est un col. Il est à 53 mm de l'optimum, hors des règles du domaine.
3. *Mode par mode, en revanche, l'image est juste.* Pour 14 modes sur 16 la dérivée s'annule sur un maximum, et pour
   12 d'entre eux l'optimum du 04/12 est à moins de 0,3 écart-type de ce maximum. Près de l'optimum, « chaque mode
   est à son sommet » est donc une bonne description, à commencer par $K_1 = \alpha_0$.
4. *Le meilleur point de la formule dans les contraintes est une illusion.* La formule lui promet +1,26 nœud ; la
   chaîne lui donne +0,05 nœud. Ce point est à 23 mm de l'optimum, dans une région sans données : la formule y est
   prolongée le long de ses directions qui montent, et ce prolongement est faux. Et c'est son seul maximum sous
   contraintes : les recherches lancées depuis une trentaine de sections admissibles y mènent toutes.
5. *La dérivée nulle sous contraintes ne retrouve pas non plus l'optimum.* Sur les 6 bornes et la contrainte
   $I_{xx}/v$ actives au vrai optimum, le point de Lagrange de la formule est à 7 mm de lui. Ce n'est pas un maximum
   (la formule remonte dans 3 directions le long des contraintes), deux de ses multiplicateurs sont négatifs, et il
   sort des autres règles du domaine.
6. *Pourquoi.* La formule donne les **valeurs** à 0,002 nœud près, mais pas les **pentes** : ses multiplicateurs sont
   10 à 20 fois ceux du gradient exact, et à l'optimum sa pente fait un angle de 67° avec la pente exacte. Or près de l'optimum, le long des contraintes, le gain est presque plat
   (quelques millièmes de nœud sur 5 à 10 mm) : c'est la pente qui décide, et une erreur de 0,002 nœud sur les
   valeurs suffit à la fausser.

**La leçon.** Une formule ajustée ne vaut que là où elle a été nourrie, et ses dérivées valent moins que ses valeurs.
La montée de gradient y répond de deux façons : elle part de la pente **exacte**, et elle n'utilise son modèle que
dans un petit rayon autour du point courant, en vérifiant chaque pas par la chaîne. Les
méthodes à krigeage (EGO, COSA) font de même autrement : elles portent une incertitude qui grandit loin des données.

## 7. Départs multiples de Sobol, avec un garde-fou sur NeuralFoil

**La méthode**, celle du mémoire de Chernukhin (Chernukhin et Zingg, AIAA Journal 51(6), 2013) : les départs sont les
points d'une suite de Sobol dans la boîte de Kulfan, pris dans l'ordre ; ceux qui sortent des contraintes sont sautés.
Une montée de gradient part de chacun.

**Le garde-fou** : après le faux sommet de la partie 3, on impose que la confiance de NeuralFoil reste au-dessus de
0,90. Cette contrainte entre dans le calcul du pas, donc la montée glisse le long d'elle.
""")

code(r"""
SOBOL = st.OUT / "sobol_multistart_2026-12-09" / "batch1"
sobol = {f.parent.name: read(f.parent) for f in sorted(SOBOL.glob("sobol*/evaluations.csv"))}
sobol_table = pd.DataFrame([{"start": name, "start gain [kt]": r["path"]["gain"].iloc[0], "final gain [kt]": r["path"]["gain"].iloc[-1],
                             "final - optimum [kt]": r["path"]["gain"].iloc[-1] - gain_ref, "alpha0 final [deg]": r["path"]["alpha0"].iloc[-1],
                             "NeuralFoil confidence (final)": r["path"]["nf_confidence_min"].iloc[-1], "final to optimum [mm]": distance(r["w"][-1], w_ref),
                             "steps kept": len(r["path"]) - 1, "minutes": r["minutes"], "end": r["end"],
                             "ends": "on the optimum of 04/12" if distance(r["w"][-1], w_ref) < SAME_MM else
                                     "on the guard" if r["path"]["nf_confidence_min"].iloc[-1] < 0.905 else "elsewhere"}
                            for name, r in sobol.items()]).set_index("start")
display(sobol_table.round({"start gain [kt]": 4, "final gain [kt]": 4, "final - optimum [kt]": 4, "alpha0 final [deg]": 2, "NeuralFoil confidence (final)": 3,
                           "final to optimum [mm]": 2, "minutes": 0}))
for file in sorted(SOBOL.glob("*/xfoil_check.csv")):
    t = pd.read_csv(file).set_index("section")
    print(f"{file.parent.name} recomputed with XFOIL polars: {t.loc['exact ascent (now)', 'gain_xfoil [kt]']:+.4f} kt (NeuralFoil {t.loc['exact ascent (now)', 'gain_neuralfoil [kt]']:+.4f}); "
          f"optimum of 04/12: {t.loc['exact ascent, step in mm rms (04/12)', 'gain_xfoil [kt]']:+.4f} kt")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                    subplot_titles=("Mean gain over MC2 on the profile [kt], zoom on the end", "NeuralFoil confidence, lowest over the incidences"))
tone = {"on the optimum of 04/12": BLUE, "on the guard": ORANGE, "elsewhere": GREY}
shown = set()
for name, r in sobol.items():
    kind = sobol_table.loc[name, "ends"]
    for row, column in ((1, "gain"), (2, "nf_confidence_min")):
        fig.add_scatter(x=r["path"].index, y=r["path"][column], mode="lines", line=dict(color=tone[kind], width=2), name=f"ends {kind}", legendgroup=kind,
                        showlegend=kind not in shown and row == 1, hovertext=name, hovertemplate="%{hovertext}<br>step %{x}: %{y:.4f}<extra></extra>", row=row, col=1)
    shown.add(kind)
fig.add_hline(y=gain_ref, line=dict(color=DARK, dash="dash", width=1.5), row=1, col=1)
fig.add_hline(y=0.90, line=dict(color=DARK, dash="dot", width=1.5), row=2, col=1)
fig.update_yaxes(range=[0.19, 0.232], row=1, col=1)
fig.update_xaxes(title_text="step kept by the ascent (0 = its start)", row=2, col=1)
fig.update_layout(height=620, title="The eight Sobol ascents with the confidence guard (dashed: optimum of 04/12; dotted: the guard at 0.90)",
                  legend=dict(orientation="h", y=-0.14), hovermode="closest")
show(fig)
""")

md(r"""
**Comment lire.** `ends` dit où la montée s'arrête : sur l'optimum du 04/12 (à moins de 2 mm), ou sur le garde-fou
(confiance finale à 0,90). Le panneau du bas montre la confiance le long de chaque montée.

**Ce que ça montre.**

- Trois départs sur huit retrouvent l'optimum du 04/12, à moins de 0,3 mm. Leur confiance finale est de 0,92 : le
  garde-fou ne les gêne pas à l'arrivée.
- Les cinq autres s'arrêtent **sur le garde-fou**, entre +0,214 et +0,228 nœud. Le départ de MC2 en fait partie : il
  s'arrête à +0,220 nœud, à 3 mm de l'optimum qu'il atteignait sans garde-fou. Le garde-fou lui barre le chemin.
- La plus haute de ces arrivées (+0,2280 nœud, au-dessus de l'optimum) perd 0,040 nœud avec les polaires XFOIL, alors
  que sa confiance respecte le seuil.

Le garde-fou sur la confiance fait donc deux fois l'inverse de ce qu'on attendait : il arrête de bonnes montées, et il
laisse passer une section que NeuralFoil surestime.

## 8. Bilan
""")

code(r"""
print(f"{len(everyone)} ascents from {len(everyone)} different starts, {sum(r['end'] == 'converged' for r in everyone.values())} converged")
summary = []
for name, w in arrivals.items():                                      # one row per distinct arrival section
    here = [r for r in everyone.values() if r["arrival"] == name]
    xfoil = [v[1] for label, v in checked.items() if label.startswith(name) or (name == "the optimum of 04/12" and label == "optimum of 04/12")]
    top = max(here, key=lambda r: r["path"]["gain"].iloc[-1])["path"].iloc[-1]      # the ascent that went highest
    summary.append({"arrival section": name, "ascents ending there": len(here), "gain, NeuralFoil [kt]": top["gain"],
                    "gain, XFOIL [kt]": xfoil[0] if xfoil else np.nan, "NeuralFoil confidence": top["nf_confidence_min"],
                    "from the optimum of 04/12 [mm]": distance(w, w_ref), "alpha0 [deg]": st.alpha0_of(w)[0]})
display(pd.DataFrame(summary).set_index("arrival section").round({"gain, NeuralFoil [kt]": 4, "gain, XFOIL [kt]": 4, "NeuralFoil confidence": 2,
                                                                 "from the optimum of 04/12 [mm]": 1, "alpha0 [deg]": 2}))
print(f"box twice as wide: {last['gain'] - first['gain']:+.4f} kt more with NeuralFoil ({100 * (last['gain'] - first['gain']) / gain_ref:.1f} % of the gain), predicted {predicted:+.4f} kt")
calls = sum(r["chain_calls"] for r in runs.values())
seconds = 60 * sum(r["minutes"] for r in runs.values()) / max(calls, 1)
print(f"cost: {calls} chain calls for the {len(runs)} new ascents, {seconds:.0f} s per call (4 ascents side by side)")
print(f"order of magnitude of a genetic algorithm, 50 sections x 40 generations = 2000 chain calls: {2000 * seconds / 3600:.0f} h on one process")
""")

md(r"""
**Ce que ces essais montrent.**

1. *La montée de gradient ne garantit pas l'optimum global.* Les 11 départs mènent à 4 sections d'arrivée différentes.
   7 montées sur 11 finissent sur l'optimum du 04/12 ; les 4 autres s'arrêtent sur trois autres sommets (B, C, D),
   à 5 à 11 mm de lui.
2. *Aucun de ces sommets n'est meilleur une fois vérifié avec XFOIL.* La section C est plus haute selon NeuralFoil
   (+0,2307 contre +0,2257 nœud) mais nettement plus basse selon XFOIL (+0,190 contre +0,221) : NeuralFoil la
   surestime, et sa confiance y tombe à 0,76. La section B est à égalité avec l'optimum en XFOIL (+0,2210 contre
   +0,2213). La section D est plus basse dans les deux cas.
3. *Tous les sommets ont presque le même $\alpha_0$*, entre −1,88° et −2,08°. Ce qui est robuste, c'est donc
   l'$\alpha_0$ ; le reste de la forme peut varier de plusieurs millimètres pour quelques millièmes de nœud.
4. *La boîte de Kulfan ne coûte rien de sûr.* Deux fois plus large, elle donne +0,0017 nœud selon NeuralFoil et
   −0,0013 nœud selon XFOIL.

**Ce qu'ils ne montrent pas.**

- Onze départs dans un espace à 16 dimensions ne sont pas une preuve : un autre sommet peut encore exister.
- L'écart entre NeuralFoil et XFOIL sur une même section (0,001 à 0,040 nœud) est plus grand que l'écart entre les
  sommets (0,005 nœud). Le classement fin des sommets est donc en dessous de la précision des polaires : ce qui limite
  ici, c'est le modèle de polaire, pas l'optimiseur.
- Tout est en foil rigide.

**Mise à jour après les parties 6 et 7.** Les sommets B, C et D de la partie 2 ne sont pas des optimums prouvés : la
pente qui reste le long de leurs contraintes vaut 0,7 %, 1,2 % et 3,1 % de la pente de départ, contre 0,1 à 0,2 % pour
l'optimum du 04/12 (certificats KKT dans leurs dossiers). Ce sont des montées arrêtées trop tôt. À ce jour, le seul
optimum établi est celui du 04/12, retrouvé par 10 montées sur 19.

**Et un algorithme génétique ?** Il explorerait plus largement, mais sans garantie non plus, et pour un coût donné
dans la dernière ligne ci-dessus. Surtout, il chercherait le maximum du paysage de NeuralFoil, et c'est justement là
(section C) que NeuralFoil se trompe le plus. Une recherche globale n'a de sens qu'avec un garde-fou sur la polaire :
une contrainte sur la confiance de NeuralFoil, ou XFOIL dans la boucle.
""")

nb = nbformat.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"display_name": ".venv-mds (3.10.14)", "language": "python", "name": "python3"},
                                                     "language_info": {"name": "python"}})
nbformat.validate(nb)
assert not TARGET.exists() or "--overwrite" in sys.argv, "the notebook exists: pass --overwrite"
nbformat.write(nb, TARGET)
print("written", TARGET, len(CELLS), "cells")
