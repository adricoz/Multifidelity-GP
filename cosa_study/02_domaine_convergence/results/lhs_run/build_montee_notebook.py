"""Builds montee_couplee.ipynb: the coupled ascent of the profile gain in the geometric characteristics, read from
the run folder of coupled_ascent.py. Usage: python results/lhs_run/build_montee_notebook.py [--overwrite]"""
import sys
from pathlib import Path

import nbformat

TARGET = Path(__file__).resolve().parents[2] / "montee_couplee.ipynb"
CELLS = []


def md(text):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# Montée couplée : $\alpha_0$ et le reste de la forme ensemble, par la chaîne complète

**La question.** Comment la section doit-elle évoluer, géométriquement, pour monter vers le maximum du gain moyen sur
le profil ? On ne suppose pas que $\alpha_0$ et le reste de la forme se règlent séparément : tout bouge ensemble.

**La règle de ce notebook : aucune loi approchée dans l'algorithme.** Pas de loi de vitesse, pas de loi de traînée.
Chaque gain vient de la chaîne complète : NPLLT x NeuralFoil, surface de réponse, VPP aux nœuds du profil.

| | Ce que c'est | Statut |
|---|---|---|
| Objectif | $\bar G(x) = \sum_c w_c\,(V_c(x) - V_c(\text{MC2}))$, l'objectif de COSA | calculé par la chaîne |
| Variables $x$ | les 10 caractéristiques géométriques ($\alpha_0$, $C_{m0}$, modes de cambrure et d'épaisseur), écart à MC2 | **exact** : elles reconstruisent la section (linéaire, inversible) |
| Contraintes | règles du domaine de sections (linéaires), boîte des scores, $I_{xx}/v \ge$ MC2 | **exactes** |
| Cavitation | pression minimale XFOIL à trois portances, règle du run de nuit | vérifiée sur chaque section candidate |
| Gradient | différences finies de la chaîne : chaque caractéristique un peu en plus, un peu en moins | numérique ; son erreur est mesurée (partie 4) |

**Trois définitions** (des choix, pas des approximations) :

- *L'équilibre.* À certains nœuds le VPP a deux équilibres. On garde **le plus rapide** parmi plusieurs départs, pour
  MC2 comme pour toutes les sections.
- *La distance entre deux formes.* Chaque caractéristique est comptée en unités de sa dispersion sur l'hypercube
  (« 1 » = un écart-type). La direction de plus grande pente dépend de ce choix.
- *$v$* = demi-épaisseur maximale ; borne de vitesse du VPP à 24 kt (comme COSA).

**Ce que la chaîne elle-même approche** (hors de ce notebook) : foil rigide, polaires NeuralFoil, surface de réponse
5 x 5 x 5 des efforts.

**Une itération de la montée** (`results/lhs_run/coupled_ascent.py`) :

1. le gradient $g$ du gain par la chaîne (20 sections) ;
2. pour plusieurs rayons $t$ : le point qui maximise $g\cdot d$ dans la boule $|d|\le t$, **à l'intérieur des
   contraintes** ;
3. le gain de ces points par la chaîne ; le meilleur est gardé s'il fait mieux que la section courante, sinon le
   rayon est réduit.

$\alpha_0$ est la première coordonnée de $x$ : la part du gradient portée par $\alpha_0$ se lit directement.

## 1. La montée
""")

code(r"""
import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

import outils_sections as st

warnings.filterwarnings("ignore")
pio.renderers.default = "plotly_mimetype"

# --- parameters ---
RUNS = {"from MC2": "coupled_ascent_2026-12-03_1100",               # the ascents read: label -> run folder in results/
        "from the crest (best random section)": "coupled_ascent_2026-12-03_e00096"}
COLOURS = ["crimson", "royalblue", "seagreen", "darkorange"]
NIGHT = "night_search_2026-12-02"                                   # the night search, for comparison
PROFILE = "profile_v2"

data = st.load(45.0)
ch = st.characteristics(data)                                       # the 10 characteristics: keys, names, spread, M
n = len(ch.keys)
runs = {}
for label, folder in RUNS.items():
    if (st.OUT / folder / "history.csv").exists():
        history = pd.read_csv(st.OUT / folder / "history.csv")     # one row per iteration (the section at its start), then the last section
        runs[label] = dict(history=history, tried=pd.read_csv(st.OUT / folder / "evaluations.csv"),      # every candidate computed
                           path=history.drop_duplicates("id").reset_index(drop=True),                    # the successive sections kept
                           gradients=history[history["slope"].notna()].drop_duplicates("id").reset_index(drop=True))
        r = runs[label]
        print(f"{label}: " + open(st.OUT / folder / "ascent.log", encoding="utf-8").readlines()[-1].strip())
        print(f"   {int(r['history']['iteration'].max()) - 1} iterations, {len(r['path']) - 1} steps kept, "
              f"{2 * n * len(r['gradients']) + len(r['tried']) + 1} sections computed by the chain")
        display(r["path"][["id", "gain", "alpha0", "thickness", "ixxv", "slope", "share_alpha0", "radius", "active"]].round(4))

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("Mean gain over MC2 on the profile [kt]", "Zero-lift angle alpha0 [deg]"))
for (label, r), colour in zip(runs.items(), COLOURS):
    fig.add_scatter(x=r["path"].index, y=r["path"]["gain"], mode="lines+markers", line_color=colour, name=label, legendgroup=label, row=1, col=1)
    fig.add_scatter(x=r["path"].index, y=r["path"]["alpha0"], mode="lines+markers", line_color=colour, legendgroup=label, showlegend=False, row=2, col=1)
fig.update_xaxes(title_text="step of the ascent (0 = its start)", row=2, col=1)
fig.update_layout(height=540, title="The coupled ascents: gain and alpha0 at every step kept", legend=dict(orientation="h", y=-0.15))
fig.show()
""")

md(r"""
**Comment lire.** Chaque ligne d'un tableau est une section gardée par la montée. `slope` est la norme du gradient (kt
par écart-type), `share_alpha0` la part de la pente portée par $\alpha_0$ seul, `active` les contraintes qui touchent.

Deux départs : **MC2**, et **la meilleure section admissible du nuage** des sections au hasard, déjà au sommet de la
parabole en $\alpha_0$ (partie 7 de `contraintes_et_recherche.ipynb`). Le gain est toujours compté par rapport à MC2.

## 2. Le gradient : qui porte la pente, $\alpha_0$ ou le reste ?

Le gradient est calculé à chaque section gardée. Sa composante sur chaque caractéristique dit de combien le gain
moyen monte quand cette caractéristique augmente d'un écart-type, **les neuf autres restant fixes**.
""")

code(r"""
fig = make_subplots(rows=len(runs), cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.12, vertical_spacing=0.14,
                    subplot_titles=sum(([f"Gradient of the gain [kt per spread], {label}", "Share of the squared slope carried by alpha0 [%]"]
                                        for label in runs), []))
for k, ((label, r), colour) in enumerate(zip(runs.items(), COLOURS)):
    g = r["gradients"][[f"g{j}" for j in range(n)]].to_numpy()
    fig.add_heatmap(z=g, x=ch.keys, y=[f"step {i}" for i in r["gradients"].index], colorscale="RdBu", zmid=0, zmin=-0.3, zmax=0.3,
                    text=np.round(g, 3), texttemplate="%{text}", showscale=k == 0, colorbar=dict(x=0.62), row=k + 1, col=1)
    fig.add_scatter(x=r["gradients"].index, y=100 * r["gradients"]["share_alpha0"], mode="lines+markers", line_color=colour, showlegend=False,
                    row=k + 1, col=2)
    fig.update_yaxes(autorange="reversed", row=k + 1, col=1)
    fig.update_yaxes(range=[0, 100], row=k + 1, col=2)
    print(f"{label}: at its start {100 * r['gradients']['share_alpha0'].iloc[0]:.0f} % of the squared slope is along alpha0, at the last gradient "
          f"{100 * r['gradients']['share_alpha0'].iloc[-1]:.0f} %; the slope goes from {r['gradients']['slope'].iloc[0]:.3f} to "
          f"{r['gradients']['slope'].iloc[-1]:.3f} kt per spread")
fig.update_layout(height=430 * len(runs), title="The gradient by the chain at every step (K1 = alpha0)")
fig.show()
print("the characteristics: " + "; ".join(f"{k} = {name}" for k, name in zip(ch.keys, ch.names)))
""")

md(r"""
**Comment lire.** Une ligne par étape, une colonne par caractéristique. Rouge : augmenter cette caractéristique fait
gagner ; bleu : la diminuer fait gagner. Depuis MC2, la colonne K1 ($\alpha_0$) domine puis s'éteint : $\alpha_0$
arrive à son sommet et le reste de la forme prend le relais. Depuis la crête, $\alpha_0$ est déjà placé : on voit
directement la pente du reste.

## 3. L'évolution de la forme, et la question : un maximum ou une crête ?

Si les montées finissent sur la **même** section, le maximum est unique. Si elles finissent sur des sections
éloignées avec presque le même gain, les maximums forment une **crête**. La distance entre deux sections est comptée
en écarts-types des caractéristiques (la définition de distance de ce notebook).
""")

code(r"""
# --- parameters ---
COSA_BEST = "2026-11-09_1325_xtr010_from5_rigid_convex_k10"   # the best COSA section on the profile (part 7 of contraintes_et_recherche)

read = lambda file: json.loads(file.read_text(encoding="utf-8"))
x_of = lambda w: ((ch.of(w) - ch.values[0]) / ch.spread)[0]                       # Kulfan weights -> characteristics, gap to MC2 in spreads
weights_of = lambda x: data.weights[0] + (x * ch.spread) @ np.linalg.inv(ch.M).T @ data.B_z
x_path = {label: r["path"][[f"x{j}" for j in range(n)]].to_numpy() for label, r in runs.items()}
fig = make_subplots(rows=1, cols=len(runs), shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=list(runs))
for k, label in enumerate(runs):
    for j, key in enumerate(ch.keys):
        fig.add_scatter(x=np.arange(len(x_path[label])), y=x_path[label][:, j], mode="lines+markers", name=f"{key}: {ch.names[j]}", legendgroup=key,
                        showlegend=k == 0, line=dict(width=4 if j == 0 else 1.5, dash=None if key.startswith("K") else "dot"), row=1, col=k + 1)
    fig.update_xaxes(title_text="step of the ascent", row=1, col=k + 1)
fig.update_layout(height=520, title="The 10 characteristics along each ascent (gap to MC2, in spreads over the hypercube)",
                  yaxis_title="gap to MC2 [spreads]", colorway=["#1f77b4", "#1f77b4", "#d62728", "#d62728", "#2ca02c", "#2ca02c", "#9467bd", "#9467bd",
                                                               "#8c564b", "#8c564b"])
fig.show()

night, cosa = read(st.OUT / NIGHT / "best.json"), read(st.ROOT / "cosa" / "runs" / COSA_BEST / "results" / "best_section.json")
shapes = [("MC2", data.weights[0], "black", "dash")]
shapes += [(f"end, {label}", weights_of(x_path[label][-1]), colour, None) for label, colour in zip(runs, COLOURS)]
shapes += [(f"start, {label}", weights_of(x_path[label][0]), colour, "dashdot") for label, colour in list(zip(runs, COLOURS))[1:]]
shapes += [("best of the night search", np.array(night["kulfan_upper"] + night["kulfan_lower"]), "grey", "dot"),
           ("best COSA section", np.array(cosa["kulfan_upper"] + cosa["kulfan_lower"]), "darkorange", "dot")]
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.3, 0.35, 0.35],
                    subplot_titles=("Contour (true proportions)", "Camber line y_c / c", "Thickness t / c"))
for label, w, colour, dash in shapes:
    up, lo, cam, th = (v[0] for v in st.shape_of(w))
    for r, (xs, ys) in enumerate(((np.r_[st.X, st.X[::-1]], np.r_[up, lo[::-1]]), (st.X, cam), (st.X, th))):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=colour, dash=dash), name=label, legendgroup=label, showlegend=r == 0, row=r + 1, col=1)
fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
fig.update_layout(height=800, legend=dict(orientation="h", y=1.13), title="The sections at the end of the ascents, against MC2 and the two references")
fig.show()
table = pd.DataFrame({label: [st.alpha0_of(w)[0], 100 * st.shape_of(w)[3].max(), 100 * np.abs(st.shape_of(w)[2]).max(),
                              st.stiffness(w)[1][0] / st.stiffness(data.weights[0])[1][0]] for label, w, _, _ in shapes},
                     index=["alpha0 [deg]", "thickness [%]", "max camber [%]", "Ixx/v vs MC2"])
display(table.round(3))
points = np.array([x_of(w) for _, w, _, _ in shapes])
print("distance between the sections [spreads of the characteristics]:")
display(pd.DataFrame(np.linalg.norm(points[:, None] - points[None], axis=2), index=[s[0] for s in shapes], columns=[s[0] for s in shapes]).round(2))
""")

md(r"""
**Comment lire.** Première figure : le trajet de chaque caractéristique, $\alpha_0$ en trait épais (une couleur par
numéro de mode, trait plein pour la cambrure, pointillé pour l'épaisseur). Deuxième figure : les sections d'arrivée
comparées à MC2 et aux deux références trouvées autrement (run de nuit, COSA). Le dernier tableau donne les distances
entre toutes ces sections : c'est lui qui dit si les arrivées se rejoignent.

## 4. Le regard critique : que vaut le gradient, et où se placent les arrivées ?

**Le contrôle du gradient.** Le gradient donne un modèle linéaire : pour un déplacement $d$, le gain prévu est
$g\cdot d$. Pour chaque section candidate on compare ce gain prévu au gain **obtenu** par la chaîne. Tant que les
points sont sur la diagonale, le gradient décrit bien le gain ; l'écart montre jusqu'à quelle distance il reste
valable.

**La comparaison.** Les gains de ce notebook utilisent la règle « équilibre le plus rapide ». Ceux du run de nuit
utilisaient un seul départ du VPP : ils ne sont pas strictement comparables. Les références (run de nuit, COSA) sont
donc recalculées avec la même règle (`results/references_fastest_requests_gains.csv`).
""")

code(r"""
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                    subplot_titles=("Gain of every candidate: linear model against the chain [kt]", "Gain against alpha0 [kt, deg]"))
every = []
for (label, r), colour in zip(runs.items(), COLOURS):
    tried = r["tried"]
    obtained = tried["gain"] - tried["iteration"].map(r["history"].drop_duplicates("iteration").set_index("iteration")["gain"])
    every.append(pd.DataFrame({"moved": tried["moved"], "ratio": obtained / tried["predicted"], "run": label}))
    fig.add_scatter(x=tried["predicted"], y=obtained, mode="markers", marker=dict(size=7, color=colour), text=tried["id"], name=f"candidates, {label}",
                    legendgroup=label, row=1, col=1)
    fig.add_scatter(x=tried["alpha0"], y=tried["gain"], mode="markers", marker=dict(size=4, color=colour, opacity=0.35), legendgroup=label,
                    showlegend=False, row=1, col=2)
    fig.add_scatter(x=r["path"]["alpha0"], y=r["path"]["gain"], mode="lines+markers", line_color=colour, name=f"ascent {label}", legendgroup=label,
                    row=1, col=2)
fig.add_scatter(x=[0, 0.25], y=[0, 0.25], mode="lines", line=dict(color="black", dash="dot"), name="model = chain", row=1, col=1)
references = st.OUT / "references_fastest_requests_gains.csv"
if references.exists():
    ref = pd.read_csv(references).merge(pd.read_csv(st.OUT / "references_fastest_requests.csv")[["id", "label", "alpha0"]], on="id")
    ref = ref[ref["id"] != "mc2"]
    fig.add_scatter(x=ref["alpha0"], y=ref["gain"], mode="markers", marker=dict(size=10, color="darkorange", symbol="diamond"), text=ref["label"],
                    name="references, same rule", row=1, col=2)
    display(ref[["label", "alpha0", "gain", "nodes_at_bound"]].sort_values("gain", ascending=False).round(4))
fig.update_xaxes(title_text="gain foreseen by the gradient", row=1, col=1)
fig.update_yaxes(title_text="gain obtained by the chain", range=[-0.1, 0.25], row=1, col=1)
fig.update_xaxes(title_text="alpha0 [deg]", row=1, col=2)
fig.update_yaxes(range=[-0.05, 0.4], row=1, col=2)
fig.update_layout(height=540, legend=dict(orientation="h", y=-0.2))
fig.show()
every = pd.concat(every)
print("gain obtained / gain foreseen (median), by distance moved [spreads] and by ascent:")
display(every.groupby([pd.cut(every["moved"], [0, 0.1, 0.2, 0.4, 0.8, 10]), "run"])["ratio"].agg(["median", "size"]).unstack("run").round(2))
for label, r in runs.items():
    print(f"{label}: end at gain {r['path']['gain'].iloc[-1]:+.4f} kt, alpha0 {r['path']['alpha0'].iloc[-1]:.2f} deg, thickness "
          f"{r['path']['thickness'].iloc[-1]:.1f} %, Ixx/v {r['path']['ixxv'].iloc[-1]:.3f} x MC2, active: {r['path']['active'].iloc[-1]}; "
          f"{int(r['history']['flips'].sum())} neighbours on another equilibrium over {2 * n * len(r['gradients']) * 48} (section, node) pairs")
""")

md(r"""
**Comment lire.**

- *Figure de gauche.* Un point par section candidate. Sur la diagonale : le gain obtenu est celui prévu par le
  gradient. Sous la diagonale : le gain plafonne, on est sorti de la zone où le gradient est valable.
- *Figure de droite.* Les trajets des montées dans le plan ($\alpha_0$, gain), avec les références recalculées par
  la même règle.

**Ce que ces montées ne disent pas.** Chacune suit la plus grande pente depuis son départ : elle trouve **un**
maximum accessible depuis ce départ sous les contraintes. Deux départs ne suffisent pas à connaître tous les
maximums. Le résultat dépend de la définition de la distance entre formes. Tout est en rigide.
""")

md(r"""
## 5. Les méthodes comparées : ce que chacune trouve, et ce qu'elle coûte

**L'unité de coût** : une section calculée par la chaîne (125 calculs aéro, puis le VPP aux 48 nœuds), environ 30 s
sur un processus. Toutes les méthodes sont comptées dans cette unité.

| Méthode | Ce qu'elle fait | Ce qu'on lui compte |
|---|---|---|
| Montée de gradient depuis MC2 | suit la pente du gain, sans modèle | ses sections |
| Montée de gradient depuis la crête | la même, depuis la meilleure section du nuage | ses sections **plus** les 100 sections du nuage qui ont donné le départ |
| EGO dans la bande de $\alpha_0$ | `mfego` à un seul niveau (la chaîne), global dans la bande | ses sections |
| EGO court autour de l'arrivée d'une montée | `mfego` à un seul niveau, dans une boule autour de la meilleure arrivée ; il réutilise les sections des montées | ses sections **plus** celles des montées |
| EGO de la nuit (pour mémoire) | `mfego` à deux niveaux (la loi, puis la chaîne) | ses sections plus les 100 du nuage ; **autre règle d'équilibre** (un seul départ du VPP : gains plus hauts d'environ 0,005 kt) |

Une montée de gradient n'est pas un EGO : elle n'a ni modèle ni mesure d'incertitude, et ne voit que le voisinage
du point courant.
""")

code(r"""
# --- parameters ---
EGO_RUNS = {"EGO in the alpha0 band": "band_ego_2026-12-03", "short EGO around the end of an ascent": "local_ego_2026-12-03"}
CLOUD_COST = 100                                                   # random sections of the cloud that gave the start on the crest

def duration(log_file):
    stamps = pd.to_datetime([line[:19] for line in open(log_file, encoding="utf-8") if line[:2] == "20"])
    return (stamps.max() - stamps.min()).total_seconds() / 60

curves, summary = {}, []
for label, r in runs.items():                                      # the ascents: cost and gain after every iteration
    cost = r["history"].dropna(subset=["slope"]).assign(sections=lambda t: 2 * n * (~t["id"].duplicated()).to_numpy()
                                                        + t["iteration"].map(r["tried"].groupby("iteration").size()).fillna(0).to_numpy())
    offset = CLOUD_COST if r["path"]["id"].iloc[0] != "mc2" else 0
    gain_after = r["history"]["gain"].shift(-1).iloc[:len(cost)].to_numpy()
    curves[f"gradient ascent {label}"] = (np.r_[offset, offset + 1 + cost["sections"].cumsum().to_numpy()], np.r_[r["path"]["gain"].iloc[0], gain_after])
    summary.append({"method": f"gradient ascent {label}", "sections it computed": int(1 + cost["sections"].sum()), "sections counted": int(offset + 1 + cost["sections"].sum()),
                    "minutes": duration(st.OUT / RUNS[label] / "ascent.log"), "best gain [kt]": r["path"]["gain"].iloc[-1],
                    "alpha0 [deg]": r["path"]["alpha0"].iloc[-1], "thickness [%]": r["path"]["thickness"].iloc[-1], "Ixx/v vs MC2": r["path"]["ixxv"].iloc[-1]})
ascents_cost = sum(row["sections it computed"] for row in summary)
for label, folder in EGO_RUNS.items():                             # the EGOs: best gain after every section computed
    if (st.OUT / folder / "evaluations.csv").exists():
        e = pd.read_csv(st.OUT / folder / "evaluations.csv")
        e = e[e["ixxv"] >= 1 - 1e-6]                               # admissible sections only (the neighbours of an ascent's gradients may break Ixx / v)
        own = e[e["source"] != "ascent"].reset_index(drop=True)
        offset = ascents_cost if (e["source"] == "ascent").any() else 0
        start = e.loc[e["source"] == "ascent", "gain"].max() if offset else np.nan
        best = np.fmax(own["gain"].cummax().to_numpy(), start if offset else -np.inf)
        curves[label] = (offset + np.arange(1, len(own) + 1), best)
        top = e.loc[e["gain"].idxmax()]
        summary.append({"method": label, "sections it computed": len(own), "sections counted": offset + len(own), "minutes": duration(st.OUT / folder / "search.log"),
                        "best gain [kt]": top["gain"], "alpha0 [deg]": top["alpha0"], "thickness [%]": top["thickness"], "Ixx/v vs MC2": top["ixxv"],
                        "best of its own sections [kt]": own["gain"].max()})
night_runs = pd.read_csv(st.OUT / NIGHT / "evaluations.csv")
night_ego = night_runs[(night_runs["level"] == 2) & night_runs["high"].notna() & (night_runs["source"] == "ego")].reset_index(drop=True)
curves["night EGO, two levels (other equilibrium rule)"] = (CLOUD_COST + np.arange(1, len(night_ego) + 1),
                                                           night_ego["high"].where(night_ego["admissible"] == True).cummax().to_numpy())
fig = go.Figure()
for (label, (cost, gain)), colour in zip(curves.items(), ["crimson", "royalblue", "seagreen", "darkorange", "grey"]):
    fig.add_scatter(x=cost, y=gain, mode="lines+markers" if len(cost) < 40 else "lines", name=label,
                    line=dict(color=colour, shape="hv", dash="dot" if "night" in label else None))
fig.update_layout(height=560, title="Best gain found against the number of sections computed by the chain",
                  xaxis=dict(title="sections computed by the chain (cost)", type="log", range=[np.log10(15), np.log10(4500)]),
                  yaxis=dict(title="best mean gain over MC2 on the profile [kt]", range=[0.2, 0.37]), legend=dict(orientation="h", y=-0.2))
fig.show()
display(pd.DataFrame(summary).set_index("method").round({"minutes": 0, "best gain [kt]": 4, "alpha0 [deg]": 2, "thickness [%]": 1, "Ixx/v vs MC2": 3}))
print("night EGO (one VPP start per node): best gain after 100 / 200 / 4 107 sections of its search: "
      + " / ".join(f"{night_ego['high'].where(night_ego['admissible'] == True).cummax().iloc[k - 1]:+.3f}" for k in (100, 200, len(night_ego))))
""")

md(r"""
**Comment lire.** En abscisse le coût (échelle logarithmique), en ordonnée le meilleur gain connu à ce coût. Une
courbe plus haute et plus à gauche est une méthode plus efficace. Le tableau donne l'arrivée de chaque méthode.

**Regard critique.**

- Les montées et les deux EGO de ce notebook utilisent la même règle d'équilibre et la même chaîne : ils sont
  comparables entre eux. L'EGO de la nuit ne l'est qu'à environ 0,005 kt près.
- Un seul essai par méthode (une graine, un départ) : un écart de quelques millièmes de nœud entre deux méthodes n'est
  pas une preuve. Le bruit des changements d'équilibre est de l'ordre de 0,002 kt.
- Le coût ne compte que la chaîne. L'ajustement du modèle d'un EGO (quelques secondes par itération ici) n'y est pas.
""")

nb = nbformat.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"display_name": ".venv-mds (3.10.14)", "language": "python", "name": "python3"},
                                                     "language_info": {"name": "python"}})
nbformat.validate(nb)
assert not TARGET.exists() or "--overwrite" in sys.argv, "the notebook exists: pass --overwrite"
nbformat.write(nb, TARGET)
print("written", TARGET, len(CELLS), "cells")
