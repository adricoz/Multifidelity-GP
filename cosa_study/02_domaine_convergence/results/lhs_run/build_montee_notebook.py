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

def show(fig):
    # readable titles: main title alone in the top margin, smaller subplot titles under it
    fig.update_annotations(font_size=12)
    fig.update_layout(title=dict(x=0.01, xanchor="left", font_size=15), margin=dict(t=110))
    fig.show()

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
show(fig)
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
                    subplot_titles=sum(([f"Gradient [kt per spread], {label}", "alpha0 share of slope² [%]"]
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
show(fig)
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
show(fig)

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
        fig.add_scatter(x=xs[::8], y=ys[::8], mode="lines", line=dict(color=colour, dash=dash), name=label, legendgroup=label, showlegend=r == 0, row=r + 1, col=1)
fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
fig.update_layout(height=860, legend=dict(orientation="h", y=-0.06), title="The sections at the end of the ascents, against MC2 and the two references")
show(fig)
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
                    subplot_titles=("Gain of each candidate: gradient vs chain [kt]", "Gain against alpha0 [kt, deg]"))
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
show(fig)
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
| Combo : gradients puis EGO | deux gradients depuis MC2 donnent la bande de $\alpha_0$ (sommet et courbure le long de $\alpha_0$, perte tolérée 0,05 kt), puis l'EGO à un niveau dans cette bande | ses sections **plus** les 45 des deux gradients |
| EGO à deux niveaux, relancé | l'algorithme de la nuit du 02/12 (`mfego` : la loi, puis la chaîne ; pas de bande), avec la même règle d'équilibre et le même budget que les autres | ses sections **plus** les 100 du nuage (ses données de départ et l'ajustement de sa loi) |
| EGO de la nuit (pour mémoire) | `mfego` à deux niveaux (la loi, puis la chaîne) | ses sections plus les 100 du nuage ; **autre règle d'équilibre** (un seul départ du VPP : gains plus hauts d'environ 0,005 kt) |

Une montée de gradient n'est pas un EGO : elle n'a ni modèle ni mesure d'incertitude, et ne voit que le voisinage
du point courant.
""")

code(r"""
# --- parameters ---
DAY = "2026-12-03"                                                 # every run folder of this day is read (multi-start)
CLOUD_COST = 100                                                   # random sections of the cloud that gave a start on the crest
THICK = 14.0                                                       # a best section thicker than this [%] is in the "thick" region
METHODS = {"gradient ascent": "crimson", "EGO in the alpha0 band": "seagreen", "short EGO around the end of an ascent": "darkorange",
           "combo: 2 gradients, then EGO in their band": "royalblue", "EGO with two levels (law, then chain), no band": "black"}

def duration(log_file):
    stamps = pd.to_datetime([line[:19] for line in open(log_file, encoding="utf-8") if line[:2] == "20"])
    return (stamps.max() - stamps.min()).total_seconds() / 60

def at_cost(cost, gain, budget):
    # best gain known once `budget` sections are computed
    known = np.asarray(gain)[np.asarray(cost) <= budget]
    return float(np.nanmax(known)) if len(known) and np.isfinite(known).any() else np.nan

curves, summary, ends = [], [], []                                 # ends: (method, run, Kulfan weights, gain) of the best section of each run
w_of_z = lambda z: data.weights[0] + (np.asarray(z, float) - data.scores[0]) @ data.B_z
for folder in sorted(st.OUT.glob(f"coupled_ascent_{DAY}*")):       # the gradient ascents: cost and gain after every iteration
    if not (folder / "history.csv").exists() or " end: " not in open(folder / "ascent.log", encoding="utf-8").read():
        continue
    history, tried = pd.read_csv(folder / "history.csv"), pd.read_csv(folder / "evaluations.csv")
    steps = history.dropna(subset=["slope"])
    sections = 2 * n * (~steps["id"].duplicated()).to_numpy() + steps["iteration"].map(tried.groupby("iteration").size()).fillna(0).to_numpy()
    from_mc2 = history["id"].iloc[0] == "mc2"
    offset = 0 if from_mc2 else CLOUD_COST
    cost = np.r_[offset + 1, offset + 1 + sections.cumsum()]
    gain = np.r_[history["gain"].iloc[0], history["gain"].shift(-1).iloc[:len(steps)].to_numpy()]
    last = history.iloc[-1]
    label = "from MC2" if from_mc2 else "from the cloud section " + folder.name.split("_")[-1]
    curves.append(("gradient ascent", label, cost, gain))
    ends.append(("gradient ascent", label, weights_of(last[[f"x{j}" for j in range(n)]].to_numpy(float)), last["gain"]))
    summary.append({"method": "gradient ascent", "run": label, "sections it computed": int(1 + sections.sum()), "sections counted": int(cost[-1]),
                    "minutes": duration(folder / "ascent.log"), "best gain [kt]": last["gain"], "alpha0 [deg]": last["alpha0"],
                    "thickness [%]": last["thickness"], "Ixx/v vs MC2": last["ixxv"]})
ascents_cost = {row["run"]: row["sections it computed"] for row in summary}
for kind, pattern in (("EGO in the alpha0 band", f"band_ego_{DAY}*"), ("short EGO around the end of an ascent", f"local_ego_{DAY}*")):
    for folder in sorted(st.OUT.glob(pattern)):                    # the EGOs: best admissible gain after every section computed
        method = kind                                              # the combo below renames its own run only
        if not (folder / "search.log").exists() or " end: " not in open(folder / "search.log", encoding="utf-8").read():
            continue
        e = pd.read_csv(folder / "evaluations.csv")
        e = e[e["ixxv"] >= 1 - 1e-6]                               # admissible sections only (the neighbours of an ascent's gradients may break Ixx / v)
        own, given = e[e["source"] != "ascent"].reset_index(drop=True), e[e["source"] == "ascent"]
        offset = ascents_cost.get("from MC2", 0) + ascents_cost.get("from the cloud section e00096", 0) if len(given) else 0   # the two ascents it reuses
        best = np.fmax(own["gain"].cummax().to_numpy(), given["gain"].max() if len(given) else -np.inf)
        label = folder.name.split("_")[-1] if "seed" in folder.name else "seed 0"
        if (folder / "combo.json").exists():                       # the band came from the first gradients of an ascent: they are paid too
            combo = read(folder / "combo.json")
            method, offset = "combo: 2 gradients, then EGO in their band", combo["gradient_sections"]
            label = f"band {combo['band'][0]:.2f} to {combo['band'][1]:.2f} deg"
        curves.append((method, label, offset + np.arange(1, len(own) + 1), best))
        top = e.loc[e["gain"].idxmax()]
        ends.append((method, label, w_of_z(top[st.SCORE_NAMES]), top["gain"]))
        summary.append({"method": method, "run": label, "sections it computed": len(own), "sections counted": offset + len(own),
                        "minutes": duration(folder / "search.log"), "best gain [kt]": top["gain"], "alpha0 [deg]": top["alpha0"],
                        "thickness [%]": top["thickness"], "Ixx/v vs MC2": top["ixxv"]})
for folder in sorted(st.OUT.glob(f"night_search_{DAY}*")):         # the two-level EGO of the night, run again with the same rule
    if not (folder / "search.log").exists() or " end: " not in open(folder / "search.log", encoding="utf-8").read():
        continue
    e = pd.read_csv(folder / "evaluations.csv")
    own = e[(e["source"] == "ego") & (e["level"] == 2) & e["high"].notna()].reset_index(drop=True)
    best = own["high"].where(own["admissible"] == True).cummax().to_numpy()
    w_top = data.weights[0] + (own.loc[own["high"].where(own["admissible"] == True).idxmax(), st.SCORE_NAMES].to_numpy(float) - data.scores[0]) @ data.B_z
    method = "EGO with two levels (law, then chain), no band"
    ends.append((method, "same rule", w_top, np.nanmax(best)))
    curves.append((method, "same rule", CLOUD_COST + np.arange(1, len(own) + 1), best))
    summary.append({"method": method, "run": "same rule", "sections it computed": len(own), "sections counted": CLOUD_COST + len(own),
                    "minutes": duration(folder / "search.log"), "best gain [kt]": np.nanmax(best), "alpha0 [deg]": st.alpha0_of(w_top)[0],
                    "thickness [%]": 100 * st.shape_of(w_top)[3].max(), "Ixx/v vs MC2": st.stiffness(w_top)[1][0] / st.stiffness(data.weights[0])[1][0]})
night_runs = pd.read_csv(st.OUT / NIGHT / "evaluations.csv")
night_ego = night_runs[(night_runs["level"] == 2) & night_runs["high"].notna() & (night_runs["source"] == "ego")].reset_index(drop=True)
night_best = night_ego["high"].where(night_ego["admissible"] == True).cummax().to_numpy()

fig = go.Figure()
shown = set()
for method, label, cost, gain in curves:
    fig.add_scatter(x=cost, y=gain, mode="lines", name=method, legendgroup=method, showlegend=method not in shown, text=[label] * len(cost),
                    line=dict(color=METHODS[method], shape="hv", width=1.8))
    shown.add(method)
fig.add_scatter(x=CLOUD_COST + np.arange(1, len(night_ego) + 1), y=night_best, mode="lines", line=dict(color="grey", dash="dot", shape="hv"),
                name="night EGO, two levels (other equilibrium rule)")
fig.update_layout(height=580, title="Best gain found against the number of sections computed by the chain (one line per run)",
                  xaxis=dict(title="sections computed by the chain (cost)", type="log", range=[np.log10(15), np.log10(4500)]),
                  yaxis=dict(title="best mean gain over MC2 on the profile [kt]", range=[0.2, 0.37]), legend=dict(orientation="h", y=-0.2))
show(fig)
summary = pd.DataFrame(summary)
summary["region"] = np.where(summary["thickness [%]"] > THICK, "thick", "thin")
display(summary.set_index(["method", "run"]).round({"minutes": 0, "best gain [kt]": 4, "alpha0 [deg]": 2, "thickness [%]": 1, "Ixx/v vs MC2": 3}))
stats = []
for method in METHODS:
    mine = [(cost, gain) for m, _, cost, gain in curves if m == method]
    rows = summary[summary["method"] == method]
    if len(rows):
        stats.append({"method": method, "runs": len(rows), "best gain: mean [kt]": rows["best gain [kt]"].mean(), "min": rows["best gain [kt]"].min(),
                      "max": rows["best gain [kt]"].max(), "spread (std)": rows["best gain [kt]"].std(),
                      "mean gain after 120 sections": np.nanmean([at_cost(c, g, 120) for c, g in mine]),
                      "mean gain after 220 sections": np.nanmean([at_cost(c, g, 220) for c, g in mine]),
                      "runs ending thick / thin": f"{int((rows['region'] == 'thick').sum())} / {int((rows['region'] == 'thin').sum())}",
                      "alpha0 of the ends [deg]": f"{rows['alpha0 [deg]'].min():.2f} to {rows['alpha0 [deg]'].max():.2f}"})
print("the methods over their runs (cost counted as in the table above):")
display(pd.DataFrame(stats).set_index("method").round(4))
print("night EGO (one VPP start per node): best gain after 100 / 200 / 4 107 sections of its search: "
      + " / ".join(f"{night_best[k - 1]:+.3f}" for k in (100, 200, len(night_ego))))
""")

md(r"""
**Comment lire.** En abscisse le coût (échelle logarithmique), en ordonnée le meilleur gain connu à ce coût. Une
courbe plus haute et plus à gauche est une méthode plus efficace. Le tableau donne l'arrivée de chaque méthode.

**Regard critique.**

- Les montées et les deux EGO de ce notebook utilisent la même règle d'équilibre et la même chaîne : ils sont
  comparables entre eux. L'EGO de la nuit ne l'est qu'à environ 0,005 kt près.
- Le nombre d'essais par méthode est écrit dans le dernier tableau (`runs`). Avec un seul essai, un écart de quelques
  millièmes de nœud entre deux méthodes n'est pas une preuve ; avec plusieurs, on compare l'écart entre les moyennes à
  la dispersion (`spread`). Le bruit des changements d'équilibre est de l'ordre de 0,002 kt.
- Le coût ne compte que la chaîne. L'ajustement du modèle d'un EGO (quelques secondes par itération ici) n'y est pas.

## 6. Toutes les sections trouvées, côte à côte

La meilleure section admissible de chaque run, classée par gain. Rouge : région épaisse (épaisseur max > 14 %) ;
bleu : région fine. MC2 en tirets gris derrière chaque vignette.
""")

code(r"""
SHORT = {"gradient ascent": "ascent", "EGO in the alpha0 band": "band EGO", "short EGO around the end of an ascent": "short EGO",
         "combo: 2 gradients, then EGO in their band": "combo", "EGO with two levels (law, then chain), no band": "2-level EGO"}
REGION_COLOUR = {"thick": "crimson", "thin": "royalblue"}
COLS = 3                                                           # vignettes per row

ends = sorted(ends, key=lambda end: -end[3])
region_of = lambda w: "thick" if 100 * st.shape_of(w)[3].max() > THICK else "thin"
P = slice(None, None, 8)                                           # one chord point in 8 is drawn (2001 points: a heavy notebook)
contour = lambda w: (np.r_[st.X[P], st.X[P][::-1]], np.r_[st.shape_of(w)[0][0][P], st.shape_of(w)[1][0][P][::-1]])
rows = -(-len(ends) // COLS)
fig = make_subplots(rows=rows, cols=COLS, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.03, vertical_spacing=0.25 / rows,
                    subplot_titles=[f"{SHORT[m]}, {run}: {g:+.4f} kt" for m, run, _, g in ends])
shown = set()
for k, (m, run, w, g) in enumerate(ends):
    r, c, region = k // COLS + 1, k % COLS + 1, region_of(w)
    fig.add_scatter(x=contour(data.weights[0])[0], y=contour(data.weights[0])[1], mode="lines", line=dict(color="grey", dash="dash", width=1),
                    name="MC2", legendgroup="MC2", showlegend=k == 0, row=r, col=c)
    fig.add_scatter(x=contour(w)[0], y=contour(w)[1], mode="lines", line=dict(color=REGION_COLOUR[region], width=2), name=f"{region} region",
                    legendgroup=region, showlegend=region not in shown, row=r, col=c)
    shown.add(region)
fig.update_layout(height=150 * rows + 160, legend=dict(orientation="h", y=-0.04),
                  title="Best section of every run, best gain first (vertical scale exaggerated, the same in every vignette)")
show(fig)

fig = go.Figure()                                                  # every section on top of the others, true proportions
for label, w, colour, dash, width in ([("MC2", data.weights[0], "black", "dash", 2.5), ("best COSA section", np.array(cosa["kulfan_upper"] + cosa["kulfan_lower"]), "darkorange", "dot", 2.5)]
                                       + [(f"{SHORT[m]}, {run}: {g:+.4f} kt", w, REGION_COLOUR[region_of(w)], None, 1.2) for m, run, w, g in ends]):
    fig.add_scatter(x=contour(w)[0], y=contour(w)[1], mode="lines", line=dict(color=colour, dash=dash, width=width), name=label)
fig.update_yaxes(scaleanchor="x", scaleratio=1, title_text="y / c")
fig.update_xaxes(title_text="x / c")
fig.update_layout(height=520, legend=dict(orientation="h", y=-0.35),
                  title="Every best section on top of the others, true proportions (red: thick region, blue: thin; zoom with the mouse)")
show(fig)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Camber line y_c / c", "Thickness t / c"))
for label, w, colour, dash, width in ([("MC2", data.weights[0], "black", "dash", 2.5), ("best COSA section", np.array(cosa["kulfan_upper"] + cosa["kulfan_lower"]), "darkorange", "dot", 2.5)]
                                       + [(f"{SHORT[m]}, {run}", w, REGION_COLOUR[region_of(w)], None, 1.2) for m, run, w, _ in ends]):
    _, _, cam, th = (v[0] for v in st.shape_of(w))
    for r, ys in enumerate((cam, th)):
        fig.add_scatter(x=st.X[P], y=ys[P], mode="lines", line=dict(color=colour, dash=dash, width=width), name=label, legendgroup=label, showlegend=r == 0, row=r + 1, col=1)
fig.update_xaxes(title_text="x / c", row=2, col=1)
fig.update_layout(height=760, title="Camber and thickness of every best section (red: thick region, blue: thin)")
show(fig)

best_x = x_of(ends[0][2])
table = pd.DataFrame([{"section": f"{SHORT[m]}, {run}" if m else run, "gain [kt]": g, "alpha0 [deg]": st.alpha0_of(w)[0],
                       "thickness [%]": 100 * st.shape_of(w)[3].max(), "x/c of max thickness": st.X[st.shape_of(w)[3][0].argmax()],
                       "max camber [%]": 100 * np.abs(st.shape_of(w)[2]).max(), "x/c of max camber": st.X[np.abs(st.shape_of(w)[2][0]).argmax()],
                       "Ixx/v vs MC2": st.stiffness(w)[1][0] / st.stiffness(data.weights[0])[1][0],
                       "distance to the best [spreads]": np.linalg.norm(x_of(w) - best_x)}
                      for m, run, w, g in ends + [(None, "MC2", data.weights[0], 0.0),
                                                  (None, "best COSA section", np.array(cosa["kulfan_upper"] + cosa["kulfan_lower"]), np.nan)]])
display(table.set_index("section").round({"gain [kt]": 4, "alpha0 [deg]": 2, "thickness [%]": 1, "x/c of max thickness": 2, "max camber [%]": 2,
                                          "x/c of max camber": 2, "Ixx/v vs MC2": 3, "distance to the best [spreads]": 2}))
""")

md(r"""
**Comment lire.** Les vignettes montrent la forme ; la seconde figure sépare la cambrure de l'épaisseur ; le tableau
donne où se placent l'épaisseur et la cambrure maximales, et la distance de chaque section à la meilleure, en
écarts-types des caractéristiques. Rappel : la région épaisse est probablement favorisée par NeuralFoil (traînée
5 à 6 points plus basse que XFOIL sur ces sections) ; le classement entre les deux régions n'est pas établi.
""")

nb = nbformat.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"display_name": ".venv-mds (3.10.14)", "language": "python", "name": "python3"},
                                                     "language_info": {"name": "python"}})
nbformat.validate(nb)
assert not TARGET.exists() or "--overwrite" in sys.argv, "the notebook exists: pass --overwrite"
nbformat.write(nb, TARGET)
print("written", TARGET, len(CELLS), "cells")
