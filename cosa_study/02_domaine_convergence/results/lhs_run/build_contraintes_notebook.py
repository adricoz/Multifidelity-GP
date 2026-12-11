"""Builds contraintes_et_recherche.ipynb (constraints, number of useful parameters, paths at kept stiffness, cavitation
by XFOIL; then the COSA profile and the search). Usage: python results/lhs_run/build_contraintes_notebook.py [--overwrite]"""
import sys
from pathlib import Path

import nbformat

TARGET = Path(__file__).resolve().parents[2] / "contraintes_et_recherche.ipynb"
CELLS = []


def md(text):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# Chercher l'optimum intelligemment : paramètres utiles, contraintes, profil de vent

**Les questions.**

1. Combien de paramètres de forme comptent vraiment pour la vitesse ? Peut-on en enlever ?
2. Que reste-t-il de la direction de l'optimum quand on impose la rigidité ? Cette direction reste-t-elle continue ?
3. Que fait la pression minimale (cavitation) le long de ces directions ?
4. (suite du notebook) Comment relier les conditions de vent comme le fait COSA, et chercher l'optimum du profil.

**D'où on part** (`caracteristiques_et_polaire.ipynb`) : la vitesse du bateau est presque une fonction de deux
nombres de la polaire de la section, $s \approx F(\alpha_0, C_D)$ : l'angle de portance nulle et la traînée à la
portance de travail.

**Les données.** Les 996 sections de l'hypercube et MC2 (TWA 45), leurs polaires NeuralFoil. Les fonctions communes
sont dans `outils_sections.py` (même dossier) pour garder ce notebook court. Les calculs VPP et XFOIL nouveaux sont
gardés dans `results/`.

## 1. Les données et le modèle à deux nombres
""")

code(r"""
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

import outils_sections as st

warnings.filterwarnings("ignore")
pio.renderers.default = "plotly_mimetype"

# --- parameters ---
TWA, TWS = 45.0, 14.0                             # the wind condition of parts 2 to 5 [deg, kt]
LIFTS = np.round(np.arange(0.1, 0.91, 0.05), 2)   # lift coefficients where the drag is read

data = st.load(TWA)                               # hypercube + MC2: scores, weights, alpha0, equilibria
polars = st.cached_polars(data)                   # NeuralFoil polars of every section
drag = st.drag_table(polars, LIFTS)
drag = drag - drag[0]                             # CD - CD of MC2, at every lift of LIFTS
k, y, at = st.speeds_at(data, TWS)                # sections with an equilibrium at TWS, and their speed vs MC2 [kt]
zeros = np.zeros(10)

speed_law = st.fit(data.dz[k], y)                 # the reference: degree-2 law in the 10 scores (66 coefficients)
model = st.two_number_model(data.alpha0[k] - data.alpha0[0], drag[k], LIFTS, y)   # speed = F(alpha0, CD at the working lift)
drag_law = st.fit(data.dz, drag[:, model["i"]])   # CD at the working lift as a degree-2 law of the scores
model_slope = lambda shift: st.model_gradient(model, data.c, drag_law, shift)    # slope of the model w.r.t. the 10 scores
ixx_mc2, ixxv_mc2 = (v[0] for v in st.stiffness(data.weights[0]))
stiff = lambda shift: st.stiffness(data.weights[0] + shift @ data.B_z)[1][0] / ixxv_mc2     # Ixx / v over MC2's
inertia = lambda shift: st.stiffness(data.weights[0] + shift @ data.B_z)[0][0] / ixx_mc2    # Ixx over MC2's
print(f"TWA {TWA:.0f} / TWS {TWS:g}: {len(y)} sections; working lift CL = {model['lift']:g}; share of the spread of the speed explained: "
      f"two-number model {model['r2']:.3f}, degree-2 law in the 10 scores {st.explained(data.dz[k], y):.3f}")
""")

md(r"""
## 2. Combien de paramètres comptent ? (sous-espace actif)

**L'idée.** En chaque section, la pente de la vitesse $\nabla s$ (10 nombres) dit dans quelle direction de l'espace
des formes la vitesse change. Si ces pentes pointent presque toujours dans les mêmes 2 ou 3 directions, la vitesse ne
dépend en pratique que de 2 ou 3 combinaisons de scores : les autres sont des paramètres qu'on peut enlever.

**La mesure (méthode du « sous-espace actif »).** On forme la matrice moyenne $C = \frac{1}{N}\sum_i \nabla s_i\,
\nabla s_i^\top$ sur toutes les sections et on la diagonalise : $C = \sum_j \mu_j\, a_j a_j^\top$. La valeur propre
$\mu_j$ est le carré moyen de la pente le long de la direction $a_j$. Si on ne garde que les $m$ premières
directions, l'erreur quadratique moyenne commise sur la vitesse est bornée par une constante fois
$\mu_{m+1} + \dots + \mu_{10}$ : **la somme des valeurs propres qu'on laisse**.

**Ce que la cellule montre**, pour la loi de référence (66 coefficients) :

- la part de $\sum \mu_j$ portée par chaque direction ;
- la **vérification** : la part des écarts de vitesse expliquée (sur des sections non vues) par une loi de degré 2
  qui n'utilise que les $m$ premières directions actives, pour $m = 1, 2, \dots, 10$ ;
- ce que sont les deux premières directions, comparées à la direction de $\alpha_0$ et à la descente de traînée.
""")

code(r"""
slopes = np.array([st.law_gradient(speed_law, shift) for shift in data.dz[k]])       # slope of the speed at every section
mu, active = np.linalg.eigh(slopes.T @ slopes / len(slopes))
mu, active = mu[::-1], active[:, ::-1]                                               # from the most active direction
kept_share = [st.explained(data.dz[k] @ active[:, :m], y) for m in range(1, 11)]
table = pd.DataFrame({"share of the slope (mu_j / sum)": mu / mu.sum(), "cumulated": np.cumsum(mu) / mu.sum(),
                      "speed explained with the first m directions (R2)": kept_share}, index=pd.RangeIndex(1, 11, name="m"))
display(table.round(4))
fig = px.line(table.reset_index().melt(id_vars="m", value_vars=["cumulated", "speed explained with the first m directions (R2)"]),
              x="m", y="value", color="variable", markers=True,
              title=f"How many combinations of scores matter for the speed (TWA {TWA:.0f} / TWS {TWS:g})")
fig.update_layout(height=420, yaxis_range=[0, 1.02], xaxis_title="number m of active directions kept", legend=dict(orientation="h", y=-0.25))
fig.show()
drag_descent = -st.remove(st.law_gradient(drag_law, zeros), data.c)
print(f"direction 1 vs the direction of alpha0: {min(st.angle(active[:, 0], data.c), st.angle(-active[:, 0], data.c)):.0f} deg | "
      f"direction 2 vs the descent of the drag at alpha0 kept: {min(st.angle(active[:, 1], drag_descent), st.angle(-active[:, 1], drag_descent)):.0f} deg")
print(f"the plane of directions 1 and 2 contains {1 - np.linalg.norm(st.remove(st.unit(data.c), active[:, 0], active[:, 1])) ** 2:.2f} of the alpha0 "
      f"direction and {1 - np.linalg.norm(st.remove(st.unit(drag_descent), active[:, 0], active[:, 1])) ** 2:.2f} of the drag descent")
""")

md(r"""
**Comment lire.** Si la courbe « speed explained » atteint presque son plafond avec 2 ou 3 directions, la recherche
d'optimum peut se faire dans ces 2 ou 3 dimensions. Les dernières lignes disent si ces directions sont bien les deux
leviers déjà trouvés ($\alpha_0$ et la traînée).

**Attention.** « Enlever » une direction veut dire que la **vitesse** n'en dépend presque pas. Les contraintes
(rigidité, cavitation), elles, en dépendent : ces directions restent utiles pour **satisfaire les contraintes sans
perdre de vitesse**. On ne les supprime pas, on change leur rôle.

## 3. Le problème avec contraintes, et ce qu'elles laissent de la pente

**Le problème.** Pour une condition de vent :

$$\max_z\; s(z) \qquad \text{avec} \qquad \frac{I_{xx}}{v}(z) \ge \frac{I_{xx}}{v}(\text{MC2}) \quad
\text{(rigidité)}, \qquad \sigma + C_{p,min}(z) \ge 0 \quad \text{(cavitation)} .$$

Ici $v$ est la **demi-épaisseur maximale** (définition du domaine de sections ; choix à confirmer : avec la distance à
la fibre la plus éloignée, les valeurs changeraient).

**Projeter la pente.** Sans contrainte, on monte le long de $\nabla s$. Si une contrainte $h(z) = $ constante doit
être gardée, on ne peut se déplacer que dans les directions où $h$ ne change pas, c'est-à-dire perpendiculaires à
$\nabla h$. La meilleure direction permise est la pente **projetée** :

$$d = \nabla s - \frac{\nabla s \cdot \nabla h}{\nabla h \cdot \nabla h}\, \nabla h .$$

Sa longueur, comparée à celle de $\nabla s$, dit ce que la contrainte laisse du gain possible.

**Le tableau.** À MC2, pour plusieurs choix de ce qu'on garde fixe : la part de la pente de vitesse qui reste, et ce
qui change par unité de déplacement le long de la direction permise.
""")

code(r"""
slope_of = lambda h, shift=zeros: np.array([(h(shift + e) - h(shift - e)) / 2e-4 for e in 1e-4 * np.eye(10)])   # finite differences
thickness_1 = lambda shift: 100 * 2 / np.pi * st.trapezoid(                      # thickness mode 1 (overall thickness) [% chord]
    (st.shape_of(data.weights[0] + shift @ data.B_z)[3][0] - st.TE_THICKNESS * st.X) * np.sin(st.THETA), st.THETA)
free = model_slope(zeros)
normals = {"Ixx/v": slope_of(stiff), "Ixx": slope_of(inertia), "thickness mode 1": slope_of(thickness_1), "alpha0": data.c}
rows = []
for label, held in (("nothing (free)", ()), ("Ixx/v", ("Ixx/v",)), ("Ixx/v and Ixx", ("Ixx/v", "Ixx")),
                    ("thickness mode 1", ("thickness mode 1",)), ("alpha0 and thickness mode 1", ("alpha0", "thickness mode 1")),
                    ("alpha0 and Ixx/v", ("alpha0", "Ixx/v"))):
    d = st.remove(free, *[normals[h] for h in held]) if held else free
    u = st.unit(d)
    rows.append({"kept fixed": label, "share of the speed slope left": np.linalg.norm(d) / np.linalg.norm(free),
                 "speed [kt per unit]": free @ u, "Ixx/v [% per unit]": 100 * normals["Ixx/v"] @ u, "Ixx [% per unit]": 100 * normals["Ixx"] @ u,
                 "alpha0 [deg per unit]": data.c @ u, "thickness mode 1 [% chord per unit]": normals["thickness mode 1"] @ u})
print(f"at MC2, TWA {TWA:.0f} / TWS {TWS:g}; angle between the free climb and the direction that lowers Ixx/v: {st.angle(free, -normals['Ixx/v']):.0f} deg")
display(pd.DataFrame(rows).set_index("kept fixed").round(3))
""")

md(r"""
**Comment lire.** La ligne « Ixx/v » dit ce qu'il reste de la pente quand la rigidité est gardée : s'il reste une
part nette, il existe une direction qui fait gagner **sans** toucher à la rigidité. Les lignes « thickness mode 1 »
montrent que figer l'épaisseur d'ensemble ne protège pas la rigidité (la colonne Ixx/v n'est pas nulle).

## 4. Le chemin à rigidité gardée : continuité, forme, cavitation, preuve

**Les chemins.** Depuis MC2, on suit la plus forte pente du modèle à deux nombres, sur `LENGTH` unités de score :

- **libre** : sans contrainte ;
- **Ixx/v gardé** : pente projetée, puis petit retour sur la surface $I_{xx}/v = $ constante à chaque pas ;
- **Ixx/v et Ixx gardés** ;
- **épaisseur d'ensemble gardée** (le mode 1 : « enlever les deux premières dimensions » ne fige pas la rigidité).

**La continuité.** Pour chaque chemin, l'angle dont la direction tourne par unité de distance : une valeur finie et
régulière = direction continue ; un pic = un coude.

**La cavitation (XFOIL).** La pression minimale $C_{p,min}$ en quelques points des chemins, à trois portances : la
portance de travail, une plus faible et une plus forte.

**La preuve (VPP).** Des points du chemin « Ixx/v gardé », et des directions témoins tirées au hasard **sur la même
surface** $I_{xx}/v$ = constante, sont écrits dans `REQUEST_FILE` ; commande :

`python results/lhs_run/verify_sections.py results/contraintes_requests_twa45_tws14_nf_llt.csv`
""")

code(r"""
# --- parameters ---
LENGTH, STEP = 2.0, 0.1           # length of the paths and distance between two positions [units of score]
CHECK = [0.5, 1.0, 1.5, 2.0]      # positions computed with the VPP on the path at kept Ixx/v
N_RANDOM = 6                      # random directions on the surface Ixx/v = constant, computed with the VPP at LENGTH
XFOIL_AT = [0.0, 1.0, 2.0]        # positions where XFOIL gives the minimum pressure
XFOIL_LIFTS = [0.2, model["lift"], 0.8]
REQUEST_FILE = st.OUT / f"contraintes_requests_twa{TWA:.0f}_tws{TWS:g}_{st.CODE}.csv"

paths = {"free": st.walk(model_slope, LENGTH, STEP),
         "Ixx/v kept": st.walk(model_slope, LENGTH, STEP, kept=(stiff,)),
         "Ixx/v and Ixx kept": st.walk(model_slope, LENGTH, STEP, kept=(stiff, inertia)),
         "thickness mode 1 kept": st.walk(model_slope, LENGTH, STEP, kept=(thickness_1,))}
distance = STEP * np.arange(int(round(LENGTH / STEP)) + 1)
index = lambda s: int(round(s / STEP))


def describe(path):
    '''Along a path: weights, gain predicted by the model (with NeuralFoil itself for the drag), stiffness, thickness, domain, turning.'''
    w = data.weights[0] + path @ data.B_z
    cd = np.array([st.at_lift(st.ALPHAS, p["CL"], p["CD"], model["lift"]) for p in map(st.neuralfoil_polar, w)])
    steps = np.diff(path, axis=0)
    turning = np.r_[np.nan, [st.angle(a, b) / STEP for a, b in zip(steps[:-1], steps[1:])], np.nan]
    return dict(weights=w, gain=st.law(model["F"], np.column_stack([path @ data.c, 1e4 * (cd - cd[0])])) - model["F"][0],
                alpha0=data.alpha0[0] + path @ data.c, stiffness=np.array([stiff(p) for p in path]), inertia=np.array([inertia(p) for p in path]),
                thickness=100 * st.shape_of(w)[3].max(axis=1), inside=data.family.contains(w), turning=turning)


info = {name: describe(path) for name, path in paths.items()}
summary = pd.concat([pd.DataFrame({"path": name, "distance": distance, "predicted speed vs MC2 [kt]": v["gain"], "Ixx/v vs MC2": v["stiffness"],
                                   "thickness [% chord]": v["thickness"], "turning of the direction [deg per unit]": v["turning"]})
                     for name, v in info.items()])
fig = px.line(summary.melt(id_vars=["path", "distance"], var_name="quantity"), x="distance", y="value", color="path", facet_col="quantity",
              facet_col_wrap=2, title=f"The four paths from MC2 (TWA {TWA:.0f} / TWS {TWS:g}): two-number model, no VPP")
fig.update_yaxes(matches=None, showticklabels=True, title=None)
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
fig.update_layout(height=650, legend=dict(orientation="h", y=-0.12))
fig.show()
display(pd.DataFrame({name: {"predicted speed vs MC2 [kt]": v["gain"][-1], "Ixx/v vs MC2": v["stiffness"][-1], "Ixx vs MC2": v["inertia"][-1],
                             "alpha0 [deg]": v["alpha0"][-1], "thickness [% chord]": v["thickness"][-1],
                             "largest turning [deg per unit]": np.nanmax(v["turning"]), "inside the domain": bool(v["inside"][-1])}
                      for name, v in info.items()}).T)

# --- the sections to compute with the VPP, and those already computed ---
rng = np.random.default_rng(0)
random_paths = [st.walk(lambda shift, g=g: g, LENGTH, STEP, kept=(stiff,)) for g in rng.standard_normal((N_RANDOM, 10))]
asked = [{"id": f"kept_{s:g}", "path": "Ixx/v kept", "distance": s, **dict(zip(st.SCORE_NAMES, data.scores[0] + paths["Ixx/v kept"][index(s)]))} for s in CHECK]
asked += [{"id": f"both_{s:g}", "path": "Ixx/v and Ixx kept", "distance": s,
           **dict(zip(st.SCORE_NAMES, data.scores[0] + paths["Ixx/v and Ixx kept"][index(s)]))} for s in CHECK[1::2]]
asked += [{"id": f"random_{j}", "path": "random, Ixx/v kept", "distance": LENGTH, **dict(zip(st.SCORE_NAMES, data.scores[0] + p[-1]))}
          for j, p in enumerate(random_paths)]
asked = pd.DataFrame(asked)
asked.to_csv(REQUEST_FILE, index=False)
real = asked.iloc[:0].assign(gain=[], cant=[], rake=[], yaw=[], alpha0=[])
done_file = REQUEST_FILE.with_name(REQUEST_FILE.name.replace("requests", "verify"))
if done_file.exists():
    v = pd.read_csv(done_file).astype({"tws": float})
    v = v[(v["tws"] == TWS) & (v["converged"] == True)].merge(asked, on="id", suffixes=("_done", ""))
    same = np.all(np.isclose(v[[f"{s}_done" for s in st.SCORE_NAMES]].to_numpy(float), v[st.SCORE_NAMES].to_numpy(float), atol=1e-9), axis=1)
    real = v[same].assign(gain=lambda t: t["speed"] - data.mc2_runs.loc[TWS, "speed"],
                          alpha0=lambda t: data.alpha0[0] + (t[st.SCORE_NAMES].to_numpy(float) - data.scores[0]) @ data.c)
print(f"{len(real)} of {len(asked)} sections are computed with the VPP"
      + ("" if len(real) == len(asked) else f"; to compute them: python results/lhs_run/verify_sections.py results/{REQUEST_FILE.name}"))

# --- the path at kept Ixx/v, with a slider ---
main = info["Ixx/v kept"]
attitude = st.law(st.fit(data.dz[k], at[st.ANGLES].to_numpy()), paths["Ixx/v kept"])
titles = [f"Path at kept Ixx/v, TWA {TWA:.0f} / TWS {TWS:g} | distance {s:.1f}: predicted {g:+.3f} kt vs MC2 | alpha0 {a:.2f} deg, "
          f"thickness {t:.1f} %, Ixx/v {r:.3f} x MC2 | {'inside the domain' if ok else 'OUTSIDE the domain'}"
          for s, g, a, t, r, ok in zip(distance, main["gain"], main["alpha0"], main["thickness"], main["stiffness"], main["inside"])]
cloud = at.assign(alpha0=data.alpha0[k], gain=y)
st.path_figure(cloud, data.mc2_runs.loc[TWS], dict(distance=distance, weights=main["weights"], attitude=attitude, alpha0=main["alpha0"],
                                                   gain=main["gain"], titles=titles), real[real["path"] == "Ixx/v kept"]).show()

# --- the proof: gain against distance, model (curves) and VPP (symbols) ---
fig = go.Figure()
for name, colour in (("free", "grey"), ("Ixx/v kept", "crimson"), ("Ixx/v and Ixx kept", "royalblue")):
    fig.add_scatter(x=distance, y=info[name]["gain"], mode="lines", line=dict(color=colour, width=3), name=f"{name}: model")
for name, colour, symbol in (("Ixx/v kept", "crimson", "diamond"), ("Ixx/v and Ixx kept", "royalblue", "square"), ("random, Ixx/v kept", "black", "x")):
    r = real[real["path"] == name]
    fig.add_scatter(x=r["distance"], y=r["gain"], mode="markers", marker=dict(size=11, color=colour, symbol=symbol), name=f"{name}: VPP")
fig.add_hline(y=0, line_color="black", line_width=1)
fig.update_layout(height=520, xaxis_title="distance from MC2 [units of score]", yaxis_title="boat speed vs MC2 [kt]",
                  title=f"Gain of speed along the paths, TWA {TWA:.0f} / TWS {TWS:g} (curves: two-number model; symbols: VPP)",
                  legend=dict(orientation="h", y=-0.2))
fig.show()

# --- the minimum pressure along the free path and the path at kept Ixx/v (XFOIL) ---
jobs = [(name, s, info[name]["weights"][index(s)]) for name in ("free", "Ixx/v kept") for s in XFOIL_AT]
with ThreadPoolExecutor(6) as pool:
    found = list(pool.map(lambda job: st.xfoil_polar(job[2]), jobs))
rows = []
for (name, s, w), polar in zip(jobs, found):
    row = {"path": name, "distance": s, "thickness [% chord]": 100 * st.shape_of(w)[3].max()}
    if polar is not None:
        a, cl = polar["alpha"].to_numpy(), polar["cl"].to_numpy()
        row.update({f"Cpmin at CL {v:g}": st.at_lift(a, cl, polar["cpmin"].to_numpy(), v) for v in XFOIL_LIFTS})
        row["CL max"] = cl.max()
    rows.append(row)
print("XFOIL (flow of the chain): minimum pressure coefficient along the two paths; closer to 0 = further from cavitation")
display(pd.DataFrame(rows).set_index(["path", "distance"]).round(3))
""")

md(r"""
**Comment lire.**

- **Les quatre chemins** : le chemin libre gagne le plus mais sa rigidité s'effondre ; le chemin « Ixx/v gardé » garde
  sa rigidité (courbe plate à 1) et gagne moins. Le chemin « épaisseur d'ensemble gardée » perd de la rigidité : ce
  n'est pas la bonne contrainte.
- **La rotation de la direction** : régulière = la direction de recherche est continue le long du chemin.
- **La preuve** : les symboles rouges sur la courbe rouge = le VPP confirme le gain à rigidité gardée ; les croix
  noires = des directions quelconques sur la même surface.
- **La pression minimale** : si elle se rapproche de 0 le long du chemin, la marge de cavitation s'améliore ; si elle
  s'en éloigne, la cavitation deviendra la contrainte suivante.

**Regard critique.** Un seul point de départ (MC2) et une seule condition ; foil rigide ; XFOIL seul pour la pression
minimale (pas de correction CFD) et à trois portances seulement ; $v$ = demi-épaisseur maximale.
""")

md(r"""
## 5. Relier les conditions de vent comme COSA

**L'objectif de COSA.** COSA ne maximise pas la vitesse à une condition, mais la **vitesse moyenne sur un profil de
navigation** : des nœuds (TWA, TWS) avec un poids $w_c$ chacun (fichier `cosa/profiles/<profil>.json`), regroupés en
modes (près, portant, queue du portant, points posés à la main) :

$$S(z) = \sum_c w_c\, V_c(z), \qquad \sum_c w_c = 1 .$$

On reprend **exactement** cet objectif : mêmes nœuds, mêmes poids, lus dans le même fichier. On l'écrit en gain sur
MC2, $\sum_c w_c\,(V_c(z) - V_c(\text{MC2}))$ : c'est le même optimum, puisque le terme de MC2 est une constante.

**La justification, en deux contrôles.**

1. On recalcule la vitesse moyenne que COSA a enregistrée pour sa meilleure section du run « près », à partir de ses
   vitesses par condition et des poids du profil : on doit retrouver le même nombre.
2. On vérifie que 100 sections par nœud suffisent pour la loi à deux nombres : la loi ajustée au nœud le plus proche
   de TWA 45 / TWS 14 doit prédire les 996 sections de l'hypercube à cette condition.

**Une loi par nœud.** Les équilibres de 100 sections aux 49 nœuds du profil sont dans
`results/profile_<profil>_nf_llt.csv` (script `results/lhs_run/sweep_profile.py`, VPP par continuation depuis
l'équilibre de MC2). À chaque nœud $c$ : $V_c(z) - V_c(\text{MC2}) \approx F_c(\alpha_0, C_D \text{ à la portance } C_L^c)$.

**Ce que la cellule montre.**

- Le tableau des nœuds : portance de travail, qualité de la loi, et l'$\alpha_0$ qui serait le meilleur **à ce nœud
  seul** (le sommet de la parabole de $F_c$ en $\alpha_0$, à traînée égale).
- La carte des nœuds dans le plan (TWA, TWS), colorée par cet $\alpha_0$, la taille donnant le poids.
- **La moyenne des optimums.** Si chaque $F_c$ est une parabole en $\alpha_0$ de courbure $\kappa_c$ et de sommet
  $\alpha_{0,c}^*$, le maximum de $\sum w_c F_c$ est en
  $\bar\alpha_0 = \sum_c w_c \kappa_c\, \alpha_{0,c}^* \,/\, \sum_c w_c \kappa_c$ : une moyenne des optimums pondérée
  par le poids **et la courbure** (une condition où la vitesse est très sensible à $\alpha_0$ compte plus). On la
  compare à l'$\alpha_0$ de MC2 et des meilleures sections de COSA.
- Le nuage des attitudes d'équilibre à quelques nœuds : il change d'allure d'une condition à l'autre.
""")

code(r"""
import json

# --- parameters ---
PROFILE = "profile_v2"            # the COSA operating profile (cosa/profiles/<name>.json)
CLOUD_NODES = 4                   # nodes whose cloud of equilibrium attitudes is drawn (the heaviest of each mode)
COSA_RUNS = {"COSA upwind (26/11)": ("2026-11-26_1349_free_upwind_bdfoilfsi", "profile_v2_upwind"),
             "COSA downwind (26/11)": ("2026-11-26_2036_free_downwind_bdfoilfsi", "profile_v2_downwind")}

read = lambda path: json.loads(path.read_text(encoding="utf-8"))
# --- control 1: the weighted mean of COSA, recomputed from its own speeds ---
for label, (run, profile_name) in COSA_RUNS.items():
    best = read(st.ROOT / "cosa" / "runs" / run / "results" / "best_section.json")
    w = pd.DataFrame(read(st.ROOT / "cosa" / "profiles" / f"{profile_name}.json")["nodes"])["weight"].to_numpy()
    v = np.array(list(best["speeds_by_condition"].values()))
    print(f"{label}: sum of w_c V_c over its {len(v)} nodes = {(w * v).sum() / w.sum():.6f} kt; mean speed recorded by COSA = {best['mean_speed']:.6f} kt")

# --- one two-number model per node of the profile ---
profile = pd.read_csv(st.OUT / f"profile_{PROFILE}_{st.CODE}.csv")
profile = profile[profile["converged"] == True]
mc2_nodes = profile[profile["section_file"] == data.names[0]].set_index("node")
table = []
for node, d in profile[profile["section_file"] != data.names[0]].groupby("node"):
    if node not in mc2_nodes.index:
        continue                                   # MC2 has no equilibrium at this node: it is left out of the objective
    rows = d["section_file"].map(data.row_of).to_numpy()
    m = st.two_number_model(data.alpha0[rows] - data.alpha0[0], drag[rows], LIFTS, d["speed"].to_numpy() - mc2_nodes.loc[node, "speed"])
    F = m["F"]                                     # F = F0 + F1 a + F2 d + F3 a^2 + F4 a d + F5 d^2  (a: alpha0, d: drag)
    table.append({"node": node, "TWA": mc2_nodes.loc[node, "twa"], "TWS": mc2_nodes.loc[node, "tws"], "mode": mc2_nodes.loc[node, "mode"],
                  "weight": mc2_nodes.loc[node, "weight"], "sections": len(d), "speed of MC2 [kt]": mc2_nodes.loc[node, "speed"],
                  "working lift": m["lift"], "R2": m["r2"], "curvature in alpha0 [kt / deg^2]": -2 * F[3],
                  "best alpha0 at this node [deg]": data.alpha0[0] - F[1] / (2 * F[3]) if F[3] < 0 else np.nan,
                  "price of the drag [kt per 1e-4]": F[2], "model": m})
table = pd.DataFrame(table).set_index("node")
table["weight"] /= table["weight"].sum()
print(f"{len(table)} nodes of {PROFILE} with an equilibrium of MC2; median R2 of the two-number model {table['R2'].median():.3f}, "
      f"{int((table['R2'] < 0.8).sum())} nodes below 0.8")
display(table.drop(columns="model").round(3))

# --- control 2: the model of the node nearest to (TWA, TWS), fitted on 100 sections, against the 996 sections of the hypercube ---
below = table[table["TWS"] <= 15.0]                   # above 15 kt of wind the hypercube of TWA 45 has two VPP equilibria
near = ((below["TWA"] - TWA) ** 2 + (below["TWS"] - TWS) ** 2).idxmin()
m, tws_near = table.loc[near, "model"], round(2 * table.loc[near, "TWS"]) / 2          # the wind speed of the hypercube nearest to the node
k_near, y_near, _ = st.speeds_at(data, tws_near)
predicted = st.law(m["F"], np.column_stack([data.alpha0[k_near] - data.alpha0[0], 1e4 * drag[k_near, m["i"]]])) - m["F"][0]
print(f"node {near} (TWA {table.loc[near, 'TWA']:.1f} / TWS {table.loc[near, 'TWS']:.1f}), fitted on {table.loc[near, 'sections']} sections: "
      f"it explains {1 - np.mean((y_near - predicted) ** 2) / np.var(y_near):.3f} of the spread of the speed of the {len(y_near)} hypercube "
      f"sections at TWA {TWA:.0f} / TWS {tws_near:g} (a model fitted on all of them: "
      f"{st.two_number_model(data.alpha0[k_near] - data.alpha0[0], drag[k_near], LIFTS, y_near)['r2']:.3f})")

# --- the mean of the optima, weighted by the weight and the curvature ---
ok = table["best alpha0 at this node [deg]"].notna() & (table["R2"] > 0.5)
pull = table.loc[ok, "weight"] * table.loc[ok, "curvature in alpha0 [kt / deg^2]"]
mean_alpha0 = float((pull * table.loc[ok, "best alpha0 at this node [deg]"]).sum() / pull.sum())
print(f"alpha0 of the mean of the optima over {int(ok.sum())} nodes: {mean_alpha0:.2f} deg | by mode: "
      + ", ".join(f"{mode} {float((pull[g.index] * g).sum() / pull[g.index].sum()):.2f}"
                  for mode, g in table.loc[ok, "best alpha0 at this node [deg]"].groupby(table.loc[ok, "mode"]))
      + f" | MC2 {data.alpha0[0]:.2f} deg")
for label, (run, _) in COSA_RUNS.items():
    best = read(st.ROOT / "cosa" / "runs" / run / "results" / "best_section.json")
    w = np.array(best["kulfan_upper"] + best["kulfan_lower"])
    print(f"   {label}: alpha0 {st.alpha0_of(w)[0]:.2f} deg, thickness {100 * st.shape_of(w)[3].max():.1f} %, Ixx/v {st.stiffness(w)[1][0] / ixxv_mc2:.2f} x MC2")

fig = px.scatter(table.reset_index(), x="TWA", y="TWS", color="best alpha0 at this node [deg]", size="weight", symbol="mode",
                 hover_data=["node", "R2", "working lift", "speed of MC2 [kt]"], color_continuous_scale="RdBu",
                 color_continuous_midpoint=float(data.alpha0[0]),
                 title=f"The nodes of {PROFILE}: the alpha0 that would be best at each node alone (size: weight; white: alpha0 of MC2)")
fig.update_layout(height=520, legend=dict(orientation="h", y=-0.15))
fig.show()

# --- the cloud of the equilibrium attitudes changes from one condition to the other ---
shown = table.sort_values("weight", ascending=False).groupby("mode").head(1).index[:CLOUD_NODES]
clouds = profile[profile["node"].isin(shown) & (profile["section_file"] != data.names[0])].copy()
clouds["condition"] = clouds["node"].map(lambda n: f"{table.loc[n, 'mode']}: TWA {table.loc[n, 'TWA']:.0f} / TWS {table.loc[n, 'TWS']:.1f}")
fig = px.scatter_3d(clouds, x="cant", y="rake", z="yaw", color="condition", opacity=0.7,
                    title="Equilibrium attitudes of the same 100 sections at four nodes of the profile")
fig.update_traces(marker_size=3)
fig.update_layout(height=650, legend=dict(orientation="h", y=0.02))
fig.show()
""")

md(r"""
**Comment lire.** Le premier contrôle doit donner deux nombres identiques : notre moyenne est bien celle de COSA. Le
tableau montre que le meilleur $\alpha_0$ n'est pas le même d'un nœud à l'autre : c'est pour cela qu'une seule section
est un compromis, et que ce compromis dépend des poids. Les nœuds de faible $R^2$ sont ceux où deux nombres ne
suffisent pas (transition de régime du bateau) : la loi y est moins fiable, d'où la vérification au VPP du run.

## 6. La recherche de l'optimum du profil (run de nuit, `mfego`)

**Le problème.** Maximiser le gain moyen du profil $\sum_c w_c\,(V_c(z) - V_c(\text{MC2}))$ sur les 10 scores, parmi
les sections **admissibles** :

- règles du domaine de sections (forme valide) ;
- rigidité $I_{xx}/v \ge$ celle de MC2, avec $v$ = demi-épaisseur maximale ;
- cavitation : pression minimale XFOIL pas plus mauvaise que celle de MC2 aux portances 0,2, 0,45 et 0,8.

**Deux niveaux de fidélité.**

| Niveau | Ce que c'est | Coût |
|---|---|---|
| 1 | la loi : $\sum_c w_c\, F_c(\alpha_0, C_D)$, avec $\alpha_0$ exact et $C_D$ par NeuralFoil | 0,1 s (plus XFOIL : 10 s) |
| 2 | le VPP aux 48 nœuds du profil | environ 1 minute |

**L'algorithme.** L'EGO multifidélité de `mfego` (co-krigeage des deux niveaux ; mérite = amélioration espérée
augmentée x rapport de coût x rapport d'information, qui choisit le point **et** le niveau). À chaque itération : un
ajustement du modèle, puis plusieurs points choisis l'un après l'autre (« kriging believer »). Le mérite est maximisé
sur des candidats **tous admissibles** en géométrie et en rigidité, tirés autour des sections admissibles connues
(large) et autour des meilleures (serré) : la recherche se fait dans les 10 dimensions, mais seulement là où les
contraintes sont tenues. La cavitation de chaque section choisie est vérifiée par XFOIL avant de lancer son VPP.

**Le lancement** (indépendant de toute session ; tout est écrit à chaque itération, un redémarrage reprend) :

`schtasks /Run /TN "Adri cosa night search"` (script `results/lhs_run/launch_night_search.ps1`).

**Ce que la cellule montre** (elle relit le dossier du run, même en cours) : l'avancement, la meilleure section
admissible et sa forme, la loi contre le VPP sur toutes les sections calculées (la justification des deux niveaux), et
le gain de la meilleure section nœud par nœud.
""")

code(r"""
# --- parameters ---
RUN = sorted(st.OUT.glob("night_search_*"))[-1] if list(st.OUT.glob("night_search_*")) else None   # the run read: the latest

if RUN is None or not (RUN / "evaluations.csv").exists():
    print("no night run yet: schtasks /Run /TN \"Adri cosa night search\"")
else:
    runs_all = pd.read_csv(RUN / "evaluations.csv")
    high = runs_all[(runs_all["level"] == 2) & runs_all["high"].notna()].reset_index(drop=True)
    new = high[high["source"] == "ego"]
    print(f"{RUN.name}: {len(runs_all)} evaluations, {len(high)} with the VPP ({len(new)} chosen by the search), "
          f"{int((runs_all['cav_margin'] < -0.02).sum())} refused by cavitation, last one at {runs_all['time'].iloc[-1]}")
    print("".join(open(RUN / "search.log", encoding="utf-8").readlines()[-3:]))

    # --- progress: the best admissible gain against the number of VPP evaluations ---
    progress = high.assign(**{"best admissible gain [kt]": high["high"].where(high["admissible"] == True).cummax(),
                              "VPP evaluations": np.arange(1, len(high) + 1)})
    fig = px.scatter(progress, x="VPP evaluations", y="high", color="admissible", symbol="source", opacity=0.6,
                     title="Gain of the profile mean speed over MC2 [kt] of every section computed with the VPP, and the best admissible one")
    fig.add_scatter(x=progress["VPP evaluations"], y=progress["best admissible gain [kt]"], mode="lines", line=dict(color="black", width=3),
                    name="best admissible so far")
    fig.update_layout(height=480, yaxis_title="gain over MC2 [kt]", legend=dict(orientation="h", y=-0.2))
    fig.show()

    # --- the two levels: the law against the VPP ---
    corr = np.corrcoef(high["low"], high["high"])[0, 1]
    fig = px.scatter(high, x="low", y="high", color="source", opacity=0.6, hover_data=["id", "cav_margin"],
                     title=f"The two levels of fidelity: gain by the law (level 1) against gain by the VPP (level 2); correlation {corr:.3f}")
    lim = [float(min(high["low"].min(), high["high"].min())), float(max(high["low"].max(), high["high"].max()))]
    fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color="black", dash="dot"), name="law = VPP")
    fig.update_layout(height=480, xaxis_title="law [kt]", yaxis_title="VPP [kt]")
    fig.show()

    # --- the best admissible section: numbers, shape, gain node by node ---
    if (RUN / "best.json").exists():
        best = read(RUN / "best.json")
        print(f"best admissible section {best['id']}: {best['gain_vs_mc2_kt']:+.4f} kt on the profile (law: {best['law_gain_kt']:+.4f}) | "
              f"alpha0 {best['alpha0_deg']:.2f} deg (MC2 {data.alpha0[0]:.2f}; mean of the optima {mean_alpha0:.2f}) | thickness "
              f"{best['thickness_pct']:.1f} % | Ixx/v {best['ixx_v_vs_mc2']:.3f} x MC2 | cavitation margin {best['cav_margin']:+.3f}")
        w_best = np.array(best["kulfan_upper"] + best["kulfan_lower"])
        fig = st.make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.3, 0.35, 0.35],
                               subplot_titles=("Contour (true proportions)", "Camber line y_c / c", "Thickness t / c"))
        sections = [("MC2", data.weights[0], "black", "dash"), ("best of the night search", w_best, "crimson", None)]
        for (label, (run, _)), colour in zip(COSA_RUNS.items(), ["royalblue", "seagreen"]):
            b = read(st.ROOT / "cosa" / "runs" / run / "results" / "best_section.json")
            sections.append((label, np.array(b["kulfan_upper"] + b["kulfan_lower"]), colour, "dot"))
        for label, w, colour, dash in sections:
            up, lo, cam, th = (v[0] for v in st.shape_of(w))
            for r, (xs, ys) in enumerate(((np.r_[st.X, st.X[::-1]], np.r_[up, lo[::-1]]), (st.X, cam), (st.X, th))):
                fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=colour, dash=dash), name=label, legendgroup=label, showlegend=r == 0,
                                row=r + 1, col=1)
        fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
        fig.update_layout(height=750, legend=dict(orientation="h", y=1.08), title="The best admissible section of the night search")
        fig.show()
        node_files = list(RUN.glob("nodes_w*.csv"))
        if node_files:
            per_node = pd.concat([pd.read_csv(f) for f in node_files])
            mine = per_node[(per_node["id"] == best["id"]) & (per_node["converged"] == True)].set_index("node")
            gain = (mine["speed"] - mc2_nodes["speed"]).dropna()
            shown = table.loc[table.index.intersection(gain.index)].assign(gain=gain)
            fig = px.scatter(shown.reset_index(), x="TWA", y="TWS", color="gain", size="weight", symbol="mode", color_continuous_scale="RdBu",
                             color_continuous_midpoint=0, hover_data=["node", "speed of MC2 [kt]"],
                             title="Gain of the best section over MC2 at every node of the profile [kt] (size: weight)")
            fig.update_layout(height=520, legend=dict(orientation="h", y=-0.15))
            fig.show()
            print("gain by mode [kt] (weighted mean inside the mode):",
                  {mode: round(float((g["gain"] * g["weight"]).sum() / g["weight"].sum()), 4) for mode, g in shown.groupby("mode")})
""")

md(r"""
**Comment lire.**

- **L'avancement** : la courbe noire est le meilleur gain admissible trouvé ; les points sont toutes les sections
  calculées au VPP (les non admissibles ne comptent pas).
- **Loi contre VPP** : des points serrés autour d'une droite = la loi est un bon premier niveau, et le co-krigeage a
  peu à corriger ; la pente et la dispersion disent ce que le VPP apporte de plus.
- **La meilleure section** : à comparer à MC2 et aux sections de COSA. Le gain nœud par nœud montre où elle gagne et
  où elle paie.

**Regard critique sur ce run.**

- La loi (niveau 1) est ajustée une fois, sur 100 sections par nœud ; aux nœuds de faible $R^2$ elle est grossière :
  c'est le VPP (niveau 2) qui décide.
- La contrainte de cavitation compare à MC2, à trois portances, par XFOIL seul (pas de correction CFD), sans tenir
  compte de la vitesse réelle du bateau à chaque condition.
- $v$ = demi-épaisseur maximale ; foil rigide ; un seul code aéro (NPLLT x NeuralFoil).
- Les candidats sont tirés autour des sections admissibles connues : une région admissible isolée, loin de celles-ci,
  ne serait pas visitée.
- Un gain n'est acquis que s'il est recalculé (les valeurs VPP du run le sont, mais avec le départ « équilibre de
  MC2 » : à vérifier avec plusieurs départs pour la section finale).
""")

md(r"""
## 7. Le nuage moyenné sur le profil : où sont les maximums

**Le but.** Voir, avec le moins d'hypothèses possible, où se placent les meilleures sections quand on moyenne toutes
les conditions de vent du profil.

**La définition (aucun modèle).** Pour une section $z$ et chaque nœud $c$ du profil, le VPP donne une vitesse et une
attitude d'équilibre. On prend l'écart à MC2, puis la moyenne pondérée par les poids $w_c$ du profil :

$$\bar G(z) = \sum_c w_c\,\big(V_c(z) - V_c(\text{MC2})\big), \qquad \overline{\Delta\text{yaw}}(z) = \sum_c w_c\,\big(\text{yaw}_c(z) - \text{yaw}_c(\text{MC2})\big)$$

et de même pour la gîte (cant) et l'assiette (rake). $\bar G$ est l'objectif de COSA à une constante près (contrôle 1
de la partie 5). Une section devient **un seul point** : c'est le nuage moyenné.

**Ce qui est exact.** $\alpha_0$ ne dépend que de la forme, pas du vent. Dans le plan ($\alpha_0$, gain moyen), la
moyenne ne déplace donc une section que verticalement.

**Trois populations, la même chaîne de calcul, les mêmes nœuds.**

| Population | Rôle |
|---|---|
| sections tirées au hasard dans l'hypercube | échantillon **non biaisé** : c'est le seul utilisé pour ajuster la parabole |
| sections du run de nuit | concentrées vers les bonnes : elles servent à l'**enveloppe** (le meilleur gain vu à chaque $\alpha_0$), pas à l'ajustement |
| meilleures sections de COSA, meilleure du run de nuit | jamais utilisées dans l'ajustement : c'est le **test** |

Les sections de COSA viennent d'un autre algorithme et d'autres codes (`results/lhs_run/cosa_bests_profile.py`).
""")

code(r"""
# --- parameters ---
NIGHT = "night_search_2026-12-02"                 # the night search whose sections are shown
SPEED_BOUND = 23.999                              # the speed unknown of the VPP is bounded at 24 kt: an equilibrium there is not a true one
BIN = 0.1                                         # width of the alpha0 bins of the upper envelope [deg]
N_DRAWS = 2000                                    # draws of the bootstrap of the top of the parabola
WELL_SAMPLED = 100                                # sections in a bin for its envelope value to be drawn as a full line

weight = mc2_nodes["weight"] / mc2_nodes["weight"].sum()
free_nodes = None                                 # filled below: the nodes where no section reaches the speed bound


def averaged(rows, key, nodes_kept=None):
    # Weighted mean over the nodes of the gaps to MC2 (speed, cant, rake, yaw), for the sections with an equilibrium at
    # every node kept. No model: VPP results and the weights of the profile only.
    kept = mc2_nodes.index if nodes_kept is None else nodes_kept
    rows = rows[(rows["converged"] == True) & rows["node"].isin(kept)].drop_duplicates([key, "node"])
    gap = rows[["speed", *st.ANGLES]].to_numpy() - mc2_nodes.loc[rows["node"], ["speed", *st.ANGLES]].to_numpy()
    w = (weight[kept] / weight[kept].sum()).loc[rows["node"]].to_numpy()
    mean = pd.DataFrame(gap * w[:, None], columns=["gain", *st.ANGLES]).assign(key=rows[key].to_numpy(), n=1).groupby("key").sum()
    return mean[mean["n"] == len(kept)].drop(columns="n")


# --- three populations of sections, all computed by the same chain at the same nodes ---
evaluations = pd.read_csv(st.OUT / NIGHT / "evaluations.csv").drop_duplicates("id").set_index("id")
night_rows = pd.concat([pd.read_csv(f) for f in (st.OUT / NIGHT).glob("nodes_w*.csv")])
cosa = pd.read_csv(st.OUT / f"cosa_bests_{PROFILE}_{st.CODE}.csv").set_index("id")
cosa_rows = pd.concat([pd.read_csv(f) for f in (st.OUT / f"cosa_bests_{PROFILE}").glob("nodes_w*.csv")])
every = pd.concat([profile.assign(key=profile["section_file"]), night_rows.assign(key=night_rows["id"]), cosa_rows.assign(key=cosa_rows["id"])])
free_nodes = mc2_nodes.index.difference(every.loc[every["speed"] >= SPEED_BOUND, "node"].unique())


def clouds(nodes_kept=None):
    random = averaged(profile[profile["section_file"] != data.names[0]], "section_file", nodes_kept)
    random["alpha0"] = data.alpha0[[data.row_of[n] for n in random.index]]
    search = averaged(night_rows, "id", nodes_kept)
    w_search = data.weights[0] + (evaluations.loc[search.index, st.SCORE_NAMES].to_numpy() - data.scores[0]) @ data.B_z
    search["alpha0"] = st.alpha0_of(w_search)
    others = averaged(cosa_rows, "id", nodes_kept).join(cosa[["section", "alpha0 [deg]"]]).rename(columns={"alpha0 [deg]": "alpha0"})
    ours = search.loc[[cosa.index[cosa["section"] == "night search"][0]]]
    return random, search, others, ours


def parabola(cloud):
    # gain = p0 + p1 alpha0 + p2 alpha0^2 by least squares: top, share explained on unseen points, spread left around it
    a, g = cloud["alpha0"].to_numpy(), cloud["gain"].to_numpy()
    p = np.polyfit(a, g, 2)
    return p, -p[1] / (2 * p[0]), st.explained(a[:, None], g), float(np.std(g - np.polyval(p, a)))


random, search, others, ours = clouds()
p, top, r2, left = parabola(random)
rng = np.random.default_rng(0)
tops = np.array([parabola(random.iloc[rng.integers(0, len(random), len(random))])[1] for _ in range(N_DRAWS)])
print(f"{len(random)} random sections, {len(search)} sections of the night search, {len(others)} best sections of COSA, at {len(mc2_nodes)} nodes")
print(f"parabola fitted on the RANDOM sections only: top at alpha0 = {top:.2f} deg (95 % of {N_DRAWS} bootstrap draws: {np.quantile(tops, 0.025):.2f} to "
      f"{np.quantile(tops, 0.975):.2f}); alpha0 alone explains {r2:.3f} of the spread of the mean gain (leave-one-out); "
      f"spread left at a given alpha0: {left:.3f} kt")
slope = np.polyfit(random["alpha0"], random["yaw"], 1)
print(f"mean yaw shift against alpha0: slope {slope[0]:.2f} deg per deg, share explained {st.explained(random[['alpha0']].to_numpy(), random['yaw'].to_numpy(), 1):.3f}")

# --- the upper envelope: the best mean gain seen in each bin of alpha0, over OUR sections (random + night search) ---
pooled = pd.concat([random, search])
envelope = pooled.groupby((pooled["alpha0"] / BIN).round() * BIN)["gain"].agg(["max", "size"])
dense = envelope[envelope["size"] >= WELL_SAMPLED]
near_top = envelope.index[envelope["max"] >= envelope["max"].max() - 0.02]
print(f"upper envelope over {len(pooled)} sections (a lower bound of the true maximum at each alpha0): highest at alpha0 = "
      f"{envelope['max'].idxmax():.1f} deg ({envelope['max'].max():+.3f} kt); within 0.02 kt of it from {near_top.min():.1f} to {near_top.max():.1f} deg; "
      f"bins with at least {WELL_SAMPLED} sections: {dense.index.min():.1f} to {dense.index.max():.1f} deg; alpha0 of our sections: "
      f"{pooled['alpha0'].min():.2f} to {pooled['alpha0'].max():.2f} deg")

# --- the test: sections never used in the fit (the COSA ones come from another algorithm and other codes) ---
test = pd.concat([others, ours.assign(section="night search")]).sort_values("gain", ascending=False)
test = test.assign(**{"distance to the top [deg]": test["alpha0"] - top, "above the parabola [kt]": test["gain"] - np.polyval(p, test["alpha0"]),
                      "below the envelope [kt]": envelope["max"].reindex((test["alpha0"] / BIN).round() * BIN).to_numpy() - test["gain"]})
display(test.set_index("section")[["alpha0", "gain", "distance to the top [deg]", "above the parabola [kt]", "below the envelope [kt]"]].round(3))

# --- the same without the nodes where a section reaches the speed bound of the VPP ---
random_f, search_f, others_f, ours_f = clouds(free_nodes)
pooled_f = pd.concat([random_f, search_f])
envelope_f = pooled_f.groupby((pooled_f["alpha0"] / BIN).round() * BIN)["gain"].max()
print(f"without the {len(mc2_nodes) - len(free_nodes)} nodes where a section reaches the bound of 24 kt (weight {1 - weight[free_nodes].sum():.3f}): "
      f"top of the parabola {parabola(random_f)[1]:.2f} deg, share explained {parabola(random_f)[2]:.3f}, envelope highest at {envelope_f.idxmax():.1f} deg")
for mode, g in mc2_nodes.groupby("mode"):
    r_m, s_m, o_m, _ = clouds(g.index)
    pooled_m = pd.concat([r_m, s_m])
    env_m = pooled_m.groupby((pooled_m["alpha0"] / BIN).round() * BIN)["gain"].max()
    print(f"   {mode} alone ({len(g)} nodes): top of the parabola {parabola(r_m)[1]:.2f} deg, share explained {parabola(r_m)[2]:.3f}, "
          f"envelope highest at {env_m.idxmax():.1f} deg ({env_m.max():+.3f} kt)")

# --- figure 1: mean gain against alpha0 ---
grid = np.linspace(random["alpha0"].min(), random["alpha0"].max(), 200)
fig = go.Figure()
fig.add_scatter(x=search["alpha0"], y=search["gain"], mode="markers", marker=dict(size=3, color="lightgrey"), name="sections of the night search")
fig.add_scatter(x=random["alpha0"], y=random["gain"], mode="markers", marker=dict(size=6, color="royalblue"), name="random sections (the fit)")
fig.add_scatter(x=grid, y=np.polyval(p, grid), mode="lines", line=dict(color="royalblue"), name="parabola of the random sections")
fig.add_scatter(x=envelope.index, y=envelope["max"], mode="lines", line=dict(color="black", width=1, dash="dot"), text=envelope["size"],
                name="upper envelope of our sections (best seen per bin)")
fig.add_scatter(x=dense.index, y=dense["max"], mode="lines", line=dict(color="black", width=2), name=f"the same, bins with at least {WELL_SAMPLED} sections")
fig.add_scatter(x=others["alpha0"], y=others["gain"], mode="markers", marker=dict(size=10, color="darkorange", symbol="diamond"),
                text=others["section"], name="best sections of COSA")
fig.add_scatter(x=ours["alpha0"], y=ours["gain"], mode="markers", marker=dict(size=14, color="crimson", symbol="star"), name="best of the night search")
fig.add_scatter(x=[data.alpha0[0]], y=[0.0], mode="markers", marker=dict(size=12, color="black", symbol="x"), name="MC2")
fig.add_vline(x=top, line=dict(color="royalblue", dash="dot"))
fig.update_layout(height=560, title="The averaged cloud: mean gain over the profile against the zero-lift angle of the section",
                  xaxis_title="alpha0 [deg]", yaxis_title="mean gain over MC2 on the profile [kt]", legend=dict(orientation="h", y=-0.18))
fig.show()

# --- figure 2: the averaged cloud of the equilibrium attitudes ---
fig = go.Figure()
low, high = float(pooled["gain"].quantile(0.02)), float(pooled["gain"].max())
for cloud, label, size, symbol in ((search, "sections of the night search", 2, "circle"), (random, "random sections", 4, "circle")):
    fig.add_scatter3d(x=cloud["cant"], y=cloud["rake"], z=cloud["yaw"], mode="markers", name=label,
                      marker=dict(size=size, symbol=symbol, color=cloud["gain"], colorscale="Viridis", cmin=low, cmax=high,
                                  colorbar=dict(title="mean gain [kt]") if size == 4 else None),
                      text=[f"alpha0 {a:.2f} deg, gain {g:+.3f} kt" for a, g in zip(cloud["alpha0"], cloud["gain"])])
fig.add_scatter3d(x=others["cant"], y=others["rake"], z=others["yaw"], mode="markers", marker=dict(size=6, color="darkorange", symbol="diamond"),
                  text=others["section"], name="best sections of COSA")
fig.add_scatter3d(x=ours["cant"], y=ours["rake"], z=ours["yaw"], mode="markers", marker=dict(size=8, color="crimson", symbol="cross"),
                  name="best of the night search")
fig.add_scatter3d(x=[0], y=[0], z=[0], mode="markers", marker=dict(size=7, color="black", symbol="x"), name="MC2")
shown = pd.concat([pooled, others])[st.ANGLES]
bounds = [float(shown.min().min()) - 0.05, float(shown.max().max()) + 0.05]     # the SAME bounds on the three axes: one degree has one length
print("extent of the averaged cloud [deg]: " + ", ".join(f"{a} {shown[a].min():+.2f} to {shown[a].max():+.2f}" for a in st.ANGLES))
fig.update_layout(height=760, title="The averaged cloud of the equilibrium attitudes: mean gaps to MC2 over the profile [deg], same bounds on the three axes",
                  scene=dict(xaxis=dict(title="mean cant gap [deg]", range=bounds), yaxis=dict(title="mean rake gap [deg]", range=bounds),
                             zaxis=dict(title="mean yaw gap [deg]", range=bounds), aspectmode="cube"),
                  legend=dict(orientation="h", y=-0.05))
fig.show()
""")

md(r"""
**Comment lire.**

- **Figure 1.** Chaque point est une section. La parabole bleue est ajustée sur les seules sections au hasard : c'est
  le gain moyen **typique** à un $\alpha_0$ donné. La courbe noire est l'enveloppe : le **meilleur** gain vu à cet
  $\alpha_0$ (trait plein là où il y a beaucoup de sections, pointillé là où il y en a peu). L'écart vertical entre
  les deux est ce que le reste de la forme apporte à $\alpha_0$ fixé.
- **Figure 2.** Le même nuage dans l'espace des attitudes moyennes. MC2 est à l'origine. Les trois axes ont les
  mêmes bornes : un degré a la même longueur partout, donc la forme vue est la vraie forme du nuage. Son étendue sur
  chaque axe est écrite au-dessus de la figure.
- **Le tableau.** Pour chaque section du test : sa distance au sommet de la parabole, sa hauteur au-dessus de la
  parabole, et ce qui lui manque pour atteindre l'enveloppe de nos sections (négatif = elle la dépasse).

**Ce qu'on peut affirmer** (nombres du 03/12, relus dans les sorties ci-dessus).

1. *Exact.* $\alpha_0$ est linéaire dans les scores et indépendant du vent ; le gain moyen est l'objectif de COSA.
2. *Mesuré sur l'échantillon non biaisé.* $\alpha_0$ seul explique 86 % de la dispersion du gain moyen (sur des
   points non vus). Le sommet de la parabole est à $-1{,}8°$, avec un intervalle à 95 % de $-2{,}1°$ à $-1{,}2°$.
3. *Testé sur des sections indépendantes.* Les meilleures sections de COSA sur le profil complet et celle du run de
   nuit sont toutes entre $-3{,}0°$ et $-1{,}4°$, les huit meilleures à moins de $0{,}6°$ du sommet.
4. *Mode par mode.* Au près le sommet est à $-3{,}6°$ et la meilleure de toutes nos sections ne gagne que 0,009 kt :
   MC2 y est déjà au maximum. Au portant le sommet est vers $-1{,}5°$. Le sommet du profil est un compromis tiré
   par le portant.
5. *Robuste à la borne de 24 kt.* Sans les trois nœuds où le VPP touche sa borne de vitesse, le sommet bouge de
   $0{,}02°$.

**Ce qu'on ne peut pas affirmer.**

- **Le côté droit du sommet.** Nos sections s'arrêtent à $\alpha_0 = -1{,}1°$ et sont rares au-delà de $-1{,}7°$.
  L'enveloppe y est une borne basse : sa descente peut venir du manque de sections. D'où l'intervalle large et
  dissymétrique du point 2.
- **Ce qui fixe le gain à $\alpha_0$ donné.** Il reste 0,08 kt de dispersion, et l'enveloppe est 0,06 à 0,11 kt
  au-dessus de la parabole : cette partie n'a pas encore de loi géométrique.
- Foil rigide, un seul départ du VPP par nœud, un seul code aéro.
""")

nb = nbformat.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"display_name": ".venv-mds (3.10.14)", "language": "python", "name": "python3"},
                                                     "language_info": {"name": "python"}})
nbformat.validate(nb)
assert not TARGET.exists() or "--overwrite" in sys.argv, "the notebook exists: pass --overwrite"
nbformat.write(nb, TARGET)
print("written", TARGET, len(CELLS), "cells")
