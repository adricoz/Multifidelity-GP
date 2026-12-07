"""Builds chaine_invariance_derivees.ipynb: the chain NPLLT x NeuralFoil x VPP link by link, its exact invariance
(the section enters only through the cells of its polar tables that are read) and the exact derivative of the VPP
link (multipliers against finite differences). Reads the outputs of chain_structure.py and vpp_multipliers.py.
Usage: python results/lhs_run/build_chaine_notebook.py [--overwrite]"""
import sys
from pathlib import Path

import nbformat

TARGET = Path(__file__).resolve().parents[2] / "chaine_invariance_derivees.ipynb"
CELLS = []


def md(text):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# La chaîne NPLLT x NeuralFoil x VPP : invariance et dérivées exactes

**Le but.** Poser une base sans approximation pour encadrer la recherche de l'optimum : ce dont le gain dépend
**exactement**, et ses dérivées **exactes**. « Exact » s'entend par rapport à la chaîne elle-même (NPLLT x NeuralFoil,
foil rigide, VPP de MDS) : on n'ajoute aucune erreur de modèle à la sienne.

**Les choix de cette étude.**

- Le nombre de Reynolds reste celui de la chaîne (vitesse fixe, $Re = 5\times10^6$ sur la corde) : le faire varier
  avec la vitesse du bateau est une autre étude.
- Les nœuds du profil où le VPP a plusieurs équilibres sont laissés de côté (une aberration du VPP qui sera corrigée).
- La section étudiée est MC2.

**Les six parties.**

1. La chaîne, maillon par maillon : ce que chacun calcule, ce qui est exact, ce qui est un choix du code.
2. L'invariance : la section n'entre que par les cases de ses tables de polaire que le calcul lit.
3. La dérivée exacte du maillon VPP (multiplicateurs), contre des différences finies.
4. Les maillons NeuralFoil et NP-LLT, et la dérivée exacte du gain par rapport à la section, contre des différences
   finies de toute la chaîne.
5. La sensibilité exacte de la vitesse à chaque case de la polaire, et au glissement de toute la polaire en
   $\alpha$ (le seul $\alpha_0$).
6. Le gradient exact par rapport aux 16 poids de Kulfan, la meilleure direction de section mesurée en millimètres de
   surface, et sa part due à $\alpha_0$.

Scripts : `results/lhs_run/chain_structure.py` (parties 1 et 2), `results/lhs_run/vpp_multipliers.py` (partie 3),
`results/lhs_run/chain_derivatives.py` (partie 4), `results/lhs_run/polar_sensitivity.py` (partie 5),
`results/lhs_run/section_direction.py` (partie 6). Aucun code de bdfoil_v1 ni de MDS n'est modifié : leurs fonctions
sont appelées, et la résolution du NP-LLT est seulement interceptée, dans le processus du script, pour en garder l'état.
""")

code(r"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

import outils_sections as st

pio.renderers.default = "plotly_mimetype"


def show(fig):
    # readable titles: main title alone in the top margin, smaller subplot titles under it
    fig.update_annotations(font_size=12)
    fig.update_layout(title=dict(x=0.01, xanchor="left", font_size=15), margin=dict(t=110))
    fig.show()


tables = json.loads((st.OUT / "chain_tables.json").read_text())
cells = pd.read_csv(st.OUT / "chain_used_cells.csv")
tests = pd.read_csv(st.OUT / "chain_invariance_tests.csv")
multipliers = pd.read_csv(st.OUT / "vpp_multipliers.csv")
""")

md(r"""
## 1. La chaîne, maillon par maillon

| Maillon | Ce qu'il calcule | Statut |
|---|---|---|
| Scores $\to$ poids de Kulfan | $w = \bar w + B\,z$ | **linéaire, exact** |
| Poids $\to$ ce que voit NeuralFoil | la section est écrite en fichier `.xf` (121 points par face), bdfoil_v1 la relit et la **réajuste** en paramètres de Kulfan (moindres carrés) | mesuré ci-dessous : l'identité à l'arrondi d'écriture près |
| Section $\to$ polaire | NeuralFoil xxxlarge : $c_l, c_d, c_m$ sur la grille $\alpha$ de la chaîne, aux nœuds de Reynolds qui encadrent le Reynolds des panneaux (8 nœuds par décade) | **dérivable exactement** (réseau de neurones écrit en `aerosandbox.numpy`, qui accepte les symboles CasADi) ; filtre de confiance **désactivé** dans notre chaîne (seuil 0) |
| Branche monotone | sur chaque nœud, la plus longue suite de $c_l$ strictement croissants qui contient $\alpha \approx 0$ | **non local** : un seul point non croissant tronque la branche |
| Polaire $\to$ circulation (NP-LLT) | Newton sur les circulations ; $c_l$ de chaque panneau lu à son incidence effective, **linéaire par morceaux en $\alpha$** sur la branche, linéaire en $\ln Re$ ; $c_l$ figé au-delà de la branche | Newton à **Jacobien analytique** déjà écrit (`kernels.residual_jacobian`) : la dérivée par rapport aux cases s'obtient par le théorème des fonctions implicites |
| Circulation $\to$ efforts | Kutta-Joukowski en champ proche, couples de section ($c_m$ lu à $(c_l, Re)$), traînée visqueuse ($c_d$ lu à $(c_l, Re)$) | les tables de $c_d$ et $c_m$ n'entrent **que** dans ce post-traitement, linéairement : les efforts sont **affines** en elles |
| Efforts $\to$ vitesse (VPP) | résidus d'équilibre de MDS écrits en CasADi ; la vitesse maximale sous les 6 équations | **Jacobien exact** (CasADi) ; dérivée de la vitesse par les multiplicateurs (partie 3) |

Références : bdfoil_v1 `doc/THEORY.md` §4.6-4.8, §5.3, §7.6-7.9 ; MDS `doc/THEORY.md` §7.8.
""")

code(r"""
fits = pd.DataFrame(tables["refit"]).T
print(f"alpha grid: {tables['alpha_grid'][0]:g} to {tables['alpha_grid'][1]:g} deg by {tables['alpha_grid'][2]:g} ({tables['n_alpha'][0]} values)")
print("Reynolds nodes of the tables: " + ", ".join(f"{r:.3e}" for r in tables["re_nodes"])
      + f"; Reynolds of the {tables['n_panels']} panels: {tables['panel_re'][0]:.4e} to {tables['panel_re'][1]:.4e}")
print("monotone CL branch of each node [deg]: " + "; ".join(f"{a:g} to {b:g}" for a, b in tables["branch"]))
print(f"confidence threshold of NeuralFoil in the chain: {tables['min_confidence_of_the_chain']:g} (no cut, no fill)")
print("the Kulfan refit of bdfoil_v1 against our weights (two sections and their mean):")
display(fits.round(10))
print(f"linearity of the refit: |refit(mean) - mean of the refits| = {tables['refit_linearity_gap']:.1e}")
""")

md(r"""
**Ce que ça dit.**

- Le réajustement de Kulfan rend nos poids à l'arrondi d'écriture du fichier près : NeuralFoil voit **notre** section.
- Les panneaux sont tous au même Reynolds (vitesse fixe, corde constante), entre deux nœuds du réseau : chaque
  lecture mélange les deux nœuds avec des poids **fixes**. La dépendance en Reynolds n'introduit donc aucun angle vif.
- La seule non-régularité de la chaîne vient de la lecture **linéaire par morceaux** en $\alpha$ (et en $c_l$) : la
  dérivée existe partout sauf aux nœuds de la grille, où elle saute (dérivée à gauche $\neq$ à droite). C'est une
  propriété du code, pas une approximation de notre part ; elle se traite exactement en travaillant par morceaux.

## 2. L'invariance : la section n'entre que par les cases lues

**L'énoncé.** À une attitude donnée, les efforts du foil ne dépendent de la section que par les cases des tables
$(c_l, c_d, c_m)$ que le calcul lit :

- le NP-LLT lit $c_l$ aux deux bouts du segment de grille qui contient l'incidence effective de chaque panneau ;
- le post-traitement lit $c_d$, $c_m$ (et $c_l$ pour se placer) aux deux bouts du segment qui contient le $c_l$ de
  chaque bande ;
- ces lectures se font sur les deux nœuds de Reynolds qui encadrent celui des panneaux.

Deux sections qui ont les mêmes valeurs dans ces cases ont **les mêmes efforts**, donc le même équilibre et la même
vitesse. Les vraies variables du problème, à une condition, sont ces cases.

**La vérification.** À un nœud du profil (l'attitude d'équilibre de MC2), une case est changée dans les tables en
mémoire et les efforts recalculés.
""")

code(r"""
OUTPUTS = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]", "Cdvisc [-]"]
node = tests.iloc[0]
print(f"node {int(node['node'])}: TWA {node['twa']:.1f} / TWS {node['tws']:.1f}, Reynolds node {node['re_node']:.3e}")
display(tests[["test", "column", "alpha", "delta", "expected", "bit_identical"] + [f"change {k}" for k in OUTPUTS]]
        .set_index("test").style.format({**{f"change {k}": "{:.2e}" for k in OUTPUTS}, "delta": "{:.1e}"}))
h, h2 = tests[tests["test"].str.endswith("step h")].iloc[0], tests[tests["test"].str.endswith("step 2h")].iloc[0]
print(f"CD enters linearly: change(2h) / change(h) on Cx = {h2['change Cx [-]'] / h['change Cx [-]']:.12f} (2 if affine)")
""")

md(r"""
**La carte des cases lues.** Pour chaque nœud du profil (en ordonnée, par TWA puis TWS) et chaque incidence de la
grille (en abscisse) : les cases lues à l'équilibre de MC2, tous nœuds de Reynolds confondus. C'est **le domaine du
problème dans l'espace des polaires**.
""")

code(r"""
grid = np.arange(tables["alpha_grid"][0], tables["alpha_grid"][1] + 1e-9, tables["alpha_grid"][2])
order = cells.drop_duplicates("node").sort_values(["twa", "tws"])
labels = [f"node {int(n)}: {a:.0f} / {s:.1f}" for n, a, s in zip(order["node"], order["twa"], order["tws"])]
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03,
                    subplot_titles=("CL cells read (NP-LLT and post-processing)", "CD and CM cells read (post-processing)"))
for col, columns in enumerate((["cl"], ["cd", "cm"])):
    read = cells[cells["column"].isin(columns)].groupby(["node", "alpha"])["panels"].sum().unstack().reindex(index=order["node"], columns=grid)
    fig.add_heatmap(z=read.to_numpy(), x=grid, y=labels, colorscale="Viridis", showscale=col == 0, colorbar=dict(title="panel reads"),
                    row=1, col=col + 1)
fig.update_xaxes(title_text="alpha of the grid [deg]")
fig.update_layout(height=900, title="The cells of MC2's polar tables read at its equilibrium, node by node (blank: not read)")
show(fig)
n_cells = 3 * len(tables["re_nodes"]) * tables["n_alpha"][0]
read_any = cells.drop_duplicates(["re_node", "alpha_index", "column"])
print(f"cells read at one node or more: {len(read_any)} of {n_cells} "
      f"({100 * len(read_any) / n_cells:.0f} %); alpha read: {cells['alpha'].min():g} to {cells['alpha'].max():g} deg")
display(read_any.groupby("column")["alpha"].agg(["min", "max", "count"]).rename(columns={"count": "cells (both Re nodes)"}))
""")

md(r"""
**Ce que ça dit.** Hors de la bande d'incidences lues, la polaire peut être n'importe quoi (pourvu que la branche
monotone reste la même) : le gain sur le profil n'en dépend pas. Toute recherche de section ne contrôle en réalité
que ces cases. C'est ici que les lois des derniers jours prennent un sens exact : $\alpha_0$ et la position des
équilibres disent **où** sont les cases lues.

**Limite.** La carte est celle de MC2. Pour une autre section, les incidences lues se déplacent (c'est ce que
mesure $\alpha_0$) ; la carte se recalcule de la même façon.

## 3. La dérivée exacte du maillon VPP

**Le théorème de l'enveloppe.** Le VPP résout : maximiser $V$ sous $\psi(x, q) = 0$ (les 6 équations d'équilibre,
$x$ les 7 inconnues, $q$ un décalage ajouté aux 6 coefficients du foil). À une solution $x^\star$, les
multiplicateurs $\lambda$ vérifient $J_x^\top\lambda = -\nabla_x(-V)$ sur les inconnues libres (pas sur une borne),
et la dérivée de la vitesse optimale est

$$\frac{dV^\star}{dq_k} = -\lambda^\top\,\frac{\partial \psi}{\partial q_k}.$$

C'est **exact** au premier ordre, sans nouvelle résolution. $J_x$ et $\partial\psi/\partial q$ viennent de CasADi
(les résidus de MDS écrits par Antoine), avec le foil de MC2 écrit lui aussi en symboles.

**La vérification.** Différences finies **centrées** sur la vitesse résolue, avec deux pas (le pas de cosa et son
quart) : si les deux pas donnent la même valeur et qu'elle égale celle des multiplicateurs, la dérivée exacte est
juste.
""")

code(r"""
ok = multipliers.dropna(subset=["dV_dq_exact"])
print(f"{ok['node'].nunique()} nodes solved (of {multipliers['node'].nunique()}); the residuals written in CasADi against "
      f"the engine of MDS, same foil: largest gap {multipliers['engine_vs_casadi_residual'].max():.1e}; "
      f"speed against the profile file: largest gap {np.abs(ok['speed'] - ok['speed_profile_file']).max():.1e} kt")
print(f"KKT residual (stationarity on the free unknowns): largest {ok['kkt_residual'].max():.1e}; "
      f"multipliers unique at every node: {bool(ok['unique'].all())}; unknowns on a bound: "
      + ", ".join(f"{v} ({n})" for v, n in ok.drop_duplicates('node')['on_bound'].fillna('none').value_counts().items()))
ok = ok.assign(**{"gap, step 1 [%]": 100 * (ok["dV_dq_fd_step1"] - ok["dV_dq_exact"]) / ok["dV_dq_exact"].abs(),
                  "gap, step 1/4 [%]": 100 * (ok["dV_dq_fd_step0.25"] - ok["dV_dq_exact"]) / ok["dV_dq_exact"].abs()})
display(ok.groupby("coefficient")[["dV_dq_exact", "gap, step 1 [%]", "gap, step 1/4 [%]"]]
        .agg({"dV_dq_exact": ["min", "max"], "gap, step 1 [%]": lambda g: g.abs().max(), "gap, step 1/4 [%]": lambda g: g.abs().max()})
        .round(4))

fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                    subplot_titles=("Finite differences against multipliers, every node and coefficient", "Gap of the finite differences [%]"))
for k, name in enumerate(ok["coefficient"].unique()):
    mine = ok[ok["coefficient"] == name]
    fig.add_scatter(x=mine["dV_dq_exact"], y=mine["dV_dq_fd_step0.25"], mode="markers", name=name, legendgroup=name,
                    text=[f"node {int(n)}" for n in mine["node"]], row=1, col=1)
    fig.add_box(y=mine["gap, step 1/4 [%]"].abs(), name=name, legendgroup=name, showlegend=False, boxpoints="all", row=1, col=2)
lim = [ok["dV_dq_exact"].min(), ok["dV_dq_exact"].max()]
fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color="black", dash="dot"), name="equal", row=1, col=1)
fig.update_xaxes(title_text="dV/dq by the multipliers [kt per unit coefficient]", row=1, col=1)
fig.update_yaxes(title_text="dV/dq by finite differences (step 1/4)", row=1, col=1)
fig.update_yaxes(type="log", title_text="|gap| [%]", row=1, col=2)
fig.update_layout(height=520, legend=dict(orientation="h", y=-0.2), title="The exact derivative of the VPP link")
show(fig)
""")

md(r"""
**Comment lire.** À gauche, chaque point est un couple (nœud, coefficient) : sur la diagonale, les différences finies
retrouvent la dérivée exacte. À droite, l'écart relatif. Un écart qui baisse quand le pas baisse (pas 1, puis 1/4)
est l'erreur des différences finies elles-mêmes, pas celle des multiplicateurs.

## 4. Les maillons NeuralFoil et NP-LLT, et la dérivée de toute la chaîne

**NeuralFoil.** Les cases $P$ (CL, CD, CM aux 49 incidences et aux 2 nœuds de Reynolds) sont une fonction lisse des 16
poids de Kulfan : NeuralFoil est un réseau de neurones écrit en `aerosandbox.numpy`, que CasADi dérive exactement. Avec
$w = w_{MC2} + B_z\,\Delta z$ (exact), $\;dP/dz = (dP/dw)\,B_z$.

**NP-LLT : le théorème des fonctions implicites.** À une attitude, les circulations $G$ vérifient
$R(G, P) = 2\lVert w(G)\rVert G - C_L(\alpha(G), P) = 0$. En différentiant cette identité :

$$J\,dG = \left.\frac{\partial C_L}{\partial P}\right|_{\alpha}dP \qquad\Rightarrow\qquad dG = J^{-1}\left.\frac{\partial C_L}{\partial P}\right|_{\alpha}dP,$$

avec $J = \partial R/\partial G$, le **Jacobien analytique** que le Newton de bdfoil_v1 calcule déjà
(`kernels.residual_jacobian`). $\partial C_L/\partial P$ à $\alpha$ fixé est connu exactement : la lecture est
linéaire dans chaque segment de la grille (poids $1-t$ et $t$ des deux cases du segment, poids des deux nœuds de
Reynolds). Puis, sans approximation :

- forces de Kutta-Joukowski $\mathbf F_i = 2q\,G_i\,dA_i\,\mathbf w_i$ : $d\mathbf F_i = 2q\,dA_i\,(dG_i\,\mathbf w_i + G_i\,d\mathbf w_i)$, $\;d\mathbf w_i = \big(\sum_j \mathbf v_{ij}\,dG_j\big)\times\boldsymbol\zeta_i$ ;
- couples de section : $c_m$ lu à $(c_l, Re)$, dérivé par la case de $c_m$ **et** par le déplacement de $c_l$ (qui change la position de la lecture) ;
- traînée visqueuse : $c_d$ lu à $(c_l, Re)$, de même.

Chaque lecture linéaire par morceaux est dérivée **dans son segment** : c'est exact tant qu'aucune lecture ne tombe
sur un nœud de grille (là, la dérivée à gauche et à droite diffèrent ; aucune n'y tombe ici).

**La surface de réponse** est linéaire en ses 125 valeurs : sa dérivée est celle des 125 efforts, exactement.

**Le VPP.** Par le théorème de l'enveloppe, la vitesse d'un nœud ne dépend au premier ordre que des efforts à
l'attitude d'équilibre : $dV/dz = (dV/dq)\cdot dS/dz\,(a^\star)$, avec les multiplicateurs de la partie 3. Le gain
sur les nœuds à un équilibre est $\sum_c w_c V_c$, sa dérivée $\sum_c w_c\,dV_c/dz$.

**La vérification de bout en bout.** Différences finies **centrées de toute la chaîne** : pour chaque score, la
section $z \pm h\,e_k$ repasse par le code aux 125 attitudes, la surface, et le VPP à tous les nœuds ; deux pas $h$.
""")

code(r"""
checks = json.loads((st.OUT / "chain_derivatives_checks.json").read_text())
fd = pd.read_csv(st.OUT / "chain_gradient_fd.csv")
print(f"NeuralFoil written in CasADi, against the tables of bdfoil_v1: {checks['neuralfoil_casadi_vs_tables']:.1e}")
print(f"the 6 coefficients + Cdvisc rebuilt from the captured NP-LLT state, against the code: {checks['reconstruction_vs_code']:.1e} "
      f"(the code run again against the stored efforts: {checks['code_vs_stored_efforts']:.1e})")
table = fd.pivot_table(index="score", columns="step", values="fd")
table.columns = [f"finite differences, h = {h:g}" for h in table.columns]
table.insert(0, "exact", np.array(checks["gradient"]))
for column in table.columns[1:]:
    table[column.replace("finite differences", "gap [%]")] = 100 * (table[column] - table["exact"]) / np.abs(table["exact"]).max()
print("gradient of the gain on the single-equilibrium nodes [kt per score unit], exact against finite differences of the whole chain "
      "(gap in % of the largest component):")
display(table.round(6))

fig = go.Figure()
fig.add_bar(x=[f"z{k}" for k in table.index], y=table["exact"], name="exact (multipliers x NP-LLT x NeuralFoil)", marker_color="seagreen")
for column, colour in zip([c for c in table.columns if c.startswith("finite")], ["black", "grey"]):
    fig.add_scatter(x=[f"z{k}" for k in table.index], y=table[column], mode="markers", marker=dict(size=10, color=colour, symbol="x"), name=column)
fig.update_layout(height=450, yaxis_title="d gain / d score [kt per unit]", legend=dict(orientation="h", y=-0.2),
                  title="The exact gradient of the gain against finite differences of the whole chain")
show(fig)
""")

md(r"""
**Comment lire.** Les barres sont la dérivée exacte ; les croix, les différences finies de toute la chaîne. Si les
deux pas donnent la même valeur et qu'elle tombe sur la barre, la dérivée exacte est juste, maillon compris.

**Pourquoi l'écart ne diminue pas avec le pas.** Deux effets du **code**, qu'on sépare ci-dessous :

1. *Le maillon NP-LLT seul.* Les cases des tables sont bougées **en mémoire** le long de la vraie direction
   $dP/dz_k$ (pas de fichier, pas de VPP), le code résout à nouveau, différences finies centrées à trois pas. Au pas
   $10^{-2}$, quelques panneaux changent de segment de la grille (les angles vifs de la lecture linéaire) ; aux pas
   plus petits, l'écart tombe à l'arrondi machine : la dérivée du théorème des fonctions implicites est **exacte**.
2. *Le fichier `.xf`.* La section est écrite avec 8 décimales et bdfoil_v1 réajuste ses poids de Kulfan : ce que
   NeuralFoil voit est nos poids **plus un arrondi** qui saute d'un point au voisin. Ce bruit, divisé par $2h$, est ce
   qui limite les différences finies de toute la chaîne aux petits pas.
""")

code(r"""
link = pd.read_csv(st.OUT / "npllt_link_check.csv")
summary = link.assign(abs_gap=link["relative_gap"].abs()).pivot_table(index=["attitude", "score"], columns="step", values="abs_gap", aggfunc="max")
summary.columns = [f"largest relative gap, step {h:g}" for h in summary.columns]
print("the NP-LLT link alone (cells moved in memory along dP/dz_k), finite differences against the implicit function theorem, "
      "largest over the 6 coefficients and Cdvisc:")
display(summary.style.format("{:.1e}"))
noise = pd.read_csv(st.OUT / "xf_rounding_noise.csv")
gaps = noise[[c for c in noise if c.startswith("refit_minus")]]
fig = go.Figure()
for column in gaps.columns[:8]:
    fig.add_scatter(x=noise["s"], y=gaps[column], mode="lines+markers", name=column.replace("refit_minus_", "weight "))
fig.update_layout(height=420, xaxis_title="s (section z0 + s e_0)", yaxis_title="weight seen by NeuralFoil - our weight",
                  legend=dict(orientation="h", y=-0.25), title="The rounding of the .xf file: what NeuralFoil sees is our section plus a non-smooth rounding")
show(fig)
print(f"largest gap {np.abs(gaps.to_numpy()).max():.1e}; largest jump between neighbouring points {np.abs(np.diff(gaps.to_numpy(), axis=0)).max():.1e}")
""")

md(r"""
**Ce que ça dit.** La dérivée calculée est celle de la chaîne **sans** cet arrondi : c'est la dérivée exacte de la
chaîne mathématique. La chaîne du code, elle, porte en plus un bruit d'environ $10^{-6}$ sur les poids, sans effet
physique (quelques $10^{-8}$ nœud sur le gain), mais qui la rend non dérivable à cette échelle. Pour l'enlever, il
suffirait de donner à NeuralFoil les poids de Kulfan directement au lieu d'un fichier de coordonnées : c'est un
changement du pipeline, à décider.

**Ce que ça apporte.** Une évaluation de la chaîne (125 calculs aéro et le VPP aux nœuds) donne maintenant le gain
**et** son gradient exact par rapport aux 10 scores, pour le coût d'environ 125 solutions linéaires de plus. Une
différence finie en demandait 20 évaluations complètes.

**Ce qui reste hors de cette dérivée.** La cavitation (Cpmin à $c_l$ fixé : NeuralFoil n'en donne pas dans
bdfoil_v1, nos recherches le prennent dans XFOIL), le nombre de Reynolds fixe, la rigidité du foil, et les nœuds à
plusieurs équilibres.
""")

md(r"""
## 5. Ce que le gain demande à la polaire : la sensibilité exacte à chaque case

**La question.** De combien le gain change-t-il si **une seule case** des tables (le $c_l$, le $c_d$ ou le $c_m$ à
une incidence de la grille) change d'une unité, tout le reste fixé ? C'est la dérivée exacte
$\partial\,\text{gain}/\partial P_c$, assemblée avec les maillons de la partie 4 : NP-LLT (fonctions implicites) aux
125 attitudes de la surface, la surface (linéaire), le VPP (multiplicateurs) à l'équilibre de chaque nœud.
NeuralFoil et la description de la section n'y entrent pas : la carte vaut pour toute section dont les tables restent
proches de celles de MC2.

**Comment lire une case.** Une case est un point de la grille (pas de 0,5°) ; la lecture linéaire étend son effet
sur $\pm0{,}5°$ autour de lui. Les deux nœuds de Reynolds sont additionnés : c'est la dérivée quand la case bouge de la
même quantité aux deux nœuds. Les cases de $c_d$ et de $c_m$ sont lues **à $c_l$ donné** (post-traitement) : leur
incidence est celle de la case de $c_l$ qui leur correspond.

**Les vérifications.** (1) La carte, multipliée par $dP/dz_k$ (NeuralFoil), doit redonner le gradient de la partie 4.
(2) La partie suivante vérifie un assemblage de la carte par des différences finies de toute la chaîne.
""")

code(r"""
sens = pd.read_csv(st.OUT / "polar_sensitivity.csv")
slide = json.loads((st.OUT / "polar_slide.json").read_text())
print(f"check: the map along dP/dz_k against the gradient of part 4, largest relative gap over nodes and scores: {slide['reassembly_gap']:.1e}")
COLS = ("cl", "cd", "cm")
by_alpha = sens.groupby(["node", "twa", "tws", "weight", "column", "alpha"], as_index=False)["dV_dP"].sum()   # both Reynolds nodes
gain = by_alpha.assign(g=by_alpha["weight"] * by_alpha["dV_dP"]).groupby(["column", "alpha"])["g"].sum().unstack(0)
live = gain.index[(gain.abs() > 0).any(axis=1)]
lo, hi = live.min() - 0.5, live.max() + 0.5
band = cells["alpha"].min(), cells["alpha"].max()                 # read at the equilibria (part 2)

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=[f"d gain / d {c.upper()} of one cell [kt per unit]" for c in COLS])
for r, c in enumerate(COLS, start=1):
    y = gain[c]
    fig.add_bar(x=gain.index, y=y, marker_color=np.where(y >= 0, "#2166ac", "#b2182b"), showlegend=False,
                hovertemplate="alpha %{x} deg: %{y:.3g} kt<extra></extra>", row=r, col=1)
    fig.add_vrect(x0=band[0], x1=band[1], fillcolor="grey", opacity=0.12, line_width=0, row=r, col=1)
fig.update_xaxes(range=[lo, hi])
fig.update_xaxes(title_text="alpha of the cell [deg] (grey: alpha read at the equilibria)", row=3, col=1)
fig.update_layout(height=760, title="What the gain asks of MC2's polar: exact derivative cell by cell (blue: the gain rises with the cell)")
show(fig)
display(gain.loc[lo:hi].T.abs().idxmax(axis=1).rename("alpha of the largest cell").to_frame()
        .assign(**{"largest |d gain / d cell| [kt]": gain.loc[lo:hi].abs().max()}))
""")

md(r"""
**Ce que ça montre (MC2, profil v2).**

- Le gain ne dépend que des cases entre −6° et +7,5°, et 92 à 96 % de sa sensibilité (somme des valeurs absolues)
  tombe dans la bande −4° à +3° lue aux équilibres. Le reste de la polaire ne compte pas.
- Les cases les plus sensibles sont entre −3,5° et 0° (maximum à −0,5° pour $c_l$ et $c_d$, à −3° pour $c_m$). Là, le
  signe est **négatif** : plus de $c_l$ à ces incidences fait baisser le gain pondéré. Entre +0,5° et +2,5°, plus de
  $c_l$ le fait monter.
- Les trois colonnes ont des profils semblables : une case de $c_l$ est aussi l'abscisse où $c_d$ et $c_m$ sont lus,
  donc les colonnes ne sont pas indépendantes. Leurs tailles, par unité, ne se comparent pas : la comparaison est
  faite plus bas, à l'échelle d'un changement de section.

**Condition par condition.** La même dérivée, pour la vitesse de chaque nœud du profil (non pondérée), en
ordonnée par TWA puis TWS. Rouge : la vitesse baisse quand la case augmente ; bleu : elle monte ; blanc : la case ne
compte pas.
""")

code(r"""
order = by_alpha.drop_duplicates("node").sort_values(["twa", "tws"])
labels = [f"node {int(n)}: {a:.0f} / {s:.1f}" for n, a, s in zip(order["node"], order["twa"], order["tws"])]
fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.09,
                    subplot_titles=[f"dV / d {c.upper()} of one cell [kt per unit]" for c in COLS])
for k, c in enumerate(COLS):
    z = by_alpha[by_alpha["column"] == c].pivot(index="node", columns="alpha", values="dV_dP").reindex(order["node"])
    z = z.loc[:, (z.columns >= lo) & (z.columns <= hi)]
    m = float(np.abs(z.to_numpy()).max()) or 1.0
    end = fig.layout[f"xaxis{k + 1 if k else ''}"].domain[1]
    fig.add_heatmap(z=z.to_numpy(), x=z.columns, y=labels, colorscale="RdBu", zmid=0, zmin=-m, zmax=m,
                    colorbar=dict(x=end + 0.005, thickness=10, len=0.9), hovertemplate="%{y}, alpha %{x}: %{z:.3g} kt<extra></extra>",
                    row=1, col=k + 1)
fig.update_xaxes(title_text="alpha of the cell [deg]")
fig.update_yaxes(title_text="node: TWA [deg] / TWS [kt]", row=1, col=1)
fig.update_layout(height=900, title="The speed of each node against each cell of the polar (single-equilibrium nodes)")
show(fig)
""")

md(r"""
**Ce que ça montre.** Les conditions ne demandent pas la même chose à la polaire.

- Aux nœuds de travers et de largue (TWA > 60°), la vitesse baisse quand $c_l$ augmente entre −3,5° et −0,5° (jusqu'à
  −5,9 kt par unité de $c_l$ à −0,5°) et monte entre +0,5° et +2,5°.
- Aux nœuds de près (TWA < 50°), c'est en partie l'inverse : la vitesse monte avec $c_l$ entre −0,5° et 0° (jusqu'à
  +1,45 kt par unité).

Le gain pondéré de la figure précédente est le bilan de ces demandes opposées : il dépend des poids du profil.

**Quelles composantes pèsent le plus ?** Une unité de $c_l$ et une unité de $c_d$ n'ont pas la même taille : la
carte seule ne permet pas de les comparer. L'échelle commune est le **changement de la section**. Quand la section
bouge le long du score $z_k$, toutes les cases bougent de $dP_c/dz_k$ (NeuralFoil, par CasADi), et la dérivée du gain
se répartit **exactement** entre elles :

$$\frac{d\,\text{gain}}{dz_k} = \underbrace{\sum_{c\,\in\,c_l}\frac{\partial\,\text{gain}}{\partial P_c}\frac{dP_c}{dz_k}}_{\text{part de } c_l}
+ \underbrace{\sum_{c\,\in\,c_d}\cdots}_{\text{part de } c_d} + \underbrace{\sum_{c\,\in\,c_m}\cdots}_{\text{part de } c_m}.$$

Les parts peuvent avoir des signes opposés : un changement de section peut faire gagner par la portance et perdre par
la traînée.
""")

code(r"""
nf = np.load(st.OUT / "polar_neuralfoil.npz")
n_re, n_alpha = len(nf["re_nodes"]), len(nf["alpha"])
n_cells = 3 * n_re * n_alpha
first = sens.iloc[:n_cells]                                       # the cells of one node, in the order of the npz
assert (first["column"].to_numpy().reshape(3, -1)[:, 0] == np.array(COLS)).all()
assert np.allclose(first["alpha"].to_numpy().reshape(3, n_re, n_alpha)[0, 0], nf["alpha"])
g = (sens["weight"].to_numpy()[::n_cells] @ sens["dV_dP"].to_numpy().reshape(-1, n_cells)).reshape(3, n_re, n_alpha)
parts = np.einsum("cja,zcja->zc", g, nf["dP_dz"])                 # (10 scores, cl / cd / cm)
gradient = np.array(json.loads((st.OUT / "chain_derivatives_checks.json").read_text())["gradient"])
print(f"check: the three parts add up to the gradient of part 4, largest relative gap {np.abs(parts.sum(axis=1) - gradient).max() / np.abs(gradient).max():.1e}")
PALETTE = {"cl": "#257de0", "cd": "#f47230", "cm": "#00b894"}

fig = go.Figure()
scores = [f"z{k}" for k in range(len(gradient))]
for c in COLS:
    fig.add_bar(x=scores, y=parts[:, COLS.index(c)], name=f"part of {c.upper()}", marker_color=PALETTE[c],
                hovertemplate="%{x}: %{y:+.4f} kt<extra>" + c.upper() + "</extra>")
fig.add_scatter(x=scores, y=gradient, mode="markers", marker=dict(symbol="diamond", size=10, color="black"), name="gradient (sum)")
fig.update_layout(barmode="relative", height=480, yaxis_title="d gain / d score [kt per unit]", legend=dict(orientation="h", y=-0.2),
                  title="Which part of the polar makes each component of the gradient (exact split)")
show(fig)
display(pd.DataFrame(parts, index=scores, columns=[f"part of {c.upper()}" for c in COLS]).assign(gradient=gradient).round(5))
""")

md(r"""
**Ce que ça montre.**

- Pour 9 des 10 scores, la part de $c_l$ est la plus grande. Seul $z_1$ agit surtout par la traînée (−0,018 sur
  −0,022 kt par unité).
- À MC2, sur ces nœuds, un changement de section agit donc sur le gain surtout **par sa courbe de portance**, beaucoup
  moins par sa traînée ou son moment.

**Où dans la polaire, le long de la meilleure direction.** La direction de plus forte pente dans l'espace des scores
est $d = \nabla\text{gain}/\lVert\nabla\text{gain}\rVert$ (chaque score compté à la même échelle). Le long de $d$, le
gain monte de $\lVert\nabla\text{gain}\rVert$ par unité, et cette pente se répartit exactement entre les cases :
$\sum_c \frac{\partial\,\text{gain}}{\partial P_c}\,(\nabla_z P_c\cdot d)$. La figure montre cette répartition par
incidence, pour $c_l$, $c_d$ et $c_m$ (les deux nœuds de Reynolds additionnés).
""")

code(r"""
d = gradient / np.linalg.norm(gradient)
along = (g * np.einsum("zcja,z->cja", nf["dP_dz"], d)).sum(axis=1)   # (3, n_alpha)
print(f"slope along d: {np.linalg.norm(gradient):.4f} kt per unit; sum of the cells: {along.sum():.4f}; "
      + ", ".join(f"{c.upper()}: {along[k].sum():+.4f}" for k, c in enumerate(COLS)))
moved = np.einsum("zcja,z->cja", nf["dP_dz"], d)[0][:, (nf["alpha"] >= band[0]) & (nf["alpha"] <= band[1])]
print(f"along d, the CL cells read at the equilibria change by {moved.min():+.4f} to {moved.max():+.4f} per unit (both Reynolds nodes)")
keep = (nf["alpha"] >= lo) & (nf["alpha"] <= hi)
fig = go.Figure()
for k, c in enumerate(COLS):
    fig.add_scatter(x=nf["alpha"][keep], y=along[k][keep], mode="lines+markers", name=c.upper(), line=dict(color=PALETTE[c], width=2),
                    marker=dict(size=8), hovertemplate="alpha %{x} deg: %{y:+.4f} kt<extra>" + c.upper() + "</extra>")
fig.add_vrect(x0=band[0], x1=band[1], fillcolor="grey", opacity=0.12, line_width=0)
fig.add_hline(y=0, line_color="grey", line_width=1)
fig.update_layout(height=460, xaxis_title="alpha of the cell [deg] (grey: alpha read at the equilibria)",
                  yaxis_title="share of the slope [kt per unit]", legend=dict(orientation="h", y=-0.25),
                  title="Along the steepest direction: where in the polar the gain comes from")
show(fig)
""")

md(r"""
**Ce que ça montre.**

- Le long de la meilleure direction, $c_l$ porte 93 % de la pente, $c_d$ 9 % et $c_m$ −2 %.
- La pente vient des cases de $c_l$ entre −3,5° et 0°. Ce sont les incidences où le gain baisse quand $c_l$ monte, et
  la meilleure direction fait justement **baisser** $c_l$ : de 0,097 à 0,099 par unité, presque uniformément sur toute
  la bande lue (ligne imprimée ci-dessus).
- Une courbe de portance qui descend uniformément est une courbe qui glisse en $\alpha$ : son $\alpha_0$ monte.
  La partie 5 b mesure ce glissement seul, exactement.
- Limite : cette direction dépend de l'échelle des scores (chacun compté à la même échelle). La répartition par score,
  au-dessus, n'a pas cette limite.

## 5 b. Le glissement de toute la polaire : la part exacte de $\alpha_0$

**L'opération.** On remplace la polaire $P(\alpha)$ par $P(\alpha - s)$ : toute la courbe glisse de $s$ en incidence.
Son angle de portance nulle devient $\alpha_0 + s$, et **rien d'autre ne change** : la pente de portance, $c_d(c_l)$ et
$c_m(c_l)$ restent les mêmes. Géométriquement, c'est la même section tournée de $s$, bord d'attaque vers le bas,
sur le foil (un autre calage).

**Pourquoi c'est utile.** Dans notre espace de recherche (poids de Kulfan, repère de la corde), une section ne peut pas
changer son $\alpha_0$ sans changer sa forme. Ce glissement isole **exactement** la part de $\alpha_0$, sans
hypothèse :

$$\frac{d\,\text{gain}}{d\alpha_0}\bigg|_{\text{forme fixée}} = -\sum_c \frac{\partial\,\text{gain}}{\partial P_c}\,\frac{\partial P_c}{\partial\alpha},$$

avec $\partial P/\partial\alpha$ donné par CasADi (NeuralFoil est lisse en $\alpha$).

**La vérification.** Différences finies centrées de **toute** la chaîne : les cases sont remplacées en mémoire par
NeuralFoil à $\alpha_i \mp h$ (aucun fichier `.xf`, donc aucun bruit d'arrondi), le code repasse aux 125 attitudes,
la surface est reconstruite et le VPP résout chaque nœud ; deux pas $h$.
""")

code(r"""
s = pd.DataFrame({"node": slide["nodes"], "weight": slide["weight"], "exact": slide["dV_dalpha0_exact"],
                  **{f"finite differences, h = {h} deg": v for h, v in slide["fd"].items()}})
s = s.merge(order[["node", "twa", "tws"]], on="node").sort_values(["twa", "tws"])
print(f"speeds with the tables against part 3: largest gap {slide['speed_gap']:.1e} kt")
print(f"d gain / d alpha0 at fixed shape: exact {slide['gain_dalpha0_exact']:+.6f} kt per deg; finite differences of the whole chain: "
      + ", ".join(f"h = {h} deg: {v:+.6f}" for h, v in slide["gain_fd"].items()))
fd_cols = [c for c in s.columns if c.startswith("finite")]
print("largest gap node by node, in % of the largest |exact|: "
      + ", ".join(f"{c[-12:]}: {100 * np.nanmax(np.abs(s[c] - s['exact'])) / np.abs(s['exact']).max():.2g} %" for c in fd_cols))
x = [f"{a:.0f} / {t:.1f} (n{int(n)})" for n, a, t in zip(s["node"], s["twa"], s["tws"])]
fig = go.Figure()
fig.add_bar(x=x, y=s["exact"], name="exact", marker_color="seagreen")
for c, colour in zip(fd_cols, ["black", "grey"]):
    fig.add_scatter(x=x, y=s[c], mode="markers", marker=dict(size=9, color=colour, symbol="x"), name=c)
fig.update_layout(height=540, yaxis_title="dV / d alpha0 at fixed shape [kt per deg]", xaxis_tickangle=-60,
                  xaxis_title="TWA [deg] / TWS [kt] (node)", legend=dict(orientation="h", y=1.0, yanchor="bottom"), title="The speed of each node when the whole polar slides (alpha0 + s), exact against finite differences")
show(fig)
""")

md(r"""
**Ce que ça montre.**

- La dérivée exacte est juste : les différences finies de toute la chaîne la retrouvent à 0,0006 % près au pas 0,01°
  et à 0,0002 % au pas 0,0025°, nœud par nœud.
- À forme fixée, monter $\alpha_0$ de MC2 fait monter le gain pondéré de **+0,189 kt par degré**.
- Le signe change avec la condition. La dérivée est négative aux nœuds de près à TWS ≥ 9,5 kt (TWA 32-45° : de −0,001
  à −0,17 kt par degré) et positive au travers et au largue, surtout à TWS 12-15 kt (TWA 68-110° : +0,6 à +1,5 kt
  par degré). Le meilleur $\alpha_0$ est donc un compromis entre conditions, fixé par les poids du profil.

## Bilan de la partie 5

- Le gain ne voit que la bande de la polaire lue aux équilibres (−4° à +3° pour MC2).
- À l'échelle d'un changement de section, le gain dépend surtout de la **courbe de portance** : 93 % de la pente la
  plus forte. La meilleure direction locale est presque un glissement uniforme de cette courbe, donc une montée de
  $\alpha_0$.
- La part de $\alpha_0$ seul se calcule exactement, sans approximation, avec des signes opposés au près et au largue.

**Limites.** MC2 seulement ; foil rigide ; Reynolds fixe ; 36 nœuds à un seul équilibre ; poids du profil v2 ;
cavitation non incluse (contrainte non active aux meilleures sections de la montée du 03/12, marge XFOIL +2,7).

## 6. Le gradient exact par rapport à la section, et la meilleure direction géométrique

**Le gradient dans les 16 poids de Kulfan.** La correspondance section $\to$ polaire au premier ordre est la dérivée
de NeuralFoil, $J = dP/dw$ (294 cases $\times$ 16 poids, par CasADi) : $\Delta P = J\,\Delta w$. Elle est linéaire
et ne contient aucun choix. On n'a pas besoin de l'inverser : la transposée ramène la demande du gain vers la section,

$$g_w = J^\top\,\frac{\partial\,\text{gain}}{\partial P},$$

avec la carte de la partie 5. C'est le gradient exact par rapport aux 16 poids, sans la PCA.

**La taille d'un changement de section.** Pour choisir une direction, il faut mesurer un changement de section. On
prend une mesure **géométrique** : le déplacement quadratique moyen des deux faces,

$$\lVert\Delta w\rVert^2 = \frac12\int_0^1\left(\Delta y_{ext}^2 + \Delta y_{int}^2\right)dx = \Delta w^\top M\,\Delta w,$$

exprimé en millimètres (corde de 700 mm). En Kulfan, $\Delta y = C(x)\sum_i \Delta w_i B_i(x)$, donc $M$ est une
matrice exacte (intégrale de polynômes, calculée par Gauss-Legendre sans erreur).

**La meilleure direction** est alors $d = M^{-1}g_w/s$, avec $s = \sqrt{g_w^\top M^{-1}g_w}$ : le gain monte de $s$
par millimètre de surface déplacée, et aucune autre direction ne fait mieux. Elle ne dépend pas de la façon de décrire
les sections : avec d'autres variables $w = T u$ décrivant les mêmes sections, on retrouve la même forme.

**La part de $\alpha_0$.** L'$\alpha_0$ de ce dossier (théorie des profils minces, `outils_sections.alpha0_of`) est
**linéaire** en $w$ : son gradient $a$ est exact. Dans la même mesure, la direction qui change le plus $\alpha_0$ par
millimètre est $M^{-1}a$, et le cosinus $\cos\theta = g_w^\top M^{-1}a/(s\,\lVert a\rVert)$ partage exactement la
pente : $s\cos\theta$ vient de $\alpha_0$, $s\sin\theta$ vient du reste de la forme, à $\alpha_0$ fixé.

**Pas encore ici :** les contraintes (Ixx/v, bord d'attaque, cavitation). Elles viennent à l'étape suivante.

**La vérification.** Différences finies centrées de **toute** la chaîne le long de $d$ (la section repasse par le
fichier `.xf`, le code aux 125 attitudes, la surface et le VPP à chaque nœud), deux pas.
""")

code(r"""
sd = json.loads((st.OUT / "section_direction.json").read_text())
shapes = np.load(st.OUT / "section_direction.npz")
print(f"metric M (Gauss-Legendre) against a 2001-point trapezoid: {sd['metric_gap']:.1e}; "
      f"B_z g_w against the gradient in the scores of part 4: {sd['scores_gap']:.1e}; alpha0 linear in w to {sd['alpha0_linearity_gap']:.1e} deg")
print(f"steepest slope: {sd['steepest_kt_per_mm']:.5f} kt per mm rms; finite differences of the whole chain: "
      + ", ".join(f"step {h} mm: {v:.5f}" for h, v in sd["fd_kt_per_mm"].items()))
split = pd.DataFrame({"kt per mm": [sd["steepest_kt_per_mm"], sd["gain_along_alpha0_kt_per_mm"], sd["gain_at_fixed_alpha0_kt_per_mm"]]},
                     index=["steepest direction (all)", "its part through alpha0", "its part at fixed alpha0"])
split["share of the squared slope [%]"] = 100 * split["kt per mm"] ** 2 / sd["steepest_kt_per_mm"] ** 2
display(split.round(5))
print(f"cos(gain gradient, alpha0 gradient) = {sd['cosine_gain_alpha0']:.3f}; along the steepest direction alpha0 moves by "
      f"{sd['alpha0_along_steepest_deg_per_mm']:+.4f} deg per mm (at most {sd['alpha0_max_deg_per_mm']:.4f} deg per mm in any direction)")
""")

code(r"""
DIRS = {"steepest": ("steepest direction", "#257de0"), "alpha0": ("most alpha0 per mm", "#f47230"),
        "fixed_alpha0": ("steepest at fixed alpha0", "#00b894")}
n, P = len(shapes["x"]), slice(None, None, 4)                   # plot one chord point in 4 (light notebook)
x = shapes["x"][P]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                    subplot_titles=("Change of the camber line [mm per mm rms]", "Change of the thickness [mm per mm rms]"))
for key, (label, colour) in DIRS.items():
    upper, lower = shapes[f"shape_{key}"][:n][P], shapes[f"shape_{key}"][n:][P]
    for col, y in ((1, (upper + lower) / 2), (2, upper - lower)):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=colour, width=2), name=label, legendgroup=key, showlegend=col == 1,
                        hovertemplate="x/c %{x:.3f}: %{y:+.3f} mm<extra>" + label + "</extra>", row=1, col=col)
fig.add_hline(y=0, line_color="grey", line_width=1)
fig.update_xaxes(title_text="x / c")
fig.update_layout(height=430, legend=dict(orientation="h", y=-0.25), title="The three section changes, for 1 mm of rms surface displacement")
show(fig)

k = 2.0                                                          # mm rms, exaggerated to be seen
fig = go.Figure()
fig.add_scatter(x=np.r_[x, x[::-1]], y=np.r_[shapes["mc2"][P], shapes["mc2_lower"][P][::-1]], mode="lines", line=dict(color="grey", width=2), name="MC2")
for key in ("steepest", "fixed_alpha0"):
    label, colour = DIRS[key]
    upper = (shapes["mc2"] + k / 700 * shapes[f"shape_{key}"][:n])[P]
    lower = (shapes["mc2_lower"] + k / 700 * shapes[f"shape_{key}"][n:])[P]
    fig.add_scatter(x=np.r_[x, x[::-1]], y=np.r_[upper, lower[::-1]], mode="lines", line=dict(color=colour, width=2), name=f"MC2 + {k:g} mm along: {label}")
fig.update_yaxes(scaleanchor="x", title_text="y / c")
fig.update_xaxes(title_text="x / c")
fig.update_layout(height=420, legend=dict(orientation="h", y=-0.3), title=f"MC2 and a {k:g} mm rms step (exaggerated), true scale")
show(fig)
""")

code(r"""
# the polar change of each direction at the Reynolds number of the panels (linear in ln Re between the two nodes, as the code)
re_nodes = shapes["re_nodes"]
t = (np.log(st.REYNOLDS) - np.log(re_nodes[0])) / (np.log(re_nodes[1]) - np.log(re_nodes[0]))
alpha = shapes["alpha"]
keep = (alpha >= lo) & (alpha <= hi)
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=[f"change of {c.upper()} per mm rms" for c in COLS])
for key, (label, colour) in DIRS.items():
    polar = (1 - t) * shapes[f"polar_{key}"][:, 0] + t * shapes[f"polar_{key}"][:, 1]
    for r in range(3):
        fig.add_scatter(x=alpha[keep], y=polar[r][keep], mode="lines+markers", line=dict(color=colour, width=2), marker=dict(size=6),
                        name=label, legendgroup=key, showlegend=r == 0, row=r + 1, col=1)
for r in range(3):
    fig.add_vrect(x0=band[0], x1=band[1], fillcolor="grey", opacity=0.12, line_width=0, row=r + 1, col=1)
fig.update_xaxes(title_text="alpha [deg] (grey: alpha read at the equilibria)", row=3, col=1)
fig.update_layout(height=760, legend=dict(orientation="h", y=-0.12), title=f"What each section change does to the polar (NeuralFoil, Re = {st.REYNOLDS:.0e})")
show(fig)
""")

md(r"""
**Ce que ça montre (MC2, sans contraintes).**

- **Le gradient exact par rapport aux 16 poids est juste.** Les différences finies de toute la chaîne le long de $d$
  donnent 0,23881 kt/mm au pas 0,1 mm et 0,23900 au pas 0,025 mm, pour 0,23900 en exact. L'écart est divisé par 24
  quand le pas est divisé par 4 : c'est la courbure, pas une erreur de la dérivée.
- **La meilleure direction rapporte 0,239 kt par millimètre** de surface déplacée (moyenne quadratique). 96 % de sa
  pente (au carré) passe par $\alpha_0$ : $\cos\theta = 0{,}98$. À $\alpha_0$ fixé, il reste 0,047 kt/mm.
- **Sa forme.** En Kulfan, le point du bord de fuite ne bouge pas. La cambrure se creuse vers $x/c \approx 0{,}95$
  (−3,8 mm par mm), puis remonte jusqu'au bord de fuite : les derniers 5 % de corde sont **relevés**, comme un petit
  volet relevé (bord de fuite « reflex »). C'est cette pente près du bord de fuite qui fait monter $\alpha_0$. Le long
  de la corde, la cambrure **ondule** de 0,3 à 0,8 mm.
- **Sa polaire.** $c_l$ baisse d'environ 0,15 par mm, presque uniformément : c'est presque un glissement de la courbe.
  $c_m$ monte de 0,037 par mm, et $c_d$ change de moins de 0,001 par mm.
- **L'α0 géométrique et celui de NeuralFoil ne bougent pas autant.** Le long de $d$, l'$\alpha_0$ des profils minces
  monte de 2,18° par mm. La baisse de $c_l$ de NeuralFoil (0,15) correspond à environ 1,3° à sa pente de portance
  (0,115 par degré). Cette direction agit surtout au bord de fuite, où la théorie des profils minces (sans couche
  limite) peut s'écarter de NeuralFoil : c'est plausible, à confirmer. C'est à garder en tête quand on utilise la loi
  géométrique de $\alpha_0$ pour des changements près du bord de fuite.

**Ce que ça apprend sur la mesure.** La direction ne dépend pas des variables choisies, mais elle **dépend de la mesure**.
Le déplacement quadratique ne pénalise ni les ondulations ni les forts changements près du bord de fuite, et la
meilleure direction en profite. D'autres mesures géométriques existent, qui pénalisent la pente ou la courbure du
changement. Le choix de la mesure est une décision à prendre, au même titre que les contraintes de l'étape suivante.

**Limites.** MC2 seulement ; sans contraintes (épaisseur près du bord de fuite, Ixx/v, bord d'attaque, cavitation) ;
premier ordre (le pas de 2 mm de la figure est exagéré pour être visible) ; foil rigide ; Reynolds fixe.
""")

md(r"""
## 7. L'optimum sous contraintes avec le gradient exact

**Le problème.** Maximiser le gain pondéré sur toutes les conditions du profil v2 à un seul équilibre (36 nœuds), par
rapport aux 16 poids de Kulfan, sous les contraintes :

- les règles linéaires du domaine des sections : bord d'attaque, surfaces qui ne se croisent pas, boîte de Kulfan
  (6 033 règles, exactes) ;
- $I_{xx}/v \ge 1{,}00\times$ celle de MC2 (valeur et gradient exacts, même formule que cosa) ;
- la cavitation par XFOIL (règle de la recherche de nuit et de la montée du 03/12) : un pas qui la viole est refusé.

Pas de boîte des scores PCA, pas d'autre pénalité sur la forme (décidé le 04/12).

**La méthode : région de confiance.** À chaque itération, la chaîne donne le gain **et** son gradient exact (partie
6). Le pas est le meilleur changement de section dans une boule de rayon $t$ (en mm de déplacement de surface), sous
les contraintes, pour un modèle $g\cdot d - \tfrac12 d^\top B d$. La courbure $B$ est apprise des gradients
successifs (BFGS). La nouvelle section est calculée par la **vraie** chaîne, et le pas n'est gardé que si le vrai gain
monte : aucune valeur gardée ne repose sur le modèle. Le VPP repart de l'équilibre précédent de chaque nœud (il suit
sa branche) ; un saut de gîte de plus de 1° serait signalé.

Script : `results/lhs_run/exact_ascent.py`, run `results/exact_ascent_2026-12-04/`.
""")

code(r"""
RUN = st.OUT / "exact_ascent_2026-12-04"
ev = pd.read_csv(RUN / "evaluations.csv")
nd = pd.read_csv(RUN / "nodes.csv")
print("".join(open(RUN / "ascent.log", encoding="utf-8").readlines()[:2]))
path = ev[(ev["kind"] == "start") | (ev["accepted"] == True)]                                  # noqa: E712
cand = ev[ev["kind"].str.startswith("candidate") | ev["kind"].str.startswith("refused")]
fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                    subplot_titles=("Gain on the single-equilibrium nodes [kt]", "alpha0 (thin airfoil) [deg]",
                                    "Ixx / v over MC2's", "Distance from MC2 [mm rms]"))
for r, col in enumerate(["gain", "alpha0", "ixxv_ratio", "distance_mm"], start=1):
    fig.add_scatter(x=path["iteration"], y=path[col], mode="lines+markers", line=dict(color="#257de0", width=2), marker=dict(size=8),
                    name="accepted sections", legendgroup="a", showlegend=r == 1, row=r, col=1)
    refused = cand[cand["accepted"] != True]                                                     # noqa: E712
    fig.add_scatter(x=refused["iteration"], y=refused[col], mode="markers", marker=dict(size=8, symbol="x", color="#f47230"),
                    name="refused candidates", legendgroup="r", showlegend=r == 1, row=r, col=1)
fig.add_hline(y=1.0, line_dash="dot", line_color="grey", row=3, col=1)
fig.update_xaxes(title_text="iteration", row=4, col=1)
fig.update_layout(height=900, legend=dict(orientation="h", y=-0.08), title="The constrained ascent with the exact gradient")
show(fig)
cols = ["kind", "iteration", "gain", "radius_mm", "step_mm", "rho", "alpha0", "ixxv_ratio", "cav_margin", "nf_confidence_min",
        "heel_jump_max", "out_of_box", "distance_mm"]
display(ev[cols].round(4))
""")

code(r"""
final = ev.loc[path["gain"].idxmax()]
old = ev[ev["kind"] == "best of 03/12"].iloc[0]
mc2_row = ev[ev["kind"] == "start"].iloc[0]
SECT = {"MC2": (mc2_row, "grey"), "exact ascent (best)": (final, "#257de0"), "best of 03/12": (old, "#f47230")}
weights_of = lambda row: row[[f"w{j}" for j in range(16)]].to_numpy(float)
summary = pd.DataFrame({name: {"gain [kt]": row["gain"], "alpha0 [deg]": row["alpha0"], "Ixx/v over MC2": row["ixxv_ratio"],
                               "cavitation margin": row["cav_margin"], "NeuralFoil confidence (min)": row["nf_confidence_min"],
                               "distance from MC2 [mm rms]": row["distance_mm"],
                               "max thickness [% c]": 100 * st.shape_of(weights_of(row))[3].max()}
                        for name, (row, _) in SECT.items()}).T
display(summary.round(4))

fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]], vertical_spacing=0.14,
                    subplot_titles=("The sections at true scale", "Camber line [% chord]", "Thickness [% chord]"))
P = slice(None, None, 8)
for name, (row, colour) in SECT.items():
    up, lo_, camber, thick = (a[0][P] for a in st.shape_of(weights_of(row)))
    xx = st.X[P]
    fig.add_scatter(x=np.r_[xx, xx[::-1]], y=np.r_[up, lo_[::-1]], mode="lines", line=dict(color=colour, width=2), name=name,
                    legendgroup=name, row=1, col=1)
    fig.add_scatter(x=xx, y=100 * camber, mode="lines", line=dict(color=colour, width=2), name=name, legendgroup=name, showlegend=False, row=2, col=1)
    fig.add_scatter(x=xx, y=100 * thick, mode="lines", line=dict(color=colour, width=2), name=name, legendgroup=name, showlegend=False, row=2, col=2)
fig.update_yaxes(scaleanchor="x", row=1, col=1)
fig.update_xaxes(title_text="x / c")
fig.update_layout(height=760, legend=dict(orientation="h", y=-0.1), title="MC2, the optimum of the exact ascent, and the best section of 03/12")
show(fig)
""")

code(r"""
alphas = np.arange(-6.0, 8.01, 0.5)
fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=("CL", "CD", "CM"))
for name, (row, colour) in SECT.items():
    polar = st.neuralfoil_polar(weights_of(row), alphas=alphas)
    for k, c in enumerate(("CL", "CD", "CM")):
        fig.add_scatter(x=alphas, y=np.asarray(polar[c]).ravel(), mode="lines", line=dict(color=colour, width=2), name=name, legendgroup=name,
                        showlegend=k == 0, row=1, col=k + 1)
for k in range(3):
    fig.add_vrect(x0=band[0], x1=band[1], fillcolor="grey", opacity=0.12, line_width=0, row=1, col=k + 1)
fig.update_xaxes(title_text="alpha [deg]")
fig.update_layout(height=430, legend=dict(orientation="h", y=-0.25),
                  title=f"Their NeuralFoil polars (Re = {st.REYNOLDS:.0e}, the chain's; grey: alpha read at MC2's equilibria)")
show(fig)

base = nd[nd["id"] == mc2_row["id"]].set_index("node")
fig = go.Figure()
for name, (row, colour) in list(SECT.items())[1:]:
    mine = nd[nd["id"] == row["id"]].set_index("node").loc[base.index]
    label = [f"{a:.0f} / {s:.1f} (n{int(n)})" for n, a, s in zip(base.index, base["twa"], base["tws"])]
    fig.add_bar(x=label, y=mine["speed"] - base["speed"], name=name, marker_color=colour)
fig.update_layout(height=520, barmode="group", xaxis_tickangle=-60, xaxis_title="TWA [deg] / TWS [kt] (node)",
                  yaxis_title="speed - MC2's [kt]", legend=dict(orientation="h", y=1.0, yanchor="bottom"),
                  title="Speed gained at each condition, against MC2")
show(fig)
""")

md(r"""
**Ce que ça montre.**

- **La montée converge en 36 itérations, environ 27 minutes sur un seul processus**, vers +0,2257 kt. Les 36 pas ont
  tous été acceptés, sans aucun refus. Les dernières itérations ne bougent plus la section que de quelques centièmes de
  millimètre, et le modèle ne prévoit plus aucun gain dans la boule de 2 mm.
- **La raideur est la contrainte qui bloque** : $I_{xx}/v = 1{,}000$ dès l'itération 7. La cavitation est active au
  départ (MC2 définit la limite, marge 0), puis la marge monte vite à 2,6. Le VPP reste sur la même branche partout
  (saut de gîte au plus 0,13°), et aucun équilibre ne sort de la boîte de la surface.
- **α0 passe de −3,94° à −1,95°.** La section finale est à 13,0 mm de MC2, presque autant que la meilleure du 03/12
  (13,2 mm).
- **La polaire.** La courbe de portance glisse vers le bas d'environ 0,25 en $c_l$. La traînée baisse dans la bande
  lue (environ 0,0076 contre 0,0083 vers 0°). Le moment devient beaucoup moins piqueur (−0,025 contre −0,073).
- **Le gain par condition.** Il vient du travers et du largue (TWA 68-110°, TWS 12-15 kt : jusqu'à +1,9 kt). Le près à
  vent fort perd (TWA 32-45°, TWS ≥ 9,5 kt : jusqu'à −0,4 kt). C'est le compromis vu en partie 5 b, et c'est le même
  partage que la meilleure section du 03/12.
- **La confiance de NeuralFoil** descend à 0,82 au milieu de la montée, puis remonte à 0,92 à la fin. À vérifier
  avec XFOIL avant toute conclusion.

**Toutes les recherches sur le même objectif.** Les meilleures sections des autres recherches de ce dossier (nuit du
02/12, EGO dans la bande d'$\alpha_0$ du 03/12, montée du 03/12) et deux sections de COSA, recalculées sur **cet**
objectif (`results/lhs_run/compare_sections.py`). COSA avait optimisé un autre problème : 48 nœuds, la chaîne et le VPP
de l'époque, une raideur plus lâche ($I_{xx}/v \ge 0{,}90$ ou $0{,}95$). Son gain ici n'est donc pas un jugement sur
COSA.
""")

code(r"""
from IPython.display import Image
display(pd.read_csv(RUN / "sections_compared.csv").round(4))
display(Image(filename=str(RUN / "sections_compared.png")))
""")

md(r"""
**Ce que ça montre.**

- **Toutes les recherches arrivent au même α0, entre −1,97° et −1,86°**, et presque au même gain : +0,220 à +0,226 kt
  pour celles qui ont la même raideur. Leurs formes sont pourtant très différentes, surtout la cambrure : à l'avant
  pour la montée exacte, plate pour la montée et l'EGO du 03/12, à l'arrière pour COSA. La section de la nuit (15 %
  d'épaisseur, cambrure négative au milieu) est à part.
- C'est cohérent avec la partie 6 (96 % de la pente passe par α0) : **le gain dépend surtout d'α0, et peu du reste
  de la forme autour de cet α0**. Cela ressemble à une crête plate plutôt qu'à plusieurs sommets séparés. C'est un
  indice, pas une preuve.
- **La montée exacte ne trouve pas mieux que les autres** (+0,0007 kt devant la recherche de nuit). Elle y arrive
  **beaucoup plus vite** : environ 27 min sur un processus, contre une nuit sur 4 workers, ou 1,1 h sur 4 workers pour la
  montée du 03/12.

**Limites.** Foil rigide ; Reynolds fixe ; 36 nœuds à un seul équilibre ; un seul départ (MC2) ; aucune garantie
d'optimum global.

**La vérification avec XFOIL** (`results/lhs_run/xfoil_check.py`). Les mêmes sections passent par la chaîne
NPLLT × XFOIL (niveau `xfoil_llt` de cosa : même ligne portante, tables XFOIL), la surface et le VPP aux mêmes nœuds,
chaque chaîne contre son propre MC2. En haut, les polaires 2D NeuralFoil (traits pleins) et XFOIL (tirets).
""")

code(r"""
display(pd.read_csv(RUN / "xfoil_check.csv").round(4))
display(Image(filename=str(RUN / "xfoil_check.png")))
""")

md(r"""
**Ce que ça montre.**

- **Le gain de la montée exacte tient avec XFOIL** : +0,2213 kt, contre +0,2257 avec NeuralFoil. Pour MC2 et cette
  section, les polaires NeuralFoil et XFOIL se superposent presque.
- La montée et l'EGO du 03/12 tiennent aussi : +0,2189 et +0,2204 kt.
- **La section de la nuit était un artefact de NeuralFoil** : elle tombe de +0,2247 à +0,1877 kt avec XFOIL.
- **Avec XFOIL, les quatre meilleures sections tiennent en 0,005 kt** : la montée exacte, l'EGO du 03/12, la montée du
  03/12, et COSA du 09/11 (+0,2167, avec une raideur plus lâche de 0,90). C'est encore la crête d'α0.
""")

assert not TARGET.exists() or "--overwrite" in sys.argv, "the notebook exists: pass --overwrite"
nb = nbformat.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"display_name": ".venv-mds (3.10.14)", "language": "python", "name": "python3"},
                                                     "language_info": {"name": "python"}})
nbformat.write(nb, TARGET)
print(f"written {TARGET} {len(CELLS)} cells")
