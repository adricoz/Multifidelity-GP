"""
Builds benchmark_cosa.ipynb: the benchmark of COSA v2, v1 and the gradient ascent at equal cost, on the problem family of
problems.py, from the raw records of harness.py (results/<arm>/<case>/seed<s>.pkl). The notebook computes every curve
and table in its cells. French text, English code.
usage: python build_benchmark_notebook.py   then
       python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds
              --ExecutePreprocessor.timeout=-1 benchmark_cosa.ipynb
"""
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
cells = []
CONCLUSIONS = r"""
Écrites le 20/12 à 16:50 d'après les mêmes enregistrements (lecture (a), temps de codes $= B$ ; les tableaux de la
section 4 font foi). Cas complets : `two_basins`, `five_basins`, `narrow`, `deceptive`, `fail_region`,
`four_conditions` ; `k5` est complet sauf `ego` (8 graines au plus) ; `k5_small_domain` et `k10` n'ont pas été
calculés ; `v2_mixany` est partiel.

1. **v2 contre v1.** À temps de codes égal, la v2 fait au moins aussi bien que la v1 partout : bassin global 9/10
   contre 1/10 (`two_basins`), 7/10 contre 0/10 (`narrow`), 10/10 contre 1/10 (`fail_region`), 8/10 contre 0/10
   (`four_conditions`). Laisser la v1 redémarrer (`v1r`) aide à 2 scores (5/10 à 6/10) mais pas sur `narrow`,
   `deceptive`, `four_conditions`.
2. **Où la v2 perd.** Contre **l'EGO directement sur la vitesse** (`mfego`), partout : il atteint le bassin global
   10/10 sur tous les cas à 2 scores sauf `narrow` (8/10), avec des pertes médianes égales ou plus petites, et
   environ 10 s de temps hors codes par run à 2 scores (112 s sur `narrow`). À 5 scores (`k5`), la v2 n'atteint le global que 3 fois sur
   10 (perte médiane 0,061 nd). La montée avec redémarrages y parvient 8 fois sur 10 (0,007 nd) ; l'EGO, dans toutes ses graines
   terminées, mais avec plus de 2 h de temps hors codes par run. Sur `deceptive`, la v2 ne trouve le global que 5 fois
   sur 10.
3. **La montée de gradient** (niveau 1 seulement, redémarrages) trouve le bon bassin dès que le niveau 1 n'est pas
   trompeur, mais elle ne descend jamais sous le biais du niveau 1 (perte 0,003 nd à 2 scores, 0,007 nd à 5 scores).
   Elle échoue par construction sur `deceptive` (0/10). Son temps hors codes est négligeable.
4. **Le temps hors codes de la v2** est de 400 à 900 s par run à 2 scores et 2 conditions, et de 2200 à 2300 s avec
   4 conditions ou 5 scores : du même ordre que la moitié du budget de codes (4000 s).
5. **Les variantes** (mesures d'options, pas une recommandation) :
   - `v2_anylevel` aide sur `two_basins`, `five_basins`, `deceptive` et `four_conditions` (10/10, 10/10, 9/10 et
     10/10 contre 9, 8, 5 et 8), mais nuit sur `narrow` (4/10 contre 7/10) et sur `k5` (1/10 contre 3/10) ;
   - `v2_mix` (1 section évaluée sur 9 par itération est un point de remplissage) gagne une graine sur `two_basins`
     et `four_conditions` et deux sur `deceptive`, ne change rien sur `five_basins`, `fail_region` et `k5`, et en
     perd une sur `narrow` ;
   - `v2_mixany` (partiel : 10 graines sur `five_basins`, `narrow` et `deceptive` seulement) ne perd rien sur `narrow`
     (7/10 comme v2, alors que chaque variante seule y perd) ; ailleurs elle ne fait pas mieux que la meilleure des deux
     variantes seules, et elle coûte 100 à 500 s de plus de temps hors codes par run ;
   - aucune ne règle le cas à 5 scores.
6. **Ce que cela veut dire pour COSA.** Sur ce banc, rien ne montre un avantage de l'approche « modèle des efforts +
   VPP » de COSA sur une optimisation bayésienne directe de la vitesse à coût de codes égal : l'EGO-vitesse fait
   mieux, pour bien moins de calcul hors codes. Trois écarts entre ce banc et le vrai problème peuvent
   changer ce classement, dans un sens ou dans l'autre, et aucun n'est mesuré : l'attitude n'a ici qu'une inconnue
   (le lacet), contre trois sur le vrai VPP ; il y a 2 à 5 scores, contre 10 à 12, alors que le temps hors codes de
   l'EGO passe de 10 s à 2 h entre 2 et 5 scores ; une vitesse coûte ici 3 calculs par condition, contre 2 à 6 tours
   de point fixe mesurés sur les vrais codes. **Ce banc ne donne donc pas de justification de COSA face à un EGO sur
   la vitesse** : elle reste à chercher sur le vrai problème.
"""
_K2 = ["two_basins", "five_basins", "narrow", "deceptive", "fail_region", "four_conditions"]
_PER_RUN = {"v2": 7, "v2_mix": 10, "v2_anylevel": 10, "v2_mixany": 12, "ego": 1, "v1r": 12, "v1": 3.5, "ascent": 0.1}
_K10 = {"v2": 40, "v2_mix": 50, "v2_anylevel": 50, "v2_mixany": 55, "ego": 10, "v1r": 30, "v1": 10, "ascent": 0.2}
# {arm: {case: minutes per run}}, fixed before the launch (19/12 16:20) from the smoke runs (section 3)
PLANNED_MINUTES = {a: {**{c: m for c in _K2}, "k5": 2.5 * m, "k5_small_domain": 2.5 * m, "k10": _K10[a]}
                   for a, m in _PER_RUN.items()}


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbformat.v4.new_code_cell(text.strip("\n").replace("__HERE__", str(HERE))))


# ---------------------------------------------------------------------------------------------------------------------
md(r"""
# Banc d'essai de COSA : boucle v2, boucle v1 et montée de gradient, à coût égal

**La question.** Trois façons de chercher la meilleure section sont comparées sur des problèmes dont on connaît la
réponse exacte :

- la **boucle v1** de COSA (`cosa/src/vpp_optimize.py`, celle des vrais runs) ;
- la **boucle v2** (`cosa/src/loop_v2.py`, un EGO sur les sections, parties E de `verifications_boucle_cosa.ipynb`) ;
- la **montée de gradient** utilisée sur le vrai problème (`exact_ascent.py`), relancée depuis plusieurs départs.

On les compare **à coût égal** : chacune reçoit le même budget de temps de calcul, et on regarde ce qu'elle rend.

**Plan du cahier.**

1. la famille de problèmes : formules, tirages aléatoires et leurs graines, images des paysages ;
2. les trois méthodes (quatre « bras ») et le modèle de coût ;
3. le plan de calcul (cas × graines × bras) et son coût prévu ;
4. les résultats, cas par cas ;
5. le temps passé hors des codes ;
6. ce que ce banc ne montre pas.

Toutes les courbes et tous les tableaux sont calculés dans les cellules à partir des enregistrements bruts des runs
(`benchmark/results`). Les `assert` vérifient ce qui doit tenir : mêmes budgets, même évaluateur exact, mêmes problèmes.
""")
md(r"""
### Vocabulaire, une notion à la fois

- **Score de section** $z_i$ : une coordonnée de la section dans l'espace réduit (sur le vrai problème, un mode de
  l'ACP des poids de Kulfan). Une section est un point $z = (z_1,\dots,z_K)$ de la boîte $[-3, 3]^K$.
- **Vitesse vraie** $V(z)$ : la vitesse moyenne sur les conditions de vent, calculée exactement sur le banc (formule
  fermée). C'est l'« évaluateur exact », le même pour toutes les méthodes.
- **Optimum global** $z^\star$ : la section admissible de plus grande vitesse vraie, $V^\star = V(z^\star)$.
- **Bassin** d'un maximum : l'ensemble des sections depuis lesquelles une montée locale de la vitesse vraie aboutit
  à ce maximum. Le **bassin global** est celui de $z^\star$.
- **Perte** d'une section rendue $z$ : $V^\star - V(z)$ en nœuds (nd). Zéro = l'optimum exact.
- **Taux de bassin global** : la part des graines où la section rendue est dans le bassin global (montée locale de
  $V$ depuis elle jusqu'à moins de 0,001 nd de $V^\star$, la tolérance de `test_two_basins.py`).
- **Niveau** d'un code : 1 = rapide et biaisé (NPLLT × NeuralFoil sur le vrai problème), 2 = le plus fidèle
  (AVL × XFOIL). Sur le banc, le niveau 2 est la vérité.
- **Graine** : le nombre qui fixe tous les tirages aléatoires d'un run ; même graine = même run.
- **Médiane, quartiles** : sur 10 graines, la médiane laisse 5 valeurs de chaque côté ; le premier et le troisième
  quartile encadrent la moitié centrale des valeurs. Ce sont des résumés de 10 runs, pas des intervalles de confiance.
""")
code(r"""
import os
import pickle
import sys
import warnings
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine
HERE = Path(r"__HERE__")
sys.path.insert(0, str(HERE))
warnings.simplefilter("ignore")
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
from plotly.subplots import make_subplots            # noqa: E402
from IPython.display import display, Markdown        # noqa: E402
import problems as pb                                # noqa: E402
import harness as h                                  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
CASES = ["two_basins", "five_basins", "narrow", "deceptive", "fail_region", "four_conditions", "k5",
         "k5_small_domain", "k10"]               # the launch order (largest dimensions last)
SEEDS = list(range(10))
MAIN_ARMS = ["v2", "ego", "v1", "v1r", "ascent"]
VARIANTS = ["v2_mix", "v2_anylevel", "v2_mixany"]
ARMS = MAIN_ARMS + VARIANTS
LOOPS = {"v2_mix": "variants:Mix", "v2_anylevel": "variants:AnyLevelFar", "v2_mixany": "variants:MixAnyLevel"}
COLORS = {"v2": "#1f77b4", "ego": "#9467bd", "v1": "#d62728", "v1r": "#ff7f0e", "ascent": "#2ca02c",
          "v2_mix": "#17becf", "v2_anylevel": "#8c564b", "v2_mixany": "#7f7f7f"}
B = h.BUDGET_S
print("cases:", CASES, "| seeds:", SEEDS, "| arms:", ARMS, "| budget B =", B, "code seconds")
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 1. La famille de problèmes

**Le point de départ** est le banc à deux bassins `cosa/tests/two_basins.py` : les vraies classes de COSA tournent,
mais les codes et le VPP sont remplacés par des formules dont on connaît l'optimum. La famille ci-dessous le
généralise sans modifier aucun fichier de `cosa/` (`benchmark/problems.py` importe `two_basins` et réutilise ses
constantes ; un test vérifie que le cas `two_basins` redonne exactement ses formules).

**Les variables d'un calcul de code.** $x = (z_1,\dots,z_K,\ \text{cant},\ \text{rake},\ \text{yaw})$ : la section et
l'attitude du foil (angles en degrés). Constantes : $S_0 = 0{,}1$, $K_I = 0{,}05$, $G = 100$ nd par unité d'effort,
$V_0 = 13$ nd, boîte $[-3, 3]^K$.

**Les codes.** Pour $L$ niveaux, on note $f_l = (L-l)/(L-1)$ la « bassesse » du niveau $l$ (1 au niveau 1, 0 au niveau
le plus haut). Avec $L = 2$ ici :

$$c_{d0,l}(z) = 0{,}02 - \sum_{b=1}^{n_b} A_{l,b}\, \exp\!\Big(-\frac{\lVert z - c_b\rVert^2}{2 w_b^2}\Big),
\qquad A_{l,b} = f_l\, A^{\text{bas}}_b + (1-f_l)\, A^{\text{haut}}_b$$

$$F_{y,l} = (1 + 0{,}05 f_l)\, S_0\, (\text{yaw} + C z_1)\,(1 + 0{,}02(\text{cant} - 4)),\qquad
k_{i,l}(z) = (1 - 0{,}1 f_l)\, K_I \Big(1 + \beta \frac{z_1}{3}\Big)$$

$$F_{x,l} = -\big[c_{d0,l}(z) + k_{i,l}(z)\, F_{y,l}^2\big] - 0{,}002\,\text{rake}^2 - 0{,}0005\, f_l\, z_2$$

Le profil de traînée $c_{d0}$ porte les **bassins** : $n_b$ creux gaussiens de centres $c_b$, de largeurs $w_b$ et de
profondeurs $A_b$ (0,001 de $c_{d0}$ = 0,1 nd de vitesse). $C = 1$ : l'attitude d'équilibre (le yaw) se décale d'un
degré par unité de $z_1$, le cas où la v1 restait dans le bassin local. Le niveau 1 est **biaisé** comme dans
`two_basins` : portance ×1,05, traînée induite ×0,9, et une pente de traînée $0{,}0005\, z_2$. Les 7 sorties des codes
sont celles de `two_basins` ($F_x$, $F_y$, et 5 efforts qui en dépendent linéairement).

**Le VPP.** Pour la condition $j$, l'équilibre demande la force latérale $T_j$ : le yaw résout $F_{y,l} = T_j$ (cant 4,
rake 0), et la vitesse est $V_j = V_0 + G\, F_{x,l}$ à ce yaw. D'où la **formule fermée** de la vitesse d'une section
au niveau $l$ :

$$V_l(z) = \frac{1}{n_c}\sum_{j=1}^{n_c} \Big[V_0 - G\big(c_{d0,l}(z) + k_{i,l}(z)\,T_j^2 + 0{,}0005\, f_l\, z_2\big)\Big]$$

La **vitesse vraie** est $V = V_L$ (niveau haut) sur l'ensemble admissible. Avec $\beta = 0$, l'optimum est le
minimum de $c_{d0}$ ; avec $\beta \neq 0$, la traînée induite dépend de la section et les conditions de vent tirent
l'optimum dans des directions différentes. L'optimum est calculé par des montées locales (SLSQP, gradient exact) depuis
chaque centre de bassin et 32 points de Sobol ; pour $K = 2$, un test vérifie qu'il bat une grille de 241 × 241 points.

**L'ensemble admissible.** La boîte, et en option un ellipsoïde $\{z : \lVert R^\top (z - m)/a\rVert^2 \le 1\}$ de
rotation $R$ aléatoire, dont les demi-axes (proportionnels à $1, \dots, 3$) sont mis à l'échelle pour qu'il occupe
**1,6 % de la boîte**, la part du vrai domaine des sections dans la boîte de ses scores.

**La zone d'échec.** En option, tout calcul de niveau 2 d'une section à moins de $r$ d'un centre échoue (ligne de
NaN, comme un échec de polaire XFOIL) ; le niveau 1 n'échoue jamais.
""")
md(r"""
### Les cas, et pourquoi ces valeurs

Chaque cas change **une** chose par rapport au cas de référence `two_basins` (sauf les cas à 5 et 10 scores, qui
changent la dimension et le nombre de bassins ensemble) :

| cas | $K$ | bassins | ce qui change | pourquoi |
|---|---|---|---|---|
| `two_basins` | 2 | 2 | rien : global $(2, 1)$, 0,3 nd, $w = 0{,}8$ ; local $(-1, 0)$, 0,2 nd | référence, le cas connu |
| `five_basins` | 2 | 5 | positions et profondeurs tirées | plusieurs pièges au lieu d'un |
| `narrow` | 2 | 2 | bassin global étroit, $w = 0{,}3$ | un optimum « pointu », peu visible |
| `deceptive` | 2 | 2 | au niveau 1, profondeurs du global et du local échangées | le niveau bas montre le mauvais bassin |
| `fail_region` | 2 | 2 | le niveau 2 échoue dans un disque de centre $(1, 0{,}5)$, rayon 0,7, entre le départ et l'optimum | un trou de données sur le chemin |
| `four_conditions` | 2 | 2 | 4 conditions, $T = 0{,}10 \dots 0{,}25$, $\beta = 0{,}25$ | des conditions qui ne veulent pas la même section |
| `k5` | 5 | 3 | dimension 5, positions tirées | plus de scores (le vrai problème en a 10) |
| `k5_small_domain` | 5 | 3 | domaine admissible = ellipsoïde de 1,6 % de la boîte, optimum sur son bord | le petit domaine du vrai problème |
| `k10` | 10 | 3 | dimension 10, positions tirées | le nombre réel de scores |

**Où l'on s'arrête et pourquoi.** 10 scores est le maximum demandé (le vrai problème a $k = 10$ à 12 modes) ; le cas
`k10` est le dernier de la liste parce que c'est le plus cher en calcul, et la liste est coupée par la fin si le temps
manque (section 3). Une seule variation de profondeur est testée (le bassin étroit garde 0,3 nd) : un global moins
profond rapproche seulement les deux bassins, ce que `five_basins` couvre déjà avec des profondeurs tirées.
Le nombre de niveaux reste 2 (le code accepte $L$ quelconque, mais les temps des codes ne sont mesurés que pour 2).
""")
md(r"""
### Tout ce qui est aléatoire : lois et graines

- **Positions des bassins** (cas `five_basins`, `k5`, `k5_small_domain`, `k10`) : instance $s$ tirée par
  `default_rng(20000 + s)`, dans cet ordre :
  - largeur $w = 0{,}8\sqrt{K/2}$ pour tous les bassins (la largeur de `two_basins`, mise à l'échelle des distances
    typiques dans la boîte, qui croissent comme $\sqrt K$) ;
  - centre global : uniforme dans $[-2{,}5;\ 2{,}5]^K$, à au moins $2w$ du départ $z = 0$ (petit domaine : hors de
    l'ellipsoïde, à 1,15 fois la distance du bord dans une direction uniforme ; l'optimum contraint est alors sur le
    bord, comme le vrai optimum est sur la contrainte $I_{xx}/v$) ;
  - centre du bassin du départ : uniforme dans la boule de rayon $w$ autour de $z = 0$ (le départ est dans un bassin
    local, comme dans `two_basins`) ;
  - autres centres : uniformes dans $[-2{,}5;\ 2{,}5]^K$ ; tous admissibles, à au moins $2w$ deux à deux (relâché de
    10 % toutes les 2000 rejections) ;
  - profondeurs : global 0,003 (0,3 nd), autres uniformes sur $[0{,}0015;\ 0{,}0025]$ ; niveau 1 = niveau 2 ;
  - ellipsoïde : rotation = facteur Q d'une matrice gaussienne $K\times K$ (même générateur) ;
  - **tirage refait** (même générateur, au plus 50 fois) tant que le départ est dans le bassin global, ou que
    l'optimum du niveau 1 n'est pas dans le bassin global (le niveau bas est biaisé mais pas trompeur, sauf dans le
    cas `deceptive`). Le nombre de tirages refaits est affiché.
- Les cas à disposition fixe (`two_basins`, `narrow`, `deceptive`, `fail_region`, `four_conditions`) ont le même
  problème pour toutes les graines ; seules les graines des méthodes changent.
- **Plan de départ** de v1 et v2 (60 calculs de niveau 1, 15 de niveau 2) : `start_design(..., seed=s)` de COSA.
- **Candidats** : v1 tire ses nuages avec `seed = s` et `screen_seed = 1000 + s` ; v2 ses suites de Sobol avec
  `sobol_seed = s` (proches : `s + itération`).
- **Départs de la montée** : le premier est $z = 0$ (comme les boucles), les suivants uniformes dans l'ensemble
  admissible, `default_rng(50000 + s)`.
""")
code(r"""
# every instance of every case: its optimum, the start's loss, how biased the low level is
rows, PROBLEMS = [], {}
for case in CASES:
    for s in SEEDS:
        p = pb.make_problem(case, s)
        PROBLEMS[case, s] = p
        z_star, v_star = p.true_optimum()
        z_low, _ = p.true_optimum(1)
        rows.append({"case": case, "seed": s, "K": p.k, "basins": len(p.centres), "conditions": len(p.targets),
                     "redraws": getattr(p, "redraws", 0), "V* [kt]": v_star,
                     "start loss [kt]": p.loss(np.zeros(p.k)),
                     "start in global basin": p.in_global_basin(np.zeros(p.k)),
                     "level-1 optimum: loss [kt]": p.loss(z_low),
                     "level-1 optimum in global basin": p.in_global_basin(z_low),
                     "admissible share of the box": p.volume_fraction() if p.domain else 1.0,
                     "fingerprint": p.fingerprint()})
INSTANCES = pd.DataFrame(rows)
assert not INSTANCES["start in global basin"].any(), "the start must be outside the global basin in every instance"
assert (INSTANCES.query("case == 'deceptive'")["level-1 optimum in global basin"] == False).all()  # noqa: E712
assert (INSTANCES.query("case != 'deceptive'")["level-1 optimum in global basin"]).all()
summary = INSTANCES.groupby("case", sort=False).agg(
    K=("K", "first"), basins=("basins", "first"), conditions=("conditions", "first"),
    redraws_max=("redraws", "max"), start_loss_median=("start loss [kt]", "median"),
    level1_loss_median=("level-1 optimum: loss [kt]", "median"),
    admissible_share=("admissible share of the box", "median"))
summary.round(4)
""")
md(r"""
**Lecture.** « start loss » : ce que perd la section de départ ; c'est la perte d'une méthode qui ne bouge pas.
« level1 loss » : ce que perd l'optimum exact du **niveau 1** ; c'est le mieux que puisse faire une méthode qui
n'utilise que le niveau 1 (la montée de gradient). Dans `deceptive`, ce niveau mène au mauvais bassin.
""")
code(r"""
# landscapes of the K = 2 cases (seed 0): true speed, with the start, the basin centres and the optimum
two_d = [c for c in CASES if pb.CASES[c]["k"] == 2]
panels = [(c, 2) for c in two_d] + [("deceptive", 1)]
fig = make_subplots(rows=2, cols=4, subplot_titles=[f"{c} (level {l})" for c, l in panels],
                    horizontal_spacing=0.05, vertical_spacing=0.1)
axis = np.linspace(-3, 3, 121)
grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
for i, (case, level) in enumerate(panels):
    p = PROBLEMS[case, 0]
    r, c = 1 + i // 4, 1 + i % 4
    v = p.level_speed(grid, level).reshape(121, 121)
    fig.add_trace(go.Contour(x=axis, y=axis, z=v, colorscale="Viridis", showscale=False, ncontours=25,
                             line_width=0.3), r, c)
    fig.add_trace(go.Scatter(x=p.centres[:, 0], y=p.centres[:, 1], mode="markers",
                             marker=dict(symbol="x", color="white", size=8), showlegend=False), r, c)
    z_star = p.true_optimum()[0]
    fig.add_trace(go.Scatter(x=[z_star[0]], y=[z_star[1]], mode="markers",
                             marker=dict(symbol="star", color="gold", size=13, line_width=1), showlegend=False), r, c)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(color="red", size=8), showlegend=False), r, c)
    if p.fail_region:
        t = np.linspace(0, 2 * np.pi, 80)
        (cx, cy), rad = p.fail_region
        fig.add_trace(go.Scatter(x=cx + rad * np.cos(t), y=cy + rad * np.sin(t), mode="lines",
                                 line=dict(color="red", dash="dash"), showlegend=False), r, c)
fig.update_layout(height=650, width=1250, title="Vitesse vraie (niveau 2) des cas à 2 scores, graine 0 ; étoile = "
                  "optimum, rond rouge = départ, croix = centres des bassins, cercle pointillé = zone d'échec ; "
                  "dernier panneau : le niveau 1 du cas trompeur")
fig.show()
""")
code(r"""
# K = 5 and 10: the true and level-1 speeds along the segment start -> optimum, seed 0 to 2
fig = make_subplots(rows=1, cols=3, subplot_titles=["k5", "k5_small_domain", "k10"])
u = np.linspace(-0.3, 1.3, 161)
for j, case in enumerate(["k5", "k5_small_domain", "k10"]):
    for s, dash in zip(SEEDS[:3], ["solid", "dash", "dot"]):
        p = PROBLEMS[case, s]
        z_star = p.true_optimum()[0]
        line = u[:, None] * z_star[None]
        for level, color in ((2, "#1f77b4"), (1, "#2ca02c")):
            fig.add_trace(go.Scatter(x=u, y=p.level_speed(line, level), line=dict(color=color, dash=dash),
                                     name=f"seed {s}, level {level}", showlegend=(j == 0)), 1, j + 1)
fig.update_xaxes(title="position sur le segment départ (0) → optimum (1)")
fig.update_yaxes(title="vitesse [nd]", col=1)
fig.update_layout(height=420, width=1250, title="Coupes des paysages à 5 et 10 scores (NaN = hors du domaine "
                  "admissible) : on traverse le bassin du départ avant de monter vers l'optimum")
fig.show()
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 2. Les bras et le modèle de coût

Un **bras** est une méthode avec ses réglages. Tous partent de la même section $z = 0$ ; tous sont jugés sur la même
vitesse vraie $V$ de la section qu'ils rendent.

| bras | ce que c'est | ce qu'il voit | quand il s'arrête |
|---|---|---|---|
| `v1` | `VPPSectionOptimizer`, réglages des vrais runs (ceux de `two_basins.run`) | plan de départ + calculs niveaux 1 et 2, VPP sur le modèle | convergence + 3 redémarrages, ou budget |
| `v1r` | le même, `max_restarts` = $10^6$ (option existante, aucun code changé) | idem | budget |
| `v2` | `LoopV2`, options par défaut (celles de `two_basins.run_v2`) | idem, VPP exact | budget |
| `ego` | EGO directement sur la **vitesse** avec le paquet `mfego` du projet | vitesses par section aux niveaux 1 et 2 | budget |
| `ascent` | montée de gradient à région de confiance, avec redémarrages | **niveau 1 seulement**, vitesse et gradient exacts | budget |
| `v2_mix`, `v2_anylevel`, `v2_mixany` | deux variantes d'exploration de la v2 et leur combinaison (section 4.11) | comme v2 | budget |

**L'EGO sur la vitesse (`ego`).** C'est la méthode « standard » à laquelle COSA doit se comparer : une optimisation
bayésienne directement sur la vitesse, sans modèle des efforts. Rien de l'acquisition n'est réécrit : la boucle est
`EGOOptimizer.run` de `mfego` (mérite = EI augmentée × rapport de coût × rapport d'information par niveau, recherche
par évolution différentielle), le modèle est le co-krigeage AR1 `MultifidelityModel` (noyau exponentiel carré,
hyperparamètres MAP, comme `mfego/main.py`). Ce qu'il fallait écrire, c'est le **simulateur** : la vitesse d'une
section au niveau $l$ = la moyenne, sur les conditions, de la vitesse d'équilibre **sur le code** de niveau $l$, par un
point fixe sur le yaw (sécante depuis 0 et 2°, arrêt quand le pas est sous $10^{-3}$°, au plus 10 calculs). Sur le
banc, $F_y$ est linéaire en yaw : 3 calculs par condition. Chaque calcul passe par le même compteur de temps
(`CODE_TIMES`) : une vitesse coûte $3 n_c \times 0{,}4$ s au niveau 1 et $3 n_c \times 8 + 220$ s au niveau 2 (soit
2,4 s et 268 s avec 2 conditions), et ce sont ces coûts que reçoit l'acquisition. Plan de départ : un hypercube latin
de 60 vitesses de niveau 1 et 12 de niveau 2 (seed = graine), le premier point de chaque niveau remplacé par le
départ $z = 0$ : environ 3350 s de codes avec 2 conditions, le coût du plan de départ de v1/v2 (3444 s) ; avec
4 conditions (`four_conditions`), une vitesse coûte deux fois plus de calculs et ce plan coûte 4080 s (18 % de plus
que celui des boucles, avantage de l'EGO dans ce cas, compté dans la lecture (c)). Section rendue : la meilleure
vitesse observée au niveau 2.

**La montée, comme `exact_ascent.py` la fait vraiment** (lu dans le script et ses dossiers de résultats) :

- les efforts viennent du **niveau bas** (NPLLT × NeuralFoil) calculé aux 125 attitudes d'une surface de réponse,
  sur laquelle le VPP est résolu ; le niveau haut n'est jamais appelé ;
- le **gradient** $dV/dz$ est exact et sort du même calcul que la vitesse (différentiation automatique, fonctions
  implicites, multiplicateurs du VPP) : un pas = **un appel de la chaîne** ;
- le **pas** : modèle $m(d) = g\cdot d - \tfrac12 d^\top B d$ ($B$ : BFGS amorti), meilleur $d$ dans la boule
  $\lVert d\rVert \le t$ et dans le domaine admissible (SLSQP, sans appel de code), ramené ×0,7 s'il en sort ;
  accepté si le rapport gain réel / gain prédit dépasse 0,05 et si la vitesse monte ; $t$ ×2 si ce rapport dépasse
  0,75 au bord, ÷2 s'il est sous 0,25, ÷4 sur un refus ; arrêt si le gain prédit est sous $10^{-6}$ nd, si
  $t < t_{\min}$ ou après 120 pas.
- **Ce qui change sur le banc** : la surface de réponse du niveau 1 est la formule elle-même (le niveau 1 analytique
  est lisse, une surface de Tchebychev serait quasi exacte) ; les rayons sont mis à l'échelle de la boîte
  ($t_0 = 0{,}2$ unité de score, et les rapports $t_{\min}/t_0 = 0{,}01$, $t_{\max}/t_0 = 8$ du script) ; et des
  **redémarrages** sont ajoutés (le script n'a qu'un départ par run ; les dossiers `from_high`, `from_low`, `restart`
  sont des relances à la main) : départ 1 = $z = 0$, puis départs uniformes dans le domaine admissible, jusqu'au
  budget. La section rendue est la meilleure **selon le niveau 1**, la seule information de la montée. Elle tourne
  jusqu'à $3B = 12\,000$ s de codes (peu coûteux), pour permettre la lecture (c) ci-dessous ; les lectures (a) et (b)
  la coupent à $B$, comme les autres.

**Le modèle de coût (horloge des codes).** Les temps moyens des vrais codes (`two_basins.CODE_TIMES`, plan du 18/12) :

- niveau 1 : 0,4 s par calcul (une attitude) ;
- niveau 2 : 8 s par calcul, plus une polaire XFOIL de 220 s au premier calcul de niveau 2 de chaque section
  (payée même si elle échoue) ;
- un appel de la chaîne de la montée = 125 calculs de niveau 1 = **50 s**. Mesuré sur le vrai problème
  (`exact_ascent_*/ascent.log`) : 22 à 53 s par pas selon les runs (36 à 87 pas jusqu'à convergence, 20 à 38 min par
  montée) ; 50 s est donc dans la fourchette haute.

**Les trois horloges**, jamais mélangées :

1. **temps de codes** (modélisé) : la somme des temps ci-dessus sur les calculs de la boucle ; le budget
   $B = 4000$ s porte sur lui ;
2. **temps hors codes** (mesuré) : le temps réel passé par la méthode en dehors des codes analytiques (ajustement des
   modèles, critères, VPP sur le modèle, sous-problèmes du pas), sur cette machine partagée (2 fils BLAS, 1 fil
   pour les 7 krigeages, priorité basse, 3 à 11 runs en parallèle) ;
3. leur **somme**.

**Le plan de départ** (60 calculs de niveau 1 + 15 de niveau 2 sur 15 sections = $60 \times 0{,}4 + 15 \times 228
= 3444$ s de codes) est donné gratuitement à v1 et v2, comme dans le banc d'origine ; la montée n'en a pas. On lit
donc aussi les résultats en le comptant : v1 et v2 à $B$ contre la montée à $B + 3444$ s.

**Pourquoi $B = 4000$ s.** C'est environ 1,7 fois le temps de codes où la v1 s'arrête d'elle-même sur le cas de
référence (2150 à 2400 s, partie E1) et un peu plus que le budget où la v2 trouvait le global en E1 (2300 à 3100 s) ;
c'est aussi ce que la machine permet pour 10 graines (section 3). Sur le vrai problème, 4000 s de codes
représentent environ 17 sections calculées au niveau haut, soit une petite fraction d'un vrai run.

**Limite du bras `ego` à garder en tête** : sur le banc, le point fixe ne coûte que 3 calculs par condition parce que
$F_y$ est linéaire en yaw ; sur les vrais codes il en faut davantage, et le VPP réel a plusieurs inconnues (cant,
rake, yaw…), ce qui renchérit chaque vitesse de l'EGO bien plus que les calculs de v1/v2.
""")
code(r"""
start_code = h.START_SIZES[0] * h.CODE_TIMES["run"][1] + h.START_SIZES[1] * (h.CODE_TIMES["run"][2]
                                                                            + h.CODE_TIMES["polar"][2])
ascent_call = h.ASCENT_RUNS_PER_CALL * h.CODE_TIMES["run"][1]
pd.DataFrame([{"level-1 run [s]": h.CODE_TIMES["run"][1], "level-2 run [s]": h.CODE_TIMES["run"][2],
               "level-2 polar per section [s]": h.CODE_TIMES["polar"][2], "ascent chain call [s]": ascent_call,
               "start design (v1, v2) [s]": start_code, "budget B [s]": B,
               "ascent settings": h.ASCENT}]).T.rename(columns={0: "value"})
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 3. Le plan de calcul et son coût

**Prévu avant le lancement** (durées par run mesurées sur des runs d'essai, 1 fil de krigeage ; colonne
« planned » du tableau) : 9 cas × 10 graines × 7 bras (v2, v2_mix, v2_anylevel, ego, v1r, v1, montée) = 630 runs,
puis un second passage `v2_mixany` (90 runs) s'il reste du temps. Ordre : cas par cas, les cas à 2 scores d'abord,
puis 5, puis 10 scores (les plus chers à la fin) ; toutes les graines et tous les bras d'un cas avant le suivant.
S'il faut couper, on coupe des **cas** entiers en commençant par les plus grandes dimensions (jamais des graines sous
10, jamais un bras). Fenêtres machine : 3 runs en parallèle jusqu'au dimanche 05:30, aucun jusqu'à la fin d'un autre
run du projet (vers 09:00), puis 11 en parallèle jusqu'à 17:30.

**Ce qui s'est réellement passé.**

- Phase 1 : 3 runs en parallèle, du samedi 16:10 au dimanche 05:25.
- Phase 2 : démarrée à 06:25 sur la ligne « smoke failed » du run voisin. Le fichier de pause `max_workers.txt = 0`,
  posé à 06:30 par un tiers pendant que le run voisin relançait sa longue exécution, l'a suspendue jusqu'à la fin de
  celle-ci (09:27).
- À 12:00, l'ordre des cas a été changé, parce que les durées mesurées avec 11 runs en parallèle (2 à 3 fois les
  durées des essais) rendaient `k5_small_domain` impossible avant 17:30 : `k5`, puis `v2_mixany` sur les cas à
  2 scores, puis le reste.
- Résultat :
  - `k5_small_domain` et `k10` ne sont **pas calculés** (coupés, les plus grandes dimensions d'abord) ;
  - `v2_mixany` est partiel ;
  - l'EGO à 5 scores a au plus 8 graines sur 10 : ses runs durent 2 à 3 h et les deux derniers ne pouvaient pas
    finir à temps.

Le tableau ci-dessous est calculé : les durées **réelles** de chaque run (temps total du processus), et pour chaque
cas le nombre de graines terminées par bras. Un bras n'entre dans les statistiques d'un cas que s'il a ses
10 graines ; un cas n'entre dans la synthèse que si ses 5 bras principaux les ont.
""")
code(r"""
PLANNED_MIN = __PLANNED__        # planned minutes per run, before the launch
records, missing = {}, []
for arm in ARMS:
    for case in CASES:
        for s in SEEDS:
            path = h.record_path(arm, case, s)
            if path.exists():
                records[arm, case, s] = pickle.loads(path.read_bytes())
            else:
                missing.append((arm, case, s))
done = pd.DataFrame([{"case": c, "arm": a, "n_seeds": sum((a, c, s) in records for s in SEEDS),
                      "median wall [min]": np.median([records[a, c, s]["wall_total_s"] / 60 for s in SEEDS
                                                      if (a, c, s) in records] or [np.nan]),
                      "planned [min]": PLANNED_MIN.get(a, {}).get(c, np.nan)}
                     for c in CASES for a in ARMS])
table = done.pivot(index="case", columns="arm", values=["n_seeds", "median wall [min]", "planned [min]"]).loc[CASES]
COMPLETE = [c for c in CASES if all((a, c, s) in records for a in MAIN_ARMS for s in SEEDS)]
COMPLETE_ARMS = {c: [a for a in ARMS if all((a, c, s) in records for s in SEEDS)] for c in CASES}
print(f"{len(records)} records, {len(missing)} missing; cases with the 5 main arms x 10 seeds: {COMPLETE}")
print("arms with 10 seeds per case:", COMPLETE_ARMS)
print("total wall of all runs: %.1f process-hours" % (sum(r["wall_total_s"] for r in records.values()) / 3600))
table.round(1)
""")
code(r"""
# what must hold in every record: same problem, same budget, same settings, same start, admissible answer
for (arm, case, s), r in records.items():
    p = PROBLEMS[case, s]
    assert r["fingerprint"] == p.fingerprint(), (arm, case, s, "problem changed since the run")
    assert r["budget_s"] == B, (arm, case, s)
    assert p.contains(r["final"]["z"])[0], (arm, case, s, "inadmissible answer")
    assert r["options"] == {} and r["loop"] == LOOPS.get(arm), (arm, case, s, "options / loop class")
    if arm == "ascent":
        assert r["call_s"] == ascent_call and r["level"] == 1 and r["settings"] == h.ASCENT
    elif arm == "ego":
        # 60 + 12 speeds: the loops' 3444 s with 2 conditions; with 4 conditions a speed costs twice the runs (4080 s)
        assert r["start"]["sizes"] == h.EGO_START and r["start"]["code_s"] <= 1.2 * start_code
    else:
        assert abs(r["start"]["code_s"] - start_code) < 1e-6, (arm, case, s, r["start"]["code_s"])
print("checks passed on", len(records), "records: same problems (fingerprints), budget", B,
      "s, start design", start_code, "s (ego: <= 1.2 x, see the table), default options, admissible answers")
display(pd.DataFrame([{"arm": a, "start design code [s], median": np.median([r["start"]["code_s"] for (a_, c, s), r
                                                                            in records.items() if a_ == a] or [0])}
                      for a in ARMS]).set_index("arm").T)
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 4. Les résultats

**Ce qu'une méthode « rend » à un instant donné**, avec sa seule information (jamais la vérité) :

- v2 : sa titulaire après chaque itération ;
- v1, v1r : parmi les optima locaux qu'elle garde et sa titulaire courante, celle de plus grande vitesse sur son
  modèle (ce que fait sa comparaison finale) ; à la fin, sa titulaire finale ;
- montée : la meilleure section selon le niveau 1 parmi les pas acceptés.

Avant son premier pas, chaque méthode rend le départ $z = 0$.

**Trois lectures à coût égal**, pour chaque run :

- **(a) temps de codes $= B$** : la dernière section rendue avant que le temps de codes dépasse $B$ (une itération
  qui finit au-delà de $B$ ne compte pas) ;
- **(b) somme $= B$** : la même chose avec la somme temps de codes + temps hors codes mesuré ;
- **(c) avec le plan de départ** : temps de codes, plan de départ compris, $= B + 3444$ s (v1 et v2 lues à $B$, la
  montée à $B + 3444$ s).
""")
code(r"""
def trace_arrays(r, with_start=False):
    # (code clock, outside clock, sections) of what the arm returns, the start z = 0 first, the final record last
    k = len(r["final"]["z"])
    t = [{"code_s": 0.0, "outside_s": 0.0, "z": np.zeros(k)}] + list(r["trace"]) + [r["final"]]
    code_s = np.array([x["code_s"] for x in t])
    outside = np.array([x["outside_s"] for x in t])
    if with_start and r["arm"] != "ascent":
        code_s = code_s + r["start"]["code_s"]
        outside = outside + r["start"]["wall_s"]
    return code_s, outside, np.array([x["z"] for x in t])


def at_cost(r, budget, clock="code", with_start=False):
    # the section returned at the last record whose clock (code, or code + outside) is <= budget
    code_s, outside, z = trace_arrays(r, with_start)
    clock_s = code_s if clock == "code" else code_s + outside
    i = np.flatnonzero(np.maximum.accumulate(clock_s) <= budget)
    return z[i[-1]] if len(i) else z[0]


READINGS = {"(a) code = B": dict(budget=B, clock="code"),
            "(b) code + outside = B": dict(budget=B, clock="sum"),
            "(c) code incl. start design = B + 3444 s": dict(budget=B + start_code, clock="code", with_start=True)}
rows = []
for (arm, case, s), r in records.items():
    p = PROBLEMS[case, s]
    row = {"arm": arm, "case": case, "seed": s,
           "code_s used": r["final"]["code_s"], "outside_s": r["final"]["outside_s"],
           "stopped by itself": r.get("stopped_by_itself", False)}
    for name, kw in READINGS.items():
        z = at_cost(r, **kw)
        row[f"loss {name}"] = p.loss(z)
        row[f"global {name}"] = p.in_global_basin(z)
    rows.append(row)
RESULTS = pd.DataFrame(rows)
print(len(RESULTS), "runs read")
""")
code(r"""
def curve(r, p, grid, clock="code", with_start=False):
    code_s, outside, z = trace_arrays(r, with_start)
    clock_s = np.maximum.accumulate(code_s if clock == "code" else code_s + outside)
    losses = p.true_optimum()[1] - p.true_speed(z)
    idx = np.searchsorted(clock_s, grid, side="right") - 1
    return losses[np.clip(idx, 0, None)]


def plot_case(case, clock="code", with_start=False, t_max=None, arms=None):
    t_max = t_max or (B + (start_code if with_start else 0)) * 1.05
    grid = np.linspace(0, t_max, 300)
    fig = go.Figure()
    for arm in arms or COMPLETE_ARMS[case]:
        runs = [(records[arm, case, s], PROBLEMS[case, s]) for s in SEEDS if (arm, case, s) in records]
        if not runs:
            continue
        L = np.array([curve(r, p, grid, clock, with_start) for r, p in runs])
        q1, med, q3 = np.nanpercentile(L, [25, 50, 75], axis=0)
        rgb = COLORS[arm]
        fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[q3, q1[::-1]], fill="toself", line_width=0,
                                 fillcolor=rgb, opacity=0.15, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=grid, y=med, line=dict(color=rgb, width=2.5),
                                 name=f"{arm} (median, {len(runs)} seeds)"))
    fig.add_vline(x=B + (start_code if with_start else 0), line_dash="dash", line_color="grey")
    label = {"code": "temps de codes", "sum": "temps de codes + temps hors codes mesuré"}[clock]
    fig.update_layout(height=380, width=900, title=f"{case} : perte vs {label}" + (" (plan de départ compris)"
                      if with_start else "") + " — médiane et quartiles", xaxis_title=f"{label} [s]",
                      yaxis_title="perte V* - V [nd]")
    return fig


def case_table(case, arms=None):
    sub = RESULTS[RESULTS.case == case]
    out = {}
    for arm in arms or COMPLETE_ARMS[case]:
        a = sub[sub.arm == arm]
        if not len(a):
            continue
        col = {"seeds": len(a)}
        for name in READINGS:
            q = np.percentile(a[f"loss {name}"], [25, 50, 75])
            col[f"{name}: loss median [Q1, Q3]"] = f"{q[1]:.4f} [{q[0]:.4f}, {q[2]:.4f}]"
            col[f"{name}: in global basin"] = f"{int(a[f'global {name}'].sum())}/{len(a)}"
        col["stopped by itself"] = f"{int(a['stopped by itself'].sum())}/{len(a)}"
        col["code time used, median [s]"] = round(float(a["code_s used"].median()))
        col["outside time, median [s]"] = round(float(a["outside_s"].median()))
        out[arm] = col
    return pd.DataFrame(out)


# the largest hole (part E2 of verifications_boucle_cosa.ipynb): on a fixed set of 1024 admissible Sobol sections of
# the instance (seed 99991), the largest distance, in the unit cube of the score box, to the nearest section that has
# a code run (start design + the arm's runs, any level); it can only decrease as runs are added
from src.section_speed import sobol_sections   # noqa: E402
HOLE_SETS = {}


HOLE_CURVES = {}


def hole_curve(r, p, key, n_check=40):
    memo = (r["arm"], key)
    if memo not in HOLE_CURVES:
        HOLE_CURVES[memo] = _hole_curve(r, p, key, n_check)
    return HOLE_CURVES[memo]


def _hole_curve(r, p, key, n_check):
    if key not in HOLE_SETS:
        HOLE_SETS[key] = (sobol_sections(lambda z: p.contains(z), -3 * np.ones(p.k), 3 * np.ones(p.k), 1024,
                                         seed=99991)[0] + 3) / 6
    H = HOLE_SETS[key]
    d = np.full(len(H), np.inf)
    start = np.asarray(r["start"]["z"]).reshape(-1, p.k)
    if len(start):
        d = np.min(np.linalg.norm(H[:, None] - ((start + 3) / 6)[None], axis=2), axis=1)
    pts = (np.asarray(r["points_z"]).reshape(-1, p.k) + 3) / 6
    runs_per_point = h.ASCENT_RUNS_PER_CALL if r["arm"] == "ascent" else 1
    cuts = np.unique(np.linspace(0, len(pts), n_check + 1).astype(int))
    out, last = [], 0
    for c in cuts:
        if c > last:
            d = np.minimum(d, np.min(np.linalg.norm(H[:, None] - pts[None, last:c], axis=2), axis=1))
            last = c
        out.append((c * runs_per_point, float(d.max())))
    return np.array(out)


def plot_holes(case, arms):
    fig = go.Figure()
    for arm in arms:
        curves = [hole_curve(records[arm, case, s], PROBLEMS[case, s], (case, s)) for s in SEEDS
                  if (arm, case, s) in records]
        if not curves:
            continue
        n_max = min(c[-1, 0] for c in curves)
        grid = np.unique(np.r_[0, np.geomspace(1, max(n_max, 1), 60)].astype(int))
        L = np.array([np.interp(grid, c[:, 0], c[:, 1]) for c in curves])
        fig.add_trace(go.Scatter(x=np.maximum(grid, 1), y=np.median(L, 0), line=dict(color=COLORS[arm], width=2.5),
                                 name=f"{arm} ({len(curves)} seeds)"))
    fig.update_layout(height=360, width=900, xaxis_type="log", title=f"{case} : plus grand trou du domaine vs nombre "
                      "de calculs de codes de la boucle (médiane ; la montée compte 125 calculs par appel)",
                      xaxis_title="calculs de codes de la boucle", yaxis_title="plus grand trou (cube unité)")
    return fig
""")

CASE_TEXT = {
    "two_basins": "Le cas de référence : le banc à deux bassins, décalage 1. En E1 (3 graines), la v1 restait dans le "
                  "bassin local (perte 0,100 nd) et la v2 trouvait le global.",
    "five_basins": "Cinq bassins placés au hasard (une disposition par graine) : plusieurs pièges.",
    "narrow": "Le bassin global est étroit ($w = 0{,}3$ au lieu de 0,8) : il occupe une petite part de la boîte.",
    "deceptive": "Le niveau 1 montre le mauvais bassin : la montée, qui ne voit que lui, ne peut pas trouver le global "
                 "(perte attendue 0,10 nd) ; v1 et v2 doivent s'appuyer sur le niveau 2.",
    "fail_region": "Le niveau 2 échoue dans un disque entre le départ et l'optimum. La montée n'est pas concernée "
                   "(elle n'utilise que le niveau 1, qui n'échoue pas).",
    "four_conditions": "Quatre conditions ; la traînée induite dépend de $z_1$ ($\\beta = 0{,}25$), donc l'optimum est "
                       "un compromis entre conditions (il se déplace de $(2, 1)$ à $(1{,}97, 1)$) et l'écart entre les "
                       "deux bassins se réduit.",
    "k5": "Cinq scores, trois bassins placés au hasard.",
    "k5_small_domain": "Cinq scores, domaine admissible = 1,6 % de la boîte, optimum sur le bord du domaine.",
    "k10": "Dix scores, trois bassins placés au hasard : le nombre réel de scores.",
}
for case in CASE_TEXT:
    md(f"### 4.{list(CASE_TEXT).index(case) + 1}. `{case}`\n\n{CASE_TEXT[case]}")
    code(f"""
case = "{case}"
arms_ok = [a for a in MAIN_ARMS if a in COMPLETE_ARMS[case]]
partial = [a for a in ARMS if a not in COMPLETE_ARMS[case] and any((a, case, s) in records for s in SEEDS)]
if partial:
    display(Markdown(f"**Bras à moins de 10 graines** (pas de statistique, valeurs brutes ci-dessous) : "
                     f"{{ {{a: sum((a, case, s) in records for s in SEEDS) for a in partial}} }}"))
    display(RESULTS[(RESULTS.case == case) & RESULTS.arm.isin(partial)].sort_values(["arm", "seed"]).round(4))
if not arms_ok:
    display(Markdown("**Cas non calculé** (coupé faute de temps machine)." if not partial else ""))
else:
    plot_case(case, arms=arms_ok).show()
    plot_case(case, clock="sum", arms=arms_ok).show()
    plot_holes(case, arms_ok).show()
    display(case_table(case, arms_ok))
""")

md(r"""
### 4.10. Synthèse à coût égal

Une ligne par cas complet ; pour chaque bras, la perte médiane et le nombre de graines dans le bassin global, aux
lectures (a) et (b). « n » = nombre de graines (10 pour tout cas complet).
""")
code(r"""
rows = []
for case in COMPLETE:
    sub = RESULTS[RESULTS.case == case]
    row = {"case": case, "n": int((sub.arm == "v2").sum())}
    for arm in MAIN_ARMS:
        a = sub[sub.arm == arm]
        for key, name in (("a", "(a) code = B"), ("b", "(b) code + outside = B")):
            row[f"{arm} loss ({key})"] = a[f"loss {name}"].median()
            row[f"{arm} global ({key})"] = f"{int(a[f'global {name}'].sum())}/{len(a)}"
    rows.append(row)
SYNTH = pd.DataFrame(rows).set_index("case") if rows else pd.DataFrame()
SYNTH.round(4)
""")
code(r"""
# where v2 loses: cases where another arm has a lower median loss, or more seeds in the global basin, at (a) or (b)
lines = []
for case in COMPLETE:
    sub = RESULTS[RESULTS.case == case]
    for name in ("(a) code = B", "(b) code + outside = B"):
        med = sub.groupby("arm")[f"loss {name}"].median()
        glob = sub.groupby("arm")[f"global {name}"].sum()
        for arm in MAIN_ARMS[1:]:
            if med[arm] < med["v2"] - 1e-4 or glob[arm] > glob["v2"]:
                lines.append(f"- `{case}`, lecture {name} : `{arm}` fait mieux que v2 (perte médiane "
                             f"{med[arm]:.4f} contre {med['v2']:.4f} nd ; bassin global {int(glob[arm])}/10 contre "
                             f"{int(glob['v2'])}/10)")
display(Markdown("**Où la v2 perd** (calculé) :\n\n" + ("\n".join(lines) if lines else "- nulle part sur les cas "
                                                                                          "complets")))
""")
md(r"""
### 4.11. Deux variantes d'exploration de la v2

**Pourquoi.** Deux défauts mesurés de la v2 : son exploration s'arrête quand le modèle réajusté devient confiant
(l'EI des sections lointaines s'effondre), et ses sections « lointaines » sont évaluées au niveau 1 alors que
« lointain » se mesure depuis les données de **niveau 2** : l'ensemble lointain ne se vide jamais. Deux options,
chacune une sous-classe de quelques lignes (`benchmark/variants.py`, `LoopV2` inchangée) :

- **`v2_mix` (mélange ε-glouton, Bull 2011, *JMLR* 12, « Convergence rates of efficient global optimization »)** :
  à chaque itération, **une** des 3 sections lointaines évaluées n'est pas choisie par l'EI : c'est le point suivant
  d'**une** suite de Sobol fixe sur tout le domaine admissible (graine 777, la même pour tous les runs), qu'il soit
  « lointain » ou non. Les 6 proches et les 2 autres lointaines sont choisies comme avant ; son niveau et son point
  fixe suivent les règles de la boucle. Bull montre que l'EI pure peut ne pas converger sur certaines fonctions et
  qu'une part fixe de points de remplissage rétablit une garantie de convergence ; c'est la version la plus simple
  de cette idée, pas un réglage optimisé.
- **`v2_anylevel`** : « lointain » se mesure depuis les sections qui ont des calculs de codes **à n'importe quel
  niveau** (et plus seulement au niveau 2). Le reste est inchangé.
- **`v2_mixany`** : les deux à la fois (lancée en second passage, seulement s'il restait du temps machine).

**Ce qu'on mesure** (mêmes cas, mêmes graines) : la perte à coût égal, le taux de bassin global, et le plus grand trou
du domaine en fonction du nombre de calculs. Ce sont des **mesures d'options**, pas une recommandation.
""")
code(r"""
def fill_share(r, k):
    # share of the loop's evaluated sections (and of its code runs) that are space-filling points of v2_mix
    fp = np.asarray(r.get("fill_points", np.zeros((0, k)))).reshape(-1, k)
    pts = np.asarray(r["points_z"]).reshape(-1, k)
    if not len(fp) or not len(pts):
        return np.nan, np.nan, 0
    is_fill = np.min(np.linalg.norm(pts[:, None] - fp[None], axis=2), axis=1) < 1e-9
    sections = np.unique(pts.round(10), axis=0)
    fill_sections = np.unique(pts[is_fill].round(10), axis=0)
    return len(fill_sections) / len(sections), is_fill.mean(), len(fp)


rows = []
for case in CASES:
    for arm in ["v2"] + VARIANTS:
        if arm not in COMPLETE_ARMS[case]:
            continue
        a = RESULTS[(RESULTS.case == case) & (RESULTS.arm == arm)]
        rs = [records[arm, case, s] for s in SEEDS]
        holes = [hole_curve(r, PROBLEMS[case, s], (case, s))[-1, 1] for s, r in zip(SEEDS, rs)]
        shares = np.array([fill_share(r, PROBLEMS[case, s].k)[:2] for s, r in zip(SEEDS, rs)])
        rows.append({"case": case, "arm": arm, "n": len(a),
                     "loss (a) median": a["loss (a) code = B"].median(),
                     "global (a)": f"{int(a['global (a) code = B'].sum())}/{len(a)}",
                     "loss (b) median": a["loss (b) code + outside = B"].median(),
                     "global (b)": f"{int(a['global (b) code + outside = B'].sum())}/{len(a)}",
                     "final largest hole, median": np.median(holes),
                     "loop code runs, median": np.median([len(r["points_z"]) for r in rs]),
                     "outside time median [s]": a["outside_s"].median(),
                     "fill share of sections": np.nanmedian(shares[:, 0]) if arm in ("v2_mix", "v2_mixany") else np.nan,
                     "fill share of runs": np.nanmedian(shares[:, 1]) if arm in ("v2_mix", "v2_mixany") else np.nan})
VAR = pd.DataFrame(rows)
display(VAR.round(4) if len(VAR) else Markdown("*aucun cas avec v2 et une variante à 10 graines*"))
""")
code(r"""
for case in CASES:
    arms = [a for a in ["v2"] + VARIANTS if a in COMPLETE_ARMS[case]]
    if len(arms) > 1:
        plot_case(case, arms=arms).show()
        plot_holes(case, arms).show()
""")
code(r"""
# the variants against v2, computed: better / worse / no difference at reading (a), per case
lines = []
for case in CASES:
    if "v2" not in COMPLETE_ARMS[case]:
        continue
    sub = RESULTS[RESULTS.case == case]
    base = sub[sub.arm == "v2"]
    for arm in VARIANTS:
        if arm not in COMPLETE_ARMS[case]:
            continue
        a = sub[sub.arm == arm]
        dl = a["loss (a) code = B"].median() - base["loss (a) code = B"].median()
        dg = int(a["global (a) code = B"].sum()) - int(base["global (a) code = B"].sum())
        dt = a["outside_s"].median() - base["outside_s"].median()
        verdict = "aide" if (dl < -1e-4 or dg > 0) and not (dl > 1e-4 or dg < 0) else \
            ("nuit" if (dl > 1e-4 or dg < 0) and not (dl < -1e-4 or dg > 0) else
             ("partagé" if abs(dl) > 1e-4 or dg != 0 else "pas de différence"))
        lines.append(f"- `{case}`, `{arm}` : {verdict} (perte médiane {dl:+.4f} nd, bassin global {dg:+d}/10, "
                     f"temps hors codes {dt:+.0f} s par run)")
display(Markdown("**Variantes contre v2, lecture (a)** (calculé) :\n\n" + "\n".join(lines) if lines else
                 "*pas de comparaison possible*"))
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 5. Le temps passé hors des codes

Le temps hors codes est **mesuré** (horloge réelle) sur une machine partagée, avec 1 fil pour les 7 krigeages et 2 fils
BLAS par run ; il dépend donc de la charge. Sur le vrai problème, il s'ajoute au temps des vrais codes. Pour la v2, la
boucle enregistre elle-même sa répartition (`loop.times`) : ajustement du modèle, VPP, critères…
""")
code(r"""
ov = RESULTS.groupby(["case", "arm"])[["code_s used", "outside_s"]].median().unstack("arm")
ov = ov.reindex([c for c in CASES if c in ov.index])
display(ov.round(0))
parts = []
for (arm, case, s), r in records.items():
    if arm == "v2" and r.get("times"):
        parts.append({"case": case, "seed": s, **{k: v for k, v in r["times"].items()}})
if parts:
    P = pd.DataFrame(parts).groupby("case").median(numeric_only=True).drop(columns="seed")
    display(Markdown("**v2 : temps hors codes par poste, médiane par cas [s]** (clés de `LoopV2.times`)"))
    display(P.reindex([c for c in CASES if c in P.index]).round(0))
""")
md(r"""
**Le budget inutilisé de la v1.** La v1 s'arrête d'elle-même quand sa troisième région a convergé ; le temps de codes
restant n'est pas dépensé. La lecture (a) la juge donc à $B$ avec ce qu'elle avait rendu à son arrêt ; `v1r` est la
même boucle à qui on interdit de s'arrêter (redémarrages sans limite), sans changer une ligne de code.
""")
code(r"""
v1 = RESULTS[RESULTS.arm == "v1"]
display(v1.groupby("case")[["code_s used"]].describe()[[("code_s used", "min"), ("code_s used", "50%"),
                                                        ("code_s used", "max")]].round(0)
        .reindex([c for c in CASES if c in set(v1.case)]))
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 6. Ce que ce banc ne montre pas

- **Un banc analytique.** Les bassins sont des creux gaussiens, les codes sont lisses et sans bruit, le niveau 1 est
  la vérité plus un biais simple. Le vrai problème a des codes bruités, des échecs qui ne sont pas des disques, des
  paysages dont on ne connaît ni le nombre de bassins ni leur largeur.
- **Des temps modélisés.** Le temps de codes vient de `CODE_TIMES` (moyennes mesurées), pas des vrais codes ; la
  montée est comptée 50 s par pas (haut de la fourchette mesurée 22–53 s). Le temps hors codes est mesuré, mais sur une
  machine partagée et avec un seul fil de krigeage : il serait plus court sur une machine libre.
- **Un seul budget.** $B = 4000$ s. Un budget plus long changerait les écarts (la v1 s'arrête seule ; la v2 et la
  montée continuent) ; les courbes montrent la perte à tout coût inférieur à $B$, pas au-delà.
- **La montée est simplifiée.** Pas de garde NeuralFoil, pas de cavitation, pas de contrainte de raideur autre que le
  domaine ; ses redémarrages sont un ajout (le script n'en a pas) ; elle ne voit jamais le niveau 2, comme le vrai
  script.
- **Ce que le vrai problème ajoute** : 10 à 12 scores avec un domaine non convexe (règles linéaires + raideur), le
  point fixe VPP ↔ codes à plusieurs équilibres, la FSI, des conditions pondérées par un profil de vent, et des
  temps hors codes plus grands (MDS/CasADi au lieu d'un VPP analytique).
- **Un seul jeu de réglages par bras** : aucun réglage n'a été ajusté pour faire gagner un bras.
""")
md(r"""
## 7. Conclusions

__CONCLUSIONS__
""")

nb = nbformat.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "venv-mds", "display_name": "venv-mds", "language": "python"}
PLANNED = repr(PLANNED_MINUTES)
CONCL = CONCLUSIONS or "*(À écrire après lecture des résultats : voir la synthèse 4.10 et « où la v2 perd ».)*"
for c in nb["cells"]:
    c["source"] = c["source"].replace("__PLANNED__", PLANNED).replace("__CONCLUSIONS__", CONCL)
nbformat.write(nb, HERE / "benchmark_cosa.ipynb")
print("written", HERE / "benchmark_cosa.ipynb", len(cells), "cells")
