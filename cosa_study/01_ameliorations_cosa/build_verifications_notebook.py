"""
Builds verifications_boucle_cosa.ipynb (cells only, not executed): ONE FUNCTION PER PART, each returning its list
of cells, assembled in PARTS. The parts of other lots are added as new functions (the cells of the older builder
work_lot_B/build_nb.py fit the same mould: wrap them in a function returning their cells, add their rows to
PROMISES). Every part calls set_verdict(key, verdict, criterion) for its promises: the head table (a display
updated in place) is filled at execution, from the numbers of the run.

    ..\\..\\.venv-mds\\Scripts\\python build_verifications_notebook.py [--out NOTEBOOK] [--quick]

--quick: a short check of the chain (4 sections, few references), written elsewhere; never the delivered notebook.
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "verifications_boucle_cosa.ipynb"

# head table: (key, part, promise), one row per promise of every part
PROMISES = [
    ("P1", "A. Point fixe VPP ↔ codes", "Le point fixe converge, en quelques tours."),
    ("P2", "A. Point fixe VPP ↔ codes", "À la convergence, la vitesse est celle des codes : celle du VPP résolu sur "
                                        "la vraie surface de réponse de la section, à l'erreur d'interpolation de "
                                        "cette surface près."),
    ("P3", "A. Point fixe VPP ↔ codes", "Cela tient aussi loin des données et avec un modèle grossier."),
    ("B1", "B1. Réévaluer les sections déjà vues", "Re-résoudre les sections déjà vues avec le modèle amélioré "
                                                   "corrige des choix anciens, à coût faible."),
    ("B2", "B2. Un pas de gradient en plus du tirage", "Le gradient du gain prédit propose de meilleures candidates "
                                                       "que le tirage au hasard."),
    ("C", "C. Échecs du code haut niveau, par section", "Traiter un échec du code haut niveau comme une propriété de "
                                                        "la section supprime les échecs répétés et leur coût, sans "
                                                        "changer ce que la boucle apprend."),
    ("D1", "D. Modèle de vitesse induit", "Au premier ordre, l'erreur de vitesse d'une section ne dépend de l'erreur "
                                          "du modèle qu'à son attitude d'équilibre."),
    ("D2", "D. Modèle de vitesse induit", "L'écart-type généralisé du gain mesure de façon calibrée l'erreur réelle "
                                          "du modèle sur la vitesse, y compris loin des données."),
    ("D2b", "D. Modèle de vitesse induit", "L'amélioration espérée calculée sur le modèle de vitesse induit met en "
                                           "tête des sections vraiment bonnes."),
    ("D3", "D. Modèle de vitesse induit", "La définition de « loin », avec la division par deux, couvre le domaine."),
    ("E1", "E. La nouvelle boucle", "La nouvelle boucle trouve l'optimum global du problème à deux bassins là où "
                                    "l'ancienne reste dans le bassin local, à budget de temps de codes égal."),
    ("E2", "E. La nouvelle boucle", "Si on la laissait tourner indéfiniment, elle explorerait tout le domaine."),
    ("E3", "E. La nouvelle boucle", "Elle le fait à un coût borné."),
    ("E4", "E. La nouvelle boucle", "La chaîne fonctionne de bout en bout sur les vrais codes (contrôle)."),
    ("G1", "G. Validation élargie du point fixe", "Là où les équations fixent l'équilibre, le point fixe redonne la "
                                                  "vitesse et l'attitude de la référence sur toute une grille large "
                                                  "de conditions de vent."),
    ("G2", "G. Validation élargie du point fixe", "Là où une attitude est sur une borne ou une inconnue est libre, le "
                                                  "biais est mesuré et borné."),
    ("G3", "G. Validation élargie du point fixe", "Là où il n'existe pas d'équilibre, le point fixe ne rend jamais une "
                                                  "valeur fausse en silence."),
    ("H1", "H. Point fixe : consolidation", "Là où G1 échoue, l'écart restant est celui de la référence (polynôme de "
                                            "degré 6), pas celui du point fixe : contre une référence convergée, le "
                                            "point fixe passe."),
    ("H2", "H. Point fixe : consolidation", "Un point fixe avec des calculs de niveau 1 seulement (ce que fait la "
                                            "boucle) suffit pour classer les sections, jugé contre la vérité de "
                                            "niveau 2."),
    ("H3", "H. Point fixe : consolidation", "Un modèle de coût simple, tiré des comptes mesurés, prédit le nombre de "
                                            "calculs du point fixe à une autre taille de grille de vent, et donne le "
                                            "nombre de conditions où point fixe et surface complète coûtent autant."),
]


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


# -------------------------------------------------------------------------------------------------------------------
def part_introduction():
    return [md(r"""
# Vérifications de la boucle de COSA

Ce notebook documente, **partie par partie, les preuves de chaque changement de la boucle de COSA** (le plan :
`plan_boucle_v2.md`, un lot à la fois). Chaque partie a la même forme :

1. **la promesse** : ce que le changement doit apporter, en une phrase ;
2. **la mesure** : calculée dans les cellules, codes compris, avec des `assert` qui arrêtent l'exécution si une
   vérification échoue ;
3. **le verdict** : *tenue*, *partielle* ou *non tenue*, avec le critère chiffré utilisé, écrit avant la mesure ;
4. **les limites** : ce que la mesure ne dit pas.

Le tableau ci-dessous récapitule promesses et verdicts. Il est rempli à l'exécution par les cellules de verdict de
chaque partie (il affiche « à calculer » tant qu'elles n'ont pas tourné).

**Foil rigide.** Tout ce notebook est calculé avec un foil **rigide** : pas de correction de déformation (FSI), comme
le run de référence du 17/12 (`--vpp exact`, sans `--fsi`). Les vitesses sont des vitesses de foil rigide.
""")]


def part_head_table():
    rows = ",\n    ".join(repr(row) for row in PROMISES)
    return [code(r"""
from IPython.display import Markdown, display, update_display

PROMISES = [
    __ROWS__,
]
VERDICTS = {}            # key -> (verdict, criterion), filled by set_verdict in each part


def verdict_table():
    lines = ["| | Partie | Promesse | Verdict | Critère et chiffres |", "|---|---|---|---|---|"]
    for key, part, promise in PROMISES:
        verdict, criterion = VERDICTS.get(key, ("à calculer", "cellule de verdict de la partie"))
        cells = [str(v).replace("|", "\\|") for v in (key, part, promise, verdict, criterion)]   # a | ends a cell
        lines.append("| {} | {} | {} | **{}** | {} |".format(*cells))
    return Markdown("\n".join(lines))


def set_verdict(key, verdict, criterion):
    # fills the row of the head table (the display of this cell is updated in place)
    VERDICTS[key] = (verdict, criterion)
    update_display(verdict_table(), display_id="tableau_verdicts")


display(verdict_table(), display_id="tableau_verdicts")
""".replace("__ROWS__", rows))]


# -------------------------------------------------------------------------------------------------------------------
def part_point_fixe():
    cells = []
    cells.append(md(r"""
## Partie A — Point fixe VPP ↔ codes : convergence, et vérification contre de vraies surfaces de réponse

**L'idée testée.** Pour juger une section, COSA résout le VPP sur un *modèle* des efforts du foil, pas sur les codes.
Le « point fixe » corrigerait ce modèle là où le bateau navigue vraiment :

1. résoudre le VPP sur le modèle : une attitude d'équilibre par condition de vent ;
2. lancer le vrai code à ces attitudes et ajouter ces calculs au modèle ;
3. résoudre de nouveau : l'équilibre bouge un peu ;
4. s'arrêter quand il ne bouge plus.

**Les trois promesses.**

- **P1** : le point fixe converge, en quelques tours.
- **P2** : à la convergence, la vitesse est celle des codes, c'est-à-dire celle du VPP résolu sur la vraie surface de
  réponse de la section (les codes sur toute la grille d'attitudes, sans modèle), à l'erreur d'interpolation de cette
  surface près.
- **P3** : cela tient aussi loin des données et avec un modèle grossier.

**Foil rigide** (rappel) : pas de FSI. Rien de COSA n'est modifié : le notebook appelle ses fonctions, et le module
d'aide `point_fixe.py` (testé sur un cas analytique par `test_point_fixe.py`) fait la tenue des comptes.
"""))
    cells.append(md(r"""
### Vocabulaire, une notion à la fois

- **Section** $z$ : le profil du foil, décrit par 10 scores d'ACP (coordonnées « blanchies » : 1 = un écart-type de
  la famille de profils). La distance entre deux sections est la distance entre leurs scores.
- **Attitude** $a$ : les trois angles du foil, cant, rake et yaw (en degrés), dans la boîte cant 0 à 8°,
  rake −1,5 à 1,5°, yaw −6 à 6°.
- **Efforts** $F(z, a)$ : les 6 coefficients du torseur du foil (Fx, Fy, Fz, Mx, My, Mz).
- **Codes** : les calculs d'efforts. *Niveau 1* : NPLLT × NeuralFoil (≈ 0,4 s par calcul). *Niveau 2* : AVL × XFOIL
  (la polaire XFOIL d'une section se calcule une fois, ≈ 220 s, puis ≈ 8 s par attitude).
- **Modèle** : le co-krigeage de COSA (`TorsorCoKriging`), qui prédit les efforts en tout $(z, a)$ à partir des
  calculs déjà faits, aux deux niveaux. Sa prédiction de *niveau 2* (« haut niveau ») est celle que lit le VPP de
  COSA ; il sait aussi donner sa prédiction de *niveau 1* seul.
- **VPP** : le programme de prédiction de vitesse (MDS, nouveau solveur exact). Pour une condition de vent (angle TWA,
  force TWS), il cherche l'équilibre du bateau : vitesse et attitude.
- **Surface de réponse** d'une section : ses efforts en fonction de l'attitude, à section fixée. Le VPP de COSA lit
  une surface polynomiale (Chebyshev) ajustée sur le modèle (degré 10 par angle).
- **Référence « par les codes »** : la surface de réponse obtenue en lançant le code sur toute une grille
  d'attitudes (les $(n+1)^3$ nœuds de Chebyshev de la boîte, $n$ = degré), sans aucun modèle, et le VPP résolu
  dessus. C'est ce que dirait « la vérité » des codes, à l'interpolation près.
- **Point fixe** : un état qui ne change plus quand on refait la boucle (résoudre, calculer, injecter). On dit que la
  boucle *converge* quand les déplacements d'un tour au suivant deviennent plus petits que des tolérances fixées.
- **Ensemble actif** d'une solution du VPP : les inconnues du VPP (vitesse, dérive, gîte, assiette, déplacement,
  safran, *flat* de la voile) qui sont **sur une borne**, et les inégalités actives (plafond de gîte). Le nombre de
  **degrés de liberté** $d$ = inconnues libres − 6 équations − inégalités actives. Si $d = 0$, les équations seules
  fixent l'état : seule la *valeur* des efforts à l'équilibre compte. Si $d > 0$, une inconnue est **libre** : la
  vitesse est un vrai maximum, qui dépend aussi de la *pente* du modèle ; un biais du second ordre est alors
  attendu même quand le modèle est juste au point.
"""))
    cells.append(md(r"""
### Mise en place

Le run de référence est le run terminé du 17/12 (`cosa/runs/2026-12-17_1837_vpp_exact_rigid_profile_v3_k10`). On en
lit le modèle final et les réglages des codes (`config.json` : niveaux `nf_llt` et `avl`, transition forcée à 3 % de
la corde, pas de second essai à 5 %). Les 9 conditions de vent sont celles de `profile_v5` (45, 80 et 130° de TWA,
trois vents chacune, poids 1/9). Les calculs de codes de ce notebook sont tous enregistrés dans
`work_point_fixe/codes/data/evaluations.csv`, et sa progression dans `work_point_fixe/codes/run.log`.
"""))
    cells.append(code(r"""
import copy
import json
import os
import pickle
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*np\.dot\(\) is faster")     # numba, inside MDS: performance only
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine: 2 BLAS threads

HERE = Path(r"__HERE__")                             # folder of point_fixe.py
COSA = HERE.parents[1] / "cosa"
WORK = Path(r"__WORK__") / "work_point_fixe"         # files written by this notebook, and the runner's polar cache
RUN = COSA / "runs" / "2026-12-17_1837_vpp_exact_rigid_profile_v3_k10"
QUICK = __QUICK__                                    # False = the full study

config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
assert config["levels"] == ["nf_llt", "avl"] and config["xtr"] == [0.03, 0.03] and config["no_xtr_fallback"]
assert config["fsi"] is False and config["vpp"] == "exact"            # rigid foil, new VPP
# the codes of the run (run_real_vpp.py --xtr 0.03 --no-xtr-fallback): read by src.foil_codes when it is imported,
# here and in the worker processes
os.environ["VPP_FOIL_XTR"] = ",".join(str(v) for v in config["xtr"])
os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"

for path in (COSA.parent / "mfego", COSA, COSA / "validation_experiments", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
from plotly.subplots import make_subplots            # noqa: E402
from experiments import FinishedRun                  # noqa: E402
from src import foil_codes                           # noqa: E402
from src.foil_codes import CODE_LEVELS               # noqa: E402
from src.operating_profile import OperatingProfile   # noqa: E402
from src.run_dir import RunDir                       # noqa: E402
from src.vpp_optimize import CodeRunner, RealFoilProblem   # noqa: E402
from src.vpp_targeted import TorsorCoKriging         # noqa: E402
import point_fixe as pf                              # noqa: E402

assert foil_codes.FLOW["xtr"] == [0.03, 0.03] and foil_codes.XTR_FALLBACK is None
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

run = FinishedRun(RUN)                               # final model (conditioned again), search space, sections
nodes = OperatingProfile.from_json(COSA / "profiles" / "profile_v5.json").nodes()
conditions = [(node["twa"], node["tws"]) for node in nodes]
weights = np.array([node["weight"] for node in nodes])
cond_names = [f"{twa:.0f}°/{tws:.1f} nd" for twa, tws in conditions]
assert len(conditions) == 9 and np.isclose(weights.sum(), 1.0)
print("conditions:", ", ".join(cond_names), "| weights", np.round(weights, 4))
print("final model of the run, points per level:", run.surrogate.sizes, "| VPP foil of the run:", config["vpp_foil"])
"""))
    cells.append(code(r"""
N_CODE_WORKERS, N_VPP_WORKERS = 8, 4      # + this kernel + nbconvert = 14 processes (at most 16 on this machine)
# COSA_NB_WORKERS caps the processes at re-execution from the caches (1 = everything in this kernel; same results)
N_CODE_WORKERS, N_VPP_WORKERS = (min(n, int(os.environ.get("COSA_NB_WORKERS", n))) for n in (N_CODE_WORKERS, N_VPP_WORKERS))
(WORK / "results").mkdir(parents=True, exist_ok=True)
LOG = RunDir(WORK / "codes")              # the runner's folder: data/evaluations.csv, run.log (progress)
log = LOG.log
problem = RealFoilProblem(run.pca, run.family)                  # rigid run: no Ixx reference, no FSI
runner = CodeRunner(problem, LOG, n_workers=N_CODE_WORKERS,
                    levels=[CODE_LEVELS[name][0] for name in config["levels"]])
vpp = pf.VPPSolver(WORK / "vpp", conditions, n_workers=N_VPP_WORKERS, degree=config["vpp_degree"][0])
BOX = vpp.box                             # cant, rake, yaw (+ speed, unused: rigid foil)
assert np.allclose(BOX[:3], np.array(problem.attitude_bounds))  # the VPP box = the box of the model


def codes(tag):
    # run_codes(x, level) -> (outputs (m, 7), seconds (m,)) of the runner, every run recorded with this tag
    def run_codes(x, level):
        y, infos = runner.run_tasks(x, level, tag=tag)
        return y, np.array([info["time_s"] for info in infos])
    return run_codes


def cached(name, compute):
    # protection against a stop of the machine: a result written by THIS notebook is read back, not recomputed
    # (delete work_point_fixe/results to recompute everything)
    path = WORK / "results" / f"{name}.pkl"
    if path.exists():
        log(f"{name}: read back from work_point_fixe/results")
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


log(f"start of the notebook: run {RUN.name}, {len(conditions)} conditions, codes {config['levels']}, "
    f"xtr {config['xtr']}, QUICK {QUICK}")
"""))
    cells.append(md(r"""
### Les 16 sections

- la **section actuelle** (le départ du run) et la **titulaire** finale du run ;
- 4 sections **proches** à 0,3 de la titulaire et 4 à 1 (tirées comme le fait COSA, `run.local_sections`, graines 1
  et 2) ;
- 6 sections **lointaines**, n'importe où dans la famille (`run.global_sections`, graine 3).

Toutes appartiennent à la famille admissible. Le tableau donne leur distance à la titulaire et à la **section calculée
la plus proche** dans les données de chaque modèle : c'est la mesure de « loin des données ».
"""))
    cells.append(code(r"""
incumbent, current = run.best, run.sections["current_section"]
local03 = run.local_sections(incumbent, 0.3, 4, seed=1)
local1 = run.local_sections(incumbent, 1.0, 4, seed=2)
far = run.global_sections(6, seed=3)
assert len(local03) == 4 and len(local1) == 4 and len(far) == 6
sections = ([{"name": "current", "group": "current", "scores": current},
             {"name": "incumbent", "group": "incumbent", "scores": incumbent}]
            + [{"name": f"local0.3_{i}", "group": "local 0.3", "scores": z} for i, z in enumerate(local03)]
            + [{"name": f"local1_{i}", "group": "local 1", "scores": z} for i, z in enumerate(local1)]
            + [{"name": f"far_{i}", "group": "far", "scores": z} for i, z in enumerate(far)])
assert run.admissible(np.array([s["scores"] for s in sections])).all()
if QUICK:
    sections = [s for s in sections if s["name"] in ("current", "incumbent", "local1_0", "far_0")]
SECTION = {s["name"]: s for s in sections}
GROUPS = ["current", "incumbent", "local 0.3", "local 1", "far"]

# the start design of the run = its first points (checked in the next cell)
N_START = {1: 256, 2: 56}
design = {"M1": [x[:, :run.k] for x in run.surrogate.x_lists],
          "M2": [x[:N_START[l + 1], :run.k] for l, x in enumerate(run.surrogate.x_lists)]}


def nearest(z, points):
    return float(np.min(np.linalg.norm(points - z, axis=1)))


table = pd.DataFrame([{"section": s["name"], "group": s["group"],
                       "dist. incumbent": np.linalg.norm(s["scores"] - incumbent),
                       "M1 nearest L1": nearest(s["scores"], design["M1"][0]),
                       "M1 nearest L2": nearest(s["scores"], design["M1"][1]),
                       "M2 nearest L1": nearest(s["scores"], design["M2"][0]),
                       "M2 nearest L2": nearest(s["scores"], design["M2"][1])} for s in sections])
print(f"{len(sections)} sections (distances in whitened scores)")
table.round(3)
"""))
    cells.append(md(r"""
### Les deux modèles de départ

- **M1** : le modèle final du run (1189 points au niveau 1, 334 au niveau 2), avec ses hyperparamètres.
- **M2**, le **modèle grossier** : la même classe et les mêmes réglages, reconstruite sur le **plan de départ seul**
  du run, hyperparamètres ajustés sur ces points (comme le run l'a fait à son premier lot).

On identifie le plan de départ par son étiquette `start` dans `data/evaluations.csv`, on vérifie ses effectifs contre
la ligne du journal du run (« start design: level 1 256 ok / 256, level 2 56 ok / 64 ») et on vérifie que ce sont bien
les premiers points du modèle final, dans le même ordre. Les deux copies ne gardent que les **6 co-krigeages des
efforts** : le septième (Cpmin) n'est pas lu par le VPP.
"""))
    cells.append(code(r"""
evaluations = pd.read_csv(RUN / "data" / "evaluations.csv")
start = evaluations[evaluations["tag"] == "start"]
counts = [int(((start.level == l) & start.ok).sum()) if i == 0 else int((start.level == l).sum())
          for l in (1, 2) for i in (0, 1)]
logged = [int(v) for v in re.search(r"start design: level 1 (\d+) ok / (\d+), level 2 (\d+) ok / (\d+)",
                                    (RUN / "run.log").read_text(encoding="utf-8")).groups()]
print("start design in evaluations.csv (ok / run, per level):", counts, "| run.log:", logged)
assert counts == logged == [256, 256, 56, 64]
inputs, outputs = [f"x{i}" for i in range(run.k + 3)], ["Fx", "Fy", "Fz", "Mx", "My", "Mz", "Cpmin"]
for level in (1, 2):
    rows = start[(start.level == level) & start.ok]
    assert len(rows) == N_START[level]
    # the CSV keeps 16 significant digits: a 1e-12 tolerance
    assert np.allclose(run.surrogate.x_lists[level - 1][:N_START[level]], rows[inputs].to_numpy(float), rtol=0, atol=1e-12)
    assert np.allclose(run.surrogate.y_lists[level - 1][:N_START[level]], rows[outputs].to_numpy(float),
                       rtol=1e-12, atol=1e-12, equal_nan=True)


def final_model():
    # the run's final model, its 6 effort co-krigings (same hyperparameters, same data)
    model = copy.copy(run.surrogate)
    model.models = [copy.deepcopy(m) for m in run.surrogate.models[:6]]
    model.n_models, model.n_threads = 6, 3
    model.x_lists = [x.copy() for x in run.surrogate.x_lists]
    model.y_lists = [y.copy() for y in run.surrogate.y_lists]
    return model


M1 = final_model()
x_check = np.column_stack([np.repeat(incumbent[None], 50, 0), problem.lo + np.random.default_rng(0).random((50, 3))
                           * (problem.hi - problem.lo)])
for level in (1, 2):
    assert np.allclose(M1.predict(x_check, level)[:, :6], run.surrogate.predict(x_check, level)[:, :6], rtol=0, atol=1e-12)

started = time.perf_counter()
M2 = TorsorCoKriging(run.surrogate.bounds, costs=run.surrogate.costs, seed=run.surrogate.seed, n_models=6,
                     n_threads=3, share_lengthscales=run.surrogate.share_lengthscales,
                     n_outputs=run.surrogate.n_outputs)
for level in (1, 2):
    M2.add(level, run.surrogate.x_lists[level - 1][:N_START[level]], run.surrogate.y_lists[level - 1][:N_START[level]])
M2.fit(refit=True)
log(f"M2 rebuilt on the start design {M2.sizes}, hyperparameters fitted in {time.perf_counter() - started:.0f} s")
for name, model in (("M1", M1), ("M2", M2)):
    rho = [round(float(m.rhos[0]), 3) for m in model.models]
    noise = [[float(f"{m.gps[l].get_noise_variance():.2e}") for m in model.models] for l in (0, 1)]
    print(f"{name}: points {model.sizes}, rho per effort {rho}")
    print(f"    noise variance level 1 {noise[0]}\n    noise variance level 2 {noise[1]}")
"""))
    cells.append(md(r"""
### La référence par les codes, niveau 1, degré 4

Pour chaque section : le code de niveau 1 aux $5^3 = 125$ nœuds de Chebyshev de la boîte d'attitudes
(`point_fixe.code_surface`, sur `vpp_exact.grid_points`), le polynôme de degré 4 par angle qui passe par ces 125
valeurs (`vpp_exact.fit`), puis le VPP résolu sur ce polynôme pour les 9 conditions (même construction et même
résolution que COSA, `ExactVPP.build`). La surface de degré 4 est donnée **directement** au VPP ; la cellule suivante
vérifie que c'est la même chose que de passer par l'interpolation de degré 10 qu'utilise COSA.

La première section est chronométrée et le temps du reste est estimé.
"""))
    cells.append(code(r"""
def references(group, level, degree):
    # {section name: code surface (pf.code_surface) + "states" (the VPP on it)}; the surfaces one section after the
    # other (each saved), then all the VPP solves at once
    out = {}
    for i, s in enumerate(group):
        key = f"ref_{s['name']}_L{level}_d{degree}"

        def compute(s=s, key=key):
            started = time.perf_counter()
            surface = pf.code_surface(codes(key), s["scores"], level, BOX, degree)
            surface["wall_s"] = time.perf_counter() - started
            return surface
        out[s["name"]] = cached(key, compute)
        r = out[s["name"]]
        if i == 0:
            log(f"reference L{level} d{degree}, first section {s['name']}: {len(r['x'])} runs, {r['wall_s']:.0f} s wall "
                f"-> about {r['wall_s'] * len(group) / 60:.1f} min for the {len(group)} sections")
        if r["n_failed"]:
            log(f"reference L{level} d{degree} {s['name']}: {r['n_failed']} failed runs: no surface")
    names = [n for n, r in out.items() if r["coefficients"] is not None]
    for n, states in zip(names, vpp.solve_coefficients([out[n]["coefficients"] for n in names], with_gradient=True)):
        out[n]["states"] = states
    return out


def describe(refs):
    rows = []
    for name, r in refs.items():
        states = r.get("states", [])
        rows.append({"section": name, "runs": len(r["x"]), "failed runs": r["n_failed"], "wall s": r["wall_s"],
                     "code s (sum)": r["seconds"].sum(),
                     "VPP solved": sum(st["success"] for st in states),
                     "weighted speed kt": float(np.sum(weights * [st["speed"] for st in states])) if states else np.nan,
                     "free (dof>0)": sum((st["dof"] or 0) > 0 for st in states),
                     "speed on bound": sum(st["speed_on_bound"] for st in states)})
    return pd.DataFrame(rows)


REF = {1: references(sections, 1, 4)}
describe(REF[1]).round(4)
"""))
    cells.append(md(r"""
### Une vérification : deux façons de donner une surface au VPP

1. La surface de degré 4 des codes, donnée telle quelle (cellule précédente), ou interpolée au degré 10 comme COSA le
   fait pour son modèle : un polynôme de degré 4 est reproduit **exactement** par l'interpolation de degré 10
   (coefficients au-delà de 4 nuls). Les équilibres doivent être les mêmes.
2. La résolution de ce notebook (`point_fixe.solve_surface`, qui garde en plus l'ensemble actif) doit redonner
   exactement celle de COSA (`ExactVPP.solve_section`) sur le modèle M1.
"""))
    cells.append(code(r"""
c4 = REF[1]["incumbent"]["coefficients"]
c10 = vpp.surface(lambda x: pf.surface_values(c4, BOX, x[:, -3:]), incumbent)
above = c10.copy()
above[:5, :5, :5] = 0.0
print(f"degree-10 interpolation of the degree-4 surface: max |coefficient - degree 4| "
      f"{np.abs(c10[:5, :5, :5] - c4).max():.1e}, max |coefficient above 4| {np.abs(above).max():.1e}")
assert np.allclose(c10[:5, :5, :5], c4, rtol=0, atol=1e-10) and np.abs(above).max() < 1e-10
direct, via10 = REF[1]["incumbent"]["states"], vpp.solve_coefficients([c10])[0]
d_speed = max(abs(a["speed"] - b["speed"]) for a, b in zip(direct, via10))
d_att = max(np.abs(a["attitude"] - b["attitude"]).max() for a, b in zip(direct, via10))
print(f"same equilibria: max |speed difference| {d_speed:.1e} kt, max |attitude difference| {d_att:.1e} deg")
assert all(a["success"] and b["success"] for a, b in zip(direct, via10)) and d_speed < 1e-5 and d_att < 1e-4

predict = lambda x: M1.predict(x)                                       # noqa: E731
ours = vpp.solve_many([(predict, incumbent)])[0]
theirs = vpp.vpp.solve_section(predict, incumbent, 1.0, conditions)
d_ours = max(abs(a["speed"] - b["speed"]) for a, b in zip(ours, theirs))
print(f"point_fixe.solve_surface vs ExactVPP.solve_section on M1: max |speed difference| {d_ours:.1e} kt")
assert d_ours < 1e-9 and all(np.allclose(a["unknowns"], b["unknowns"], rtol=0, atol=1e-9) for a, b in zip(ours, theirs))
"""))
    cells.append(md(r"""
### La référence par les codes, niveau 2, degré 4 : un point d'abord

Au niveau 2, une section dont la polaire XFOIL échoue coûte ≈ 360 s et échoue de nouveau à chaque attitude. Règle :
pour chaque section retenue (actuelle, titulaire, une proche à 1, une lointaine), **un seul calcul de niveau 2
d'abord** (le premier nœud de la grille ; il calcule et met en cache la polaire). S'il échoue, la section est notée
et on prend la suivante du même groupe. Les quatre premiers calculs partent ensemble.
"""))
    cells.append(code(r"""
L2_GROUPS = ["incumbent"] if QUICK else ["current", "incumbent", "local 1", "far"]


def choose_level2():
    pending = {g: [s for s in sections if s["group"] == g] for g in L2_GROUPS}
    chosen, failed, probes = {}, [], []
    while any(g not in chosen and pending[g] for g in L2_GROUPS):
        batch = [(g, pending[g].pop(0)) for g in L2_GROUPS if g not in chosen and pending[g]]
        x = np.vstack([np.concatenate([s["scores"], pf.attitude_grid(BOX, 4)[0]]) for _, s in batch])
        y, infos = runner.run_tasks(x, 2, tag="probe_L2")
        for (g, s), y_i, info in zip(batch, y, infos):
            probes.append({"section": s["name"], "group": g, "ok": bool(np.all(np.isfinite(y_i))),
                           "seconds": info["time_s"], "error": info["error"][:160]})
            if probes[-1]["ok"]:
                chosen[g] = s["name"]
            else:
                failed.append(s["name"])
                log(f"level 2 failed for {s['name']} ({info['time_s']:.0f} s): {info['error'][:120]}")
    return {"chosen": chosen, "failed": failed, "probes": probes}


L2 = cached("level2_selection", choose_level2)
print(pd.DataFrame(L2["probes"]).to_string())
missing = [g for g in L2_GROUPS if g not in L2["chosen"]]
print("sections at level 2:", L2["chosen"], "| failed at level 2:", L2["failed"] or "none",
      "| groups without a level-2 section:", missing or "none")
L2_SECTIONS = [SECTION[L2["chosen"][g]] for g in L2_GROUPS if g in L2["chosen"]]
REF[2] = references(L2_SECTIONS, 2, 4)
describe(REF[2]).round(4)
"""))
    cells.append(md(r"""
### L'erreur d'interpolation de la référence elle-même : degré 6

La référence de degré 4 n'est qu'une interpolation des codes. Pour savoir de combien elle peut se tromper, on refait
la surface au **degré 6** ($7^3 = 343$ calculs) : au niveau 1 pour les 4 sections du niveau 2, au niveau 2 pour la
titulaire. L'écart des vitesses et des attitudes d'équilibre entre degrés 4 et 6, $\varepsilon$, est l'erreur propre
de la référence : c'est la marge de la promesse P2 (« à l'erreur d'interpolation près »). On la retient par niveau
comme le plus grand écart mesuré, et on la met en face des repères de COSA : gain minimal pour changer de titulaire
0,002 nd, tolérance de convergence d'une région 0,01 nd.
"""))
    cells.append(code(r"""
MIN_GAIN, CONVERGE_TOL = config["min_gain"], config["converge"][1]     # COSA's yardsticks: 0.002 kt, 0.01 kt
REF6 = {1: references(L2_SECTIONS, 1, 6),
        2: {} if QUICK else references([SECTION["incumbent"]], 2, 6)}


def state_gap(ref_a, ref_b):
    # per condition: speed b - a, largest attitude difference (both solved), NaN otherwise
    out = []
    for sa, sb in zip(ref_a["states"], ref_b["states"]):
        ok = sa["success"] and sb["success"]
        out.append((sb["speed"] - sa["speed"] if ok else np.nan,
                    np.abs(sb["attitude"] - sa["attitude"]).max() if ok else np.nan, sa["dof"], sb["dof"]))
    return np.array(out, dtype=float)


rows = []
for level in (1, 2):
    for name, r6 in REF6[level].items():
        gap = state_gap(REF[level][name], r6)
        for c in range(len(conditions)):
            rows.append({"level": level, "section": name, "condition": cond_names[c], "dV kt (d6 - d4)": gap[c, 0],
                         "d attitude deg": gap[c, 1], "dof d4": gap[c, 2], "dof d6": gap[c, 3]})
eps_table = pd.DataFrame(rows)
EPS, EPS_W, EPS_A = {}, {}, {}
for level in (1, 2):
    part = eps_table[eps_table.level == level]
    EPS[level] = float(part["dV kt (d6 - d4)"].abs().max()) if len(part) else np.nan
    EPS_A[level] = float(part["d attitude deg"].max()) if len(part) else np.nan
    EPS_W[level] = (float(max(abs(np.nansum(weights * g["dV kt (d6 - d4)"].to_numpy())) for _, g in part.groupby("section")))
                    if len(part) else np.nan)
    print(f"level {level}: reference error eps = max |V(d6) - V(d4)| = {EPS[level]:.5f} kt per condition, "
          f"{EPS_W[level]:.5f} kt weighted, attitude {EPS_A[level]:.4f} deg "
          f"(COSA: min gain {MIN_GAIN} kt, convergence {CONVERGE_TOL} kt)")
    if np.isfinite(EPS[level]) and EPS[level] > MIN_GAIN:
        print(f"   -> at level {level} the degree-4 reference is NOT accurate enough to judge a speed at COSA's 0.002 kt")
print(describe(REF6[1]).round(4).to_string())
if REF6[2]:
    print(describe(REF6[2]).round(4).to_string())
eps_table.round(5)
"""))
    cells.append(md(r"""
### Le point fixe au niveau 1 seul (E1)

Le VPP de COSA lit la prédiction de *haut niveau* du modèle. Pour comparer à une référence de **niveau 1** sans
mélanger les niveaux, l'expérience E1 fait tourner le VPP sur la **prédiction de niveau 1** du modèle (le
co-krigeage la donne : `predict(x, level=1)`, conditionnée sur toutes les données) et n'injecte que des calculs de
niveau 1. Pour chaque section et chaque modèle de départ (M1, M2), sur une **copie** du modèle :

1. tour 0 : VPP sur le modèle → 9 attitudes d'équilibre ;
2. tour $k$ : le code aux 9 attitudes, l'écart modèle − code y est noté **avant** l'injection, les 9 calculs sont
   ajoutés au modèle, qui est **conditionné** sans changer ses hyperparamètres (`fit(refit=False)`), puis le VPP est
   résolu de nouveau ;
3. arrêt quand **toutes** les attitudes bougent de moins de $10^{-3}$° et toutes les vitesses de moins de
   $10^{-4}$ nd entre deux tours, ou après **10 tours** (non convergé : c'est un résultat, montré plus bas).

Les 32 points fixes avancent ensemble (les calculs d'un tour partent en un seul lot).
"""))
    cells.append(code(r"""
MODELS = {"M1": M1, "M2": M2}


def make(pairs, predict_level, inject_levels, refit):
    # pairs [(model name, section)]: one fixed point each, on a deep copy of the model
    def factory():
        fps = []
        for m, s in pairs:
            model = copy.deepcopy(MODELS[m])
            model.n_threads = 6 if refit else 3            # a refit of 6 co-krigings: one thread per co-kriging
            fps.append(pf.FixedPoint(f"{s['name']}|{m}", model, s["scores"], predict_level, inject_levels,
                                     refit=refit, max_iter=10, tol_attitude=1e-3, tol_speed=1e-4))
        return fps
    return factory


def every(models, group):
    return [(m, s) for m in models for s in group]


def experiment(key, factory):
    def compute():
        started = time.perf_counter()
        fps = factory()
        log(f"{key}: {len(fps)} fixed points")
        records = pf.run_fixed_points(fps, vpp.solve_many, codes(key), lambda m: log(f"{key}: {m}"))
        return {"records": records, "wall_s": time.perf_counter() - started}
    result = cached(key, compute)
    log(f"{key}: done in {result['wall_s'] / 60:.1f} min, statuses "
        f"{pd.Series([r['status'] for r in result['records']]).value_counts().to_dict()}")
    return result


EXP = {"E1": experiment("E1_conditioning", make(every(["M1", "M2"], sections), 1, (1,), False))}
"""))
    cells.append(md(r"""
### Réajuster les hyperparamètres à chaque tour (sous-ensemble)

Même expérience E1, mais après chaque injection les hyperparamètres du modèle sont **réajustés**
(`fit(refit=True)`, comme le run le fait périodiquement). Question : la limite ou le nombre de tours changent-ils ?

**Réduction (coût)** : un réajustement de M1 (≈ 1500 points, 6 co-krigeages) prend ≈ 5 min, mesuré, et les
réajustements des points fixes d'un tour se suivent. Le sous-ensemble est donc : **M2 sur les 4 sections du
niveau 2** (≈ 10 s par réajustement), et **M1 sur 2 d'entre elles seulement**, la titulaire (près des données) et la
lointaine (loin des données).
"""))
    cells.append(code(r"""
REFIT_M1 = [s for s in L2_SECTIONS if s["group"] in ("incumbent", "far")]
EXP["E1r"] = experiment("E1_refit", make(every(["M1"], REFIT_M1) + every(["M2"], L2_SECTIONS), 1, (1,), True))
"""))
    cells.append(md(r"""
### Les deux niveaux (E2)

Le cas de COSA : le VPP lit la prédiction de **haut niveau** du modèle, et à chaque attitude d'équilibre on lance
**les deux codes** (niveau 1 et niveau 2 au même point : le plan reste emboîté, un point de niveau 2 n'entre que si
le niveau 1 au même point est entré). Comparaison avec la référence de **niveau 2**, sur les 4 sections du niveau 2,
modèles M1 et M2, conditionnement sans réajustement.
"""))
    cells.append(code(r"""
EXP["E2"] = experiment("E2_two_levels", make(every(["M1", "M2"], L2_SECTIONS), None, (1, 2), False))
"""))
    cells.append(md(r"""
### Mesures

Un tableau par condition (une ligne par expérience, section, modèle et condition) et un tableau par point fixe. Les
écarts $e = V - V_\text{réf}$ sont pris contre la référence de degré 4 du niveau de l'expérience (niveau 1 pour E1,
niveau 2 pour E2). « Tour 0 » = ce que le modèle seul aurait dit ; « convergé » = le dernier tour. La vitesse
pondérée est $\sum_c w_c V_c$ sur les conditions résolues des deux côtés.
"""))
    cells.append(code(r"""
EXP_LEVEL = {"E1": 1, "E1r": 1, "E2": 2}


def gap_of(record, k, c):
    # largest |model - code| over the 6 efforts at the code run of round k for condition c, before its injection
    # (coefficient units), NaN when that condition was not run at that round
    entry = record["history"][k] if k < len(record["history"]) else None
    if entry is None or "gap" not in entry or not entry["success"][c]:
        return np.nan
    return float(np.abs(entry["gap"][max(record["inject_levels"])][int(entry["success"][:c].sum())]).max())


cond_rows, fp_rows = [], []
for exp, result in EXP.items():
    level = EXP_LEVEL[exp]
    for r in result["records"]:
        name, model = r["name"].split("|")
        ref = REF[level].get(name)
        ref_states = ref.get("states") if ref else None
        first, last = r["history"][0], r["history"][-1]
        e0, e, ok_all = np.full(len(conditions), np.nan), np.full(len(conditions), np.nan), []
        for c in range(len(conditions)):
            s0, s1 = first["states"][c], last["states"][c]
            sr = ref_states[c] if ref_states else None
            ok = bool(s1["success"] and sr is not None and sr["success"])
            ok0 = bool(s0["success"] and sr is not None and sr["success"])
            e0[c] = s0["speed"] - sr["speed"] if ok0 else np.nan
            e[c] = s1["speed"] - sr["speed"] if ok else np.nan
            cond_rows.append({
                "exp": exp, "section": name, "group": SECTION[name]["group"], "model": model, "condition": cond_names[c],
                "weight": weights[c], "status": r["status"], "rounds": r["n_rounds"], "solved": bool(s1["success"]),
                "V0": s0["speed"], "V": s1["speed"], "Vref": sr["speed"] if sr else np.nan, "e0": e0[c], "e": e[c],
                "att_err0": np.abs(s0["attitude"] - sr["attitude"]).max() if ok0 else np.nan,
                "att_err": np.abs(s1["attitude"] - sr["attitude"]).max() if ok else np.nan,
                "dof": s1["dof"], "dof_ref": sr["dof"] if sr else None,
                "bounds": ", ".join(s1["active_bounds"] + s1["active_inequalities"]),
                "bounds_ref": ", ".join(sr["active_bounds"] + sr["active_inequalities"]) if sr else "",
                "speed_on_bound": s1["speed_on_bound"],
                "first_gap": gap_of(r, 0, c), "last_gap": gap_of(r, len(r["history"]) - 2, c)})
            ok_all.append(ok and ok0)
        both = np.array(ok_all)
        runs = {l: sum(len(h["x"]) for h in r["history"] if "x" in h) for l in r["inject_levels"]}
        seconds = {l: sum(float(h["code_s"][l].sum()) for h in r["history"] if "code_s" in h) for l in r["inject_levels"]}
        fp_rows.append({
            "exp": exp, "section": name, "group": SECTION[name]["group"], "model": model, "status": r["status"],
            "rounds": r["n_rounds"], "solved": int(last["success"].sum()), "compared": int(both.sum()),
            "Ew0": float(np.sum(weights[both] * e0[both])), "Ew": float(np.sum(weights[both] * e[both])),
            "max|e0|": float(np.nanmax(np.abs(e0))) if both.any() else np.nan,
            "max|e|": float(np.nanmax(np.abs(e))) if both.any() else np.nan,
            "max att err": float(np.nanmax([row["att_err"] for row in cond_rows[-len(conditions):]])),
            "runs L1": runs.get(1, 0), "runs L2": runs.get(2, 0), "code s L1": seconds.get(1, 0.0),
            "code s L2": seconds.get(2, 0.0), "VPP solves": len(r["history"]),
            "size start": r["sizes_start"], "size end": r["sizes_end"]})
C = pd.DataFrame(cond_rows)
F = pd.DataFrame(fp_rows)
F.round(5)
"""))
    cells.append(md(r"""
**Ce qui est enregistré à chaque tour**, sur un exemple (la titulaire, modèle grossier M2, E1) : par condition,
l'attitude et la vitesse d'équilibre, le déplacement depuis le tour précédent, le plus grand écart modèle − code des
6 efforts au point calculé **avant** l'injection (en unités de coefficient), l'ensemble actif et si la vitesse est
sur sa borne.
"""))
    cells.append(code(r"""
example = next(r for r in EXP["E1"]["records"] if r["name"] == "incumbent|M2")
lines = []
for h in example["history"]:
    for c in range(len(conditions)):
        s = h["states"][c]
        gap = (np.abs(h["gap"][1][int(h["success"][:c].sum())]).max() if "gap" in h and h["success"][c] else np.nan)
        lines.append({"round": h["iteration"], "condition": cond_names[c], "cant": s["attitude"][0],
                      "rake": s["attitude"][1], "yaw": s["attitude"][2], "speed kt": s["speed"],
                      "move att deg": h["move_attitude"][c] if "move_attitude" in h else np.nan,
                      "move speed kt": h["move_speed"][c] if "move_speed" in h else np.nan,
                      "max |model - code| before injection": gap,
                      "active set": ", ".join(s["active_bounds"] + s["active_inequalities"]),
                      "dof": s["dof"], "speed on bound": s["speed_on_bound"]})
print(f"{example['name']}: {example['status']} after {example['n_rounds']} rounds, model {example['sizes_start']} -> "
      f"{example['sizes_end']}")
pd.DataFrame(lines).round(5)
"""))
    cells.append(md(r"""
### 1. Nombre de tours (P1)

Nombre de tours de codes jusqu'à la convergence, par groupe de sections et par modèle de départ (médiane / maximum,
et combien de points fixes ont convergé). La figure montre, tour après tour, le plus grand déplacement d'attitude
sur les 9 conditions (échelle logarithmique ; tirets : la tolérance $10^{-3}$°).
"""))
    cells.append(code(r"""
def summary(group):
    conv = group[group.status == "converged"]
    return pd.Series({"converged": f"{len(conv)}/{len(group)}",
                      "rounds median": float(conv.rounds.median()) if len(conv) else np.nan,
                      "rounds max": int(conv.rounds.max()) if len(conv) else np.nan})


rounds_table = F.groupby(["exp", "model", "group"], sort=False).apply(summary, include_groups=False).unstack("model")
display(rounds_table)
print("distribution of the rounds (converged fixed points):",
      F[F.status == "converged"].groupby("exp").rounds.value_counts().sort_index().to_dict())

fig = make_subplots(rows=1, cols=len(EXP), subplot_titles=[f"{k}" for k in EXP], shared_yaxes=True)
colors = {"M1": "#1f77b4", "M2": "#d62728"}
for col, (exp, result) in enumerate(EXP.items(), start=1):
    for r in result["records"]:
        name, model = r["name"].split("|")
        moves = [float(np.nanmax(h["move_attitude"])) for h in r["history"][1:]]
        fig.add_trace(go.Scatter(x=list(range(1, len(moves) + 1)), y=moves, mode="lines+markers",
                                 line=dict(color=colors[model], width=1), marker=dict(size=4), opacity=0.7,
                                 name=model, legendgroup=model, showlegend=(col == 1 and name == sections[0]["name"]),
                                 hovertext=r["name"]), row=1, col=col)
    fig.add_hline(y=1e-3, line_dash="dash", line_color="grey", row=1, col=col)
fig.update_yaxes(type="log", title_text="plus grand déplacement d'attitude (°)", row=1, col=1)
fig.update_xaxes(title_text="tour")
fig.update_layout(template="plotly_white", height=380, title="Déplacement de l'équilibre d'un tour au suivant")
fig.show()
"""))
    cells.append(md(r"""
### 2. Vitesse à la convergence contre la référence (P2)

Pour chaque point fixe : l'écart de vitesse pondérée au **tour 0** ($E_{w,0}$, ce que le modèle seul disait) et à la
**convergence** ($E_w$), et le plus grand écart par condition, en face de l'erreur propre de la référence
$\varepsilon$ (degré 4 contre 6) et des repères de COSA. La figure montre $|E_w|$ au tour 0 et à la convergence.
"""))
    cells.append(code(r"""
err = F[["exp", "section", "group", "model", "status", "rounds", "Ew0", "Ew", "max|e0|", "max|e|", "max att err"]].copy()
err["eps (level)"] = [EPS[EXP_LEVEL[e]] for e in err.exp]
display(err.round(5))
conv = F[F.status == "converged"]
for exp, part in conv.groupby("exp"):
    level = EXP_LEVEL[exp]
    print(f"{exp} (level {level}, {len(part)} converged): median |Ew0| {part.Ew0.abs().median():.5f} -> median |Ew| "
          f"{part.Ew.abs().median():.5f} kt, max |Ew| {part.Ew.abs().max():.5f} kt, max |e_c| {part['max|e|'].max():.5f} kt "
          f"| eps level {level}: {EPS[level]:.5f} kt per condition, {EPS_W[level]:.5f} kt weighted")

fig = go.Figure()
labels = [f"{r.exp} {r.section} {r.model}" for r in F.itertuples()]
fig.add_trace(go.Scatter(x=labels, y=F.Ew0.abs(), mode="markers", name="tour 0 (modèle seul)",
                         marker=dict(symbol="circle-open", size=8, color="#7f7f7f")))
fig.add_trace(go.Scatter(x=labels, y=F.Ew.abs(), mode="markers", name="dernier tour",
                         marker=dict(size=7, color="#1f77b4")))
fig.add_hline(y=MIN_GAIN, line_dash="dash", line_color="#d62728", annotation_text="gain minimal de COSA 0,002 nd")
for level, dash in ((1, "dot"), (2, "dashdot")):
    if np.isfinite(EPS_W[level]) and EPS_W[level] > 0:
        fig.add_hline(y=EPS_W[level], line_dash=dash, line_color="grey",
                      annotation_text=f"erreur propre de la référence, niveau {level}")
fig.update_yaxes(type="log", title_text="|écart de vitesse pondérée à la référence| (nd)")
fig.update_layout(template="plotly_white", height=430, title="Ce que disait le modèle seul, et la limite du point fixe")
fig.show()
"""))
    cells.append(md(r"""
### 2 bis. D'où vient l'écart qui reste ? (diagnostic, hors critère)

À la convergence, le modèle est égal au code à l'attitude d'équilibre $a^*$ (on y a injecté un calcul). L'écart qui
reste à la référence peut venir de **la référence elle-même** (son polynôme de degré 4 ne passe pas exactement par
le code en $a^*$, qui n'est pas un nœud), ou **du point fixe** (la surface de degré 10 du modèle, et les termes du
second ordre). Deux mesures, qui ne changent pas le critère du verdict :

1. **contre la référence de degré 6**, là où elle existe : si l'écart diminue, c'est la référence de degré 4 qui se
   trompait ;
2. **l'erreur de la référence en $a^*$, traduite en vitesse au premier ordre** : on connaît le code en $a^*$ (dernier
   calcul du point fixe) et la surface de référence en $a^*$ ; avec les sensibilités exactes du VPP à l'équilibre
   de référence, $\partial V/\partial C$ (`SectionVPP.gradient`),
   $\delta_\text{réf} = \partial V/\partial C \cdot \big(F_\text{code}(a^*) - F_\text{réf}(a^*)\big)$.
   Si le point fixe donne la vitesse des codes, alors $e \approx \delta_\text{réf}$ ; le reste
   $e - \delta_\text{réf}$ estime l'erreur propre du point fixe.
"""))
    cells.append(code(r"""
diag = []
for exp, result in EXP.items():
    level = EXP_LEVEL[exp]
    for r in result["records"]:
        name, model = r["name"].split("|")
        ref, ref6 = REF[level].get(name), REF6[level].get(name)
        if r["status"] != "converged" or not ref or "states" not in ref:
            continue
        entry, last = r["history"][-2], r["history"][-1]          # the last code round, the final solve
        top = max(r["inject_levels"])
        for c in range(len(conditions)):
            sr = ref["states"][c]
            if not (last["success"][c] and entry["success"][c] and sr["success"]):
                continue
            row = int(entry["success"][:c].sum())
            a_star = entry["x"][row, -3:]
            f_code = entry["y"][top][row, :6]
            delta = float(sr["gradient"] @ (f_code - pf.surface_values(ref["coefficients"], BOX, a_star)[0]))
            e = last["speed"][c] - sr["speed"]
            e6 = (last["speed"][c] - ref6["states"][c]["speed"]
                  if ref6 and "states" in ref6 and ref6["states"][c]["success"] else np.nan)
            diag.append({"exp": exp, "section": name, "group": SECTION[name]["group"], "model": model,
                         "condition": cond_names[c], "e": e, "delta_ref": delta, "e - delta_ref": e - delta, "e vs d6": e6})
D = pd.DataFrame(diag)
for exp, part in D.groupby("exp"):
    print(f"{exp}: {len(part)} conditions | median |e| {part.e.abs().median():.5f} kt, max {part.e.abs().max():.5f} | "
          f"median |e - delta_ref| {part['e - delta_ref'].abs().median():.5f} kt, max {part['e - delta_ref'].abs().max():.5f}")
    with6 = part[np.isfinite(part["e vs d6"])]
    if len(with6):
        print(f"     where a degree-6 reference exists ({len(with6)} conditions): median |e| vs d4 "
              f"{with6.e.abs().median():.5f}, vs d6 {with6['e vs d6'].abs().median():.5f} kt; max {with6.e.abs().max():.5f} "
              f"vs {with6['e vs d6'].abs().max():.5f} kt")
fig = go.Figure()
for exp, symbol in zip(D.exp.unique(), ("circle", "square", "diamond")):
    part = D[D.exp == exp]
    fig.add_trace(go.Scatter(x=part.delta_ref, y=part.e, mode="markers", name=exp, marker=dict(symbol=symbol, size=6),
                             hovertext=part.section + " " + part.model + " " + part.condition))
span = float(np.nanmax(np.abs(D[["e", "delta_ref"]].to_numpy()))) if len(D) else 1.0
fig.add_trace(go.Scatter(x=[-span, span], y=[-span, span], mode="lines", line=dict(color="grey", dash="dash"),
                         name="e = δ réf"))
fig.update_layout(template="plotly_white", height=420, width=560,
                  title="Écart à la référence contre l'erreur de la référence en a*",
                  xaxis_title="δ réf : erreur de la référence en a*, en vitesse (nd)",
                  yaxis_title="e : point fixe − référence (nd)")
fig.show()
"""))
    cells.append(md(r"""
### 3. Inconnues libres : le biais du second ordre

Les conditions où, à la convergence, une inconnue du VPP est libre ($d > 0$, la vitesse est un vrai maximum) contre
celles fixées par les équations ($d = 0$). Au point fixe le modèle est juste en valeur à l'équilibre, pas en pente :
si $d > 0$ un écart du second ordre est attendu. On le mesure contre la référence, avec son signe.
"""))
    cells.append(code(r"""
CC = C[C.status == "converged"].copy()
CC["kind"] = np.where(CC.dof.fillna(-1) > 0, "free (dof>0)", np.where(CC.dof.fillna(-1) == 0, "fixed (dof=0)", "unsolved"))
by_kind = CC.groupby(["exp", "kind"]).agg(n=("e", "size"), mean_e=("e", "mean"), median_abs_e=("e", lambda v: v.abs().median()),
                                         max_abs_e=("e", lambda v: v.abs().max()),
                                         mean_att_err=("att_err", "mean"))
display(by_kind.round(5))
print("active sets met at convergence:", CC.bounds.value_counts().to_dict())
print("active sets of the references:", CC.bounds_ref.value_counts().to_dict())
diff = CC[CC.bounds != CC.bounds_ref]
print(f"conditions whose active set differs from the reference's: {len(diff)}")
free = CC[CC.kind == "free (dof>0)"]
free[["exp", "section", "model", "condition", "dof", "dof_ref", "bounds", "bounds_ref", "e", "att_err"]].round(5) if len(free) \
    else print("no converged condition with a free unknown: every equilibrium met here is fixed by the equations")
"""))
    cells.append(md(r"""
### 4. Cas non convergés, cycles, conditions sans équilibre

Les points fixes qui n'ont pas convergé en 10 tours, avec leur historique (plus grand déplacement d'attitude et de
vitesse à chaque tour), et les conditions où le VPP n'a pas trouvé d'équilibre (sur le modèle ou sur la référence).
"""))
    cells.append(code(r"""
bad = [(exp, r) for exp, result in EXP.items() for r in result["records"] if r["status"] != "converged"]
print(f"{len(bad)} fixed points not converged")
for exp, r in bad:
    moves = [(round(float(np.nanmax(h["move_attitude"])), 5), round(float(np.nanmax(h["move_speed"])), 6))
             for h in r["history"][1:]]
    print(f"  {exp} {r['name']}: {r['status']} after {r['n_rounds']} rounds; (attitude deg, speed kt) moves {moves}")
unsolved = C[~C.solved][["exp", "section", "model", "condition", "status"]]
print(f"conditions without equilibrium on the model at the last round: {len(unsolved)}")
if len(unsolved):
    display(unsolved)
for level in (1, 2):
    for name, r in REF[level].items():
        if "states" not in r:
            print(f"reference L{level} {name}: no surface ({r['n_failed']} failed runs)")
            continue
        missed = [cond_names[c] for c, s in enumerate(r["states"]) if not s["success"]]
        if missed:
            print(f"reference L{level} {name}: VPP without equilibrium at {missed}")
on_bound = C[C.speed_on_bound]
print(f"conditions with the speed on its bound at the last round: {len(on_bound)}")
"""))
    cells.append(md(r"""
### 5. Réajuster ou seulement conditionner

Même sections, même modèle de départ : E1 (conditionnement) contre E1r (réajustement des hyperparamètres à chaque
tour). Limite à garder en tête : les hyperparamètres de M1 ont été ajustés par le run sur 1230 points (son dernier
réajustement), pas sur ses 1523 points finaux ; le premier réajustement de E1r change donc les hyperparamètres aussi
pour cette raison, pas seulement à cause des 9 points injectés.
"""))
    cells.append(code(r"""
pair = F[F.exp.isin(["E1", "E1r"])].pivot_table(index=["section", "model"], columns="exp",
                                                 values=["rounds", "Ew"], aggfunc="first")
pair = pair.dropna()
if len(pair):
    pair[("|Ew refit - Ew cond|", "")] = (pair[("Ew", "E1r")] - pair[("Ew", "E1")]).abs()
display(pair.round(5))
limits = C[C.exp.isin(["E1", "E1r"])].pivot_table(index=["section", "model", "condition"], columns="exp", values="V")
limits = limits.dropna()
if len(limits):
    print(f"largest |V(refit) - V(conditioning)| over the conditions: {(limits['E1r'] - limits['E1']).abs().max():.5f} kt")
times = [h.get("fit_s", np.nan) for r in EXP["E1r"]["records"] for h in r["history"][:-1]]
print(f"time of one refit: median {np.nanmedian(times):.0f} s, max {np.nanmax(times):.0f} s")
"""))
    cells.append(md(r"""
### 6. Coût : point fixe contre surface complète

Calculs de codes et secondes de calcul (somme des temps des calculs, comme le « code time » de COSA) pour juger une
section : point fixe (moyenne par point fixe convergé) contre surface complète de degré 4 (125 calculs). Au niveau 2
la polaire XFOIL de la section (≈ 220 s, payée une fois par section dans les deux cas) est comptée à part : elle a été
calculée par le premier calcul d'essai. Et la taille du modèle avant et après.
"""))
    cells.append(code(r"""
rows = []
for level in (1, 2):
    refs = [r for r in REF[level].values() if "states" in r]
    rows.append({"level": level, "method": "full surface d4", "runs": float(np.mean([len(r["x"]) for r in refs])),
                 "code s": float(np.mean([r["seconds"].sum() for r in refs])), "VPP solves": 1.0,
                 "error vs reference (max |Ew|)": EPS_W[level], "note": "error = its own interpolation error (d4 vs d6)"})
    for exp in [e for e in EXP if EXP_LEVEL[e] == level]:
        for model in ("M1", "M2"):
            part = F[(F.exp == exp) & (F.model == model) & (F.status == "converged")]
            if not len(part):
                continue
            rows.append({"level": level, "method": f"fixed point {exp} {model}",
                         "runs": float(part[f"runs L{level}"].mean()), "code s": float(part[f"code s L{level}"].mean()),
                         "VPP solves": float(part["VPP solves"].mean()),
                         "error vs reference (max |Ew|)": float(part.Ew.abs().max()),
                         "note": f"+ {part['runs L1'].mean():.0f} level-1 runs" if level == 2 else ""})
cost = pd.DataFrame(rows)
polar = pd.DataFrame(L2["probes"])
print(f"level-2 polar (first run of a section): {polar[polar.ok].seconds.mean():.0f} s on average "
      f"({len(polar)} probes, {int((~polar.ok).sum())} failed, {polar[~polar.ok].seconds.sum():.0f} s lost)")
display(cost.round(4))
print("model sizes (level 1, level 2): M1", M1.sizes, "M2", M2.sizes, "| after a fixed point, e.g.:",
      F.groupby(["exp", "model"])["size end"].first().to_dict())
print("wall time of the experiments:", {k: f"{v['wall_s'] / 60:.1f} min" for k, v in EXP.items()})
"""))
    cells.append(md(r"""
### Verdicts

Les critères, écrits **avant** la mesure, s'appliquent à tous les points fixes de E1, E1r et E2 :

- **P1** (converge en quelques tours) : *tenue* si **tous** les points fixes convergent (tolérances $10^{-3}$°,
  $10^{-4}$ nd) en **5 tours au plus** ; *partielle* si au moins 80 % convergent en 10 tours au plus ; *non tenue*
  sinon.
- **P2** (vitesse = celle des codes, à l'erreur de la référence près) : sur les points fixes convergés, $e_c$ =
  vitesse du point fixe − vitesse de la référence de degré 4 du même niveau. *Tenue* si $|e_c| \le \varepsilon$ pour
  toutes les conditions ($\varepsilon$ = plus grand écart degré 4 / degré 6 mesuré à ce niveau) ; *partielle* sinon,
  si l'écart de vitesse pondérée $|E_w|$ reste sous le gain minimal de COSA (0,002 nd) pour tous ; *non tenue* sinon.
- **P3** (loin des données, modèle grossier) : les critères P1 et P2 appliqués aux seuls points fixes partis de **M2**
  ou sur une section **lointaine** ; le verdict est le moins bon des deux.
"""))
    cells.append(code(r"""
ORDER = {"tenue": 0, "partielle": 1, "non tenue": 2}


def verdict_p1(part):
    converged = part.status == "converged"
    numbers = (f"{int(converged.sum())}/{len(part)} convergés, tours médiane "
               f"{part[converged].rounds.median():.0f}, max {part[converged].rounds.max():.0f}" if converged.any()
               else f"0/{len(part)} convergés")
    if converged.all() and part.rounds.max() <= 5:
        return "tenue", numbers
    if converged.mean() >= 0.8:
        return "partielle", numbers
    return "non tenue", numbers


def verdict_p2(part):
    conv = part[part.status == "converged"]
    cond = C.merge(conv[["exp", "section", "model"]], on=["exp", "section", "model"])
    cond = cond[np.isfinite(cond.e)]
    if not len(cond):
        return "non tenue", "aucun point fixe convergé comparable à une référence"
    strict = all(abs(r.e) <= EPS[EXP_LEVEL[r.exp]] for r in cond.itertuples())
    practical = bool((conv.Ew.abs() <= MIN_GAIN).all())
    worst = cond.assign(ratio=[abs(r.e) / EPS[EXP_LEVEL[r.exp]] for r in cond.itertuples()]).ratio.max()
    numbers = (f"max |e_c| {cond.e.abs().max():.4f} nd (ε niv. 1 {EPS[1]:.4f}, niv. 2 {EPS[2]:.4f}), "
               f"max |e_c|/ε {worst:.1f}, max |E_w| {conv.Ew.abs().max():.4f} nd (seuil 0,002), "
               f"{len(cond)} conditions")
    if strict:
        return "tenue", numbers
    if practical:
        return "partielle", numbers
    return "non tenue", numbers


v1, n1 = verdict_p1(F)
v2, n2 = verdict_p2(F)
hard = F[(F.model == "M2") | (F.group == "far")]
v31, n31 = verdict_p1(hard)
v32, n32 = verdict_p2(hard)
v3 = max((v31, v32), key=ORDER.get)
set_verdict("P1", v1, f"tous convergés en ≤ 5 tours (tenue), ≥ 80 % en ≤ 10 (partielle) : {n1}")
set_verdict("P2", v2, f"|e_c| ≤ ε partout (tenue), |E_w| ≤ 0,002 nd partout (partielle) : {n2}")
set_verdict("P3", v3, f"P1 et P2 sur M2 ou sections lointaines ({len(hard)} points fixes) : P1 {v31} ({n31}) ; "
                      f"P2 {v32} ({n32})")
for key in ("P1", "P2", "P3"):
    print(key, "->", VERDICTS[key][0], "|", VERDICTS[key][1])
"""))
    cells.append(md(r"""
### Point fixe ou surface complète pour juger une section : la comparaison chiffrée

Le tableau du coût (section 6) et celui des verdicts mis côte à côte. **Aucun choix n'est fait ici** : la décision
revient à l'utilisateur. Ce que chaque méthode donne en plus de son coût :

- la **surface complète** donne les efforts de la section sur toute la boîte d'attitudes : réutilisable pour
  d'autres conditions de vent ou un autre profil, sans nouveau calcul ; son erreur est son erreur d'interpolation
  ($\varepsilon$) ;
- le **point fixe** ne donne les codes qu'aux équilibres des conditions résolues ; une autre condition demande de
  nouveaux tours ; ses points enrichissent aussi le modèle de COSA là où le bateau navigue.
"""))
    cells.append(code(r"""
comparison = cost.rename(columns={"runs": "runs per section", "code s": "code s per section",
                                  "error vs reference (max |E_w|)": "max |E_w| vs reference (kt)"})
comparison = comparison.merge(pd.DataFrame([{"method": f"fixed point {exp} {m}", "P1 (all converged?)":
                                             f"{int((g.status == 'converged').sum())}/{len(g)}"}
                                            for (exp, m), g in F.groupby(["exp", "model"])]), on="method", how="left")
display(comparison.round(4))
print("verdicts:", {key: VERDICTS[key][0] for key in ("P1", "P2", "P3")})
print(f"reference error eps (d4 vs d6), weighted: level 1 {EPS_W[1]:.5f} kt, level 2 {EPS_W[2]:.5f} kt; "
      f"COSA: min gain {MIN_GAIN} kt, convergence {CONVERGE_TOL} kt")
"""))
    cells.append(md(r"""
### Limites

- **Foil rigide** : aucune déformation ; le point fixe avec FSI reste à mesurer.
- **Échantillon** : 16 sections (1 actuelle, 1 titulaire, 8 proches, 6 lointaines), 9 conditions, 2 modèles de
  départ. Le niveau 2 n'est mesuré que sur 4 sections.
- **La référence n'est pas la vérité des codes** : c'est un polynôme de degré 4 par angle qui passe par les codes
  aux nœuds. Son erreur $\varepsilon$ n'est mesurée (degré 6) que sur 4 sections au niveau 1 et 1 section au
  niveau 2, et supposée valoir pour les autres.
- **Tolérance d'arrêt** : le critère porte sur le dernier déplacement ; quand la contraction est lente, la distance
  à la limite peut dépasser ce déplacement (facteur $|f|/(1-|f|)$, vérifié sur le cas analytique de
  `test_point_fixe.py`).
- **Réajustement** : la comparaison E1 / E1r est confondue avec le fait que M1 n'avait pas été réajusté sur tous ses
  points ; et elle ne porte que sur 4 sections.
- **VPP** : départ à froid, un équilibre par vent ; un second équilibre éventuel n'est pas cherché. Les équilibres
  sur une borne de la boîte d'attitudes ou de vitesse sont comptés dans l'ensemble actif.
- **M2** : reconstruit avec la classe, les réglages et la graine du run, mais ses hyperparamètres sont réajustés
  aujourd'hui ; ce n'est pas un modèle sauvegardé par le run.
"""))
    cells.append(code(r"""
runner.close()
vpp.close()
log("end of the notebook")
"""))
    return cells


# -------------------------------------------------------------------------------------------------------------------
def part_reevaluation():
    cells = []
    cells.append(md(r"""
## Partie B1 — Réévaluer les sections déjà vues

**La promesse (B1).** Re-résoudre les sections déjà vues avec le modèle amélioré corrige des choix anciens, à coût
faible.

**Le problème.** Une section résolue tôt, puis écartée, a été jugée avec un modèle grossier. Sans changement, COSA ne
la regarde plus jamais. **Le changement** (option `--reevaluate-every n`, éteinte par défaut) : COSA garde une
*archive* de toutes les sections résolues ; toutes les n mises à jour, il note toute l'archive avec le modèle
**courant** par la même note que le criblage ($\mu + \kappa\sigma$, gratuite, sans VPP), et ajoute les
`n_reevaluated` meilleures (3 par défaut) aux sections résolues par le VPP dans cette mise à jour. Elles concourent
avec le trio et le titulaire sur les mêmes critères. Avec `--recheck-last` (enregistrement seul), chaque mise à jour
re-résout aussi les sections de la mise à jour précédente avec son modèle et note leur gain « alors » et
« maintenant ».

**Rappel : une mise à jour de COSA.** 1) *criblage* : 256 sections tirées (la moitié dans la zone de confiance
autour du titulaire), notées sans VPP ; 2) *résolution* : les 3 meilleures notes (le *trio*) et le titulaire sont
résolus par le VPP sur le modèle, la plus grande vitesse pondérée devient titulaire ; 3) *enrichissement* : un lot de
16 calculs de codes autour de leurs états d'équilibre.

**Données.** Le run du 17/12 (`2026-12-17_1837_vpp_exact_rigid_profile_v3_k10`), **rejoué en entier** (ses 75 mises
à jour). Attention : les parties B utilisent les **32 conditions du profil v3** du run (poids 1/32), pas les 9
conditions de `profile_v5` de la partie A. Seul le VPP tourne, sur le modèle final ; aucun code n'est lancé.

### Le critère, écrit avant la mesure

Au modèle final du run, sur le rejeu complet :

- **(a) des choix anciens à corriger** : au moins une mise à jour où une section résolue avec la gagnante est plus
  rapide qu'elle de plus de **0,002 nd** (le gain minimal de COSA pour changer de titulaire) ;
- **(b) la règle les retrouve** : la meilleure section de l'archive (VPP, modèle final) est parmi les 3 premières de
  la note du criblage (`VPPSectionOptimizer.revisits`, `n_reevaluated` = 3) ;
- **(c) coût faible** : réévaluer toutes les 5 mises à jour (classement + 3 sections) coûte au plus **5 %** de la
  durée du run.

Verdict : *tenue* si (a), (b) et (c) ; *partielle* si (b) et (c) mais pas (a) (la règle marche et coûte peu, mais
ce run n'avait pas de choix à corriger) ; *non tenue* si (b) ou (c) échoue. On donne en plus, sans qu'il entre dans
le verdict : (d) une section écartée battrait-elle la section finale ?
"""))
    cells.append(md(r"""
### Vocabulaire et mise en place

- **Section** $z$ : 10 scores d'ACP ; **attitude** $a$ : cant, rake, yaw ; **efforts** $F(z, a)$ : les 6
  coefficients du foil, prédits par le **modèle** (co-krigeage) ; **résoudre une section** : chercher l'équilibre du
  bateau par le VPP à chaque condition, avec les efforts du modèle.
- **Vitesse pondérée** : $\bar V = \sum_c w_c V_c / \sum_c w_c$ sur les conditions résolues par toutes les sections
  comparées. **mkt** : millinœud (0,001 nd).
- **Sensibilités** $d_c = \partial V_c / \partial F$ (exactes avec le nouveau VPP).

On construit le vrai `VPPSectionOptimizer` avec le modèle final du run, le VPP du run (rigide, degrés `vpp_degree`)
et ses réglages ; ses résolutions passent par un groupe de 4 processus (`VPPPool`, machine partagée). Les résultats
longs sont gardés dans `work_lot_B/results/` et relus à la ré-exécution (supprimer ce dossier pour tout recalculer).
Première vérification : **la résolution de la section finale redonne exactement les vitesses enregistrées par le
run** à sa dernière mise à jour (même modèle, même VPP déterministe).
"""))
    cells.append(code(r"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine: 2 BLAS threads (also in the VPP workers)

COSA = Path(r"__HERE__").parents[1] / "cosa"
for path in (COSA.parent / "mfego", COSA, COSA / "validation_experiments", COSA / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
from experiments import FinishedRun                  # noqa: E402
from src.run_dir import RunDir                       # noqa: E402
from src.vpp_exact import ExactVPP                   # noqa: E402
from src.vpp_optimize import GRADIENT_STEP, RealFoilProblem, VPPPool, VPPSectionOptimizer   # noqa: E402

RUN = COSA / "runs" / "2026-12-17_1837_vpp_exact_rigid_profile_v3_k10"
WORK_B = Path(r"__WORK__") / "work_lot_B"
(WORK_B / "results").mkdir(parents=True, exist_ok=True)
run = FinishedRun(RUN)                               # final model (conditioned again), search space, sections
run.surrogate.n_threads = 1
config = run.config
assert config["fsi"] is False and config["vpp"] == "exact"            # rigid foil, new VPP
conditions = [tuple(c) for c in config["conditions"]]
weights = np.array(config["condition_weights"], dtype=float)
settings = config["optimizer"]
updates = json.loads((RUN / "results" / "updates.json").read_text(encoding="utf-8"))
history = pd.read_csv(RUN / "results" / "history.csv")
K = run.k
MIN_GAIN = config["min_gain"]                        # 0.002 kt: COSA's yardstick for a change of incumbent


def cached_b(name, compute):
    # a long result written by THIS notebook is read back, not recomputed (delete work_lot_B/results to recompute)
    path = WORK_B / "results" / f"{name}.pkl"
    if path.exists():
        print(f"{name}: read back from work_lot_B/results")
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


N_VPP_WORKERS = min(4, int(os.environ.get("COSA_NB_WORKERS", 4)))   # shared machine (cap: see part A)
LOG_B = RunDir(WORK_B / "vpp")                       # the optimizer's log (progress: work_lot_B/vpp/run.log)
vpp = ExactVPP(None, WORK_B / "vpp" / "data" / "main", *config["vpp_degree"])          # rigid: fsi None
vpp_pool = VPPPool(LOG_B, N_VPP_WORKERS, {"vpp": "exact", "work_dir": str(WORK_B / "vpp" / "data" / "workers"),
                                          "degree": config["vpp_degree"], "fsi": False, "foil": "CFoilFSI",
                                          "with_hvol": False})
problem = RealFoilProblem(run.pca, run.family)       # rigid run: no Ixx reference, stiffness ratios 1
opt = VPPSectionOptimizer(problem, run.surrogate, None, vpp, conditions, LOG_B, time_limit_s=0.0,
                          condition_weights=weights, start_scores=run.best, n_screen=settings["n_screen"],
                          n_top=settings["n_top"], kappa=settings["kappa"], vpp_pool=vpp_pool,
                          local_fraction=settings["local_fraction"], radius=settings["radius"])
opt.publish()                                        # the final model for the VPP workers


def solve(sections):
    # VPP on the final model (pool of N_VPP_WORKERS processes): states [section][condition]
    return opt.solve_sections([np.asarray(z, dtype=float) for z in sections])


def speeds_of(states):
    return np.array([s["speed"] if s["success"] else np.nan for s in states])


def gap(speeds_a, speeds_b):
    # weighted speed of a minus b, on the conditions solved by both (the rule of update())
    both = np.isfinite(speeds_a) & np.isfinite(speeds_b)
    return float(np.sum(weights[both] * (speeds_a - speeds_b)[both]) / weights[both].sum())


solve([run.best])                                    # starts the workers (first call: imports, MDS)
started = time.perf_counter()
best_states = solve([run.best])[0]
t_one = time.perf_counter() - started                # one section, 32 conditions, one process
best_speeds = speeds_of(best_states)
difference = np.nanmax(np.abs(best_speeds - np.array(updates[-1]["incumbent_speeds"])))
print(f"{len(updates)} updates, {len(conditions)} conditions, k = {K}, final design per level {run.surrogate.sizes}")
print(f"final incumbent: weighted speed {np.sum(weights * best_speeds):.5f} kt, all conditions solved: "
      f"{np.isfinite(best_speeds).all()}, largest difference with the run's record {difference:.1e} kt; "
      f"one section solved in {t_one:.1f} s")
assert np.allclose(updates[-1]["incumbent"], run.best)
assert np.isfinite(best_speeds).all() and difference < 1e-6
"""))
    cells.append(md(r"""
### 1. Ce que le run a gardé, et ce qu'on retrouve

`updates.json` garde, à chaque mise à jour, les vitesses pondérées des sections résolues (`candidate_speeds` :
l'ancien titulaire, puis le trio dans l'ordre de sa note) et les scores du titulaire. **Il ne garde pas les scores
du trio.** On les retrouve autrement : les calculs de codes du lot qui suit la mise à jour u sont choisis dans des
nuages de points autour des états des sections résolues en u, et un point sur deux garde la section **exacte**
(seule l'attitude bouge). Dans `history.csv`, `near_state = True` signale exactement ces points. Les sections
distinctes des points `near_state` du lot u sont donc des sections résolues à la mise à jour u. On ne retrouve que
celles qui ont reçu au moins un calcul : on compte ce qui manque.

Pour une section écartée, la vitesse au moment de son jugement est l'une des vitesses du trio enregistrées, sans
qu'on sache laquelle : on dispose de l'**ensemble** des vitesses des écartées de chaque mise à jour. Les vitesses de
la gagnante et de l'ancien titulaire, elles, sont connues section par section.
"""))
    cells.append(code(r"""
x_history = np.array([json.loads(s) for s in history["x"]])
batch_of = history["batch"].to_numpy()
near_state = history["near_state"].to_numpy(dtype=bool)
start_scores = run.sections["current_section"]        # the incumbent before update 0


def same(a, b):
    return np.allclose(a, b)                           # the optimizer's notion of "same section" (update)


records, coverage = [], []                             # one row per solved section and update
for u, rec in enumerate(updates[:-1]):                 # update u is followed by batch u (update_every 1)
    found = []
    for z in x_history[(batch_of == u) & near_state][:, :K]:
        if not any(same(z, q) for q in found):
            found.append(z)
    assert len(found) <= settings["n_top"] + 1         # at most the incumbent + the trio
    winner = np.array(rec["incumbent"])
    if u == 0:
        old = start_scores
    elif updates[u - 1]["region"] == rec["region"]:
        old = np.array(updates[u - 1]["incumbent"])
    else:
        old = None                                     # first update of a new region: start section not stored
    speeds = list(rec["candidate_speeds"])
    pool = speeds[1:] if old is not None else speeds[:]   # early speeds of the discarded sections (a set)
    if rec["changed"] or old is None:
        pool.pop(int(np.argmin(np.abs(np.array(pool) - rec["incumbent_speed"]))))
    losers = [z for z in found if not same(z, winner) and (old is None or not same(z, old))]
    coverage.append({"update": u, "expected": len(pool), "found": len(losers)})
    records.append({"update": u, "region": rec["region"], "role": "gagnante", "scores": winner,
                    "early_speed": rec["incumbent_speed"]})
    if old is not None and not same(old, winner):
        records.append({"update": u, "region": rec["region"], "role": "ancien titulaire", "scores": old,
                        "early_speed": speeds[0]})
    for z in losers:
        records.append({"update": u, "region": rec["region"], "role": "écartée", "scores": z, "early_speed": np.nan})
    rec["_loser_pool"] = pool

coverage = pd.DataFrame(coverage)
print(f"discarded sections recovered: {coverage.found.sum()} of {coverage.expected.sum()} "
      f"({100 * coverage.found.sum() / coverage.expected.sum():.0f} %); updates with all of them: "
      f"{int((coverage.found == coverage.expected).sum())} of {len(coverage)}")
assert (coverage.found <= coverage.expected).all()
assert all(u["probability_compared"] == 1.0 for u in updates)   # every update compared on all 32 conditions

unique = []                                            # the distinct sections: the archive the run would have had
for r in records:
    match = next((i for i, q in enumerate(unique) if same(q["scores"], r["scores"])), None)
    if match is None:
        unique.append({"scores": r["scores"], "first_update": r["update"], "region": r["region"]})
    r["section"] = match if match is not None else len(unique) - 1
records = pd.DataFrame(records)
print(f"{len(unique)} distinct solved sections recovered ({len(records)} (section, update) pairs)")
"""))
    cells.append(md(r"""
### 2. Toutes ces sections, re-résolues sur le modèle final

L'étape coûteuse de la partie : chaque section, 32 conditions, sur 4 processus. La section finale est parmi elles :
elle sert de référence.
"""))
    cells.append(code(r"""
def replay():
    started = time.perf_counter()
    out = []
    for i in range(0, len(unique), 40):
        out += [speeds_of(s) for s in solve([q["scores"] for q in unique[i:i + 40]])]
        LOG_B.log(f"replay: {min(i + 40, len(unique))} / {len(unique)} sections")
    return {"speeds": np.array(out), "wall_s": time.perf_counter() - started}


REPLAY = cached_b("replay_final_speeds", replay)
final_speeds = REPLAY["speeds"]
assert len(final_speeds) == len(unique)
n_failed = int((~np.isfinite(final_speeds)).sum())
print(f"{len(unique)} sections in {REPLAY['wall_s'] / 60:.1f} min on {N_VPP_WORKERS} processes; "
      f"{n_failed} failed (section, condition) solves out of {final_speeds.size}")
final_gap = np.array([gap(v, best_speeds) for v in final_speeds])     # to the final incumbent, final model
records["final_gap"] = final_gap[records.section]
records["final_mean"] = [float(np.sum(weights * final_speeds[s])) if np.isfinite(final_speeds[s]).all()
                         else np.nan for s in records.section]
"""))
    cells.append(md(r"""
### 3. De combien les vitesses bougent

Pour la gagnante et l'ancien titulaire de chaque mise à jour, on connaît la vitesse pondérée **sur le modèle de
cette mise à jour**. La différence avec la vitesse de la **même section** sur le modèle final ne vient que du
modèle : le VPP est déterministe et les 32 conditions sont résolues dans les deux cas.
"""))
    cells.append(code(r"""
known = records[records.early_speed.notna() & records.final_mean.notna()].copy()
known["drift"] = known.early_speed - known.final_mean
fig = go.Figure()
for region, part in known.groupby("region"):
    fig.add_scatter(x=part["update"], y=1000 * part.drift, mode="markers", name=f"région {region}")
fig.update_layout(template="plotly_white", height=380, xaxis_title="mise à jour u (modèle u)",
                  yaxis_title="V(modèle u) - V(modèle final) [mkt]",
                  title="Même section, modèle de la mise à jour contre modèle final")
fig.show()
thirds = pd.cut(known["update"], 3, labels=["premier tiers", "deuxième tiers", "dernier tiers"])
drift_table = known.groupby(thirds, observed=True).drift.agg(
    n="size", median_abs=lambda d: np.median(np.abs(d)), max_abs=lambda d: np.max(np.abs(d)))
print((drift_table.assign(median_abs=1000 * drift_table.median_abs, max_abs=1000 * drift_table.max_abs)
       .rename(columns={"median_abs": "|écart| médian [mkt]", "max_abs": "|écart| max [mkt]"})).round(2))
"""))
    cells.append(md(r"""
### 4. Le classement change-t-il ? (critère a)

À chaque mise à jour, sur le modèle final, la gagnante reste-t-elle la plus rapide des sections résolues avec elle
(ancien titulaire et écartées retrouvées), et de combien ? La figure compare, pour les mises à jour dont toutes les
écartées ont été retrouvées, l'écart de la meilleure écartée à la gagnante au moment du jugement (modèle u, connu par
l'ensemble des vitesses) et sur le modèle final.
"""))
    cells.append(code(r"""
rows = []
for u, part in records.groupby("update"):
    win = part[part.role == "gagnante"].iloc[0]
    others = part[part.role != "gagnante"]
    if others.empty or not np.isfinite(others.final_gap).all():
        continue
    margin = win.final_gap - others.final_gap.max()     # winner minus the best of the others, final model
    complete = bool(coverage.found[u] == coverage.expected[u])
    pool = updates[u]["_loser_pool"]
    losers = part[part.role == "écartée"]
    rows.append({"update": u, "region": win.region, "winner_still_best": margin >= 0.0,
                 "final_margin_mkt": 1000 * margin,
                 "early_best_loser_gap_mkt": 1000 * (max(pool) - updates[u]["incumbent_speed"]) if complete else np.nan,
                 "final_best_loser_gap_mkt": 1000 * (losers.final_gap.max() - win.final_gap)
                 if complete and len(losers) else np.nan})
ranking = pd.DataFrame(rows)
flipped = ranking[~ranking.winner_still_best]
flipped_big = ranking[ranking.final_margin_mkt < -1000 * MIN_GAIN]
print(f"updates where the winner is still the fastest of its update on the final model: "
      f"{int(ranking.winner_still_best.sum())} of {len(ranking)}; beaten by more than {MIN_GAIN} kt: "
      f"{len(flipped_big)}")
if len(flipped):
    print(flipped[["update", "region", "final_margin_mkt"]].round(3).to_string(index=False))
both = ranking.dropna(subset=["early_best_loser_gap_mkt", "final_best_loser_gap_mkt"])
fig = go.Figure(go.Scatter(x=both.early_best_loser_gap_mkt, y=both.final_best_loser_gap_mkt, mode="markers",
                           text=[f"u = {u}" for u in both["update"]], marker=dict(color=both.region)))
lim = [min(both.early_best_loser_gap_mkt.min(), both.final_best_loser_gap_mkt.min()) - 1, 1]
fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(dash="dot", color="grey"), name="y = x")
fig.update_layout(template="plotly_white", height=420, showlegend=False,
                  xaxis_title="meilleure écartée - gagnante, modèle u [mkt]",
                  yaxis_title="meilleure écartée - gagnante, modèle final [mkt]",
                  title="Écart de la meilleure écartée à la gagnante, au moment du jugement et à la fin")
fig.show()
"""))
    cells.append(md(r"""
### 5. Une section écartée bat-elle la section finale ? (information d)

Pour chaque section écartée retrouvée et jamais titulaire ensuite : sa vitesse pondérée moins celle de la section
finale, toutes deux sur le modèle final (conditions résolues par les deux).
"""))
    cells.append(code(r"""
winners = set(records.section[records.role == "gagnante"])
discarded = records[(records.role == "écartée") & ~records.section.isin(winners)].drop_duplicates("section")
fig = go.Figure()
for region, part in discarded.groupby("region"):
    fig.add_scatter(x=part["update"], y=1000 * part.final_gap, mode="markers", name=f"région {region}")
fig.add_hline(y=0.0, line_dash="dot", line_color="grey")
fig.update_layout(template="plotly_white", height=380, xaxis_title="mise à jour où elle a été écartée",
                  yaxis_title="V(section) - V(section finale), modèle final [mkt]",
                  title="Les sections écartées, rejugées sur le modèle final")
fig.show()
top = discarded.nlargest(5, "final_gap")[["update", "region", "final_gap"]]
print("the 5 best discarded sections on the final model (gap to the final incumbent, mkt):")
print(top.assign(final_gap=1000 * top.final_gap).round(3).to_string(index=False))
for threshold in (MIN_GAIN, 0.0, -0.5e-3, -1e-3):
    print(f"discarded sections at {1000 * threshold:+.1f} mkt of the final incumbent or better: "
          f"{int((discarded.final_gap >= threshold).sum())} of {len(discarded)}")
"""))
    cells.append(md(r"""
### 6. La note du criblage retrouverait-elle les bonnes ? (critère b)

C'est la règle du changement : on ne re-résout pas toute l'archive, on la classe par la note du criblage
$\mu + \kappa\sigma$ autour du titulaire, et on re-résout les `n_reevaluated` premières. On l'applique avec la
fonction de COSA (`VPPSectionOptimizer.revisits`), à la fin du run : titulaire = section finale, archive = toutes
les autres sections retrouvées, `n_reevaluated` = 3. On compare au classement vrai (VPP sur le modèle final).
"""))
    cells.append(code(r"""
opt.incumbent, opt.incumbent_states = run.best.copy(), best_states
opt.derivatives = vpp.sensitivities(run.surrogate.predict, run.best, 1.0, conditions)   # exact dV/dC
best_derivatives = opt.derivatives.copy()
assert np.isfinite(opt.derivatives).all()
archive = [i for i, q in enumerate(unique) if not same(q["scores"], run.best)]
opt.archive = [{"scores": unique[i]["scores"], "update": unique[i]["first_update"], "speed": np.nan,
                "sizes": None, "region": unique[i]["region"], "n_solved": 1} for i in archive]
opt.reevaluate_every, opt.n_reevaluated, opt.n_updates = 1, 3, 1
started = time.perf_counter()
picked = opt.revisits([run.best])
t_ranking = time.perf_counter() - started
picked_index = [archive[next(j for j, e in enumerate(opt.archive) if e is p)] for p in picked]
mu, sigma = opt.first_order_scores(np.vstack([run.best[None]] + [unique[i]["scores"][None] for i in archive]))
score = (mu + opt.kappa * sigma)[1:]
true = final_gap[archive]
order_true = np.argsort(-true)
rank_true = {archive[j]: r + 1 for r, j in enumerate(order_true)}
best_found = archive[order_true[0]] in picked_index      # the true best archived section is picked
print(f"ranking of {len(archive)} archived sections by the screening score: {t_ranking:.1f} s")
print("picked by the score (true rank among the archive, gap to the final incumbent):")
for i in picked_index:
    print(f"   section first solved at update {unique[i]['first_update']}: true rank {rank_true[i]}, "
          f"gap {1000 * final_gap[i]:+.3f} mkt")
print("true best 3:", [f"update {unique[archive[j]]['first_update']}, {1000 * true[j]:+.3f} mkt"
                       for j in order_true[:3]])
spearman = pd.Series(score).rank().corr(pd.Series(true).rank())
print(f"rank correlation (Spearman) between the score and the true gap: {spearman:.2f}; "
      f"the true best archived section is among the 3 picked: {best_found}")
fig = go.Figure(go.Scatter(x=1000 * mu[1:], y=1000 * true, mode="markers",
                           error_x=dict(array=1000 * sigma[1:], thickness=0.5),
                           marker=dict(color=[unique[i]["region"] for i in archive])))
fig.add_scatter(x=[1000 * true.min(), 0], y=[1000 * true.min(), 0], mode="lines", line=dict(dash="dot", color="grey"))
fig.update_layout(template="plotly_white", height=420, showlegend=False,
                  xaxis_title="gain prédit au premier ordre mu (barres : sigma) [mkt]",
                  yaxis_title="gain vrai sur le modèle final (VPP) [mkt]",
                  title="Archive : note du criblage contre VPP, autour de la section finale")
fig.show()
"""))
    cells.append(md(r"""
### 7. Le coût d'une réévaluation tous les n pas (critère c)

Deux variantes : re-résoudre **toute** l'archive tous les n pas (le coût grandit avec l'archive, donc
quadratiquement sur le run), ou la **classer** par la note et ne re-résoudre que les 3 premières (la règle retenue).
Taille de l'archive à la mise à jour u : les sections distinctes retrouvées résolues jusqu'à u. Les secondes sont
celles d'**un processus** (une section mesurée seule, $t_1$) ; le run avait 6 processus VPP, qui divisent les
résolutions mais pas le classement. La part du run est comptée avec ses 6 processus.
"""))
    cells.append(code(r"""
first = np.array([q["first_update"] for q in unique])
archive_size = np.array([(first <= u).sum() for u in range(len(updates))])
run_minutes = updates[-1]["elapsed_min"]
RUN_VPP_WORKERS = config["vpp_workers"]
rows = []
for n in (1, 5, 10, 25):
    due = [u for u in range(1, len(updates)) if u % n == 0]
    whole = sum(archive_size[u] for u in due) * t_one
    ranked = len(due) * (t_ranking + 3 * t_one)          # t_ranking: the full final archive (upper bound)
    ranked_run = len(due) * (t_ranking + np.ceil(3 / RUN_VPP_WORKERS) * t_one)
    rows.append({"n": n, "re-evaluations": len(due), "whole archive, 1 process [min]": whole / 60,
                 "ranked + 3 solved, 1 process [min]": ranked / 60,
                 "ranked + 3 solved, share of the run [%]": 100 * ranked_run / 60 / run_minutes})
cost_table = pd.DataFrame(rows)
print(f"one section {t_one:.1f} s, ranking of {len(archive)} sections {t_ranking:.1f} s, run length "
      f"{run_minutes:.0f} min with {RUN_VPP_WORKERS} VPP processes")
cost_table.round(2)
"""))
    cells.append(md(r"""
### 8. Le modèle du début se trompe-t-il ? (`--recheck-last`, hors critère)

Question : à quel point le modèle se trompe-t-il au début d'un run, là où il décide de l'exploration locale ? Avec
`--recheck-last`, chaque mise à jour re-résout, avec son modèle (qui a reçu un lot de calculs de plus), les sections
de la mise à jour précédente, et enregistre leur gain sur le titulaire d'alors **tel que prédit à ce moment-là** et
**tel que vu maintenant**. Aucune décision ne le lit.

**Aucun run réel n'a encore cette option** ; on la montre sur le problème analytique à deux bassins
(`cosa/tests/two_basins.py` : vraies classes de COSA, codes et VPP analytiques ; décalage `c_shift` = 1, graine 0,
20 lots), où le vrai gain est connu exactement.
"""))
    cells.append(code(r"""
import two_basins as tb                              # noqa: E402  (cosa/tests)

bench = cached_b("two_basins_recheck", lambda: tb.run(1.0, seed=0, n_batches=20, recheck_last=True))
pairs = pd.DataFrame([{"update": r["previous_update"], "n_then": sum(r["sizes_then"]), "n_now": sum(r["sizes_now"]),
                       "gain_then": p["gain_then"], "gain_now": p["gain_now"],
                       "gain_true": tb.true_speed(np.array(p["scores"]), 1.0)[0]
                       - tb.true_speed(np.array(r["reference_scores"]), 1.0)[0]}
                      for r in bench["recheck"] for p in r["pairs"]]).dropna()
fig = go.Figure()
fig.add_scatter(x=1000 * pairs.gain_then, y=1000 * pairs.gain_now, mode="markers",
                marker=dict(color=pairs["update"], colorscale="Viridis", showscale=True,
                            colorbar=dict(title="mise à jour")), name="sections")
lim = [1000 * pairs[["gain_then", "gain_now"]].min().min(), 1000 * pairs[["gain_then", "gain_now"]].max().max()]
fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(dash="dot", color="grey"), name="y = x")
fig.update_layout(template="plotly_white", height=420, xaxis_title="gain prédit alors [mkt]",
                  yaxis_title="gain vu au pas suivant [mkt]",
                  title="Deux bassins : gain d'une section sur le titulaire, au pas n et au pas n + 1")
fig.show()
pairs["error_then"] = pairs.gain_then - pairs.gain_true
pairs["error_now"] = pairs.gain_now - pairs.gain_true
halves = pd.cut(pairs["update"], 2, labels=["première moitié", "seconde moitié"])
print((1000 * pairs.groupby(halves, observed=True)[["error_then", "error_now"]]
       .agg(lambda e: np.sqrt(np.mean(e ** 2)))).round(2).rename(columns=lambda c: c + " RMS [mkt]"))
print(f"two-basin run: loss {bench['loss']:+.4f} kt, {len(pairs)} pairs")
"""))
    cells.append(md(r"""
### Verdict B1

Le critère est celui écrit en tête de partie.
"""))
    cells.append(code(r"""
crit_a = len(flipped_big) > 0
crit_b = bool(best_found)
share_5 = float(cost_table.loc[cost_table.n == 5, "ranked + 3 solved, share of the run [%]"].iloc[0])
crit_c = share_5 <= 5.0
verdict_b1 = ("tenue" if crit_a and crit_b and crit_c else "partielle" if crit_b and crit_c else "non tenue")
numbers_b1 = (f"(a) gagnante battue de plus de {MIN_GAIN} nd sur le modèle final dans {len(flipped_big)} mises à jour "
              f"sur {len(ranking)} (battue tout court : {len(flipped)}) ; (b) meilleure section de l'archive parmi les "
              f"3 choisies : {'oui' if crit_b else 'non'} (Spearman note/VPP {spearman:.2f}) ; (c) tous les 5 pas : "
              f"{share_5:.1f} % du run ; (d, hors critère) meilleure écartée contre la section finale "
              f"{1000 * discarded.final_gap.max():+.1f} mkt ; dérive médiane même section, premier tiers "
              f"{1000 * drift_table.median_abs.iloc[0]:.1f} mkt, dernier {1000 * drift_table.median_abs.iloc[-1]:.1f} mkt")
set_verdict("B1", verdict_b1, numbers_b1)
print("B1 ->", verdict_b1, "|", numbers_b1)
"""))
    cells.append(md(r"""
### Limites

- **Sections retrouvées, pas enregistrées.** Le run n'a pas gardé les scores du trio ; on les a retrouvés par les
  calculs de codes faits sur la section exacte (le compte est donné en 1), et la section de départ de chaque région
  n'est pas connue.
- **Vitesse au moment du jugement.** Pour une écartée on ne connaît que l'ensemble des vitesses du trio : la dérive
  « même section » (3) n'est mesurée que sur les gagnantes et les anciens titulaires.
- **Le modèle final n'est pas la vérité.** Tout est jugé sur le modèle final, foil rigide. Une section écartée tôt
  n'a souvent pas reçu de calculs ensuite : son jugement final repose sur un modèle peu informé chez elle.
- **La règle n'est testée qu'à la fin du run.** Le critère (b) applique la note à la fin ; la note d'une mise à jour
  ancienne dépendait de son modèle, que le run n'a pas gardé. La question « la réévaluation aurait-elle changé le
  chemin du run » n'est pas mesurée ici.
- **La note est locale.** C'est un développement au premier ordre autour du titulaire ; pour une section lointaine
  de l'archive, c'est la formule qui juge.
- **Interaction avec les redémarrages.** L'archive est gardée d'une région à l'autre : une section du bassin d'une
  région déjà convergée peut gagner et clore aussitôt la région courante (règle `merge_distance`). Sur le banc à deux
  bassins, les régions 1 à 3 duraient déjà une seule mise à jour sans l'option ; à décider.
- **`--recheck-last` montré sur un problème analytique seulement** (8). Avec l'ancien VPP (dépendant du chemin),
  ces résolutions en plus peuvent changer les résolutions suivantes ; avec le nouveau VPP (départ à froid), non.
"""))
    return cells


# -------------------------------------------------------------------------------------------------------------------
def part_gradient():
    cells = []
    cells.append(md(r"""
## Partie B2 — Un pas de gradient en plus du tirage

**La promesse (B2).** Le gradient du gain prédit propose de meilleures candidates que le tirage au hasard.

**Le problème.** En 10 dimensions, 128 tirages au hasard couvrent mal la zone de confiance. Le modèle donne une
pente gratuitement. **Le changement** (option `--n-gradient G`, éteinte par défaut) : à chaque criblage, on ajoute
aux sections tirées G sections le long de la pente du gain prédit,

$$ z_0 + t\,r\,\frac{g}{\lVert g\rVert}, \qquad t = \tfrac1G, \tfrac2G, \dots, 1, $$

$r$ le rayon de la zone de confiance, mesuré comme le tirage (distance euclidienne des scores). Une candidate hors de
la famille est **abandonnée, pas projetée** (version simple). Le gradient **propose**, il ne décide rien : ses
candidates reçoivent la même note et le même contrôle par le VPP que les autres. Cette partie réutilise la mise en
place de la partie B1 (même run, même modèle final, mêmes 32 conditions).

### Le critère, écrit avant la mesure

Sur les couples (centre, rayon) de la section 2 (6 centres × 3 rayons) :

- **(a) le gradient propose** : part des couples où au moins une candidate du gradient reste dans la famille ;
- **(b) il propose mieux** : parmi ces couples, part de ceux où la meilleure candidate du gradient a un gain vrai
  (VPP sur le modèle final) supérieur de plus de **0,002 nd** (le gain minimal de COSA) à celui de la meilleure des 3
  tirées que le criblage aurait gardées.

Verdict : *tenue* si (a) ≥ 75 % et (b) ≥ 75 % ; *partielle* si (b) ≥ 50 % ; *non tenue* sinon.

### 1. Le gradient lui-même (vérification)

Le gain prédit au premier ordre (la note $\mu$ du criblage) est, autour du titulaire $z_0$ :

$$ \mu(z) = \frac{\sum_c w_c\, d_c \cdot [F(z, a_c) - F(z_0, a_c)]}{\sum_c w_c}, $$

avec $a_c$ les attitudes d'équilibre du titulaire et $d_c$ ses sensibilités. Sa pente en $z_0$ :

$$ g = \frac{\sum_c w_c\, d_c \cdot \partial F / \partial z\,(z_0, a_c)}{\sum_c w_c}. $$

COSA la calcule par **différences centrées** de `predict` (pas `GRADIENT_STEP` sur les scores), car les classes du
modèle n'offrent pas de dérivée. On la vérifie contre la **dérivée analytique** de la moyenne du co-krigeage :
$m(x) = \mu_L + \sum_j c(x, x_j)\,\alpha_j$, $c$ la covariance (noyau de Matérn 5/2 par niveau) ; la dérivée du
noyau en $x$ est exacte, $\partial k / \partial u_i = -t_1 \tfrac53 (1 + \sqrt5 r) e^{-\sqrt5 r} (u_i - u_{j,i}) /
\ell_i^2$. Le pas d'une différence centrée fait un compromis : l'arrondi de `predict` (relatif $\varepsilon$) donne
une erreur $\approx \varepsilon |F| / h$, la courbure une erreur $\approx h^2 |F'''| / 6$. On trace l'erreur contre
le pas.
"""))
    cells.append(code(r"""
def kernel_input_gradient(kernel, u, data):
    # d k(u, data_j) / d u (n, d) for the kernels of mfego (exact)
    diff = u - data
    scaled = diff / kernel.lengthscale ** 2
    name = type(kernel).__name__
    if name == "Matern52Kernel":
        r = np.sqrt(np.sum(diff * scaled, axis=1))
        factor = -kernel.signal_variance * 5.0 / 3.0 * (1.0 + np.sqrt(5.0) * r) * np.exp(-np.sqrt(5.0) * r)
    elif name == "SquaredExponentialKernel":
        factor = -kernel.signal_variance * np.exp(-0.5 * np.sum(diff * scaled, axis=1))
    else:
        raise NotImplementedError(name)
    return factor[:, None] * scaled


def mean_gradient(model, x):
    # d m_L / d x (d,) of a co-kriging's top-level mean at x (d,), raw units
    lo, hi = model.input_bounds[:, 0], model.input_bounds[:, 1]
    u, data = (x - lo) / (hi - lo), model._unit(model.x_all)
    p_x = model._factors(np.array([model.num_levels]))[0]
    p_data = model._factors(model.levels_all)
    grad = np.zeros(len(x))
    for m, gp in enumerate(model.gps):
        grad += gp.y_std ** 2 * p_x[m] * ((p_data[:, m] * model.alpha) @ kernel_input_gradient(gp.kernel, u, data))
    return grad / (hi - lo)


def analytic_gain_gradient(z0, states, derivatives):
    # g from the analytic mean gradients
    g, total = np.zeros(K), 0.0
    for state, d, w in zip(states, derivatives, weights):
        if not state["success"]:
            continue
        x = np.concatenate([z0, [state["Cant_Eff"], state["Rake_Eff"], state["Yaw_Eff"]]])
        g += w * sum(d[k] * mean_gradient(run.models[k], x)[:K] for k in range(6))
        total += w
    return g / total


def fd_gain_gradient(h):
    # centred differences of the first-order gain, step h (the stencil of VPPSectionOptimizer.gain_gradient)
    eye = h * np.eye(K)
    gain, _ = opt.first_order_scores(np.vstack([opt.incumbent[None], opt.incumbent + eye, opt.incumbent - eye]),
                                     with_sigma=False)
    return (gain[1:K + 1] - gain[K + 1:]) / (2.0 * h)


opt.incumbent, opt.incumbent_states, opt.derivatives = run.best.copy(), best_states, best_derivatives
g_exact = analytic_gain_gradient(run.best, best_states, best_derivatives)
g_cosa = opt.gain_gradient()
steps = np.logspace(-7, -1, 13)
errors = [np.linalg.norm(fd_gain_gradient(h) - g_exact) / np.linalg.norm(g_exact) for h in steps]
error_cosa = np.linalg.norm(g_cosa - g_exact) / np.linalg.norm(g_exact)
error_check = np.linalg.norm(fd_gain_gradient(10 * GRADIENT_STEP) - g_exact) / np.linalg.norm(g_exact)
x0 = np.concatenate([run.best, run.attitudes[0]])  # round-off of predict: one point alone and inside a batch
batch_points = np.vstack([x0 + 0.1 * np.random.default_rng(0).standard_normal((50, len(x0))), x0[None]])
roundoff = np.max(np.abs(run.surrogate.predict(x0[None])[0, :6] - run.surrogate.predict(batch_points)[-1, :6])
                  / np.abs(run.surrogate.predict(x0[None])[0, :6]))
fig = go.Figure(go.Scatter(x=steps, y=errors, mode="lines+markers", name="différences centrées"))
fig.add_vline(x=GRADIENT_STEP, line_dash="dot", annotation_text="pas de COSA")
fig.update_layout(template="plotly_white", height=380, xaxis_type="log", yaxis_type="log",
                  xaxis_title="pas h (scores)", yaxis_title="|g_DF - g_analytique| / |g_analytique|",
                  title="Gradient du gain prédit en la section finale : erreur contre le pas")
fig.show()
print(f"|g| = {np.linalg.norm(g_exact):.4f} kt per unit score; relative round-off of predict {roundoff:.1e}")
print(f"COSA's gradient (step {GRADIENT_STEP:g}): relative error {error_cosa:.1e}; step {10 * GRADIENT_STEP:g}: "
      f"{error_check:.1e}")
assert error_cosa < 1e-4 and error_check < 1e-3
"""))
    cells.append(md(r"""
### 2. Où se classent les candidates du gradient ?

Pour chaque centre et chaque rayon, on fait ce que fait le criblage dans la zone de confiance : 128 sections tirées
(`local_sections`, comme le run : `local_fraction` = 0,5 de 256), plus les G = 3 candidates du gradient
(`VPPSectionOptimizer.gradient_sections`), toutes notées par $\mu + \kappa\sigma$. On donne le rang de la meilleure
candidate du gradient parmi les 131 (1 = la meilleure note).

**Centres** : la section finale, et, parce qu'en un optimum la pente pousse souvent contre une contrainte du
domaine, des titulaires **en cours de route** : la section de départ du run et le premier titulaire de chaque région
(6 centres). Pour chaque centre : ses états d'équilibre et ses sensibilités exactes sur le modèle final.
**Rayons** : 0,1 (le plancher du run, atteint en fin de région), 0,3 et 1 (le rayon de départ).
"""))
    cells.append(code(r"""
first_of_region = {}
for rec in updates:
    first_of_region.setdefault(rec["region"], np.array(rec["incumbent"]))
centres = {"section finale": run.best, "départ du run": start_scores,
           **{f"début région {r}": z for r, z in first_of_region.items()}}
radii = (0.1, 0.3, 1.0)
n_local = int(round(settings["local_fraction"] * settings["n_screen"]))


def screen_all():
    opt.n_gradient = 3
    screens, centre_states = [], {}
    for c, (name, z0) in enumerate(centres.items()):
        opt.incumbent, opt.incumbent_states = np.asarray(z0, dtype=float), solve([z0])[0]
        opt.derivatives = vpp.sensitivities(run.surrogate.predict, opt.incumbent, 1.0, conditions)
        centre_states[name] = (opt.incumbent_states, opt.derivatives.copy())
        for radius in radii:
            opt.radius = radius
            local = problem.local_sections(opt.incumbent, radius, n_local, seed=1000 * c + int(100 * radius))
            grad, n_proposed, norm_g = opt.gradient_sections()
            candidates = np.vstack([opt.incumbent[None], local, grad])
            mu, sigma = opt.first_order_scores(candidates)
            score = (mu + opt.kappa * sigma)[1:]
            rank = np.argsort(np.argsort(-score)) + 1        # 1 = best score
            is_grad = np.r_[np.zeros(len(local), bool), np.ones(len(grad), bool)]
            screens.append({"centre": name, "radius": radius, "g_norm": norm_g, "proposed": n_proposed,
                            "in_family": len(grad),
                            "best_gradient_rank": int(rank[is_grad].min()) if len(grad) else None,
                            "gradient_in_top3": int(np.sum(rank[is_grad] <= 3)),
                            "best_mu_gradient_mkt": 1000 * mu[1:][is_grad].max() if len(grad) else np.nan,
                            "best_mu_random_mkt": 1000 * mu[1:][~is_grad].max(),
                            "_sections": candidates[1:], "_score": score, "_is_grad": is_grad, "_mu": mu[1:]})
        LOG_B.log(f"gradient screening: centre {name} done")
    return {"screens": screens, "centre_states": centre_states}


SCREENS = cached_b("gradient_screens", screen_all)
screens, centre_states = SCREENS["screens"], SCREENS["centre_states"]
screens_table = pd.DataFrame([{k: v for k, v in s.items() if not k.startswith("_")} for s in screens])
screens_table.round(3)
"""))
    cells.append(md(r"""
### 3. Le gain vrai : le gradient propose-t-il mieux ? (critères a et b)

La note n'est qu'une prédiction au premier ordre. On résout par le VPP (sur le modèle final) les candidates du
gradient restées dans la famille et les **3 meilleures tirées** (par la note : ce que le criblage aurait gardé), et
on calcule leur gain vrai : vitesse pondérée moins celle du centre, sur les conditions résolues par les deux.
"""))
    cells.append(code(r"""
def true_gains_all():
    rows = []
    for s in screens:
        centre_speeds = speeds_of(centre_states[s["centre"]][0])
        random_top = np.where(~s["_is_grad"])[0][np.argsort(-s["_score"][~s["_is_grad"]])[:3]]
        chosen = list(np.where(s["_is_grad"])[0]) + list(random_top)
        for i, st in zip(chosen, solve(s["_sections"][chosen])):
            rows.append({"centre": s["centre"], "radius": s["radius"],
                         "source": "gradient" if s["_is_grad"][i] else "tirage (top 3)",
                         "mu_mkt": 1000 * s["_mu"][i], "true_gain_mkt": 1000 * gap(speeds_of(st), centre_speeds)})
    return pd.DataFrame(rows)


true_gains = cached_b("gradient_true_gains", true_gains_all)
summary = true_gains.pivot_table(index=["centre", "radius"], columns="source", values="true_gain_mkt", aggfunc="max")
print("best TRUE gain over the centre [mkt] (VPP on the final model):")
print(summary.round(3).to_string())
fig = go.Figure()
for source, part in true_gains.groupby("source"):
    fig.add_scatter(x=part.mu_mkt, y=part.true_gain_mkt, mode="markers", name=source,
                    text=[f"{c}, r = {r}" for c, r in zip(part.centre, part.radius)])
lim = [true_gains[["mu_mkt", "true_gain_mkt"]].min().min(), true_gains[["mu_mkt", "true_gain_mkt"]].max().max()]
fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(dash="dot", color="grey"), name="y = x")
fig.update_layout(template="plotly_white", height=420, xaxis_title="gain prédit mu [mkt]",
                  yaxis_title="gain vrai (VPP sur le modèle final) [mkt]",
                  title="Candidates du gradient et meilleures tirées : prédiction contre VPP")
fig.show()
"""))
    cells.append(md(r"""
### Verdict B2

Le critère est celui écrit en tête de partie.
"""))
    cells.append(code(r"""
n_pairs = len(screens_table)
proposing = screens_table[screens_table.in_family > 0]
share_a = len(proposing) / n_pairs
compared = summary.dropna() if "gradient" in summary.columns else summary.iloc[0:0]
difference_mkt = (compared["gradient"] - compared["tirage (top 3)"]) if len(compared) else pd.Series(dtype=float)
better = int((difference_mkt > 1000 * MIN_GAIN).sum())
share_b = better / len(compared) if len(compared) else 0.0
verdict_b2 = "tenue" if share_a >= 0.75 and share_b >= 0.75 else "partielle" if share_b >= 0.5 else "non tenue"
final = screens_table[screens_table.centre == "section finale"]
numbers_b2 = (f"(a) une candidate du gradient dans la famille pour {len(proposing)} couples sur {n_pairs} "
              f"({100 * share_a:.0f} %), aucune à la section finale ({int(final.in_family.sum())} sur "
              f"{int(final.proposed.sum())}) ; (b) meilleure que la meilleure des 3 tirées de plus de {MIN_GAIN} nd "
              f"dans {better} couples sur {len(compared)} ({100 * share_b:.0f} %), plus grande tout court dans "
              f"{int((difference_mkt > 0).sum())}, écart médian {difference_mkt.median():+.2f} mkt ; "
              f"gradient vérifié (erreur relative {error_cosa:.1e})")
set_verdict("B2", verdict_b2, numbers_b2)
print("B2 ->", verdict_b2, "|", numbers_b2)
vpp_pool.close()
if vpp_pool.path is not None and vpp_pool.path.exists():
    vpp_pool.path.unlink()                           # the published model (~90 MB), read by the workers only
LOG_B.log("end of parts B1 and B2")
"""))
    cells.append(md(r"""
### Limites

- **Un modèle figé.** Tout est mesuré sur le modèle final ; pendant un run, le modèle des premières mises à jour est
  plus grossier et sa pente moins sûre.
- **Version simple.** Une candidate hors de la famille est abandonnée. En un optimum dont une contrainte est
  active, la pente pousse contre la contrainte et la version simple ne propose rien ; suivre la pente *le long* de
  la contrainte (projection) serait un autre algorithme, non testé ici.
- **Un seul pas.** On ne fait qu'un pas, sur trois longueurs ; on ne cherche pas le meilleur pas le long de la pente.
- **Gain vrai = VPP sur le modèle.** Le « gain vrai » est celui du modèle final, pas des codes ; foil rigide.
- **Quelques centres.** Six centres et trois rayons : une mesure, pas une statistique.
- **L'option reste éteinte par défaut** (`--n-gradient 0`).
"""))
    return cells


def part_hf_by_section():
    cells = []
    cells.append(md(r"""
## Partie C — Les échecs du code haut niveau, traités par section

**La promesse (C).** Traiter un échec du code haut niveau comme une propriété de la section supprime les échecs
répétés et leur coût, sans changer ce que la boucle apprend.

**Le problème.** Le niveau haut est AVL × XFOIL. La polaire XFOIL ne dépend que de la **section** : elle est calculée
au premier calcul haut niveau d'une section (de l'ordre de 150 à 360 s), puis gardée en cache (les attitudes
suivantes de cette section : quelques secondes). Quand la polaire échoue (XFOIL ne converge pas assez d'incidences
dans ses 3 essais de 120 s), le calcul coûte environ 360 s. Aujourd'hui la boucle traite un échec comme celui d'un
**point** : seul un voisinage de 1e-3 autour du point en échec est exclu. Donc (a) plusieurs attitudes d'une même
section nouvelle partent dans le même lot et échouent toutes (et, quand la polaire réussit, plusieurs processus la
calculent chacun en même temps) ; (b) la section peut être redemandée plus tard.

**Le changement** (option `--hf-by-section`, éteinte par défaut ; `VPPSectionOptimizer.run_by_section`) :

1. **une sonde d'abord** : dans un lot, les calculs haut niveau sont groupés par section (« même section » = la règle
   existante du code, `np.allclose` sur les scores). Une section qui n'a encore aucun calcul haut niveau réussi dans
   le run reçoit **un seul** calcul haut niveau d'abord (toutes les sondes du lot en parallèle, avec tous les calculs
   bas niveau et les calculs haut niveau des sections qui marchent déjà) ; ses autres calculs haut niveau ne partent
   que si la sonde réussit (la polaire est alors en cache). Si elle échoue, ils ne sont **pas lancés** : ils sont
   traités pour le modèle exactement comme des calculs en échec ;
2. **une section en échec n'est plus redemandée au niveau haut** (son niveau bas reste disponible). Règle à
   l'identique : rien n'est supposé sur les sections voisines ;
3. **signalement** (enregistrement seul) : un titulaire, ou une section rendue à la fin, sans aucun calcul haut niveau
   réussi qui lui soit propre est signalé dans le journal, dans `updates.json` et dans le résumé.

Pour L niveaux : les « niveaux haut » sont ceux dont le code calcule une polaire par section (par défaut, tous les
niveaux au-dessus de 1) ; la sonde est le calcul du plus bas d'entre eux.

### Le critère, écrit avant la mesure

- **(a) plus d'échec répété** : sur le rejeu de chaque run enregistré, aucun calcul haut niveau en échec ne reste sur
  une section qui a déjà échoué (ni dans le même lot, ni plus tard) ; on donne les heures non dépensées ;
- **(b) ce que la boucle apprend ne change pas** : les calculs que la règle retire (non lancés ou non redemandés)
  ont **tous** échoué dans les enregistrements, donc l'ensemble des points qui entrent dans le modèle est inchangé ;
- **(c) de bout en bout** : avec les vraies classes sur le problème à deux bassins muni d'une région où le niveau haut
  échoue, l'option allumée coûte **exactement un** calcul haut niveau en échec par section en échec, et l'option
  éteinte en coûte plus (sinon le banc n'exerce pas la règle).

Verdict : *tenue* si (a), (b) et (c) ; *partielle* si (a) et (c) mais pas (b) ; *non tenue* si (a) ou (c) échoue.
"""))
    cells.append(code(r"""
import json
import os
import pickle
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine
COSA = Path(r"__HERE__").parents[1] / "cosa"
for path in (COSA.parent / "mfego", COSA, COSA / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402

WORK_C = Path(r"__WORK__") / "work_lot_C"
(WORK_C / "results").mkdir(parents=True, exist_ok=True)


def cached_c(name, compute):
    # a long result written by THIS notebook is read back, not recomputed (delete work_lot_C/results to recompute)
    path = WORK_C / "results" / f"{name}.pkl"
    if path.exists():
        print(f"{name}: read back from work_lot_C/results")
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


RUNS = ["2026-12-17_1837_vpp_exact_rigid_profile_v3_k10", "2026-12-18_1313_ref_1cond_free_nf100",
        "2026-11-25_1957_ixxv095_rigidcodes_fsi_k10", "2026-11-12_1118_ixxv095_rigid_xtr003_k10_nocfd"]
HF = 2                                               # the high level of these runs (checked below)


def section_ids(scores):
    # the code's notion of "same section": np.allclose on the scores, first representative kept
    reps, ids = [], []
    for z in scores:
        j = next((j for j, r in enumerate(reps) if np.allclose(r, z)), None)
        if j is None:
            reps.append(z)
            j = len(reps) - 1
        ids.append(j)
    return np.array(ids)


records, KS = {}, {}
for name in RUNS:
    config = json.loads((COSA / "runs" / name / "config.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(COSA / "runs" / name / "data" / "evaluations.csv")
    k = int(config["k"])
    assert {"tag", "level", "ok", "time_s", "error", *[f"x{i}" for i in range(k + 3)]} <= set(ev.columns), name
    assert len(config["levels"]) == 2 and config["levels"][-1] == "avl", name      # level 2 = AVL x XFOIL
    ev["section"] = section_ids(ev[[f"x{i}" for i in range(k)]].to_numpy())
    ev["batch"] = ev.tag.str.extract(r"^batch(\d+)$")[0].astype(float)          # NaN: start, validation
    records[name], KS[name] = ev, k
print("records read:", {n: len(e) for n, e in records.items()})
"""))
    cells.append(md(r"""
### 1. Les faits, dans les enregistrements

Pour chaque run, tous ses calculs haut niveau (départ, boucle, validation) : nombre, sections distinctes, échecs et
leur temps, premiers échecs d'une section et répétitions. On vérifie d'abord que les chiffres du plan (run du 17/12)
sont reproduits. Puis la question qui conditionne la règle : **une section qui a échoué échoue-t-elle toujours ?**
"""))
    cells.append(code(r"""
rows = []
for name, ev in records.items():
    hf = ev[ev.level == HF]
    failed_before, first, repeat = set(), 0, 0
    for s, ok in zip(hf.section, hf.ok):
        if not ok:
            repeat += s in failed_before
            first += s not in failed_before
            failed_before.add(s)
    later_ok = 0                                     # sections with a success AFTER a failure (any tags)
    for s, g in hf.groupby("section"):
        okv = g.ok.to_numpy()
        later_ok += bool((~okv).any() and okv[np.argmax(~okv):].any())
    rows.append({"run": name[:16], "HF runs": len(hf), "sections": hf.section.nunique(),
                 "failed": int((~hf.ok).sum()), "failed [h]": hf.time_s[~hf.ok].sum() / 3600,
                 "HF time [h]": hf.time_s.sum() / 3600, "first failures": first, "repeats": repeat,
                 "not a polar error": int((~hf.ok & ~hf.error.astype(str).str.contains("PolarError")).sum()),
                 "sections ok after a failure": later_ok})
facts = pd.DataFrame(rows)
f17 = facts.iloc[0]
assert (f17["HF runs"], f17["sections"], f17["failed"], f17["first failures"], f17["repeats"]) == (762, 327, 312, 128, 184)
assert round(f17["failed [h]"]) == 31 and round(f17["HF time [h]"]) == 49
display(facts.round(2))
hf17 = records[RUNS[0]][records[RUNS[0]].level == HF]
fig = go.Figure()
for ok, label in ((True, "réussi"), (False, "en échec")):
    fig.add_histogram(x=np.log10(hf17.time_s[hf17.ok == ok]), name=label, nbinsx=60, opacity=0.75)
fig.update_layout(template="plotly_white", barmode="overlay", height=360, xaxis_title="log10 durée du calcul [s]",
                  yaxis_title="calculs", title="Run du 17/12 : durée des calculs haut niveau (AVL × XFOIL)")
fig.show()
print("failed runs: time", hf17.time_s[~hf17.ok].min().round(1), "-", hf17.time_s[~hf17.ok].max().round(1), "s;",
      "error:", hf17.error[~hf17.ok].str.extract(r"(polar end gap: [^(]*)")[0].value_counts().to_dict())
"""))
    cells.append(md(r"""
**Lecture.** Trois populations de durées : quelques secondes (polaire déjà en cache), 100 à 360 s (polaire calculée
par ce calcul), et ≈ 360 s pour **tous** les échecs (3 essais XFOIL de 120 s : « polar end gap », pas assez
d'incidences convergées). Un échec n'est donc **pas strictement** une propriété de la section : la durée limite fait
que le résultat dépend aussi de la charge de la machine. La dernière colonne compte les sections qui ont réussi
**après** avoir échoué (souvent en validation, où 20 à 50 attitudes de la même section partent ensemble et où
quelques-unes passent juste sous la limite, puis les suivantes lisent la polaire en cache). Dans le run du 12/11,
quelques échecs ne viennent pas de la polaire (AVL : « strips or panels outside ») : la règle, qui ne lit pas le
message d'erreur, les traite comme des échecs de section s'ils tombent sur une sonde.
"""))
    cells.append(md(r"""
### 2. Le rejeu de la règle sur les lots enregistrés (aucun code lancé)

**Comment les lots sont identifiés.** Chaque calcul enregistré porte le `tag` de son origine : `start` (plan de
départ), `batch<n>` (le lot n de la boucle, tous ses calculs, des deux niveaux), `validation_*` (après la boucle).
Dans un même tag, les lignes sont dans l'ordre des tâches (`CodeRunner.run_tasks` les enregistre dans l'ordre :
choix par choix, niveau 1 puis niveau 2). La sonde d'une section dans un lot est donc **sa première ligne haut
niveau** dans le tag, comme dans le code (le premier calcul du plus bas niveau haut).

**La règle rejouée, lot par lot dans l'ordre** (les sections connues au départ : celles du plan de départ réussies
au niveau haut ; la règle ne s'applique qu'aux lots de la boucle) :
- section déjà en échec → la ligne **n'est pas redemandée** ;
- section avec un calcul haut niveau réussi → la ligne part comme enregistrée ;
- sinon : la première ligne est la **sonde** ; si elle a réussi, les autres partent **après** elle (polaire en cache) ;
  si elle a échoué, la section passe en échec et les autres sont **non lancées**.

**L'hypothèse du rejeu, en clair.** La règle change les calculs lancés, donc les choix suivants de la boucle auraient
été différents (le modèle, les états, les candidats). Le rejeu mesure le **coût sur la séquence enregistrée**, pas
un nouveau run. On prend aussi le résultat enregistré de chaque calcul comme celui qu'il aurait eu (les sondes ont
tourné avec, autour d'elles, les calculs en double que la règle aurait évités).
"""))
    cells.append(code(r"""
RAN = ["run (known)", "probe ok", "probe failed", "after probe"]
REMOVED = ["skipped", "not asked"]


def replay(ev):
    # fate of every high-level row of the loop's batches under the rule (rows outside the batches: "outside")
    ev = ev.copy()
    hf = ev.level == HF
    ev["fate"] = np.where(hf & ev.batch.notna(), "", "outside")
    known = set(ev[hf & ev.ok & (ev.tag == "start")].section)
    failed = set()
    for b in sorted(ev.batch.dropna().unique()):
        rows = ev[(ev.batch == b) & hf]
        groups = {}
        for i, s in zip(rows.index, rows.section):
            if s in failed:
                ev.at[i, "fate"] = "not asked"
            elif s in known:
                ev.at[i, "fate"] = "run (known)"
            else:
                groups.setdefault(s, []).append(i)
        for s, index in groups.items():
            probe, rest = index[0], index[1:]
            good = bool(ev.at[probe, "ok"])
            ev.at[probe, "fate"] = "probe ok" if good else "probe failed"
            ev.loc[rest, "fate"] = "after probe" if good else "skipped"
            if not good:
                failed.add(s)
        ran = ev.loc[rows.index]
        known |= set(ran[ran.fate.isin(RAN) & ran.ok].section)
    loop = ev[ev.fate != "outside"]
    assert (loop.fate != "").all() and (loop.fate.isin(RAN + REMOVED)).all()
    assert loop[loop.fate == "probe failed"].section.is_unique             # one failed probe per section at most
    return ev


replays = {name: replay(ev) for name, ev in records.items()}
fates = pd.concat({name[:16]: r[r.fate != "outside"].groupby(["fate", "ok"]).time_s.agg(["count", "sum"])
                   for name, r in replays.items()}, names=["run"])
fates["sum"] = fates["sum"] / 3600
display(fates.rename(columns={"count": "rows", "sum": "code time [h]"}).round(2))
"""))
    cells.append(md(r"""
### 3. Ce que la règle aurait économisé, et ce qu'elle ne récupère pas

- **Non dépensé** : les lignes non lancées (après une sonde en échec) et non redemandées (section déjà en échec),
  leur temps enregistré ;
- **polaires en double évitées** : les calculs réussis d'une section nouvelle lancés dans le **même lot** que sa sonde
  réussie ; ils ont calculé la polaire en même temps qu'elle (leurs durées le montrent, à comparer à la durée d'un
  calcul en cache : la médiane des calculs réussis de sections déjà connues, dans le même run). Sous la règle, ils
  partent après la sonde : on compte leur temps moins cette médiane ;
- **non récupéré** : le premier échec de chaque section (la sonde en échec) coûte toujours ses 360 s ; les échecs en
  validation et au départ sont hors de la boucle, la règle ne les touche pas.

Les parts sont rapportées au temps haut niveau de tout le run et à celui des lots de la boucle.
"""))
    cells.append(code(r"""
rows = []
for name, r in replays.items():
    hf = r[r.level == HF]
    loop = hf[hf.fate != "outside"]
    cached = loop[(loop.fate == "run (known)") & loop.ok].time_s.median()
    removed = loop[loop.fate.isin(REMOVED)]
    duplicates = loop[(loop.fate == "after probe") & loop.ok]
    saved_dup = np.maximum(duplicates.time_s - cached, 0.0).sum()
    ran_failed = loop[loop.fate.isin(RAN) & ~loop.ok]
    repeats_left = int((ran_failed.groupby("section").size() - 1).sum())   # a section failing more than once
    outside_failed = hf[(hf.fate == "outside") & ~hf.ok]
    probe_failed = loop[loop.fate == "probe failed"]
    not_spent = removed.time_s.sum() + saved_dup
    rows.append({"run": name[:16], "batches": int(r.batch.max()) + 1,
                 "removed rows": len(removed), "removed [h]": removed.time_s.sum() / 3600,
                 "duplicates": len(duplicates), "duplicates median [s]": duplicates.time_s.median(),
                 "cached median [s]": cached, "duplicates saved [h]": saved_dup / 3600,
                 "not spent [h]": not_spent / 3600, "share of HF time [%]": 100 * not_spent / hf.time_s.sum(),
                 "share of loop HF time [%]": 100 * not_spent / loop.time_s.sum(),
                 "kept: failed probes": len(probe_failed), "kept: failed probes [h]": probe_failed.time_s.sum() / 3600,
                 "failed probes not polar": int((~probe_failed.error.astype(str).str.contains("PolarError")).sum()),
                 "point failures of known sections": len(ran_failed) - len(probe_failed),
                 "repeated failures left": repeats_left,
                 "outside the loop: failed [h]": outside_failed.time_s.sum() / 3600})
costs = pd.DataFrame(rows).set_index("run")
display(costs.T.round(2))
fig = go.Figure()
for column, label in (("removed [h]", "non lancés / non redemandés"), ("duplicates saved [h]", "polaires en double"),
                      ("kept: failed probes [h]", "premiers échecs (gardés)"),
                      ("outside the loop: failed [h]", "échecs hors boucle (non couverts)")):
    fig.add_bar(x=costs.index, y=costs[column], name=label)
fig.update_layout(template="plotly_white", barmode="group", height=380, yaxis_title="temps de code [h]",
                  title="Rejeu de la règle : temps de code haut niveau, par run")
fig.show()
"""))
    cells.append(md(r"""
### 4. La boucle apprend-elle la même chose ?

Un point entre dans le modèle au niveau haut quand son calcul haut niveau réussit **et** que son calcul bas niveau
(même point, même lot) a réussi (règle du plan emboîté de `step`). Sous la règle, sur la séquence enregistrée, les
points qui entrent sont les mêmes **à condition** que chaque calcul retiré ait échoué. On le vérifie, et on liste les
contre-exemples. Les calculs bas niveau ne sont jamais retirés (ils partent tous à la première vague) ; un calcul non
lancé est traité comme un échec (aucune valeur, point exclu), ce que fait déjà `step` pour un échec : la tenue des
comptes du « kriging believer » n'en dépend pas (les valeurs crues sont oubliées au réajustement suivant).
"""))
    cells.append(code(r"""
rows, lost_rows = [], []
for name, r in replays.items():
    xcols = [f"x{i}" for i in range(KS[name] + 3)]
    loop = r[r.batch.notna()]
    lf_ok = {(b, tuple(np.round(x, 12))) for b, x in zip(loop.batch[(loop.level == 1) & loop.ok],
                                                           loop[(loop.level == 1) & loop.ok][xcols].to_numpy())}
    hf = loop[loop.level == HF]
    enters = np.array([(b, tuple(np.round(x, 12))) in lf_ok for b, x in zip(hf.batch, hf[xcols].to_numpy())]) & hf.ok
    recorded = hf[enters]
    under_rule = recorded[~recorded.fate.isin(REMOVED)]
    lost = recorded[recorded.fate.isin(REMOVED)]
    unknown = hf[(hf.fate == "after probe") & ~hf.ok]
    rows.append({"run": name[:16], "HF points in the model (recorded)": len(recorded),
                 "under the rule": len(under_rule), "lost": len(lost),
                 "lost share [%]": 100 * len(lost) / len(recorded),
                 "failed after a successful probe (outcome unknown)": len(unknown)})
    lost_rows += [{"run": name[:16], "batch": int(b), "fate": f, "time_s": t}
                  for b, f, t in zip(lost.batch, lost.fate, lost.time_s)]
model_check = pd.DataFrame(rows).set_index("run")
display(model_check.round(2))
display(pd.DataFrame(lost_rows))
"""))
    cells.append(md(r"""
**Lecture.** Les calculs perdus sont des calculs réussis sur une section dont un autre calcul avait échoué juste
avant (même lot, la sonde tirée en premier a échoué alors qu'une attitude voisine passait), ou plus tard (la section
réussit au lot suivant, quand la polaire passe sous la limite de temps). Ce sont les cas de la partie 1 où l'échec
n'est pas une propriété pure de la section.
"""))
    cells.append(md(r"""
### 5. De bout en bout : les vraies classes, sur le problème à deux bassins

Le banc `cosa/tests/two_basins.py` (vraies classes de COSA : `RealFoilProblem`, `start_design`, `TorsorCoKriging`,
`VPPSectionOptimizer` ; codes et VPP analytiques ; décalage `c_shift` = 1, graine 0, 40 lots, les réglages des runs
réels) reçoit une **région où le niveau haut échoue** : tout calcul au-dessus du niveau 1 d'une section à moins de
0,4 (la demi-largeur des bassins) du bassin local $z = (-1, 0)$ renvoie un échec, comme une polaire XFOIL en échec.
Région choisie avant le calcul : c'est là que la boucle passe la plupart de ses calculs sur ce banc (audit du
17/12), donc là que la règle est exercée. Deux runs : option éteinte, option allumée. Le reste du banc est inchangé
(sans région d'échec, ses chiffres d'audit ne bougent pas : `tests/test_two_basins.py`).
"""))
    cells.append(code(r"""
import two_basins as tb                              # noqa: E402  (cosa/tests)

REGION = (tb.Z_LOCAL, tb.WIDTH / 2)
bench = {mode: cached_c(f"two_basins_{mode}", lambda on=on: tb.run(1.0, seed=0, n_batches=40, fail_region=REGION,
                                                                  hf_by_section=on))
         for mode, on in (("off", False), ("on", True))}
rows = []
for mode, b in bench.items():
    sections = section_ids(np.array([p[:tb.K] for p, _ in b["hf_failures"]])) if b["hf_failures"] else np.array([])
    per_section = np.bincount(sections) if len(sections) else np.array([0])
    rows.append({"option": mode, "batches": b["n_batches"], "HF failed runs": len(b["hf_failures"]),
                 "failed sections": len(set(sections.tolist())), "max failed runs per section": int(per_section.max()),
                 "probes": sum(x["hf_probes"] for x in b["hf_batches"]),
                 "skipped": sum(x["hf_skipped"] for x in b["hf_batches"]),
                 "design (levels 1/2)": "/".join(map(str, b["design"])),
                 "final incumbent": np.round(b["incumbent"], 2).tolist(), "loss [kt]": b["loss"],
                 "incumbent has an HF run": b["incumbent_hf_ok"],
                 "in the failure region": bool(np.linalg.norm(b["incumbent"] - tb.Z_LOCAL) < REGION[1])})
demo = pd.DataFrame(rows).set_index("option")
display(demo.T)
flags = [line for line in bench["on"]["log"] if "high level by section:" in line]
print("option on, end of the run:", flags[-1] if flags else "no summary line")
exercised = demo.loc["off", "max failed runs per section"] > 1
print("the bench exercises the rule (a section fails twice at the high level without the option):", exercised)
print("same design and same final incumbent with and without the option:",
      demo.loc["off", "design (levels 1/2)"] == demo.loc["on", "design (levels 1/2)"]
      and demo.loc["off", "final incumbent"] == demo.loc["on", "final incumbent"])
"""))
    cells.append(md(r"""
### Verdict C

Le critère est celui écrit en tête de partie.
"""))
    cells.append(code(r"""
crit_a = int(costs["repeated failures left"].sum()) == 0
crit_b = int(model_check["lost"].sum()) == 0
crit_c = demo.loc["on", "max failed runs per section"] == 1 and demo.loc["off", "max failed runs per section"] > 1
verdict_c = "tenue" if crit_a and crit_b and crit_c else "partielle" if crit_a and crit_c else "non tenue"
bench_note = "" if exercised else " : le banc n'exerce pas la règle (aucune section en double échec sans l'option)"
per_run = "; ".join(f"{run}: {c['not spent [h]']:.1f} h ({c['share of HF time [%]']:.0f} % du temps haut niveau), "
                    f"dont {int(c['duplicates'])} polaires en double ({c['duplicates saved [h]']:.1f} h)"
                    for run, c in costs.iterrows())
numbers_c = (f"(a) échecs répétés restants : {int(costs['repeated failures left'].sum())} ; non dépensé : {per_run} ; "
             f"non récupéré : {int(costs['kept: failed probes'].sum())} premiers échecs "
             f"({costs['kept: failed probes [h]'].sum():.1f} h) ; (b) calculs réussis retirés : "
             f"{int(model_check['lost'].sum())} sur {int(model_check['HF points in the model (recorded)'].sum())} points "
             f"haut niveau du modèle ({', '.join(f'{r}: {int(n)}' for r, n in model_check['lost'].items())}) ; "
             f"(c) deux bassins : échecs haut niveau {demo.loc['off', 'HF failed runs']} -> "
             f"{demo.loc['on', 'HF failed runs']}, au plus {demo.loc['on', 'max failed runs per section']} par section "
             f"avec l'option (contre {demo.loc['off', 'max failed runs per section']} sans), {demo.loc['on', 'skipped']} "
             f"non lancés{bench_note} ; "
             f"perte {demo.loc['off', 'loss [kt]']:.4f} -> {demo.loc['on', 'loss [kt]']:.4f} nd")
set_verdict("C", verdict_c, numbers_c)
print("C ->", verdict_c, "|", numbers_c)
"""))
    cells.append(md(r"""
### Limites

- **Le niveau haut reste sans données là où XFOIL échoue.** Une section en échec n'a jamais de valeur haute : le
  modèle y **extrapole** depuis les sections voisines et le niveau bas, et rien ne le corrige. Le signalement (titulaire
  ou section rendue sans calcul haut niveau propre) le dit, il ne change aucune décision.
- **Règle à l'identique seulement.** Une section voisine d'une section en échec, à 1e-6 près en scores, est une
  section nouvelle : elle reçoit sa sonde. Rien n'est supposé sur le voisinage.
- **Un échec n'est pas une propriété pure de la section.** La polaire échoue par manque de temps (3 × 120 s), donc
  aussi selon la charge : quelques sections réussissent après un échec (partie 1), et la règle perd ces calculs
  (partie 4). Elle ne lit pas le message d'erreur : un échec AVL (non lié à la polaire) sur une sonde ferme aussi la
  section au niveau haut.
- **Rejeu, pas re-run.** Les heures sont celles de la séquence enregistrée ; la boucle aurait fait d'autres choix
  (un calcul non redemandé aurait été remplacé par un autre, dont le coût n'est pas compté). C'est du temps de code
  (somme des durées des calculs), pas du temps d'horloge : un lot avec une sonde réussie attend sa sonde avant de
  lancer les autres attitudes (une seconde vague, en cache, de quelques secondes).
- **Hors de la boucle.** Le plan de départ et la validation finale ne passent pas par la règle (colonne « outside
  the loop » de la partie 3 : la validation d'une section en échec lance toutes ses attitudes, qui échouent).
"""))
    return cells


# -------------------------------------------------------------------------------------------------------------------
def part_section_speed():
    cells = []
    cells.append(md(r"""
## Partie D — Le modèle de vitesse induit par le modèle des efforts

**L'idée.** Le cœur de COSA est un modèle des 6 efforts du foil $F(z, a)$, en fonction de la section $z$ (10 scores) et
de l'attitude $a$ (cant, rake, yaw), avec une incertitude. Le VPP transforme ce modèle en une vitesse par section :
$J(z) = \sum_c w_c V_c[F(z, \cdot)] / \sum_c w_c$ sur les conditions de vent $c$. Le modèle des efforts **induit**
donc un modèle de la vitesse sur l'espace des sections :

- sa **valeur** : le VPP résolu sur la moyenne du modèle ;
- son **incertitude** : par le théorème des multiplicateurs (théorème de l'enveloppe), au premier ordre, l'erreur de
  vitesse d'une section ne dépend de l'erreur du modèle $\varepsilon = F - \text{moyenne}$ **qu'à ses propres
  attitudes d'équilibre** $a_c(z)$ : $\delta V_c = d_c(z) \cdot \varepsilon(z, a_c(z))$, avec $d_c = \partial V_c /
  \partial F$ les sensibilités exactes du VPP à cet équilibre. Pour le **gain** sur la titulaire $z_0$,
  $G(z) = J(z) - J(z_0)$, l'erreur est une combinaison linéaire de l'erreur gaussienne du modèle ; sa variance se
  calcule exactement avec la covariance a posteriori du co-krigeage (`src/section_speed.gain_covariance`).
  Aujourd'hui COSA prend pour toutes les sections les attitudes et sensibilités **de la titulaire**
  (`first_order_scores`, `gain_variance`) : juste près d'elle, faux loin d'elle ;
- l'**amélioration espérée** $EI(z) = \mu \Phi(\mu / \sigma) + \sigma \varphi(\mu / \sigma)$ ($\mu$ le gain prédit,
  $\sigma$ son écart-type) désigne les sections prometteuses **ou** incertaines ;
- **loin** : une section est lointaine quand aucune section calculée ne se trouve à moins d'une distance de
  corrélation du modèle ; quand il n'en reste plus, la distance est divisée par 2.

Cette partie ne change pas la boucle de COSA (c'est le lot suivant) : elle prouve ou réfute les briques.

### Les promesses et leurs critères, écrits avant la mesure

- **D1** : *au premier ordre, l'erreur de vitesse d'une section ne dépend de l'erreur du modèle qu'à son attitude
  d'équilibre.* On ajoute au modèle une bosse lisse d'amplitude $t$ sur un effort, à une section et une condition
  données, et on mesure le changement de vitesse $\Delta V(t)$ de cette condition :
  (i) bosse **centrée sur** l'attitude d'équilibre : prédiction $\Delta V = t \, d \cdot \text{bosse}(a_c)$ ;
  (ii-a) une bosse de même amplitude et largeur centrée **à une largeur** de l'équilibre, décalée d'une constante pour
  que la surface lue par le VPP soit **nulle à l'équilibre, avec une pente non nulle** ;
  (ii-b) la même, à laquelle on retire aussi son plan tangent : **nulle avec sa pente** à l'équilibre.
  Prédiction pour (ii) : $\Delta V = 0$ au premier ordre (un $O(t^2)$ au plus ; quand les équations fixent l'état,
  $d = 0$ degré de liberté, l'ancien état reste solution exacte et $\Delta V = 0$ à la tolérance du solveur près).
  *Critère* : (a) cas (i), pour chaque série avec $d = 0$ : erreur relative $|\Delta V / \Delta V_{pred} - 1| \le 1\,\%$
  au plus petit $t$ ($10^{-3}$ de l'étendue de l'effort) et pente log-log de $|\Delta V|$ en fonction de $t$ entre
  0,95 et 1,05 ; (b) cas (ii) : à chaque $t$, $|\Delta V| \le \max(1\,\% \text{ de } |\Delta V_{pred}(i)|,\
  10 \times \text{plancher})$, le plancher étant l'écart mesuré au cas (i) pour $t = 10^{-9}$ (bruit du solveur).
  *Tenue* si (a) et (b) pour toutes les séries ; *partielle* si pour au moins 90 % ; *non tenue* sinon.
- **D2** : *l'écart-type généralisé du gain est une mesure calibrée de l'erreur réelle du modèle sur la vitesse, y
  compris loin des données.* Vérité : la carte de vérité (codes sur toute la grille d'attitudes, niveau haut). Pour
  chaque section : $z = (\text{gain vrai} - \mu) / \sigma$. *Critère* : dans chaque case {1 condition, 9 conditions}
  × {proche, loin} contenant au moins 10 sections, la part des $|z| \le 2$ est d'au moins 90 % et celle des
  $|z| \le 1$ est entre 50 et 85 % (gaussienne : 95,4 % et 68,3 %). *Tenue* si toutes les cases mesurables sont
  calibrées ; *partielle* si au moins une ; *non tenue* si aucune. La même mesure est donnée pour la formule actuelle de
  COSA (attitudes de la titulaire).
- **D2b** : *l'amélioration espérée calculée sur le modèle de vitesse induit met en tête des sections vraiment
  bonnes.* *Critère*, par jeu de conditions : (1) le gain vrai moyen du premier décile selon l'EI dépasse le gain vrai
  moyen de toutes les sections de plus de 2 erreurs-types d'un décile tiré au hasard ; (2) la meilleure section vraie
  est dans ce décile. *Tenue* si (1) et (2) avec 1 et avec 9 conditions ; *non tenue* si (1) échoue avec les deux ;
  *partielle* sinon.
- **D3** : *la définition de « loin », avec la division par deux, couvre le domaine.* On ajoute des sections
  lointaines une à une (ordre de la suite de Sobol, sans aucun calcul de code : seulement les distances), en divisant
  l'échelle par 2 quand il n'en reste plus. *Critère* : chaque fois que les candidates sont couvertes à l'échelle
  $r$, le plus grand trou mesuré sur un jeu **témoin** de sections (une autre suite de Sobol, jamais candidate) est au
  plus $2r$. *Tenue* si c'est vrai à chaque échelle atteinte et qu'au moins deux échelles sont atteintes sans épuiser
  les candidates ; *partielle* si c'est vrai partout mais sur une seule échelle non épuisée ; *non tenue* sinon.

**Foil rigide**, comme tout ce notebook.
"""))
    cells.append(md(r"""
### Mise en place

- **Modèle** : le modèle final du run `cosa/runs/2026-12-18_1313_ref_1cond_free_nf100` (domaine à courbure libre,
  règle Ixx/v à la fibre neutre à 1,0 ; codes NPLLT × NeuralFoil puis AVL × XFOIL, transition 3 %). Ce run a cherché
  sur **une seule** condition (TWA 80°, TWS 10,5 nd) : ses données sont autour des attitudes de cette condition.
- **Vérité** : la carte de vérité `carte_verite/` (en cours de calcul par une autre tâche : on en lit une **copie
  figée** de `carte.csv`, ses 67 premières sections, l'état sur lequel la lecture ci-dessous a été écrite ; rien n'y
  est écrit). Même domaine, mêmes codes,
  9 conditions de `profile_v5`, surfaces des codes de degré 4 (erreur d'interpolation ≈ 0,0005 nd sur la vitesse
  pondérée, jusqu'à 0,003 nd par condition).
- **VPP** : le nouveau VPP exact (rigide, degré 10), 4 processus. Tout résultat long est gardé dans
  `work_lot_D/results/` et relu à la ré-exécution.
"""))
    cells.append(code(r"""
import json
import math
import os
import pickle
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine: 2 BLAS threads (also in the VPP workers)
HERE_D = Path(r"__HERE__")
COSA = HERE_D.parents[1] / "cosa"
for path in (COSA.parent / "mfego", COSA, COSA / "validation_experiments", HERE_D):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
from plotly.subplots import make_subplots            # noqa: E402
from scipy.stats import spearmanr                    # noqa: E402
from experiments import FinishedRun                  # noqa: E402
from src.operating_profile import OperatingProfile   # noqa: E402
from src.section_speed import (effort_lengthscales, effort_prior_std, expected_improvement,  # noqa: E402
                               far_sections, gain_covariance, nearest_data_distance, section_lengthscales,
                               sobol_sections)
from src.sequential_design import level_variances, level_weights, to_unit   # noqa: E402
from src.vpp_optimize import VPPSectionOptimizer     # noqa: E402
import point_fixe as pf                              # noqa: E402

WORK_D = Path(r"__WORK__") / "work_lot_D"
(WORK_D / "results").mkdir(parents=True, exist_ok=True)
QUICK_D = __QUICK__


def cached_d(name, compute):
    # a long result written by THIS notebook is read back, not recomputed (delete work_lot_D/results to recompute)
    path = WORK_D / "results" / f"{name}.pkl"
    if path.exists():
        print(f"{name}: read back from work_lot_D/results")
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


RUN_D = COSA / "runs" / "2026-12-18_1313_ref_1cond_free_nf100"
MAP = HERE_D / "carte_verite"
run_d = FinishedRun(RUN_D)
K = run_d.k
models_d = run_d.surrogate.models[:6]                # the 6 efforts the VPP reads (Cpmin is not read)
EFFORTS = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
nodes_d = OperatingProfile.from_json(COSA / "profiles" / "profile_v5.json").nodes()
conds = [(node["twa"], node["tws"]) for node in nodes_d]
w9 = np.array([node["weight"] for node in nodes_d])
labels = [f"{twa:.0f}_{tws:.2f}" for twa, tws in conds]
ONE = labels.index("80_10.50")                       # the condition the run searched
assert run_d.config["conditions"] == [[80.0, 10.5]] and run_d.config["fsi"] is False

# same problem for the model and the truth map: domain, rule, codes, conditions
setup = json.loads((MAP / "setup.json").read_text(encoding="utf-8"))
assert Path(setup["search_space"]).name == Path(run_d.config["search_box"]).name and setup["k"] == K
assert setup["box"] == run_d.config["search_box_name"] and setup["ixx_v_rule"] == run_d.config["ixx_v_rule"]
assert setup["ixx_v_factor"] == run_d.config["ixx_v_factor"] and setup["levels"] == run_d.config["levels"]
assert Path(setup["codes_of"]).name == RUN_D.name and setup["foil"] == "RIGID" and setup["degree"] == 4
assert np.allclose(np.array(setup["conditions"]), np.array(conds))
# the map is still being written: part D reads a copy FROZEN at the state its reading was written on, the first 67
# sections of the map (ranks 0 to 66: the incumbent and 66 other sections, all with level 2 ok)
FROZEN_D = WORK_D / "carte_copy_frozen.csv"
if not FROZEN_D.exists():
    full_map = pd.read_csv(MAP / "carte.csv")
    full_map[full_map["rank"] <= 66].to_csv(FROZEN_D, index=False)
carte = pd.read_csv(FROZEN_D)
assert len(carte) == 67 and (carte.L2_status == "ok").all() and sorted(carte["rank"]) == list(range(67))
ZC = [f"z{i}" for i in range(K)]
z0 = run_d.best                                      # the run's incumbent, in the map as best_ref_1cond
assert np.allclose(carte.loc[carte.id == "best_ref_1cond", ZC].to_numpy(float)[0], z0, rtol=0, atol=1e-12)
LO, HI = np.array(run_d.surrogate.bounds, dtype=float).T
x_check = run_d.surrogate.x_lists[0][:5]
assert np.allclose(to_unit(models_d[0], x_check), (x_check - LO) / (HI - LO))   # the model's unit cube = its bounds
vpp_d = pf.VPPSolver(WORK_D / "vpp", conds, n_workers=min(4, int(os.environ.get("COSA_NB_WORKERS", 4))),
                     degree=run_d.config["vpp_degree"][0])     # cap: see part A
BOX_D = vpp_d.box
print(f"model: {run_d.surrogate.sizes} points per level | truth map: {len(carte)} sections in the copy "
      f"({int((carte.L2_status == 'ok').sum())} with level 2 ok) | weights {np.round(w9, 4)}")


def model_states(sections):
    # the VPP on the model's top-level mean, with the exact sensitivities dV/dF at each equilibrium
    coefficients = [vpp_d.surface(run_d.surrogate.predict, z) for z in sections]
    out = []
    for states in vpp_d.solve_coefficients(coefficients, with_gradient=True):
        out.append({"success": np.array([bool(s["success"]) for s in states]),
                    "speed": np.array([s["speed"] if s["success"] else np.nan for s in states], dtype=float),
                    "attitude": np.array([s["attitude"] for s in states], dtype=float),
                    "gradient": np.array([s["gradient"] for s in states], dtype=float),
                    "dof": [s["dof"] for s in states]})
    return out


inc = cached_d("incumbent_states", lambda: model_states([z0])[0])
assert inc["success"].all() and np.isfinite(inc["gradient"]).all()
print("incumbent on the model:", dict(zip(labels, np.round(inc["speed"], 4))), "| dof", inc["dof"])
"""))
    cells.append(md(r"""
### La distance de corrélation dans l'espace des sections

Le co-krigeage a **6 modèles d'efforts**, chacun à **2 niveaux** ; chaque niveau a ses propres longueurs de
corrélation (une par entrée, entrées ramenées à $[0, 1]$). Il faut en tirer **une** distance. Le modèle du niveau haut
s'écrit $Z_2 = \rho Z_1 + \delta_2$ : la correction $\delta_2$ n'est renseignée que par les calculs du niveau haut.

Candidates calculées ci-dessous :

1. **« a priori »** : la longueur effective du niveau haut entier ($Z_2$, mélange des deux niveaux pondéré par leurs
   variances a priori), la plus courte des 6 efforts ;
2. **« correction, min »** : les longueurs de $\delta_2$, la plus courte des 6 efforts dans chaque dimension (une
   section n'est proche que si **aucun** modèle d'effort n'extrapole) ;
3. **« correction, moyenne géométrique »** sur les 6 efforts ;
4. **« correction, pondérée »** : moyenne géométrique pondérée par la part de chaque effort dans l'incertitude de la
   vitesse, $\sum_c w_c |d_{ck}| \times$ écart-type a priori de $\delta_2$ (sensibilités de la titulaire).

La distance d'une section aux données est $\sqrt{\sum_i ((z_i - z'_i) / ((b_i - a_i)\, \ell_i))^2}$ vers la section
calculée la plus proche ($[a_i, b_i]$ la boîte des entrées du modèle). Le choix est **ouvert** (décision de
l'utilisateur) ; on donne les chiffres de chacune.
"""))
    cells.append(code(r"""
d_top = np.unique(run_d.surrogate.x_lists[-1][:, :K], axis=0)     # sections with top-level code data
d_all = np.unique(np.vstack(run_d.surrogate.x_lists)[:, :K], axis=0)
T_corr = effort_lengthscales(models_d, range(K))
T_prior = effort_lengthscales(models_d, range(K), source="prior")
omega = (w9[:, None] * np.abs(inc["gradient"])).sum(axis=0) * effort_prior_std(models_d)
LENGTHS = {"prior, min": section_lengthscales(T_prior),
           "correction, min": section_lengthscales(T_corr),
           "correction, geomean": section_lengthscales(T_corr, "geomean"),
           "correction, weighted": section_lengthscales(T_corr, "weighted", omega)}
CHOSEN = "correction, min"
L_D = LENGTHS[CHOSEN]
print("effort weights of the speed uncertainty (normalised):", dict(zip(EFFORTS, np.round(omega / omega.sum(), 3))))
display(pd.DataFrame(T_corr, index=EFFORTS, columns=ZC).round(3).rename_axis("delta_2 lengths"))
display(pd.DataFrame(T_prior, index=EFFORTS, columns=ZC).round(2).rename_axis("whole top level (prior)"))

# which level carries the posterior uncertainty of the top level, at the map's sections (incumbent's attitudes)?
Z_map = carte[ZC].to_numpy(float)
share = []
for k, model in enumerate(models_d):
    p = level_weights(model)
    parts = []
    for a in inc["attitude"]:
        x = np.column_stack([Z_map, np.repeat(a[None], len(Z_map), 0)])
        lv = (p[:, None] ** 2) * level_variances(model, to_unit(model, x))
        parts.append(lv[-1] / lv.sum(axis=0))
    share.append(np.median(parts))
print("median share of the top-level posterior variance carried by delta_2:", dict(zip(EFFORTS, np.round(share, 2))))

rows = []
for name, lengths in LENGTHS.items():
    for data_name, data in (("top level", d_top), ("all levels", d_all)):
        dist = nearest_data_distance(Z_map, data, lengths, LO[:K], HI[:K])
        rows.append({"lengths": name, "data": data_name, "median distance": np.median(dist),
                     "max distance": dist.max(), "far at scale 1 [%]": 100 * np.mean(dist > 1.0),
                     "far at scale 1/2 [%]": 100 * np.mean(dist > 0.5)})
LT = pd.DataFrame(rows).set_index(["lengths", "data"])
display(pd.DataFrame(LENGTHS, index=ZC).T.round(3))
print(f"truth-map sections, distance to the run's data ({len(d_top)} sections with top-level data, "
      f"{len(d_all)} with any):")
LT.round(3)
"""))
    cells.append(code(r"""
def distance_d(sections):
    # the distance used below: delta_2 lengths, shortest over the efforts, to the sections with top-level data
    return nearest_data_distance(sections, d_top, L_D, LO[:K], HI[:K])


print(f"chosen: {CHOSEN}, data = the {len(d_top)} sections with top-level code data;",
      "lengths (unit cube):", np.round(L_D, 3))
"""))
    cells.append(md(r"""
**Choix retenu ici (ouvert)** : « correction, min », vers les sections qui ont des données de niveau haut.
Raisons : le niveau bas a des longueurs plus grandes que la boîte (2 à 10 en unités de la boîte) et beaucoup de
points ; la mesure « a priori » est dominée par lui et déclare tout le domaine proche, alors que la ligne précédente
montre qu'une grande part de l'incertitude a posteriori du niveau haut est portée par la correction $\delta_2$. Le
minimum sur les efforts est le choix prudent. Les autres candidates restent possibles : leurs parts de sections
lointaines sont dans le tableau.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### D1. L'erreur de vitesse ne dépend, au premier ordre, que de l'erreur à l'équilibre

**Protocole.** 4 sections (la titulaire du run, la section actuelle, les deux premières sections Sobol de la carte),
les 9 conditions, et pour chaque condition les **2 efforts** qui pèsent le plus sur sa vitesse ($|d_k| \times$
étendue de l'effort sur la surface). La bosse est une gaussienne en attitude, de largeur 0,2 de la boîte dans chaque
angle, d'amplitude $t \times$ l'étendue de l'effort, $t \in \{10^{-3}, 3\cdot10^{-3}, 10^{-2}, 3\cdot10^{-2}\}$, plus
$t = 10^{-9}$ pour mesurer le plancher du solveur. Le VPP lit une surface polynomiale (Chebyshev, degré 10) ajustée
sur le modèle : la bosse est vue à travers cette interpolation, qui est linéaire ; on ajoute donc aux coefficients de
la surface du modèle ceux de la bosse, et la prédiction utilise la valeur de la bosse **interpolée** à l'équilibre.
Pour (ii-a) et (ii-b), la constante et le plan tangent retirés sont ceux de la bosse interpolée : la surface lue par
le VPP est exactement nulle à l'équilibre (et de pente nulle en (ii-b)), ce qui est vérifié. Une résolution par
condition (les conditions sont indépendantes).
"""))
    cells.append(code(r"""
W_BUMP = 0.2                                         # width of the bump, fraction of the attitude box
T_LIST = [1e-9, 1e-3, 3e-3, 1e-2, 3e-2]
lo3, span3 = BOX_D[:3, 0], BOX_D[:3, 1] - BOX_D[:3, 0]
sobol_map = carte[carte.kind == "sobol"]
d1_sections = {"incumbent": z0, "current": carte.loc[carte.id == "current", ZC].to_numpy(float)[0],
               sobol_map.iloc[0].id: sobol_map.iloc[0][ZC].to_numpy(float),
               sobol_map.iloc[1].id: sobol_map.iloc[1][ZC].to_numpy(float)}


def unit_att(a):
    return (np.atleast_2d(a) - lo3) / span3


def gaussian(centre):
    return lambda a: np.exp(-np.sum((unit_att(a) - centre) ** 2, axis=1) / (2.0 * W_BUMP ** 2))


def effort_surface(z, effort, f):
    # coefficients of the interpolant the VPP reads, of f(attitude) on one effort and 0 on the others
    def predict(x):
        out = np.zeros((len(x), 6))
        out[:, effort] = f(x[:, K:K + 3])
        return out
    return vpp_d.surface(predict, z)


def value_gradient(coefficients, effort, a, h=1e-4):
    value = lambda p: pf.surface_values(coefficients, BOX_D, p)[:, effort]      # noqa: E731
    a = np.asarray(a, dtype=float)
    return value(a)[0], np.array([(value(a + h * e) - value(a - h * e))[0] / (2.0 * h) for e in np.eye(3)])


def away_centre(u):
    # one width from the equilibrium, along the axis and side with the most room left in the box
    options = [(min(u[i] + s * W_BUMP, 1.0 - u[i] - s * W_BUMP), i, s) for i in range(3) for s in (1.0, -1.0)]
    _, i, s = max(options)
    centre = u.copy()
    centre[i] += s * W_BUMP
    return centre


def compute_d1():
    sections = list(d1_sections.values())
    base = model_states(sections)
    jobs, meta = [], []
    for (name, z), st in zip(d1_sections.items(), base):
        c0 = vpp_d.surface(run_d.surrogate.predict, z)
        grid = np.column_stack([np.repeat(z[None], 125, 0), pf.attitude_grid(BOX_D, 4)])
        spread = np.ptp(run_d.surrogate.predict(grid)[:, :6], axis=0)          # range of each effort
        for c in np.flatnonzero(st["success"]):
            a_c, d_c = st["attitude"][c], st["gradient"][c]
            u_c = unit_att(a_c)[0]
            jobs.append((c0, conds[c]))
            meta.append({"section": name, "c": int(c), "effort": -1, "case": "base", "t": 0.0, "dof": st["dof"][c]})
            for e in np.argsort(-np.abs(d_c) * spread)[:2]:
                ci = effort_surface(z, e, gaussian(u_c))
                vi, _ = value_gradient(ci, e, a_c)
                away = gaussian(away_centre(u_c))
                va, ga = value_gradient(effort_surface(z, e, away), e, a_c)
                ca = effort_surface(z, e, lambda a, f=away, va=va: f(a) - va)
                cb = effort_surface(z, e, lambda a, f=away, va=va, ga=ga, a_c=a_c:
                                    f(a) - va - (np.atleast_2d(a) - a_c) @ ga)
                checks = {"i": value_gradient(ci, e, a_c), "ii-a": value_gradient(ca, e, a_c),
                          "ii-b": value_gradient(cb, e, a_c)}
                for case, cf in (("i", ci), ("ii-a", ca), ("ii-b", cb)):
                    for t in T_LIST:
                        amplitude = t * spread[e]
                        jobs.append((c0 + amplitude * cf, conds[c]))
                        meta.append({"section": name, "c": int(c), "effort": int(e), "case": case, "t": t,
                                     "dof": st["dof"][c], "d": d_c[e], "amplitude": amplitude,
                                     "scale_i": amplitude * d_c[e] * vi,
                                     "predicted": amplitude * d_c[e] * vi if case == "i" else 0.0,
                                     "value_at_eq": checks[case][0], "slope_at_eq": np.linalg.norm(checks[case][1])})
    states = [s[0] for s in vpp_d.pool.map(pf._solve_task, [(cf, [cond], False) for cf, cond in jobs])]
    for m, s in zip(meta, states):
        m.update(success=bool(s["success"]), speed=s["speed"] if s["success"] else np.nan, dof_solved=s["dof"])
    return meta


D1 = pd.DataFrame(cached_d("d1_bumps", compute_d1))
base_speed = D1[D1.case == "base"].set_index(["section", "c"]).speed
B1 = D1[D1.case != "base"].copy()
B1["dV"] = B1.speed.to_numpy() - base_speed.loc[list(zip(B1.section, B1.c))].to_numpy()
print(f"{len(D1)} single-condition solves, {int((~D1.success).sum())} failed; dof of the base states:",
      D1[D1.case == "base"].dof.value_counts().to_dict())
print("surface read by the VPP at the equilibrium: case (ii-a) max |value| / slope norm",
      f"{B1[B1.case == 'ii-a'].value_at_eq.abs().max():.1e} / min {B1[B1.case == 'ii-a'].slope_at_eq.min():.2f};",
      f"case (ii-b) max |value| {B1[B1.case == 'ii-b'].value_at_eq.abs().max():.1e}, "
      f"max slope {B1[B1.case == 'ii-b'].slope_at_eq.max():.1e} (per unit amplitude)")
assert B1[B1.case != "i"].value_at_eq.abs().max() < 1e-9 and B1[B1.case == "ii-b"].slope_at_eq.max() < 1e-6
"""))
    cells.append(code(r"""
FLOOR = float((B1[(B1.case == "i") & (B1.t == T_LIST[0])].dV - B1[(B1.case == "i") & (B1.t == T_LIST[0])].predicted)
              .abs().max())
T_MEAS = T_LIST[1:]
series = []
for key, g in B1.groupby(["section", "c", "effort", "case"]):
    g = g.set_index("t").loc[T_MEAS]
    ok = bool(g.success.all())
    dv = g.dV.to_numpy()
    above = np.abs(dv) > 10 * FLOOR
    slope = np.polyfit(np.log(T_MEAS)[above], np.log(np.abs(dv[above])), 1)[0] if above.sum() >= 2 else np.nan
    row = {"section": key[0], "condition": labels[key[1]], "effort": EFFORTS[key[2]], "case": key[3],
           "dof": g.dof.iloc[0], "solved": ok, "slope": slope, "max |dV| [kt]": np.abs(dv).max(),
           "max |dV| / |dV_pred(i)|": np.max(np.abs(dv) / np.abs(g.scale_i.to_numpy()))}
    if key[3] == "i":
        row["rel. error at t=1e-3"] = abs(dv[0] / g.predicted.iloc[0] - 1.0)
        row["pass"] = ok and row["rel. error at t=1e-3"] <= 0.01 and 0.95 <= slope <= 1.05
    else:
        row["pass"] = ok and bool(np.all(np.abs(dv) <= np.maximum(0.01 * np.abs(g.scale_i.to_numpy()), 10 * FLOOR)))
    series.append(row)
S1 = pd.DataFrame(series)
print(f"solver floor (case i at t = 1e-9): {FLOOR:.2e} kt")
summary_d1 = S1.groupby("case").agg(series=("pass", "size"), passed=("pass", "sum"),
                                    slope_min=("slope", "min"), slope_max=("slope", "max"),
                                    max_ratio=("max |dV| / |dV_pred(i)|", "max"), max_dV=("max |dV| [kt]", "max"))
summary_d1["rel. error max (i)"] = [S1[S1.case == "i"]["rel. error at t=1e-3"].max(), np.nan, np.nan]
display(summary_d1)
print("dof of the series:", S1.dof.value_counts().to_dict())

fig = make_subplots(rows=1, cols=2, subplot_titles=["|ΔV| / |ΔV prédit (i)| selon t", "cas (i) : ΔV / ΔV prédit − 1"])
colors = {"i": "#1f77b4", "ii-a": "#d62728", "ii-b": "#2ca02c"}
for case in ("i", "ii-a", "ii-b"):
    for n, (key, g) in enumerate(B1[B1.case == case].groupby(["section", "c", "effort"])):
        g = g.set_index("t").loc[T_MEAS]
        fig.add_trace(go.Scatter(x=T_MEAS, y=np.maximum(np.abs(g.dV / g.scale_i), 1e-12), mode="lines",
                                 line=dict(color=colors[case], width=1), opacity=0.4, name=f"cas {case}",
                                 legendgroup=case, showlegend=n == 0), row=1, col=1)
        if case == "i":
            fig.add_trace(go.Scatter(x=T_MEAS, y=g.dV / g.predicted - 1.0, mode="lines", showlegend=False,
                                     line=dict(color=colors[case], width=1), opacity=0.4), row=1, col=2)
fig.update_xaxes(type="log", title="t (fraction de l'étendue de l'effort)")
fig.update_yaxes(type="log", row=1, col=1)
fig.update_layout(height=420, width=1000)
fig.show()
"""))
    cells.append(code(r"""
ok_series = S1[S1.dof == 0]
share_pass = ok_series["pass"].mean() if len(ok_series) else 0.0
verdict_d1 = "tenue" if share_pass == 1.0 else "partielle" if share_pass >= 0.9 else "non tenue"
si = S1[S1.case == "i"]
numbers_d1 = (f"{len(ok_series)} séries à d = 0 ({S1.section.nunique()} sections, {S1.condition.nunique()} conditions, "
              f"2 efforts chacune), {int(ok_series['pass'].sum())} conformes ; cas (i) : erreur relative au plus "
              f"{si['rel. error at t=1e-3'].max() * 100:.2f} % à t = 1e-3, pentes log-log {si.slope.min():.3f} à "
              f"{si.slope.max():.3f} ; cas (ii-a) et (ii-b) : |ΔV| au plus "
              f"{S1[S1.case != 'i']['max |dV| / |dV_pred(i)|'].max():.1e} fois celui du cas (i) "
              f"(max {S1[S1.case != 'i']['max |dV| [kt]'].max():.1e} nd ; plancher du solveur {FLOOR:.1e} nd) ; "
              f"séries à d > 0 : {int((S1.dof != 0).sum())}")
set_verdict("D1", verdict_d1, numbers_d1)
print("D1 ->", verdict_d1, "|", numbers_d1)
"""))
    cells.append(md(r"""
**Limites de D1.**
- La perturbation est ajoutée à la surface lue par le VPP (linéarité de l'interpolation) : on teste la propriété du
  VPP et de ses sensibilités, pas l'interpolation de Chebyshev elle-même.
- Toutes les conditions rencontrées ont $d = 0$ (les équations fixent l'état), comme au lot A : le cas d'une inconnue
  libre, où un $O(t^2)$ est attendu en (ii-a), n'est pas exercé ici (lot G).
- 4 sections, 2 efforts par condition : un échantillon, pas tout le domaine.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### D2. L'écart-type généralisé du gain est-il calibré ?

**Protocole.** Pour chaque section de la carte (niveau 2 réussi) : le VPP sur le modèle (niveau haut) donne la
vitesse prédite par condition, l'attitude d'équilibre et les sensibilités exactes ; la carte donne la vitesse vraie
(niveau haut, VPP sur la surface des codes). Gain prédit $\mu$ et gain vrai sur la titulaire du run ; écart-type
généralisé $\sigma$ (chaque section à ses propres attitudes et sensibilités) ; $z = (\text{vrai} - \mu)/\sigma$.
À côté, la formule actuelle de COSA (`first_order_scores` : $\mu_1$ par développement à l'ordre 1 aux attitudes de la
titulaire, $\sigma_1$ aux attitudes de la titulaire), avec les sensibilités exactes de la titulaire. D'abord sur la
**seule condition du run** (TWA 80°, TWS 10,5 nd), puis sur les **9**. Proche / loin : distance de corrélation
choisie plus haut, échelle 1. Une section dont une condition n'a pas d'équilibre (modèle ou vérité) est écartée et
comptée.
"""))
    cells.append(code(r"""
ok_cols = [f"L2_{label}_ok" for label in labels]
truth = carte[carte.L2_status == "ok"].copy()
truth[ok_cols] = truth[ok_cols].fillna(False).astype(bool)
truth = truth[truth.id != "best_ref_1cond"].reset_index(drop=True)
if QUICK_D:
    truth = truth.iloc[:12]
inc_truth = carte[carte.id == "best_ref_1cond"].iloc[0]
V0_true = inc_truth[[f"L2_{label}_V" for label in labels]].to_numpy(float)
assert np.all(np.isfinite(V0_true))

store_path = WORK_D / "results" / "d2_model_states.pkl"
store = pickle.loads(store_path.read_bytes()) if store_path.exists() else {}
todo = [i for i in truth.id if i not in store]
print(f"{len(truth)} truth-map sections with level 2 ok (incumbent apart); {len(store)} read back, "
      f"{len(todo)} to solve on the model")
for start in range(0, len(todo), 16):                # saved after every batch (a stop of the machine)
    ids = todo[start:start + 16]
    sections = truth.set_index("id").loc[ids, ZC].to_numpy(float)
    store.update(zip(ids, model_states(sections)))
    store_path.write_bytes(pickle.dumps(store))
    print(f"  {min(start + 16, len(todo))}/{len(todo)} solved", flush=True)

Z2 = truth[ZC].to_numpy(float)
M2 = [store[i] for i in truth.id]
Vm = np.array([m["speed"] for m in M2])
Am = np.array([m["attitude"] for m in M2])
Dm = np.array([m["gradient"] for m in M2])
okm = np.array([m["success"] for m in M2])
Vt = truth[[f"L2_{label}_V" for label in labels]].to_numpy(float)
okt = truth[ok_cols].to_numpy(bool)
dist2 = distance_d(Z2)
print("dof of the model's states:", pd.Series([d for m in M2 for d in m["dof"]]).value_counts(dropna=False).to_dict())


def analyse(cs):
    # gains over the incumbent on the conditions cs: induced model (own attitudes) and COSA's first-order formula
    cs = list(cs)
    w = w9[cs]
    sel = okm[:, cs].all(axis=1) & okt[:, cs].all(axis=1) & np.isfinite(Dm[:, cs]).all(axis=(1, 2))
    mu = (Vm[sel][:, cs] - inc["speed"][cs]) @ w / w.sum()
    true = (Vt[sel][:, cs] - V0_true[cs]) @ w / w.sum()
    error_j = (Vm[sel][:, cs] - Vt[sel][:, cs]) @ w / w.sum()               # the speed itself, model - truth
    sigma = gain_covariance(models_d, Z2[sel], Am[sel][:, cs], Dm[sel][:, cs], w, z0, inc["attitude"][cs],
                            inc["gradient"][cs])
    fake = SimpleNamespace(
        surrogate=run_d.surrogate, condition_weights=w, derivatives=inc["gradient"][cs],
        incumbent_states=[{"success": True, "Cant_Eff": a[0], "Rake_Eff": a[1], "Yaw_Eff": a[2], "speed": v}
                          for a, v in zip(inc["attitude"][cs], inc["speed"][cs])],
        vpp=SimpleNamespace(fsi=None), problem=SimpleNamespace(stiffness_ratios=lambda z: np.ones(len(z))))
    mu1, sigma1 = VPPSectionOptimizer.first_order_scores(fake, np.vstack([z0, Z2[sel]]))
    return pd.DataFrame({"id": truth.id[sel].to_numpy(), "distance": dist2[sel], "near": dist2[sel] <= 1.0,
                         "mu": mu, "sigma": sigma, "true": true, "mu1": mu1[1:], "sigma1": sigma1[1:],
                         "z": (true - mu) / sigma, "z1": (true - mu1[1:]) / sigma1[1:],
                         "error_J": error_j}), int((~sel).sum())


R1, out1 = analyse([ONE])
R9, out9 = analyse(range(len(conds)))
print(f"left out (no equilibrium somewhere): 1 condition {out1}, 9 conditions {out9}")


def coverage(frame, zc, mc, sc):
    z = frame[zc].to_numpy()
    return pd.Series({"n": len(frame), "|z|<=1 [%]": 100 * np.mean(np.abs(z) <= 1),
                      "|z|<=2 [%]": 100 * np.mean(np.abs(z) <= 2), "|z|<=3 [%]": 100 * np.mean(np.abs(z) <= 3),
                      "rms z": np.sqrt(np.mean(z ** 2)) if len(z) else np.nan,
                      # the speed itself: the first-order formula has none of its own
                      "rms error of J [mkt]": 1e3 * np.sqrt(np.mean(frame.error_J ** 2)) if mc == "mu" else np.nan,
                      "rms error of mu [mkt]": 1e3 * np.sqrt(np.mean((frame.true - frame[mc]) ** 2)),
                      "median sigma [mkt]": 1e3 * np.median(frame[sc])})


rows = {}
for set_name, frame in (("1 condition", R1), ("9 conditions", R9)):
    for group, part in (("near", frame[frame.near]), ("far", frame[~frame.near]), ("all", frame)):
        rows[(set_name, group, "induced (own equilibria)")] = coverage(part, "z", "mu", "sigma")
        rows[(set_name, group, "COSA first order")] = coverage(part, "z1", "mu1", "sigma1")
COV = pd.DataFrame(rows).T
print("Gaussian reference: 68.3 / 95.4 / 99.7 %")
COV.round(2)
"""))
    cells.append(code(r"""
# the same by distance terciles (9 conditions), a graded view of "far"
R9["tercile"] = pd.qcut(R9.distance, 3, labels=["near third", "middle third", "far third"])
display(pd.DataFrame({name: pd.concat([coverage(f, "z", "mu", "sigma").add_prefix("induced: "),
                                        coverage(f, "z1", "mu1", "sigma1").add_prefix("first order: ")])
                      for name, f in R9.groupby("tercile", observed=True)}).round(2))

fig = make_subplots(rows=1, cols=2, subplot_titles=["9 conditions : gain prédit (±2σ) et gain vrai [nd]",
                                                    "z selon la distance aux données"])
for near, color in ((True, "#1f77b4"), (False, "#d62728")):
    part = R9[R9.near == near]
    name = "proche" if near else "loin"
    fig.add_trace(go.Scatter(x=part.true, y=part.mu, error_y=dict(array=2 * part.sigma, thickness=1), mode="markers",
                             marker=dict(color=color, size=6), name=f"induit, {name}", text=part.id), row=1, col=1)
    fig.add_trace(go.Scatter(x=part.distance, y=part.z, mode="markers", marker=dict(color=color, size=6),
                             name=f"z induit, {name}", text=part.id), row=1, col=2)
fig.add_trace(go.Scatter(x=R9.distance, y=R9.z1, mode="markers", marker=dict(color="gray", symbol="x", size=6),
                         name="z formule actuelle", text=R9.id), row=1, col=2)
lim = [min(R9.true.min(), R9.mu.min()), max(R9.true.max(), R9.mu.max())]
fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="black", dash="dot"), showlegend=False), 1, 1)
for level in (-2, 2):
    fig.add_hline(y=level, line=dict(color="gray", dash="dot"), row=1, col=2)
fig.update_xaxes(title="gain vrai [nd]", row=1, col=1)
fig.update_yaxes(title="gain prédit [nd]", row=1, col=1)
fig.update_xaxes(title="distance de corrélation à la donnée la plus proche", row=1, col=2)
fig.update_layout(height=450, width=1100)
fig.show()
"""))
    cells.append(code(r"""
def calibrated(row):
    return row["|z|<=2 [%]"] >= 90.0 and 50.0 <= row["|z|<=1 [%]"] <= 85.0


cells_d2 = {(s, g): COV.loc[(s, g, "induced (own equilibria)")] for s in ("1 condition", "9 conditions")
            for g in ("near", "far")}
measurable = {key: row for key, row in cells_d2.items() if row["n"] >= 10}
n_ok = sum(calibrated(row) for row in measurable.values())
verdict_d2 = ("tenue" if measurable and n_ok == len(measurable) else "partielle" if n_ok else "non tenue")
first = {key: COV.loc[(key[0], key[1], "COSA first order")] for key in cells_d2}
numbers_d2 = "; ".join(
    f"{s}, {g} (n = {int(row['n'])}) : |z|≤1 {row['|z|<=1 [%]']:.0f} %, |z|≤2 {row['|z|<=2 [%]']:.0f} %, "
    f"σ médian {row['median sigma [mkt]']:.2f} mnd, erreur rms de μ {row['rms error of mu [mkt]']:.2f} mnd "
    f"[formule actuelle : |z|≤2 {first[(s, g)]['|z|<=2 [%]']:.0f} %, erreur rms de μ "
    f"{first[(s, g)]['rms error of mu [mkt]']:.2f} mnd]" for (s, g), row in cells_d2.items())
numbers_d2 += f" ; cases mesurables (≥ 10 sections) : {len(measurable)}, calibrées : {n_ok}"
ratio = {key: row["rms error of mu [mkt]"] / row["median sigma [mkt]"] for key, row in cells_d2.items()}
print("rms error of mu / median sigma (1 = sigma of the right size, < 1 = sigma too large):",
      {f"{s}, {g}": round(r, 2) for (s, g), r in ratio.items()})
set_verdict("D2", verdict_d2, numbers_d2)
print("D2 ->", verdict_d2, "|", numbers_d2)
"""))
    cells.append(md(r"""
**L'amélioration espérée (D2b).** On classe les sections par l'EI calculée sur le modèle induit ($\mu$, $\sigma$
généralisé), et on regarde leur gain vrai. À titre de comparaison : le classement par $\mu$ seul, et le score du
criblage actuel de COSA, $\mu_1 + \sigma_1$ ($\kappa = 1$).
"""))
    cells.append(code(r"""
def ranking(frame):
    n_top = max(1, math.ceil(0.1 * len(frame)))
    se = frame.true.std(ddof=1) / math.sqrt(n_top)
    best = frame.true.idxmax()
    out = {}
    for name, score in (("EI induced", expected_improvement(frame.mu, frame.sigma)), ("mu induced", frame.mu),
                        ("COSA screening mu1 + sigma1", frame.mu1 + frame.sigma1)):
        top = frame.index[np.argsort(-np.asarray(score))[:n_top]]
        out[name] = {"top decile size": n_top, "mean true gain top [mkt]": 1e3 * frame.true[top].mean(),
                     "mean true gain all [mkt]": 1e3 * frame.true.mean(), "2 SE [mkt]": 2e3 * se,
                     "(1) above": frame.true[top].mean() > frame.true.mean() + 2 * se,
                     "(2) true best in top": best in top, "best true gain [mkt]": 1e3 * frame.true.max(),
                     "Spearman with true gain": spearmanr(score, frame.true)[0]}
    return pd.DataFrame(out).T


RK = {"1 condition": ranking(R1), "9 conditions": ranking(R9)}
display(pd.concat(RK))
grade = {s: int(bool(r.loc["EI induced", "(1) above"])) + int(bool(r.loc["EI induced", "(1) above"])
                                                              and bool(r.loc["EI induced", "(2) true best in top"]))
         for s, r in RK.items()}
verdict_d2b = ("tenue" if all(g == 2 for g in grade.values()) else
               "non tenue" if all(g == 0 for g in grade.values()) else "partielle")
numbers_d2b = "; ".join(
    f"{s} : premier décile EI ({int(r.loc['EI induced', 'top decile size'])} sections) gain vrai moyen "
    f"{r.loc['EI induced', 'mean true gain top [mkt]']:.1f} mnd contre {r.loc['EI induced', 'mean true gain all [mkt]']:.1f}"
    f" (2 ET {r.loc['EI induced', '2 SE [mkt]']:.1f}), meilleure vraie dans le décile : "
    f"{'oui' if r.loc['EI induced', '(2) true best in top'] else 'non'}, Spearman "
    f"{r.loc['EI induced', 'Spearman with true gain']:.2f} (criblage actuel : "
    f"{r.loc['COSA screening mu1 + sigma1', 'Spearman with true gain']:.2f})" for s, r in RK.items())
set_verdict("D2b", verdict_d2b, numbers_d2b)
print("D2b ->", verdict_d2b, "|", numbers_d2b)
"""))
    cells.append(md(r"""
**Lecture** (exécution du 18/12 au soir, 66 sections de la carte ; à une ré-exécution, les tableaux font foi).
- **La formule actuelle de COSA se trompe lourdement loin de la titulaire** : erreur rms de son gain prédit $\mu_1$
  de 113 à 144 mnd, contre 14 à 28 mnd pour le modèle induit (VPP résolu sur le modèle). Son $\sigma_1$ est du même
  ordre que $\sigma$ : ses $z$ sont donc très grands ($|z| \le 2$ pour 8 à 50 % des sections seulement). Ce n'est pas
  le modèle des efforts qui est faux, c'est le développement autour des attitudes de la titulaire.
- **Le $\sigma$ généralisé n'est jamais trop petit** ($|z| \le 2$ pour 100 % des sections, partout), **mais il est
  trop grand** : près des données, environ deux fois (erreur rms / $\sigma$ médian = 0,50 à 0,57 ; $|z| \le 1$ pour 96
  à 98 %) ; loin, moins (rapport 0,69 à 0,75 ; $|z| \le 1$ pour 86 %, juste au-dessus de la borne de 85 % du critère ;
  avec les 50 premières sections c'était 80 % : le verdict est au bord du critère). Il croît avec la distance moins
  vite que l'erreur réelle (par tiers de distance, 9 conditions : $\sigma$ médian 23 → 27 mnd, erreur rms 12, 11 puis
  21 mnd). Pour l'EGO du lot suivant : un $\sigma$ prudent ne bloque pas l'exploration, mais un $\sigma$ trop grand
  près des données y dépense plus de calculs que nécessaire.
- **1 condition contre 9** : sur la seule condition du run, $\sigma$ et l'erreur sont plus grands que sur la moyenne
  des 9 (près des données : $\sigma$ 35 contre 24 mnd, erreur 18 contre 14 mnd) : les erreurs des 9 conditions ne sont
  pas parfaitement corrélées et la moyenne en efface une partie. La justesse condition par condition n'est pas mesurée
  ici.
- **D2b** : l'EI classe les sections avec une corrélation de rang de 0,82 (1 condition) et 0,88 (9 conditions) avec
  le gain vrai, contre 0,997 pour $\mu$ seul : elle sacrifie une partie du classement à l'exploration, comme voulu.
  Aucune section de la carte ne bat la titulaire (meilleur gain vrai : −107 et −34 mnd) : le test porte sur le
  classement relatif, pas sur la découverte d'une amélioration.
"""))
    cells.append(md(r"""
**Limites de D2 et D2b.**
- **Vérité approchée** : la surface des codes de la carte est de degré 4 ; son erreur d'interpolation (≈ 0,5 mnd sur
  la vitesse pondérée, jusqu'à 3 mnd par condition) entre dans « gain vrai − $\mu$ » sans être dans $\sigma$. Le
  tableau donne $\sigma$ médian pour juger de son poids, surtout sur une seule condition.
- **Bruit des codes** : $\sigma$ est l'écart-type de la fonction latente (sans le bruit appris du modèle) ; la vérité
  contient le bruit des codes, lissé par l'ajustement de degré 4.
- **Premier ordre** : $\sigma$ suppose l'erreur du modèle petite devant ce qui déplace l'équilibre ; le biais du
  second ordre (l'équilibre bouge quand le modèle change) n'est pas dans $\sigma$.
- **Échantillon** : les sections disponibles de la carte au moment de l'exécution (nombre affiché), une seule
  titulaire, un seul modèle (celui d'un run sur une condition), hyperparamètres du modèle fixés.
- **Proche / loin** dépend de la distance choisie (choix ouvert) ; la vue par tiers de distance ne dépend que de
  l'ordre des distances.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### D3. La définition de « loin », avec la division par deux, couvre-t-elle le domaine ?

**Protocole** (aucun calcul de code : seulement des distances).
- **Candidates** : les 2048 premières sections admissibles de la suite de Sobol de la carte (brouillée, graine 0, sur
  la boîte des scores ; `section_speed.sobol_sections`). On vérifie que les sections Sobol de la carte en sont bien
  les premières (même suite, mêmes indices).
- **Témoin** : 1024 sections admissibles d'une autre suite (graine 1), jamais candidates : on y mesure le **plus grand
  trou**, la plus grande distance d'une section témoin à la donnée la plus proche.
- **Départ** : les sections du run qui ont des données de niveau haut. On ajoute à chaque pas la première candidate
  lointaine dans l'ordre de la suite (ordre indépendant de l'EI) ; quand il n'y a plus de lointaine à l'échelle $r$,
  les candidates sont couvertes à $r$ et l'échelle passe à $r/2$ (`far_sections`).
"""))
    cells.append(code(r"""
N_CAND, N_TEST = (256, 128) if QUICK_D else (2048, 1024)
cand, cand_index, _ = cached_d(f"d3_candidates_{N_CAND}", lambda: sobol_sections(
    run_d.admissible, run_d.family.lower, run_d.family.upper, N_CAND, seed=0))
test, _, _ = cached_d(f"d3_test_{N_TEST}", lambda: sobol_sections(
    run_d.admissible, run_d.family.lower, run_d.family.upper, N_TEST, seed=1))
in_range = sobol_map[sobol_map.sobol_index <= cand_index[-1]]
position = {int(i): j for j, i in enumerate(cand_index)}
assert all(int(i) in position for i in in_range.sobol_index)
assert np.allclose(cand[[position[int(i)] for i in in_range.sobol_index]], in_range[ZC].to_numpy(float), atol=1e-12)
assert list(in_range.sobol_index) == list(cand_index[:len(in_range)])          # the map's are the first ones
print(f"the {len(in_range)} Sobol sections of the map are the first {len(in_range)} candidates (same indices, "
      f"same scores); candidates up to index {cand_index[-1]} of the sequence")

scale_d = (HI[:K] - LO[:K]) * L_D
start_c, start_t, start_map = distance_d(cand), distance_d(test), distance_d(sobol_map[ZC].to_numpy(float))
# the smallest hole these candidates can leave on the held-out set (every candidate and the run's data as data)
floor_hole = float(np.minimum(start_t, nearest_data_distance(test, cand, L_D, LO[:K], HI[:K])).max())
print(f"smallest held-out hole reachable with these {len(cand)} candidates: {floor_hole:.3f}")
display(pd.DataFrame({f"far at r = 1/{int(1 / r)} [%]" if r < 1 else "far at r = 1 [%]":
                      {"truth-map Sobol sections": 100 * np.mean(start_map > r),
                       "candidates": 100 * np.mean(start_c > r), "held-out": 100 * np.mean(start_t > r)}
                      for r in (1.0, 0.5, 0.25, 0.125)}).round(1))


def simulate():
    dc, dt = start_c.copy(), start_t.copy()
    sc, st = cand / scale_d, test / scale_d
    is_data = np.zeros(len(cand), dtype=bool)
    scale, history, events = 1.0, [(0, 1.0, dt.max())], []
    while True:
        far, used = far_sections(np.where(is_data, 0.0, dc), scale)
        if used < scale or not far.any():            # the candidates are covered at `scale`
            events.append({"scale covered": scale, "added so far": int(is_data.sum()), "held-out hole": dt.max(),
                           "exhausted": bool(is_data.all())})
        if not far.any():
            break
        scale = used
        i = int(np.flatnonzero(far)[0])               # first far candidate in the order of the sequence
        is_data[i] = True
        dc = np.minimum(dc, np.linalg.norm(sc - sc[i], axis=1))
        dt = np.minimum(dt, np.linalg.norm(st - sc[i], axis=1))
        history.append((int(is_data.sum()), scale, dt.max()))
    return pd.DataFrame(history, columns=["added", "scale", "held-out hole"]), pd.DataFrame(events)


H3, E3 = simulate()
E3["added for this scale"] = E3["added so far"].diff().fillna(E3["added so far"]).astype(int)
E3["hole <= 2 r"] = E3["held-out hole"] <= 2 * E3["scale covered"]
display(E3)
fig = go.Figure(go.Scatter(x=H3.added, y=H3["held-out hole"], mode="lines", name="plus grand trou (témoin)"))
fig.add_trace(go.Scatter(x=H3.added, y=H3.scale, mode="lines", line=dict(dash="dot"), name="échelle r"))
fig.update_layout(xaxis_title="sections ajoutées (ordre de la suite de Sobol)", yaxis_title="distance de corrélation",
                  height=400, width=800)
fig.show()
"""))
    cells.append(code(r"""
real = E3[~E3.exhausted]
holds = bool(E3["hole <= 2 r"].all())
verdict_d3 = ("tenue" if holds and len(real) >= 2 else "partielle" if holds and len(real) == 1 else "non tenue")
numbers_d3 = (f"au départ, lointaines à r = 1 : {100 * np.mean(start_map > 1):.0f} % des sections Sobol de la carte, "
              f"{100 * np.mean(start_c > 1):.0f} % des {len(cand)} candidates ; "
              + "; ".join(f"couvert à r = {e['scale covered']:.4g} après {e['added so far']} ajouts "
                          f"(+{e['added for this scale']}), trou témoin {e['held-out hole']:.3f}"
                          f"{' (candidates épuisées)' if e['exhausted'] else ''}" for _, e in E3.iterrows())
              + f" ; trou témoin au départ {H3['held-out hole'].iloc[0]:.3f}, plus petit trou atteignable avec ces "
              f"candidates {floor_hole:.3f}")
set_verdict("D3", verdict_d3, numbers_d3)
print("D3 ->", verdict_d3, "|", numbers_d3)
vpp_d.close()
"""))
    cells.append(md(r"""
**Lecture** (exécution du 18/12 au soir). Au départ, 16 % des candidates sont lointaines à $r = 1$. Il faut en ajouter 92 pour
couvrir les candidates à $r = 1$ (trou témoin 1,23 → 1,13, au plus $2r$), puis 1 755 de plus pour $r = 1/2$ (trou
0,82, au plus $2r$) : **diviser l'échelle par 2 a coûté environ 19 fois plus de sections** (soit $2^d$ avec une
dimension effective $d \approx 4{,}2$). À $r = 1/4$, les 2048 candidates sont épuisées et le trou témoin reste à
0,815, le plus petit possible avec elles : **le critère écrit échoue à cette échelle**, faute de candidates, alors
qu'il tient aux deux échelles précédentes. Au rythme de 3 lointaines par itération, couvrir à $r = 1$ demanderait
environ 31 itérations, à $r = 1/2$ environ 600.
"""))
    cells.append(md(r"""
**Limites de D3.**
- **Ensemble fini** : on ne peut pas descendre sous l'échelle à laquelle les 2048 candidates elles-mêmes couvrent le
  domaine ; dans la boucle, la liste se prolonge (la suite de Sobol reprend où elle s'était arrêtée), ce qui n'est pas
  simulé ici.
- **Dimension** : en dimension effective $d$, diviser l'échelle par 2 multiplie le nombre de sections nécessaires par
  jusqu'à $2^d$ ; les nombres d'ajouts par échelle ci-dessus le mesurent sur ce domaine.
- **Ordre d'ajout** : ordre de la suite, pas l'EI ; la boucle choisira par l'EI parmi les lointaines, ce qui change
  l'ordre mais pas la règle de couverture (une échelle n'est divisée que quand plus aucune lointaine ne reste).
- **Distance figée** : les longueurs de corrélation sont celles du modèle final ; dans la boucle elles changent à
  chaque réajustement des hyperparamètres.
"""))
    return cells


# -------------------------------------------------------------------------------------------------------------------
def part_loop_v2():
    cells = []
    cells.append(md(r"""
## Partie E — La nouvelle boucle : un EGO sur les sections

**L'idée.** La boucle v2 (`cosa/src/loop_v2.py`, option `run_real_vpp.py --loop v2`, l'ancienne boucle reste le
défaut) est un EGO sur les **sections**. Le modèle des efforts reste l'objet central ; le VPP en déduit un modèle de la
vitesse par section (valeur : le VPP résolu sur le modèle ; incertitude : `gain_covariance`, partie D) ;
l'**amélioration espérée** (EI) désigne les sections à évaluer, prometteuses **ou** incertaines ; une section désignée
est **obligatoirement** calculée par les codes, au point fixe VPP ↔ codes (partie A), et ses calculs entrent dans le
modèle. Une itération :

1. la titulaire $z_0$ résolue par le VPP sur le modèle (états, sensibilités exactes) ;
2. **proches** : 128 points d'une suite de Sobol dans la boule de confiance autour de $z_0$ (rayon réglé par la règle
   de l'ancienne boucle : ×1,5 quand la titulaire change d'au moins 0,002 nd, ×0,7 sinon, entre 0,1 et 3), gain par
   la formule à l'attitude de la titulaire, puis EI ;
3. **lointaines** : les 64 points suivants d'**une** suite de Sobol reprise d'une itération à l'autre, admissibles et
   à plus d'une distance de corrélation des données de niveau haut (échelle divisée par 2 quand il n'en reste plus
   dans la fenêtre parcourue) ; gain par le VPP sur le modèle, $\sigma$ à leur propre équilibre ; EI ;
4. **archive** : tous les 5 pas, les 3 meilleures sections déjà évaluées sont re-résolues ;
5. **sélection** : les 6 proches et les 3 lointaines de plus grande EI (une famille trop courte donne ce qu'elle a) ;
6. **évaluation** : pour chaque section, le **niveau** qui maximise (réduction de la variance de son gain par des
   calculs à ses attitudes d'équilibre, aux niveaux 1 à $l$) / (leur coût) ; puis les points fixes ; échecs du niveau
   haut par section (partie C) ;
7. **comparaison** sur le modèle mis à jour ; la meilleure devient titulaire ; **équité** : si la gagnante et la
   titulaire n'ont pas toutes deux (ou toutes deux pas) un calcul de niveau haut réussi, celle qui en manque est
   évaluée au niveau haut, puis on compare de nouveau ;
8. enregistrements. Aucun nuage tiré au hasard, aucun redémarrage, aucun test de convergence : seul le budget arrête
   la boucle.

**Les quatre promesses, et leurs critères (écrits avant les mesures).**

- **E1** : la nouvelle boucle trouve l'optimum global du problème à deux bassins là où l'ancienne reste dans le bassin
  local. *Critère* : perte de la v2 ≤ 0,001 nd (la tolérance de `test_two_basins.py`) dans les 6 cas (décalage 0,5 et
  1, graines 0, 1, 2) → *tenue* ; dans au moins un des 3 cas de décalage 1 (où l'ancienne échoue) mais pas les 6 →
  *partielle* ; dans aucun des cas de décalage 1 → *non tenue*.
- **E2** : si on la laissait tourner indéfiniment, elle explorerait tout le domaine. *Critère* (observé sur un budget
  long, décalage 1, graines 0 et 1) : le plus grand trou de la v2 décroît encore dans la seconde moitié de ses calculs
  (pas de plateau), et celui de l'ancienne boucle ne décroît plus dans sa seconde moitié (plateau) ou elle s'arrête
  d'elle-même → *tenue (observée)* ; seule la première condition → *partielle* ; sinon *non tenue*.
- **E3** : elle le fait à un coût borné. *Critère* : le nombre de calculs par itération reste sous la borne
  structurelle (sections évaluées × tours maximum × conditions × niveaux) **et** le temps de calcul par itération
  hors codes ne croît pas (médiane du dernier quart des itérations ≤ celle du premier quart) → *tenue* ; seule la
  première condition → *partielle* ; sinon *non tenue*.
- **E4** : la chaîne fonctionne de bout en bout sur les vrais codes (contrôle, pas un résultat). *Critère* : une ou
  deux itérations depuis l'état final du run `2026-12-18_1313_ref_1cond_free_nf100` (sélection, points fixes,
  injection, comparaison, enregistrements) sans erreur → *tenue* ; avec une étape manquante → *partielle*.

*À dire avant les chiffres* : un essai de mise au point (décalage 1, graine 0, 20 itérations) a été lancé avant
l'écriture de ces critères ; aucun réglage n'en a été tiré, et il fait partie des cas mesurés ci-dessous.
"""))
    cells.append(md(r"""
### Vocabulaire, une notion à la fois

- **EI (amélioration espérée)** d'une section : la moyenne de la partie positive de son gain sur la titulaire,
  $\mu\,\Phi(\mu/\sigma) + \sigma\,\varphi(\mu/\sigma)$ ; grande si $\mu$ est grand (prometteuse) ou si $\sigma$ est
  grand (incertaine).
- **Plus grande EI restante** (par famille) : la plus grande EI des candidates non retenues d'une itération ;
  l'indicateur d'optimalité d'un EGO (petite : « d'après le modèle, plus rien à gagner ») ; ce n'est pas une preuve.
- **Échelle lointaine** $r$ : une section est lointaine si aucune section calculée au niveau haut n'est à moins de $r$
  distances de corrélation (longueurs de la correction du niveau haut, la plus courte des 6 efforts, partie D).
- **Plus grand trou** : sur un ensemble fixe de 1024 sections (suite de Sobol), la plus grande distance à la section
  calculée la plus proche, dans le cube unité de la boîte des scores ; il ne peut que décroître quand on calcule.
- **Budget de temps de codes** : sur le banc, chaque calcul coûte le temps moyen mesuré des vrais codes (niveau 1 :
  0,4 s ; niveau 2 : 8 s par attitude, plus la polaire XFOIL de 220 s au premier calcul d'une section), plan du 18/12.
  Le budget est la somme de ces temps sur les calculs de la boucle (plan de départ exclu, le même pour les deux).
"""))
    cells.append(code(r"""
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine: 2 BLAS threads, also in the worker processes
HERE_E = Path(r"__HERE__")
COSA = HERE_E.parents[1] / "cosa"
for path in (COSA.parent / "mfego", COSA, COSA / "tests", COSA / "validation_experiments", HERE_E):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
from IPython.display import display                  # noqa: E402
import two_basins as tb                              # noqa: E402
from src.section_speed import nearest_data_distance, sobol_sections   # noqa: E402

WORK_E = Path(r"__WORK__") / "work_lot_E"
(WORK_E / "results").mkdir(parents=True, exist_ok=True)
QUICK_E = __QUICK__
N_PROC = 3                                           # + this kernel = 4 processes of this notebook at most


def cached_e(name, compute):
    # a long result written by THIS notebook is read back, not recomputed (delete work_lot_E/results to recompute)
    path = WORK_E / "results" / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


def run_cases(prefix, function, cases):
    # cases {name: kwargs}: the missing ones in N_PROC processes, each cached as soon as it is done
    paths = {name: WORK_E / "results" / f"{prefix}_{name}.pkl" for name in cases}
    todo = [name for name in cases if not paths[name].exists()]
    if todo:
        with ProcessPoolExecutor(N_PROC) as pool:
            futures = {name: pool.submit(function, **cases[name]) for name in todo}
            for name, future in futures.items():
                paths[name].write_bytes(pickle.dumps(future.result()))
                print(f"{prefix}_{name}: done", flush=True)
    return {name: pickle.loads(paths[name].read_bytes()) for name in cases}


SHIFTS, SEEDS = ([1.0], [0]) if QUICK_E else ([0.5, 1.0], [0, 1, 2])
CAP = 3 if QUICK_E else 40                           # iterations at most of the v2 in E1 (computing time of the bench)
print("cases:", [(c, s) for c in SHIFTS for s in SEEDS], "| v2 cap", CAP, "iterations")
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### E1. L'optimum global du problème à deux bassins

**Protocole.** Le banc analytique `cosa/tests/two_basins.py` (vraies classes de COSA, codes et VPP remplacés par une
vérité connue : deux bassins, le global en $z = (2, 1)$, 0,3 nd ; le local en $(-1, 0)$, 0,2 nd ; l'attitude
d'équilibre se décale de « décalage » degrés par unité de score). Pour chaque cas :

1. **ancienne boucle** : le run standard du banc (40 lots de 16, réglages des vrais runs, convergence et redémarrages
   compris : celui que `test_two_basins.py` fige) ; son **temps de codes** $B$ est la somme des temps des calculs de
   sa boucle ;
2. **boucle v2** : même plan de départ, **même budget $B$** de temps de codes, au plus 40 itérations (plafond de temps
   de calcul du banc, fixé avant les mesures ; s'il arrête la v2 avant $B$, elle a dépensé moins que l'ancienne, ce
   qui est dit).

La v2 a besoin d'un VPP exact avec sensibilités et de temps de calcul mesurés : le banc lui fournit `tb.ExactVpp`
(même équilibre en yaw que `tb.Vpp`, sensibilités par le théorème des fonctions implicites) et des temps par calcul
(`tb.CODE_TIMES`) ; ses réglages par défaut et les chiffres de l'audit sont inchangés (tests `test_two_basins.py`).
"""))
    cells.append(code(r"""
def first_found(result, c_shift):
    # first iteration whose incumbent is within 0.001 kt of the true optimum (None: never)
    for u in result["updates"]:
        if "final" not in u and tb.true_speed(np.array(u["incumbent"]), c_shift)[0] >= result["v_best"] - 1e-3:
            return u["iteration"]
    return None


cases = {f"c{c}_s{s}": dict(c_shift=c, seed=s) for c in SHIFTS for s in SEEDS}
OLD = run_cases("e1_old", tb.run, cases)
BUDGET = {name: float(np.nansum(r["seconds"])) for name, r in OLD.items()}
V2 = run_cases("e1_v2", tb.run_v2, {name: dict(**kw, budget_s=BUDGET[name], max_iterations=CAP)
                                     for name, kw in cases.items()})
rows = []
for name in cases:
    o, v = OLD[name], V2[name]
    rows.append({"cas": name, "ancienne : perte [nd]": o["loss"], "ancienne : calculs bassin global / local":
                 f"{o['runs_in_global_basin']} / {o['runs_in_local_basin']}", "ancienne : lots": o["n_batches"],
                 "budget B [s]": BUDGET[name], "v2 : perte [nd]": v["loss"],
                 "v2 : calculs bassin global / local": f"{v['runs_in_global_basin']} / {v['runs_in_local_basin']}",
                 "v2 : itérations": v["n_iterations"], "v2 : temps de codes [s]": v["code_s"],
                 "v2 arrêtée par": "budget" if v["code_s"] >= BUDGET[name] else "plafond d'itérations",
                 "v2 : 1re itération à perte ≤ 0,001": first_found(v, cases[name]["c_shift"])})
E1 = pd.DataFrame(rows).set_index("cas")
E1.round(4)
"""))
    cells.append(code(r"""
found = {name: V2[name]["loss"] <= 1e-3 for name in cases}
large = [name for name in cases if cases[name]["c_shift"] == 1.0]
old_local = [name for name in large if OLD[name]["loss"] > 1e-3]
verdict_e1 = "tenue" if all(found.values()) else "partielle" if any(found[n] for n in large) else "non tenue"
numbers_e1 = ("v2 : " + ", ".join(f"{n} perte {V2[n]['loss']:.4f} nd ({V2[n]['runs_in_global_basin']} calculs dans le "
                                  f"bassin global, {V2[n]['n_iterations']} itérations, {V2[n]['code_s']:.0f} s de "
                                  f"codes pour B = {BUDGET[n]:.0f} s)" for n in cases)
              + f" ; ancienne boucle dans le bassin local pour {len(old_local)} des {len(large)} cas de décalage 1 "
              + "(" + ", ".join(f"{n} perte {OLD[n]['loss']:.4f}" for n in large) + ")")
set_verdict("E1", verdict_e1, numbers_e1)
print("E1 ->", verdict_e1, "|", numbers_e1)
"""))
    cells.append(md(r"""
**Lecture** (exécution du 18/12 au soir). L'ancienne boucle s'arrête d'elle-même (convergence et 3 redémarrages) après
16 à 26 lots ; son temps de codes $B$ va de 2 152 à 3 121 s. Décalage 0,5 : les deux boucles trouvent l'optimum global.
Décalage 1 : l'ancienne reste dans le bassin local dans les 3 cas (perte 0,1000 nd ; 3, 3 et 4 calculs dans le bassin
global) ; la v2 finit à 0,0000 à 0,0001 nd de l'optimum, au même budget (elle est arrêtée par le budget après 11 à 13
itérations, qu'elle dépasse d'au plus une itération : 0,1 à 13 %). Dans les 3 cas de décalage 1, c'est une section
**lointaine** qui fait passer la titulaire dans le bassin global (itération 1 ou 2) ; les proches affinent ensuite
(perte ≤ 0,001 nd aux itérations 5 à 7). Le banc teste le mécanisme sur 2 scores et 2 conditions ; il ne dit rien de
la difficulté du vrai problème. Le cas décalage 1, graine 0 est figé dans la suite de tests (test lent
`test_v2_finds_the_global_optimum_where_the_old_loop_does_not`).
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### E2. Exploration de tout le domaine à la limite (budget long)

**Protocole.** Décalage 1, graines 0 et 1. Ancienne boucle : le banc avec 120 lots au plus (elle peut s'arrêter
d'elle-même : convergence et 3 redémarrages, ses réglages). Boucle v2 : 60 itérations (budget de codes non limitant).
Le **plus grand trou** est mesuré après chaque calcul, de la même façon pour les deux boucles, sur un ensemble fixe de
1024 sections (Sobol, graine 2026), données du plan de départ comprises, tous niveaux confondus (« une section a été
calculée ») ; l'échelle lointaine de la v2 est lue dans ses enregistrements.

**Ce qui peut être prouvé ici, et ce qui ne l'est pas.** Une exécution finie ne prouve aucune propriété « à la
limite » : on observe seulement si le trou continue de décroître (pas de plateau) tant que la boucle tourne. Les
preuves publiées (Vazquez et Bect 2010) supposent des hyperparamètres fixes ; ils sont réestimés ici.
"""))
    cells.append(code(r"""
LONG_SEEDS = [0] if QUICK_E else [0, 1]
LONG_OLD = run_cases("e2_old", tb.run, {f"s{s}": dict(c_shift=1.0, seed=s, n_batches=6 if QUICK_E else 120)
                                        for s in LONG_SEEDS})
LONG_V2 = run_cases("e2_v2", tb.run_v2, {f"s{s}": dict(c_shift=1.0, seed=s, budget_s=1e12,
                                                       max_iterations=4 if QUICK_E else 60) for s in LONG_SEEDS})
LOWER, UPPER = np.full(tb.K, -tb.BOX), np.full(tb.K, tb.BOX)
H_SET = sobol_sections(lambda z: np.ones(len(z), dtype=bool), LOWER, UPPER, 1024, seed=2026)[0]


def hole_curve(result):
    # largest hole after each code run of the loop (start design data included), any level
    d = nearest_data_distance(H_SET, np.vstack([x[:, :tb.K] for x in result["start_x"]]), np.ones(tb.K), LOWER, UPPER)
    out = [d.max()]
    for p, _ in result["points"]:
        d = np.minimum(d, np.linalg.norm((H_SET - p[:tb.K]) / (UPPER - LOWER), axis=1))
        out.append(d.max())
    return np.array(out)


fig = go.Figure()
rows = []
for s in LONG_SEEDS:
    for label, result in (("ancienne", LONG_OLD[f"s{s}"]), ("v2", LONG_V2[f"s{s}"])):
        curve = hole_curve(result)
        mid = len(curve) // 2
        stopped = any("no restart left" in line for line in result["log"])
        rows.append({"boucle": label, "graine": s, "calculs": len(curve) - 1, "trou au départ": curve[0],
                     "trou à mi-parcours": curve[mid], "trou à la fin": curve[-1],
                     "décroît dans la 2e moitié": bool(curve[-1] < curve[mid]), "arrêtée seule": stopped,
                     "perte [nd]": result["loss"]})
        fig.add_trace(go.Scatter(x=np.arange(len(curve)), y=curve, mode="lines", name=f"{label}, graine {s}",
                                 line=dict(dash="solid" if label == "v2" else "dot")))
fig.update_layout(xaxis_title="calculs de codes de la boucle", yaxis_title="plus grand trou (cube unité)",
                  height=420, width=850)
fig.show()
E2 = pd.DataFrame(rows)
display(E2.round(4))
scale = go.Figure()
for s in LONG_SEEDS:
    ups = [u for u in LONG_V2[f"s{s}"]["updates"] if "final" not in u]
    scale.add_trace(go.Scatter(x=[u["iteration"] for u in ups], y=[u["far"]["scale"] for u in ups],
                               mode="lines+markers", name=f"graine {s}"))
scale.update_layout(xaxis_title="itération de la v2", yaxis_title="échelle lointaine r", yaxis_type="log",
                    height=350, width=850)
scale.show()
print({f"s{s}": LONG_V2[f"s{s}"]["scale_history"] for s in LONG_SEEDS})
"""))
    cells.append(code(r"""
v2_rows, old_rows = E2[E2.boucle == "v2"], E2[E2.boucle == "ancienne"]
a = bool(v2_rows["décroît dans la 2e moitié"].all())
b = bool(((~old_rows["décroît dans la 2e moitié"]) | old_rows["arrêtée seule"]).all())
verdict_e2 = "tenue (observée)" if a and b else "partielle" if a else "non tenue"
numbers_e2 = "; ".join(f"{r.boucle} graine {r.graine} : trou {r['trou au départ']:.3f} → {r['trou à mi-parcours']:.3f} "
                       f"(mi-parcours) → {r['trou à la fin']:.3f} en {r.calculs} calculs"
                       f"{', arrêtée seule' if r['arrêtée seule'] else ''}" for _, r in E2.iterrows()) \
    + " ; observé sur un budget fini, rien n'est prouvé à la limite"
set_verdict("E2", verdict_e2, numbers_e2)
print("E2 ->", verdict_e2, "|", numbers_e2)
"""))
    cells.append(md(r"""
**Lecture.** L'ancienne boucle s'arrête d'elle-même dans les deux cas (18 et 16 lots, 291 et 257 calculs) : son trou se
fige (0,115 et 0,172). La v2 fait ses 60 itérations (1 630 et 1 518 calculs, environ 37 min chacune). Graine 1 : son trou
décroît encore dans la seconde moitié (0,162 → 0,122). Graine 0 : il vaut **0,140 à mi-parcours comme à la fin** (aucun
recul sur les 815 derniers calculs), plus que celui de l'ancienne boucle (0,115) malgré 5 fois plus de calculs : **le
critère écrit n'est pas tenu**. Les enregistrements disent pourquoi : dès l'itération 7 (graine 0) ou 9 (graine 1), la
plus grande EI restante des lointaines vaut 0 en double précision, et les 3 lointaines retenues ont une EI nulle dans 49
itérations sur 60 (graine 0) ; le modèle, dont les hyperparamètres sont réestimés, est sûr que les régions lointaines
sont moins bonnes ($\mu \approx -0{,}3$ nd pour $\sigma$ de 0,0003 à 0,002 nd), et l'EI ne les distingue plus. Les
lointaines sont aussi évaluées presque toujours au niveau 1 (9 sur 180 au niveau 2, graine 0), alors que « loin » se
mesure aux données de niveau haut : elles ne vident pas l'ensemble lointain. Sur ce banc le modèle a raison (il n'y a
pas de troisième bassin) : l'indicateur d'optimalité dit « plus rien à gagner », et c'est vrai ; mais l'exploration
n'est alors plus portée par l'EI. C'est la limite connue (Bull 2011) : rien n'est prouvé à la limite, et l'observation
finie contredit le critère pour une graine sur deux.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### E3. Le coût : part des lointaines, croissance du modèle, temps, points fixes, erreurs du modèle

Mesuré sur les exécutions v2 de E1 et E2 (banc, **2 conditions de vent**), plus E4 (vrai problème, **1 condition**).
Pour **9 conditions**, la croissance du modèle est une **projection** (calculs par section et par itération × 9 / 2),
pas une mesure.
"""))
    cells.append(code(r"""
ALL_V2 = {**{f"E1 {n}": r for n, r in V2.items()}, **{f"E2 {n}": r for n, r in LONG_V2.items()}}
N_EVAL, MAX_ITER, N_COND, N_LEV, N_REEV = 9, 10, len(tb.CONDITIONS), 2, 3
BOUND = (N_EVAL + (1 + N_EVAL + N_REEV)) * MAX_ITER * N_COND * N_LEV   # evaluated + at most one fairness each
rows, gaps, rounds = [], [], []
for name, r in ALL_V2.items():
    ups = [u for u in r["updates"] if "final" not in u]
    sizes = np.array([u["n_l1"] + u["n_l2"] for u in ups])
    added = np.diff(np.r_[sum(len(x) for x in r["start_x"]), sizes])
    code = {"near": 0.0, "far": 0.0, "fair": 0.0}
    for u in ups:
        for s in u["selected"]:
            if "fixed_point" in s:
                code[s["family"]] += s["fixed_point"]["code_s"]
                rounds.append({"run": name, "family": s["family"], "rounds": s["fixed_point"]["rounds"],
                               "status": s["fixed_point"]["status"]})
                gaps.append({"run": name, "family": s["family"], "gap": s["predicted_minus_seen"],
                             "sigma": s["sigma"]})
        code["fair"] += sum(f.get("code_s", 0.0) for f in u["fairness"])
    wall = np.array([u["times"]["total"] - u["times"].get("codes", 0.0) for u in ups])
    q = max(len(wall) // 4, 1)
    rows.append({"run": name, "itérations": len(ups), "points ajoutés / itération (médiane, max)":
                 f"{np.median(added):.0f}, {added.max():.0f}", "max sous la borne": bool(added.max() <= BOUND),
                 "part du temps de codes aux lointaines": code["far"] / max(sum(code.values()), 1e-12),
                 "évaluations d'équité": sum(len(u["fairness"]) for u in ups),
                 "temps / itération hors codes, 1er quart [s]": np.median(wall[:q]),
                 "dernier quart [s]": np.median(wall[-q:]), "taille finale": int(sizes[-1])})
E3 = pd.DataFrame(rows).set_index("run")
display(E3.round(3))
R = pd.DataFrame(rounds)
G = pd.DataFrame(gaps)
G["|écart| / sigma"] = (G.gap.abs() / G.sigma).replace(np.inf, np.nan)
print(f"borne structurelle : {BOUND} calculs par itération ({N_EVAL} sections + au plus {1 + N_EVAL + N_REEV} "
      f"évaluations d'équité, {MAX_ITER} tours, {N_COND} conditions, {N_LEV} niveaux)")
print("tours des points fixes (par famille):")
display(R.groupby("family").rounds.describe().round(2))
print("statuts:", R.status.value_counts().to_dict())
print("écart gain prédit (à la sélection) − gain vu après les codes (modèle mis à jour), par famille [nd]:")
display(G.groupby("family").agg(median_gap=("gap", "median"), median_abs_gap=("gap", lambda g: g.abs().median()),
                                share_within_2_sigma=("|écart| / sigma", lambda z: float(np.mean(z <= 2)))).round(4))
per_section = np.median([s["fixed_point"]["injected"] / N_COND for r in ALL_V2.values()
                         for u in r["updates"] if "final" not in u for s in u["selected"] if "fixed_point" in s])
print(f"points injectés par section évaluée et par condition (médiane) : {per_section:.1f} -> projection 9 conditions : "
      f"{9 * per_section:.0f} points par section évaluée, {9 * 9 * per_section:.0f} par itération de 9 sections "
      "(projection, pas une mesure)")
"""))
    cells.append(code(r"""
ok_bound = bool(E3["max sous la borne"].all())
grows = bool((E3["dernier quart [s]"] > E3["temps / itération hors codes, 1er quart [s]"]).any())
verdict_e3 = "tenue" if ok_bound and not grows else "partielle" if ok_bound else "non tenue"
numbers_e3 = (f"calculs par itération sous la borne ({BOUND}) : {'oui' if ok_bound else 'non'} (médianes "
              + ", ".join(E3["points ajoutés / itération (médiane, max)"]) + ") ; temps hors codes par itération "
              + ", ".join(f"{n} {r['temps / itération hors codes, 1er quart [s]']:.0f} → {r['dernier quart [s]']:.0f} s"
                          for n, r in E3.iterrows())
              + f" ; part du temps de codes aux lointaines {E3['part du temps de codes aux lointaines'].min():.2f} à "
              f"{E3['part du temps de codes aux lointaines'].max():.2f} ; points fixes {R.status.value_counts().to_dict()}"
              f", tours médians {R.rounds.median():.0f}")
set_verdict("E3", verdict_e3, numbers_e3)
print("E3 ->", verdict_e3, "|", numbers_e3)
"""))
    cells.append(md(r"""
**Lecture.** Le nombre de calculs par itération reste sous la borne structurelle (880) : médiane 22 à 36, au plus 162
(points fixes au plafond de 10 tours). Les points fixes convergent presque tous (1 866 sur 1 878 ; 1 tour médian près de
la titulaire, 2 loin) ; les 12 autres s'arrêtent au plafond de 10 tours, la vitesse glissant encore de 1 à 5·10⁻⁴ nd
par tour quand des calculs sont réinjectés presque aux mêmes attitudes (tolérance de 10⁻⁴ nd, celle de la partie A,
sévère sur ce banc où $\partial V / \partial F_x = 100$). La part du temps de codes passée sur les lointaines va de 2 à
50 % selon le cas (elle dépend des niveaux choisis : une polaire de niveau 2 coûte 220 s). L'écart entre le gain prédit
à la sélection et le gain vu après les codes est petit (médiane de |écart| 0,0007 nd loin, moins de 0,0001 près) et
dans 2 $\sigma$ pour 98 % des lointaines, 85 % des proches (leur $\sigma$ vient de la formule à l'attitude de la
titulaire). Le temps de calcul par itération hors codes croît avec la taille du modèle (10 → 19 s sur les runs longs,
pics de 250 à 560 s aux réajustements des hyperparamètres) : **partielle**. Vrai problème (E4, 1 condition) : 2 points
par section et par itération ; pour 9 conditions, projection de 9 à 18 points par section, de l'ordre de 80 à 160 par
itération de 9 sections, à mesurer.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### E4. Contrôle sur le vrai problème (une ou deux itérations, pas un run)

Depuis l'état final du run `2026-12-18_1313_ref_1cond_free_nf100` (son modèle final, sa titulaire, son rayon final ;
une condition, TWA 80° / TWS 10,5 nd ; foil rigide), 2 itérations de la v2 sur les vrais codes (NPLLT × NeuralFoil,
AVL × XFOIL, réglages du run : transition à 3 %, pas de second essai à 5 %), dans un dossier de travail
`work_lot_E/e4_run` (rien n'est écrit dans `cosa/runs`). Pour rester à quelques minutes de codes de haut niveau sur
une machine partagée : 2 proches et 1 lointaine par itération, 3 processus de codes, VPP dans ce processus. Le niveau
de chaque section est choisi par la règle, rien n'est forcé dans la boucle. Pour contrôler aussi le chemin AVL × XFOIL
de la v2 (sonde de la polaire, injection au niveau 2), **après** les deux itérations et hors de toute décision de la
boucle, la titulaire finale reçoit un point fixe aux niveaux 1 et 2 (ce que ferait la règle d'équité) : c'est un
contrôle de la chaîne, signalé comme tel. Si sa polaire XFOIL échoue (le cas de la partie C), le chemin d'échec est
contrôlé ; le chemin de réussite l'est alors sur la titulaire du run, dont la polaire a réussi dans le run (choisie pour
cette raison, et dit), par un point fixe aux niveaux 1 et 2 sur le modèle final du run.
"""))
    cells.append(code(r"""
RUN_E = COSA / "runs" / "2026-12-18_1313_ref_1cond_free_nf100"


def e4_loop():
    # the loop v2 on the final state of the run (model, incumbent, radius), its runner and VPP; nothing run yet
    import json  # noqa: PLC0415
    config = json.loads((RUN_E / "config.json").read_text(encoding="utf-8"))
    assert config["levels"] == ["nf_llt", "avl"] and config["fsi"] is False and config["vpp"] == "exact"
    os.environ["VPP_FOIL_XTR"] = ",".join(str(v) for v in config["xtr"])
    os.environ["VPP_FOIL_XTR_FALLBACK"] = "off" if config["no_xtr_fallback"] else "on"
    from experiments import FinishedRun  # noqa: PLC0415
    from src import foil_codes  # noqa: PLC0415
    from src.foil_codes import CODE_LEVELS  # noqa: PLC0415
    from src.loop_v2 import LoopV2  # noqa: PLC0415
    from src.run_dir import RunDir  # noqa: PLC0415
    from src.vpp_exact import ExactVPP  # noqa: PLC0415
    from src.vpp_optimize import CodeRunner, RealFoilProblem  # noqa: PLC0415
    foil_codes.FLOW["xtr"] = list(config["xtr"])
    if config["no_xtr_fallback"]:
        foil_codes.XTR_FALLBACK = None
    finished = FinishedRun(RUN_E)
    last = json.loads((RUN_E / "results" / "updates.json").read_text(encoding="utf-8"))[-1]
    log_dir = RunDir(WORK_E / "e4_run")
    problem = RealFoilProblem(finished.pca, finished.family)          # rigid: no Ixx reference
    runner = CodeRunner(problem, log_dir, n_workers=3, levels=[CODE_LEVELS[n][0] for n in config["levels"]])
    vpp = ExactVPP(None, WORK_E / "e4_run" / "vpp", degree=config["vpp_degree"][0])
    loop = LoopV2(problem, finished.surrogate, runner, vpp, config["conditions"], log_dir, time_limit_s=np.inf,
                  max_iterations=2, seed=0, start_scores=finished.best, condition_weights=config["condition_weights"],
                  refit_growth=1.25, radius=last["radius"], min_gain=config["min_gain"], kappa=1.0,
                  n_near_eval=2, n_far_eval=1, sobol_seed=config["screen_seed"])
    loop.fitted_size = sum(finished.surrogate.sizes)                  # the run's hyperparameters: no refit at once
    return loop, runner, finished, last


def e4_compute():
    loop, runner, finished, last = e4_loop()
    sizes_start = list(finished.surrogate.sizes)
    started = time.perf_counter()
    loop.run_loop()
    wall_loop = time.perf_counter() - started
    # chain check of the level-2 path, outside the loop's decisions: a fixed point at levels 1 and 2 of the final
    # incumbent (what the fairness rule would run)
    z_check = loop.incumbent.copy()
    check = loop.fixed_points([z_check], [loop.solve_states([z_check])[0]], [2], "level2check")[0]
    check["has_level2_run"] = loop.has_run(z_check, 2)
    runner.close()
    return {"updates": loop.updates, "history": loop.history, "n_runs": dict(runner.n_runs),
            "code_time": dict(runner.time), "hf_failed": [(s.tolist(), l) for s, l in loop.hf_failed],
            "sizes_start": sizes_start, "sizes_end": list(loop.surrogate.sizes), "wall_s": wall_loop,
            "wall_check_s": time.perf_counter() - started - wall_loop, "level2_check": check,
            "start_speed": last["incumbent_speed"]}


def e4_best_compute():
    # success path of level 2: a fixed point at levels 1 and 2 of the run's incumbent, on the run's final model
    loop, runner, finished, _ = e4_loop()
    started = time.perf_counter()
    check = loop.fixed_points([finished.best], [loop.solve_states([finished.best])[0]], [2], "level2best")[0]
    check["has_level2_run"] = loop.has_run(finished.best, 2)
    runner.close()
    return {**check, "wall_s": time.perf_counter() - started, "sizes_end": list(loop.surrogate.sizes)}


E4R = None if QUICK_E else cached_e("e4_smoke", e4_compute)
E4B = None if QUICK_E or E4R["level2_check"]["has_level2_run"] else cached_e("e4_level2_best", e4_best_compute)
if E4R is not None:
    ups = [u for u in E4R["updates"] if "final" not in u]
    for u in ups:
        print(f"iteration {u['iteration']}: near pool {u['near']['pool']}, far pool {u['far']['pool']} (scale "
              f"{u['far']['scale']:.4g}), selected {[s['family'] for s in u['selected']]}, levels "
              f"{[s['rule_level'] for s in u['selected']]}, fixed points "
              f"{[(s['fixed_point']['status'], s['fixed_point']['rounds']) for s in u['selected'] if 'fixed_point' in s]}"
              f", fairness {u['fairness']}, incumbent {u['incumbent_speed']:.4f} kt ({u['winner']}), "
              f"times {dict((k, round(v, 1)) for k, v in u['times'].items())}")
        display(pd.DataFrame([{**{k: s.get(k) for k in ("family", "mu", "sigma", "ei", "rule_level", "rule_ratios",
                                                        "gain_after", "predicted_minus_seen")},
                               "injected": s.get("fixed_point", {}).get("injected")} for s in u["selected"]]))
    print("code runs per level:", E4R["n_runs"], "| code time [s]:", {k: round(v) for k, v in E4R["code_time"].items()},
          "| design", E4R["sizes_start"], "->", [ups[-1]["n_l1"], ups[-1]["n_l2"]], "| wall", round(E4R["wall_s"]), "s",
          "| high-level failures", E4R["hf_failed"])
    print("level-2 chain check (outside the loop), final incumbent:", E4R["level2_check"], "| design after it",
          E4R["sizes_end"], f"| {E4R['wall_check_s']:.0f} s")
    if E4B is not None:
        print("level-2 chain check, the run's incumbent:", E4B)
"""))
    cells.append(code(r"""
if E4R is None:
    set_verdict("E4", "à calculer", "mode rapide : E4 non exécutée")
else:
    ups = [u for u in E4R["updates"] if "final" not in u]
    steps = {"sélection": all(len(u["selected"]) > 0 for u in ups),
             "points fixes": all("fixed_point" in s for u in ups for s in u["selected"]),
             "injection": ups[-1]["n_l1"] + ups[-1]["n_l2"] > sum(E4R["sizes_start"]),
             "comparaison": all(np.isfinite(u["incumbent_speed"]) for u in ups),
             "niveau 2 demandé par la règle": any(s["rule_level"] == 2 for u in ups for s in u["selected"]),
             "chemin d'échec du niveau 2 (sonde, fermeture)": not E4R["level2_check"]["has_level2_run"],
             "chemin niveau 2 (contrôle hors boucle)": any(c is not None and c["has_level2_run"] and c["injected"] > 0
                                                           for c in (E4R["level2_check"], E4B))}
    core = ["sélection", "points fixes", "injection", "comparaison", "chemin niveau 2 (contrôle hors boucle)"]
    verdict_e4 = "tenue" if all(steps[k] for k in core) else "partielle"
    numbers_e4 = (", ".join(f"{k} : {'oui' if v else 'non'}" for k, v in steps.items())
                  + f" ; {len(ups)} itérations, calculs {E4R['n_runs']}, temps de codes "
                  f"{ {k: round(v) for k, v in E4R['code_time'].items()} } s, {E4R['wall_s'] / 60:.1f} min en tout ; "
                  "contrôle de la chaîne, pas un résultat")
    set_verdict("E4", verdict_e4, numbers_e4)
    print("E4 ->", verdict_e4, "|", numbers_e4)
"""))
    cells.append(md(r"""
**Lecture.** Les deux itérations tournent de bout en bout (environ 4 min chacune, dont 3,7 min de VPP : 64 lointaines,
les sections retenues et la comparaison, dans ce processus). La règle de niveau choisit le niveau 1 pour les 6 sections
(rapport niveau 1 / niveau 2 de 1,7 à 6,6 avec les coûts de réglage 1 et 6 : aucun temps de niveau 2 n'est encore mesuré
dans la boucle) ; les points fixes convergent en 2 tours ; la titulaire change deux fois (proches, +0,0012 puis
+0,0004 nd sur le modèle). La lointaine retenue a une EI quasi nulle ($\mu = -0{,}21$ nd, $\sigma = 0{,}04$ nd) : c'est
la meilleure de sa famille. Contrôle du niveau 2 hors boucle : la polaire XFOIL de la titulaire finale échoue (trois
dépassements de 120 s, 361 s perdus), la section est fermée au niveau 2 et garde son niveau 1 (règle de la partie C) ;
sur la titulaire du run (polaire réussie dans le run), le point fixe aux niveaux 1 et 2 converge en 2 tours et injecte
ses 4 calculs (269 s de codes). Rien de cela n'est un résultat sur la vitesse.
"""))
    cells.append(md(r"""
**Limites de la partie E.**
- **Hyperparamètres réestimés** : les résultats publiés de densité de l'EI (Vazquez et Bect 2010) supposent un modèle à
  paramètres fixes ; ils ne s'appliquent pas tels quels (Bull 2011 : avec des paramètres estimés, l'EI peut manquer
  l'optimum). La partie D a mesuré un $\sigma$ prudent (jamais trop petit sur 66 sections réelles), sans garantie.
- **Point fixe** : validé (partie A) seulement là où les équations fixent l'équilibre, et dans la configuration
  « VPP sur le niveau haut, codes aux niveaux 1 et 2 ». Quand la règle de niveau choisit le seul niveau 1, le point
  fixe converge vers l'équilibre du modèle conditionné par le niveau 1, configuration que la partie A n'a pas validée
  contre une référence.
- **Banc** : deux scores de section, deux conditions, des temps de codes modélisés ; il teste le mécanisme, pas la
  difficulté du vrai problème (10 scores, 1,6 % de la boîte admissible).
- **Foil rigide** partout.
- **E3** : la projection à 9 conditions n'est pas une mesure ; le temps de calcul du modèle croît avec sa taille.
- **E4** : deux itérations sur une condition ; un contrôle de la chaîne, pas un résultat sur la vitesse.
"""))
    return cells


# -------------------------------------------------------------------------------------------------------------------
def part_wide_validation():
    cells = []
    cells.append(md(r"""
## Partie G — Validation élargie du point fixe : beaucoup plus de conditions de vent

**Pourquoi cette partie.** La partie A a montré que le point fixe VPP ↔ codes converge en 2 à 3 tours et redonne la
vitesse des codes. Mais elle n'a testé que les 9 conditions de `profile_v5` (45, 80 et 130° de TWA, vents de 8,9 à
14,2 nd), où l'équilibre est partout fixé par les équations : P2 et P3 n'y ont été jugées que « partielles ». Avant de
s'appuyer sur le point fixe, on refait la même étude sur une grille de vent beaucoup plus large, qui contient exprès
les cas difficiles : petit temps où le VPP peut ne pas trouver d'équilibre, vent fort où la vitesse atteint sa borne
de 24 nd, vent arrière où une inconnue du VPP devient libre ou une attitude touche le bord de sa boîte.

**Ce qui change par rapport à la partie A, une chose à la fois.**

1. **99 conditions** au lieu de 9.
2. Chaque cas (section, niveau de code, condition) est rangé dans une **classe**, selon ce qui fixe l'équilibre **de
   référence** ; toutes les mesures sont données classe par classe.
3. La **référence** est au degré 6 par angle ($7^3 = 343$ calculs de code par section et par niveau), et son erreur
   propre est bornée par une surface de degré 8 ($9^3 = 729$ calculs) au niveau 1 sur 3 sections.
4. On mesure la vitesse **et** l'attitude, et ce que fait le point fixe là où la référence n'a **pas d'équilibre**.

Le point fixe lui-même est **exactement celui de la partie A** (`point_fixe.FixedPoint`, mêmes tolérances, 10 tours au
plus, conditionnement sans réajustement, toutes les conditions d'une section dans un seul point fixe). **Foil rigide**,
comme tout ce notebook.
"""))
    cells.append(md(r"""
### Vocabulaire nouveau (le reste est défini en partie A)

- **Condition de vent** : un couple (TWA, TWS), angle et force du vent réel. La **grille** est l'ensemble des 99
  conditions étudiées.
- **Cas** : une section, un niveau de code (1 ou 2), une condition.
- **Classe d'un cas** : ce qui fixe l'équilibre du VPP résolu sur la **référence** de la section (fonction
  `point_fixe.classify`, la première qui s'applique dans cet ordre) :
  1. *sans équilibre* : le VPP ne trouve pas d'équilibre ;
  2. *inconnue libre* : $d > 0$, une inconnue n'est retenue par rien (en pratique le *flat* de la voile, ni à pleine
     puissance ni bloqué par le plafond de gîte) : la vitesse est alors un vrai **maximum** sur cette direction, qui
     dépend de la **pente** des efforts et pas seulement de leur valeur ;
  3. *borne d'attitude* : cant, rake ou yaw sur le bord de la boîte de la surface (cant 0 à 8°, rake ±1,5°, yaw ±6° ;
     les bornes du solveur sont exactement cette boîte) ;
  4. *borne de vitesse* : la vitesse sur la borne du VPP (24 nd, bord de la surface de coque) ;
  5. *autre borne* : une autre inconnue sur sa borne (par exemple le safran à −10°) ;
  6. *plafond de gîte* : vent fort, l'inégalité du plafond de gîte est active (la coque au vent reste juste dans
     l'eau), la voile est réduite ;
  7. *rapide* : rien d'autre que la pleine puissance, mais une vitesse de plus de 20 nd ;
  8. *normale* : la voile à pleine puissance (*flat* sur sa borne haute) et rien d'autre.

  Dans les classes 3 à 8, les équations et les contraintes actives fixent l'état ($d \le 0$).
- **Écarts** au point fixe convergé : $e_V = V_\text{point fixe} - V_\text{réf}$ (nd) et $e_A$ = le plus grand écart des
  trois angles d'attitude (°), contre la référence de degré 6 du même niveau.
- **Convergence d'une condition** : le tour à partir duquel elle ne bouge plus (même succès qu'au tour d'avant et,
  si elle est résolue, déplacements sous $10^{-3}$° et $10^{-4}$ nd) ; `point_fixe.condition_rounds`. Le point fixe
  d'une section, lui, ne s'arrête que quand **toutes** ses conditions sont immobiles (règle de la partie A).
"""))
    cells.append(md(r"""
### Les promesses et leurs critères, écrits avant la mesure

**L'erreur propre de la référence, par classe.** Sur les 3 sections calculées aussi au degré 8 (niveau 1), pour
chaque classe $c$ : $\varepsilon_V(c)$ = le plus grand $|V_{d8} - V_{d6}|$ et $\varepsilon_A(c)$ = le plus grand écart
d'attitude entre degrés 6 et 8, sur les conditions de cette classe (classe de la référence de degré 6). Une classe qui
a moins de 3 cas mesurés prend la plus grande valeur de toutes les classes avec équilibre (« borne empruntée »). Le
seuil d'un cas ajoute la tolérance d'arrêt du point fixe, doublée comme sur le banc analytique de la partie A :
$\tau_V(c) = \varepsilon_V(c) + 2 \times 10^{-4}$ nd, $\tau_A(c) = \varepsilon_A(c) + 2 \times 10^{-3}$°. **Au niveau 2**
(pas de degré 8, trop cher), $\varepsilon$ est celui du niveau 1 multiplié par $R(c) = \max(1,\ \max|V_{d4}-V_{d6}|_{niv.2}
/ \max|V_{d4}-V_{d6}|_{niv.1})$, rapport mesuré sur les mêmes sections et la même classe (de même pour l'attitude) :
si la surface du niveau 2 est plus rugueuse, sa référence se trompe plus.

**Un cas passe** si le point fixe le résout au dernier tour, si la condition a convergé, et si $|e_V| \le \tau_V$ et
$e_A \le \tau_A$. Tous les cas comptent : 2 niveaux, 2 modèles de départ (M1 riche, M2 grossier), toutes les sections.

- **G1** : *là où les équations fixent l'équilibre (classes normale, rapide, plafond de gîte, borne de vitesse,
  autre borne), le point fixe redonne la vitesse et l'attitude de la référence sur toute la grille.*
  *Tenue* si tous les cas passent ; *partielle* si au moins 95 % passent et que tous les cas résolus des deux côtés
  ont $|e_V| \le 0{,}002$ nd (gain minimal de COSA) ; *non tenue* sinon.
- **G2** : *là où une attitude est sur une borne ou une inconnue est libre, le biais est mesuré et borné.* Par
  classe : *tenue* si tous les cas passent (pas de biais au-delà de l'erreur de la référence) ; *partielle* si tous
  sont résolus et convergés avec $|e_V| \le 0{,}002$ nd et $e_A \le 0{,}01$° (dix fois la tolérance d'arrêt) : le
  biais existe mais il est borné sous les repères de COSA ; *non tenue* sinon (le biais mesuré est alors écrit). Le
  verdict de G2 est le moins bon des deux classes ; si une classe n'a aucun cas, elle est « non mesurée » et G2 est au
  mieux *partielle*.
- **G3** : *là où il n'existe pas d'équilibre (la référence échoue), le point fixe ne rend jamais une valeur fausse
  en silence.* Pour chaque tel cas, le point fixe peut : (a) signaler l'échec (pas d'équilibre au dernier tour) ;
  (b) ne pas converger sur cette condition (signalé aussi) ; (c) rendre un état convergé. Dans le cas (c), on vérifie
  si cet état est un équilibre de la référence : le VPP est relancé **sur la surface de référence en partant de cet
  état** (`solve_surface(..., warm=...)`, sans second essai à froid). S'il y converge au même endroit ($|\Delta V|
  \le \tau_V$, $\Delta A \le \tau_A$, le plus grand seuil du niveau), l'équilibre existe et c'est le départ à froid de
  la référence qui l'a manqué : la valeur n'est pas fausse. Sinon, c'est une **valeur fausse rendue en silence**.
  *Tenue* s'il n'y en a aucune ; *non tenue* sinon.
"""))
    cells.append(md(r"""
### Mise en place : deux familles de sections, deux modèles chacune

Les sections viennent de **deux domaines de profils**, chacun avec son run terminé qui fournit les modèles de départ.
Les deux runs ont les mêmes codes (niveau 1 NPLLT × NeuralFoil, niveau 2 AVL × XFOIL, transition 3 %, sans repli) :

| Famille | Run (modèles) | Sections | Données du modèle riche M1 |
|---|---|---|---|
| *convexe* (partie A) | `2026-12-17_1837_vpp_exact_rigid_profile_v3_k10` | 6 sections de la partie A : actuelle, titulaire, une proche à 0,3, une à 1, deux lointaines ; leurs surfaces de degré 6 déjà calculées en partie A sont relues | entraîné sur 32 conditions (TWA 34 à 92°, TWS 8,6 à 15 nd) |
| *libre* (carte de vérité) | `2026-12-18_1313_ref_1cond_free_nf100` | 5 sections de la carte de vérité dont la polaire XFOIL a réussi : actuelle, titulaire du run, la plus proche et les deux plus loin des données | entraîné sur **une seule** condition (80°, 10,5 nd) |

M2 est, comme en partie A, la même classe de modèle reconstruite sur le **plan de départ seul** du run.

**Niveau 2** sur 5 sections (2 convexes, 3 libres), avec la règle de la partie C : un calcul d'essai d'abord, qui
paie la polaire ; une section dont la polaire échoue est signalée et écartée. Les polaires déjà calculées par la
partie A et par la carte de vérité sont copiées dans le cache de cette partie (même section, mêmes réglages : seul le
coût change).

**Calculs** : 4 processus de codes, le VPP dans ce noyau (6 processus au plus avec nbconvert, machine partagée).
Tout résultat long est gardé dans `work_lot_G/results/` et relu à la ré-exécution ; les mesures et les verdicts sont
calculés dans les cellules à partir de ces données brutes.
"""))
    cells.append(code(r"""
import copy
import os
import pickle
import re
import shutil
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*np\.dot\(\) is faster")     # numba, inside MDS: performance only
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"                       # shared machine: 2 BLAS threads
os.environ["VPP_FOIL_XTR"] = "0.03,0.03"             # the codes of both runs (checked below), read at the import of
os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"          # src.foil_codes, here and in the worker processes

HERE_G = Path(r"__HERE__")
COSA = HERE_G.parents[1] / "cosa"
for path in (COSA.parent / "mfego", COSA, COSA / "validation_experiments", HERE_G):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
from plotly.subplots import make_subplots            # noqa: E402
from experiments import FinishedRun                  # noqa: E402
from src import foil_codes                           # noqa: E402
from src.foil_codes import CODE_LEVELS               # noqa: E402
from src.run_dir import RunDir                       # noqa: E402
from src.vpp_optimize import CodeRunner, RealFoilProblem   # noqa: E402
from src.vpp_targeted import TorsorCoKriging         # noqa: E402
import point_fixe as pf                              # noqa: E402

WORK_G = Path(r"__WORK__") / "work_lot_G"
(WORK_G / "results").mkdir(parents=True, exist_ok=True)
QUICK_G = __QUICK__                                  # False = the full study
LOT_A = HERE_G / "work_point_fixe" / "results"       # lot A's code surfaces (read only)
MAP_G = HERE_G / "carte_verite"                      # the truth map (read only: another task writes it)
RUNS_G = {"convexe": COSA / "runs" / "2026-12-17_1837_vpp_exact_rigid_profile_v3_k10",
          "libre": COSA / "runs" / "2026-12-18_1313_ref_1cond_free_nf100"}
RUN_G = {src: FinishedRun(path) for src, path in RUNS_G.items()}
for src, r in RUN_G.items():
    assert r.config["levels"] == ["nf_llt", "avl"] and r.config["xtr"] == [0.03, 0.03] and r.config["no_xtr_fallback"]
    assert r.config["fsi"] is False and r.config["vpp"] == "exact" and r.config["vpp_degree"][0] == 10
assert foil_codes.FLOW["xtr"] == [0.03, 0.03] and foil_codes.XTR_FALLBACK is None
K_G = 10
assert all(r.k == K_G for r in RUN_G.values())
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


def cached_g(name, compute):
    # a result written by THIS part is read back, not recomputed (delete work_lot_G/results to recompute)
    path = WORK_G / "results" / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


# the grid: TWA x TWS, chosen to contain every class (see the text)
TWA_G = [45, 90, 150] if QUICK_G else [40, 50, 60, 75, 90, 105, 120, 135, 145, 150, 155]
TWS_G = [6, 12, 18] if QUICK_G else [6, 7, 8, 10, 12, 14, 16, 18, 20]
COND_G = [(float(a), float(s)) for a in TWA_G for s in TWS_G]
COND_NAMES_G = [f"{a:.0f}°/{s:.0f} nd" for a, s in COND_G]
DEG_REF, DEG_CHECK = (2, 3) if QUICK_G else (6, 8)  # reference degree, degree of the check of its own error
TOL_ATT, TOL_SPEED, MAX_ITER = 1e-3, 1e-4, 10        # the fixed point of part A
N_CODE_WORKERS_G = 4                                 # + this kernel + nbconvert = 6 processes; the VPP runs here

LOG_G = RunDir(WORK_G / "codes")                     # data/evaluations.csv (every code run), run.log (progress)
VPP_G = pf.VPPSolver(WORK_G / "vpp", COND_G, n_workers=0, degree=10)
BOX_G = VPP_G.box
PROBLEM_G = {src: RealFoilProblem(r.pca, r.family) for src, r in RUN_G.items()}   # rigid: no Ixx reference
for problem in PROBLEM_G.values():
    assert np.allclose(BOX_G[:3], np.array(problem.attitude_bounds))


def copy_polars(source):
    # XFOIL polars already paid by part A or by the truth map: same section, same settings, only the cost changes
    # (a folder is copied once its two files exist and have not changed for a minute: the map is being written)
    target, copied = LOG_G.path("data", "codes", "polar_cache"), 0
    target.mkdir(parents=True, exist_ok=True)
    for entry in (source.iterdir() if source.exists() else []):
        files = [entry / "polar.csv", entry / "meta.json"]
        if (entry.is_dir() and not (target / entry.name).exists() and all(f.exists() for f in files)
                and time.time() - max(f.stat().st_mtime for f in files) > 60):
            shutil.copytree(entry, target / entry.name)
            copied += 1
    return copied


polar_sources = {"part A": HERE_G / "work_point_fixe" / "codes" / "data" / "codes" / "polar_cache",
                 "truth map": next(MAP_G.glob("codes/**/polar_cache"), MAP_G / "missing")}
print("polars copied into work_lot_G:", {k: copy_polars(v) for k, v in polar_sources.items()})

RUNNER_G = {}


def run_codes_g(src, tag):
    # run_codes(x, level) of the section family src, every run recorded with this tag; ONE pool of code processes
    # at a time (the other family's pool is closed first)
    def run(x, level):
        for other, runner in RUNNER_G.items():
            if other != src:
                runner.close()
        if src not in RUNNER_G:
            RUNNER_G[src] = CodeRunner(PROBLEM_G[src], LOG_G, n_workers=N_CODE_WORKERS_G,
                                       levels=[CODE_LEVELS[name][0] for name in ("nf_llt", "avl")])
        y, infos = RUNNER_G[src].run_tasks(x, level, tag=tag)
        return y, np.array([info["time_s"] for info in infos])
    return run


print(f"{len(COND_G)} conditions: TWA {TWA_G} x TWS {TWS_G} | reference degree {DEG_REF}, check degree {DEG_CHECK} "
      f"| QUICK {QUICK_G}")
"""))
    cells.append(md(r"""
### Pourquoi cette grille

TWA de 40 à 155° (pas de 10 à 15°, plus serré au vent arrière), TWS 6, 7, 8, 10, 12, 14, 16, 18 et 20 nd. Le choix a été
fait **avant** l'étude, par un essai du VPP sur quelques surfaces de degré 4 de la carte de vérité, pour que la grille
contienne toutes les classes : la vitesse atteint sa borne de 24 nd par vent fort de travers ; le plafond de gîte est
actif au près par vent fort ; à 6 nd et au-delà de 130° le VPP ne trouve souvent pas d'équilibre ; les inconnues
libres apparaissent entre 140 et 155° ; le yaw touche sa borne et le safran la sienne vers 155°. Les mesures ci-dessous
disent quelles classes ont vraiment été rencontrées.
"""))
    cells.append(md(r"""
### Les sections

Le tableau donne, pour chaque section, la distance (scores blanchis) à la **section calculée la plus proche** dans les
données de chaque modèle de départ, au niveau 2 et à tous niveaux : c'est la mesure de « loin des données » de la
partie A. Les sections libres sont choisies dans une **copie figée** de `carte.csv` (prise une fois, la carte grandit
encore) parmi celles dont les deux niveaux ont réussi : la plus proche des données de niveau 2 du run, et les deux
plus lointaines.
"""))
    cells.append(code(r"""
def lot_a_surface(name, level, degree):
    path = LOT_A / f"ref_{name}_L{level}_d{degree}.pkl"
    return pickle.loads(path.read_bytes()) if path.exists() else None


def nearest_g(z, points):
    return float(np.min(np.linalg.norm(points - z, axis=1)))


def start_sizes(r):
    # the start design of a run = its first points: sizes from run.log, checked against data/evaluations.csv
    logged = [int(v) for v in re.search(r"start design: level 1 (\d+) ok / (\d+), level 2 (\d+) ok / (\d+)",
                                        (r.root / "run.log").read_text(encoding="utf-8")).groups()]
    ev = pd.read_csv(r.root / "data" / "evaluations.csv")
    start = ev[ev["tag"] == "start"]
    counts = [int(((start.level == l) & start.ok).sum()) if i == 0 else int((start.level == l).sum())
              for l in (1, 2) for i in (0, 1)]
    assert counts == logged, (counts, logged)
    inputs = [f"x{i}" for i in range(r.k + 3)]
    for level in (1, 2):
        rows = start[(start.level == level) & start.ok]
        assert np.allclose(r.surrogate.x_lists[level - 1][:len(rows)], rows[inputs].to_numpy(float), rtol=0, atol=1e-12)
    return {1: logged[0], 2: logged[2]}


N_START_G = {src: start_sizes(r) for src, r in RUN_G.items()}
DATA_G = {(src, "M1"): [x[:, :K_G] for x in r.surrogate.x_lists] for src, r in RUN_G.items()}
DATA_G.update({(src, "M2"): [x[:N_START_G[src][l + 1], :K_G] for l, x in enumerate(r.surrogate.x_lists)]
               for src, r in RUN_G.items()})

# family "convexe": the sections of part A (their degree-4 code surface keeps their scores)
conv = RUN_G["convexe"]
CONVEX_IDS = {"current": "actuelle", "incumbent": "titulaire", "local0.3_0": "proche 0,3", "local1_0": "proche 1",
              "far_0": "lointaine", "far_1": "lointaine"}
SECTIONS_G = [{"name": f"convexe:{i}", "source": "convexe", "id": i, "group": g,
               "scores": lot_a_surface(i, 1, 4)["x"][0, :K_G]} for i, g in CONVEX_IDS.items()]
assert np.allclose(SECTIONS_G[0]["scores"], conv.sections["current_section"], rtol=0, atol=1e-12)
assert np.allclose(SECTIONS_G[1]["scores"], conv.best, rtol=0, atol=1e-12)

# family "libre": sections of the truth map whose two levels succeeded, from a frozen copy of carte.csv
carte_g_path = WORK_G / "carte_copy.csv"
if not carte_g_path.exists():
    shutil.copy(MAP_G / "carte.csv", carte_g_path)
carte_g = pd.read_csv(carte_g_path)
ZC_G = [f"z{i}" for i in range(K_G)]
both_ok = carte_g[(carte_g.L1_status == "ok") & (carte_g.L2_status == "ok")].copy()
both_ok["d_top"] = [nearest_g(z, DATA_G[("libre", "M1")][1]) for z in both_ok[ZC_G].to_numpy(float)]
sobol_g = both_ok[both_ok.kind == "sobol"].sort_values("d_top")
FREE_IDS = {"current": "actuelle", "best_ref_1cond": "titulaire", sobol_g.id.iloc[0]: "proche des données",
            sobol_g.id.iloc[-1]: "loin des données", sobol_g.id.iloc[-2]: "loin des données"}
for i, g in FREE_IDS.items():
    SECTIONS_G.append({"name": f"libre:{i}", "source": "libre", "id": i, "group": g,
                       "scores": both_ok.loc[both_ok.id == i, ZC_G].to_numpy(float)[0]})
FAR_FREE = sobol_g.id.iloc[-1]
L2_NAMES = ["convexe:incumbent", "convexe:far_0", "libre:best_ref_1cond", f"libre:{sobol_g.id.iloc[0]}",
            f"libre:{FAR_FREE}"]
D8_NAMES = ["convexe:incumbent", "libre:best_ref_1cond", f"libre:{FAR_FREE}"]
if QUICK_G:
    SECTIONS_G = [s for s in SECTIONS_G if s["name"] in ("convexe:incumbent", "libre:best_ref_1cond")]
    L2_NAMES, D8_NAMES = ["libre:best_ref_1cond"], ["convexe:incumbent"]
SECTION_G = {s["name"]: s for s in SECTIONS_G}
for src in RUNS_G:
    z = np.array([s["scores"] for s in SECTIONS_G if s["source"] == src])
    assert RUN_G[src].admissible(z).all()

section_table = pd.DataFrame([{
    "section": s["name"], "group": s["group"], "level 2": s["name"] in L2_NAMES, "degree 8": s["name"] in D8_NAMES,
    **{f"{m} nearest {lab}": nearest_g(s["scores"], np.vstack(DATA_G[(s["source"], m)]) if lab == "any" else
                                       DATA_G[(s["source"], m)][1]) for m in ("M1", "M2") for lab in ("L2", "any")}}
    for s in SECTIONS_G])
print(f"{len(SECTIONS_G)} sections; start designs {N_START_G}; truth map copy: {len(carte_g)} sections, "
      f"{len(both_ok)} with both levels ok")
section_table.round(3)
"""))
    cells.append(md(r"""
### La référence par les codes, au degré 6

Pour chaque section : le code de niveau 1 aux $7^3 = 343$ nœuds de Chebyshev de la boîte d'attitudes, le polynôme de
degré 6 par angle qui passe par ces valeurs, puis le VPP résolu dessus pour les 99 conditions (même construction et
même résolution que COSA). Au niveau 2, d'abord le calcul d'essai (règle de la partie C), puis les 343 calculs. Au
niveau 1, le **degré 8** sur 3 sections sert à borner l'erreur propre de la référence. Les surfaces de **degré 4**
déjà calculées (partie A, carte de vérité) sont relues sur les sections du niveau 2 pour mesurer le rapport $R(c)$.
Les surfaces sont indépendantes du vent (foil rigide) : une seule surface par section et par niveau sert aux 99
conditions.
"""))
    cells.append(code(r"""
def solved_states(key, coefficients):
    return cached_g(f"{key}_states", lambda: pf.solve_surface(VPP_G.vpp, coefficients, COND_G))


def reference_g(s, level, degree):
    # the code surface of section s at a level and degree (part A's when it exists, else computed and cached),
    # and the VPP on it for the whole grid
    key = f"ref_{s['source']}_{s['id']}_L{level}_d{degree}"
    surface = lot_a_surface(s["id"], level, degree) if s["source"] == "convexe" else None
    if surface is not None:
        assert np.allclose(surface["x"][:, :K_G], s["scores"], rtol=0, atol=1e-12)
        surface = dict(surface, origin="part A")
    else:
        def compute():
            started = time.perf_counter()
            out = pf.code_surface(run_codes_g(s["source"], key), s["scores"], level, BOX_G, degree)
            out["wall_s"] = time.perf_counter() - started
            return out
        surface = dict(cached_g(key, compute), origin="part G")
    if surface["coefficients"] is not None:
        surface["states"] = solved_states(key, surface["coefficients"])
    return surface


def probe_level2():
    # one level-2 run first per section (it pays the XFOIL polar); a failed section is dropped (part C's rule)
    out = []
    for src in RUNS_G:
        group = [SECTION_G[n] for n in L2_NAMES if SECTION_G[n]["source"] == src
                 and not (src == "convexe" and lot_a_surface(SECTION_G[n]["id"], 2, DEG_REF) is not None)]
        if group:
            x = np.vstack([np.concatenate([s["scores"], pf.attitude_grid(BOX_G, DEG_REF)[0]]) for s in group])
            y, seconds = run_codes_g(src, "probe_L2")(x, 2)
            out += [{"section": s["name"], "ok": bool(np.all(np.isfinite(y_i))), "seconds": float(t)}
                    for s, y_i, t in zip(group, y, seconds)]
    return out


REF_G = {}
for s in SECTIONS_G:
    REF_G[(s["name"], 1, DEG_REF)] = reference_g(s, 1, DEG_REF)
LOG_G.log("part G: level-1 references done")
PROBES_G = cached_g("probe_level2", probe_level2)
print("level-2 probes:", PROBES_G or "none needed (part A surfaces)")
L2_DROPPED = [p["section"] for p in PROBES_G if not p["ok"]]
L2_G = [SECTION_G[n] for n in L2_NAMES if n not in L2_DROPPED]
print("level-2 sections:", [s["name"] for s in L2_G], "| dropped (polar failed):", L2_DROPPED or "none")
for s in L2_G:
    REF_G[(s["name"], 2, DEG_REF)] = reference_g(s, 2, DEG_REF)
LOG_G.log("part G: level-2 references done")
for name in D8_NAMES:
    REF_G[(name, 1, DEG_CHECK)] = reference_g(SECTION_G[name], 1, DEG_CHECK)
LOG_G.log("part G: degree-8 checks done")


def d4_surface(s, level):
    # the degree-4 code surface already computed: part A (convexe) or the truth map (libre)
    if s["source"] == "convexe":
        return lot_a_surface(s["id"], level, 4)
    d = pickle.loads((MAP_G / "sections" / f"{s['id']}.pkl").read_bytes())
    assert d["degree"] == 4 and np.allclose(d["scores"], s["scores"], rtol=0, atol=1e-12)
    return d["levels"][level]["surface"]


REF4_G = {}
for s, level in [(s, l) for s in L2_G for l in (1, 2)] + [(SECTION_G[n], 1) for n in D8_NAMES]:
    surface = d4_surface(s, level)
    if surface is not None and surface.get("coefficients") is not None and (s["name"], level) not in REF4_G:
        REF4_G[(s["name"], level)] = {"states": solved_states(f"ref_{s['source']}_{s['id']}_L{level}_d4",
                                                              surface["coefficients"])}

ref_table = pd.DataFrame([{"section": n, "level": l, "degree": d, "origin": r["origin"], "runs": len(r["x"]),
                           "failed runs": r["n_failed"], "code s (sum)": float(np.sum(r["seconds"])),
                           "VPP solved": sum(st["success"] for st in r.get("states", []))}
                          for (n, l, d), r in REF_G.items()])
print(f"degree-4 surfaces re-solved on the grid: {len(REF4_G)}")
ref_table.round(1)
"""))
    cells.append(md(r"""
### Les classes rencontrées

Chaque cas de référence (degré 6) est classé par `point_fixe.classify`. Le tableau compte les cas par classe, niveau
et famille ; la figure montre la carte des classes sur la grille pour deux sections (niveau 1). La marge à la boîte
est la plus petite distance de l'attitude d'équilibre au bord de la boîte (°).
"""))
    cells.append(code(r"""
FR_G = {"normal": "normale", "fast": "rapide (V > 20 nd)", "heel cap": "plafond de gîte",
        "speed bound": "borne de vitesse", "other bound": "autre borne", "attitude bound": "borne d'attitude",
        "free unknown": "inconnue libre", "no equilibrium": "sans équilibre"}
G1_CLASSES = ["normal", "fast", "heel cap", "speed bound", "other bound"]
G2_CLASSES = ["attitude bound", "free unknown"]
G3_CLASSES = ["no equilibrium"]
assert sorted(G1_CLASSES + G2_CLASSES + G3_CLASSES) == sorted(pf.CLASSES)


def box_margin(attitude):
    return float(np.min(np.minimum(attitude - BOX_G[:3, 0], BOX_G[:3, 1] - attitude)))


ref_rows = []
for (name, level, degree), r in REF_G.items():
    for c, st in enumerate(r.get("states", [])):
        ref_rows.append({"section": name, "source": SECTION_G[name]["source"], "level": level, "degree": degree,
                         "c": c, "condition": COND_NAMES_G[c], "twa": COND_G[c][0], "tws": COND_G[c][1],
                         "class": pf.classify(st), "solved": st["success"],
                         "V": st["speed"] if st["success"] else np.nan,
                         "margin box deg": box_margin(st["attitude"]) if st["success"] else np.nan,
                         "active": ", ".join(st["active_bounds"] + st["active_inequalities"]), "dof": st["dof"]})
REFC_G = pd.DataFrame(ref_rows)
REF6C = REFC_G[REFC_G.degree == DEG_REF]
counts = REF6C.groupby(["class", "level", "source"]).size().unstack(["level", "source"]).fillna(0).astype(int)
counts.index = [FR_G[c] for c in counts.index]
display(counts)
missing = [FR_G[c] for c in pf.CLASSES if c not in set(REF6C["class"])]
print("classes never met on the grid (degree-6 references):", missing or "none")
print("active sets met:", REF6C[REF6C.solved].active.value_counts().to_dict())
print("smallest margin to the attitude box of a solved reference state, per class (deg):",
      REF6C[REF6C.solved].groupby("class")["margin box deg"].min().round(4).rename(index=FR_G).to_dict())

colors_g = {"normal": "#1f77b4", "fast": "#17becf", "heel cap": "#9467bd", "speed bound": "#2ca02c",
            "other bound": "#8c564b", "attitude bound": "#ff7f0e", "free unknown": "#d62728",
            "no equilibrium": "#7f7f7f"}
shown = [n for n in ("convexe:incumbent", "libre:best_ref_1cond") if n in SECTION_G]
fig = make_subplots(rows=1, cols=len(shown), subplot_titles=shown, shared_yaxes=True)
for col, name in enumerate(shown, start=1):
    part = REF6C[(REF6C.section == name) & (REF6C.level == 1)]
    for cls in pf.CLASSES:
        sub = part[part["class"] == cls]
        if len(sub):
            fig.add_trace(go.Scatter(x=sub.tws, y=sub.twa, mode="markers", name=FR_G[cls], legendgroup=cls,
                                     showlegend=col == 1, marker=dict(symbol="square", size=17, color=colors_g[cls]),
                                     hovertext=sub.active), row=1, col=col)
fig.update_xaxes(title_text="TWS (nd)")
fig.update_yaxes(title_text="TWA (°)", row=1, col=1)
fig.update_layout(template="plotly_white", height=460, title="Ce qui fixe l'équilibre de référence (niveau 1, degré 6)")
fig.show()
"""))
    cells.append(md(r"""
### L'erreur propre de la référence : degré 6 contre degré 8 (niveau 1)

Sur les 3 sections calculées au degré 8 : par condition, l'écart de vitesse et d'attitude entre les équilibres des
degrés 6 et 8, rangé par classe (de la référence de degré 6). On en tire $\varepsilon(c)$ et les seuils $\tau(c)$
(règle écrite plus haut). Pour voir si les surfaces convergent, la même mesure entre les degrés 4 et 6 est donnée à
côté. Puis le rapport $R(c)$ entre niveaux, mesuré entre degrés 4 et 6 sur les sections du niveau 2.
"""))
    cells.append(code(r"""
def pair_gap(states_a, states_b):
    # per condition: |V_b - V_a|, largest attitude difference (both solved, NaN otherwise), solved a, solved b
    out = []
    for a, b in zip(states_a, states_b):
        both = a["success"] and b["success"]
        out.append((abs(b["speed"] - a["speed"]) if both else np.nan,
                    float(np.abs(b["attitude"] - a["attitude"]).max()) if both else np.nan, a["success"], b["success"]))
    return out


rows = []
for name in D8_NAMES:
    r6, r8 = REF_G[(name, 1, DEG_REF)], REF_G[(name, 1, DEG_CHECK)]
    r4 = REF4_G.get((name, 1))
    g68 = pair_gap(r6["states"], r8["states"])
    g46 = pair_gap(r4["states"], r6["states"]) if r4 else [(np.nan, np.nan, False, False)] * len(COND_G)
    for c in range(len(COND_G)):
        rows.append({"section": name, "condition": COND_NAMES_G[c], "class": pf.classify(r6["states"][c]),
                     "dV d6-d8": g68[c][0], "dA d6-d8": g68[c][1], "solved d6": g68[c][2], "solved d8": g68[c][3],
                     "dV d4-d6": g46[c][0], "dA d4-d6": g46[c][1]})
EPS_ROWS_G = pd.DataFrame(rows)
solved68 = EPS_ROWS_G[np.isfinite(EPS_ROWS_G["dV d6-d8"])]
EPS_ALL = (float(solved68["dV d6-d8"].max()), float(solved68["dA d6-d8"].max()))
EPS_G = {}
for cls in G1_CLASSES + G2_CLASSES:
    part = solved68[solved68["class"] == cls]
    borrowed = len(part) < 3
    EPS_G[cls] = {"n": len(part), "eps_V": EPS_ALL[0] if borrowed else float(part["dV d6-d8"].max()),
                  "eps_A": EPS_ALL[1] if borrowed else float(part["dA d6-d8"].max()), "borrowed": borrowed,
                  "max dV d4-d6": float(part["dV d4-d6"].max()) if len(part) else np.nan}

# the ratio R(c) between levels, from the degree-4 / degree-6 gaps on the level-2 sections
rows = []
for s in L2_G:
    for level in (1, 2):
        r4, r6 = REF4_G.get((s["name"], level)), REF_G.get((s["name"], level, DEG_REF))
        if r4 and r6 and "states" in r6:
            for c, g in enumerate(pair_gap(r4["states"], r6["states"])):
                rows.append({"section": s["name"], "level": level, "c": c, "class": pf.classify(r6["states"][c]),
                             "dV d4-d6": g[0], "dA d4-d6": g[1]})
LEVEL_GAP_G = pd.DataFrame(rows)
for cls in EPS_G:
    rv = ra = np.nan
    if len(LEVEL_GAP_G):
        part = LEVEL_GAP_G[LEVEL_GAP_G["class"] == cls]
        m = part.groupby("level")[["dV d4-d6", "dA d4-d6"]].max()
        if {1, 2} <= set(m.index) and np.all(np.isfinite(m.to_numpy())) and (m.loc[1] > 0).all():
            rv, ra = float(m.loc[2, "dV d4-d6"] / m.loc[1, "dV d4-d6"]), float(m.loc[2, "dA d4-d6"] / m.loc[1, "dA d4-d6"])
    EPS_G[cls].update(R_V=rv, R_A=ra)


def tau(cls, level):
    # thresholds of a case: the reference's own error (level 2: times R(c) when R(c) > 1) + twice the stop tolerance
    e = EPS_G[cls]
    scale_v = max(1.0, e["R_V"]) if level == 2 and np.isfinite(e["R_V"]) else 1.0
    scale_a = max(1.0, e["R_A"]) if level == 2 and np.isfinite(e["R_A"]) else 1.0
    return e["eps_V"] * scale_v + 2 * TOL_SPEED, e["eps_A"] * scale_a + 2 * TOL_ATT


eps_table = pd.DataFrame([{"class": FR_G[c], "cases d6/d8": e["n"], "eps_V kt": e["eps_V"], "eps_A deg": e["eps_A"],
                           "borrowed": e["borrowed"], "max dV d4-d6 kt": e["max dV d4-d6"], "R_V": e["R_V"],
                           "R_A": e["R_A"], "tau_V L1": tau(c, 1)[0], "tau_A L1": tau(c, 1)[1], "tau_V L2": tau(c, 2)[0],
                           "tau_A L2": tau(c, 2)[1]} for c, e in EPS_G.items()])
mismatch = EPS_ROWS_G[EPS_ROWS_G["solved d6"] != EPS_ROWS_G["solved d8"]]
print(f"degree 6 vs 8, level 1, {len(D8_NAMES)} sections: {len(solved68)} conditions solved by both; largest "
      f"|dV| {EPS_ALL[0]:.5f} kt, attitude {EPS_ALL[1]:.5f} deg; solved by only one of the two: {len(mismatch)}")
if len(mismatch):
    display(mismatch[["section", "condition", "class", "solved d6", "solved d8"]])
eps_table.round(5)
"""))
    cells.append(md(r"""
### Le point fixe sur la grille

Comme en partie A, deux expériences, chacune avec les deux modèles de départ :

- **E1** : le VPP lit la prédiction de **niveau 1** du modèle, seuls des calculs de niveau 1 sont injectés ; toutes
  les sections ; comparée à la référence de niveau 1 ;
- **E2** : le VPP lit la prédiction de **haut niveau** (celle de COSA), les deux codes sont lancés à chaque
  équilibre ; les sections du niveau 2 ; comparée à la référence de niveau 2.

Toutes les conditions d'une section sont dans **un seul** point fixe (99 calculs par tour au plus, aux équilibres
résolus). Un groupe = une famille × un modèle × une expérience ; chaque groupe est gardé dès qu'il est fini.
"""))
    cells.append(code(r"""
MODEL_CACHE_G = {}


def model_g(src, which):
    # M1: the run's final model, its 6 effort co-krigings; M2: the same class on the start design, refitted
    if (src, which) not in MODEL_CACHE_G:
        r = RUN_G[src]
        if which == "M1":
            m = copy.copy(r.surrogate)
            m.models = [copy.deepcopy(x) for x in r.surrogate.models[:6]]
            m.x_lists = [x.copy() for x in r.surrogate.x_lists]
            m.y_lists = [y.copy() for y in r.surrogate.y_lists]
            m.n_models, m.n_threads = 6, 2
        else:
            m = TorsorCoKriging(r.surrogate.bounds, costs=r.surrogate.costs, seed=r.surrogate.seed, n_models=6,
                                n_threads=2, share_lengthscales=r.surrogate.share_lengthscales,
                                n_outputs=r.surrogate.n_outputs)
            for level in (1, 2):
                n = N_START_G[src][level]
                m.add(level, r.surrogate.x_lists[level - 1][:n], r.surrogate.y_lists[level - 1][:n])
            m.fit(refit=True)
        MODEL_CACHE_G[(src, which)] = m
    return MODEL_CACHE_G[(src, which)]


def experiment_g(exp, src, which, group):
    key = f"{exp}_{src}_{which}"

    def compute():
        started = time.perf_counter()
        base = model_g(src, which)
        fps = []
        for s in group:
            model = copy.deepcopy(base)
            model.n_threads = 2
            fps.append(pf.FixedPoint(f"{s['name']}|{which}", model, s["scores"], 1 if exp == "E1" else None,
                                     (1,) if exp == "E1" else (1, 2), refit=False, max_iter=MAX_ITER,
                                     tol_attitude=TOL_ATT, tol_speed=TOL_SPEED))
        LOG_G.log(f"{key}: {len(fps)} fixed points of {len(COND_G)} conditions")
        records = pf.run_fixed_points(fps, VPP_G.solve_many, run_codes_g(src, key), lambda m: LOG_G.log(f"{key}: {m}"))
        return {"records": records, "wall_s": time.perf_counter() - started}
    result = cached_g(key, compute)
    LOG_G.log(f"{key}: {result['wall_s'] / 60:.1f} min, statuses "
              f"{pd.Series([r['status'] for r in result['records']]).value_counts().to_dict()}")
    return result


EXP_G = {}
for src in RUNS_G:
    for which in ("M1", "M2"):
        group = [s for s in SECTIONS_G if s["source"] == src]
        if group:
            EXP_G[("E1", src, which)] = experiment_g("E1", src, which, group)
for src in RUNS_G:
    for which in ("M1", "M2"):
        group = [s for s in L2_G if s["source"] == src]
        if group:
            EXP_G[("E2", src, which)] = experiment_g("E2", src, which, group)
"""))
    cells.append(md(r"""
### Le cas où la référence n'a pas d'équilibre : relance depuis l'état du point fixe (pour G3)

Pour chaque cas où la référence échoue mais où le point fixe rend un état au dernier tour, le VPP est relancé sur la
surface de référence **en partant de cet état**.
"""))
    cells.append(code(r"""
EXP_LEVEL_G = {"E1": 1, "E2": 2}


def warm_checks():
    out = []
    for (exp, src, which), result in EXP_G.items():
        level = EXP_LEVEL_G[exp]
        for rec in result["records"]:
            name = rec["name"].split("|")[0]
            ref = REF_G[(name, level, DEG_REF)]
            last = rec["history"][-1]
            idx = [c for c in range(len(COND_G)) if not ref["states"][c]["success"] and last["states"][c]["success"]]
            if not idx:
                continue
            states = pf.solve_surface(VPP_G.vpp, ref["coefficients"], [COND_G[c] for c in idx],
                                      warm=[last["states"][c]["unknowns"] for c in idx])
            out += [{"exp": exp, "section": name, "model": which, "c": c, "warm_success": st["success"],
                     "warm_speed": st["speed"], "warm_attitude": st["attitude"],
                     "fp_speed": last["states"][c]["speed"], "fp_attitude": last["states"][c]["attitude"]}
                    for c, st in zip(idx, states)]
    return out


WARM_G = pd.DataFrame(cached_g("g3_warm_checks", warm_checks),
                      columns=["exp", "section", "model", "c", "warm_success", "warm_speed", "warm_attitude",
                               "fp_speed", "fp_attitude"])
LOG_G.log(f"part G: warm checks done ({len(WARM_G)} cases)")
for runner in RUNNER_G.values():
    runner.close()
print(f"{len(WARM_G)} cases where the reference has no equilibrium but the fixed point returns a state")
"""))
    cells.append(md(r"""
### Mesures : une ligne par cas

Pour chaque expérience, section, modèle et condition : classe de la référence et classe de l'état du point fixe au
dernier tour, écarts au tour 0 (le modèle seul) et au dernier tour, convergence de la condition, nombre de
changements d'ensemble actif d'un tour à l'autre, et la **distance aux données** du modèle de départ : distance du
point (section, attitude de référence), entrées ramenées à $[0, 1]$ par les bornes du modèle, au plus proche point de
ses données (tous niveaux). C'est la réponse à « à quelle distance de ses données le modèle riche travaille-t-il sur
cette grille ? ».
"""))
    cells.append(code(r"""
def unit_g(src, x):
    lo, hi = np.array(RUN_G[src].surrogate.bounds, dtype=float).T
    return (x - lo) / (hi - lo)


DATA_UNIT_G = {(src, m): unit_g(src, np.vstack([x[:N_START_G[src][l + 1]] if m == "M2" else x
                                               for l, x in enumerate(r.surrogate.x_lists)]))
               for src, r in RUN_G.items() for m in ("M1", "M2")}

rows = []
for (exp, src, which), result in EXP_G.items():
    level = EXP_LEVEL_G[exp]
    for rec in result["records"]:
        name = rec["name"].split("|")[0]
        ref = REF_G[(name, level, DEG_REF)]
        per = pf.condition_rounds(rec)
        first, last = rec["history"][0], rec["history"][-1]
        tv, ta = {}, {}
        for c in range(len(COND_G)):
            sr, s0, s1 = ref["states"][c], first["states"][c], last["states"][c]
            ok, ok0 = s1["success"] and sr["success"], s0["success"] and sr["success"]
            cls = pf.classify(sr)
            point = np.concatenate([SECTION_G[name]["scores"], sr["attitude"]]) if sr["success"] else None
            rows.append({
                "exp": exp, "level": level, "source": src, "section": name, "group": SECTION_G[name]["group"],
                "model": which, "c": c, "condition": COND_NAMES_G[c], "twa": COND_G[c][0], "tws": COND_G[c][1],
                "class": cls, "class_fp": pf.classify(s1), "solved_ref": sr["success"], "solved_fp": s1["success"],
                "solved_fp0": s0["success"], "V": s1["speed"] if s1["success"] else np.nan,
                **{f"{angle}_fp": s1["attitude"][k] if s1["success"] else np.nan
                   for k, angle in enumerate(("cant", "rake", "yaw"))},
                "Vref": sr["speed"] if sr["success"] else np.nan,
                "e0": s0["speed"] - sr["speed"] if ok0 else np.nan, "e": s1["speed"] - sr["speed"] if ok else np.nan,
                "att0": float(np.abs(s0["attitude"] - sr["attitude"]).max()) if ok0 else np.nan,
                "att": float(np.abs(s1["attitude"] - sr["attitude"]).max()) if ok else np.nan,
                "rounds_c": np.nan if per["rounds"][c] is None else per["rounds"][c],
                "set_changes": int(per["set_changes"][c]), "flips": int(per["success_flips"][c]),
                "fp_status": rec["status"], "fp_rounds": rec["n_rounds"],
                "dist_data": (float(np.min(np.linalg.norm(DATA_UNIT_G[(src, which)] - unit_g(src, point), axis=1)))
                              if point is not None else np.nan),
                "tau_V": tau(cls, level)[0] if cls in EPS_G else np.nan,
                "tau_A": tau(cls, level)[1] if cls in EPS_G else np.nan})
G_C = pd.DataFrame(rows)
G_C["converged_c"] = np.isfinite(G_C.rounds_c)
G_C["passes"] = (G_C.solved_fp & G_C.solved_ref & G_C.converged_c & (G_C.e.abs() <= G_C.tau_V)
                 & (G_C.att <= G_C.tau_A))
assert len(G_C) == len(COND_G) * sum(len(r["records"]) for r in EXP_G.values())
print(f"{len(G_C)} cases ({G_C.groupby(['exp', 'model']).size().to_dict()})")

train = {src: np.array(r.config["conditions"], dtype=float) for src, r in RUN_G.items()}
for src, t in train.items():
    inside = [(t[:, 0].min() <= a <= t[:, 0].max()) and (t[:, 1].min() <= s <= t[:, 1].max()) for a, s in COND_G]
    print(f"{src}: the run searched {len(t)} condition(s), TWA {t[:, 0].min():.0f}-{t[:, 0].max():.0f}, "
          f"TWS {t[:, 1].min():.1f}-{t[:, 1].max():.1f}: {sum(inside)}/{len(COND_G)} grid conditions inside that box")
dist = G_C[G_C.solved_ref].groupby(["source", "model"]).dist_data.describe()[["50%", "max"]]
print("distance of the reference equilibria to the data of the start model (unit box of the model):")
display(dist.round(3))
"""))
    cells.append(md(r"""
### 1. Convergence, par classe

Pour chaque classe, niveau et modèle : combien de cas ont convergé (la condition ne bouge plus), en combien de tours
(médiane, maximum), et combien de cas ont changé d'ensemble actif ou de succès d'un tour à l'autre. Puis les points
fixes de section qui n'ont pas convergé en 10 tours, avec la raison : quelles conditions bougeaient encore au dernier
tour, et de quelle classe elles sont.
"""))
    cells.append(code(r"""
def conv_summary(group):
    c = group[group.converged_c]
    return pd.Series({"cases": len(group), "converged": int(group.converged_c.sum()),
                      "rounds median": float(c.rounds_c.median()) if len(c) else np.nan,
                      "rounds max": float(c.rounds_c.max()) if len(c) else np.nan,
                      "active set changed": int((group.set_changes > 0).sum()), "success flipped": int((group.flips > 0).sum())})


conv_table = G_C.groupby(["class", "level", "model"]).apply(conv_summary, include_groups=False)
conv_table = conv_table.rename(index=FR_G, level=0)
display(conv_table)
fps_g = G_C.drop_duplicates(["exp", "section", "model"])[["exp", "section", "model", "fp_status", "fp_rounds"]]
print("fixed points of a section:", fps_g.groupby(["exp", "model"]).fp_status.value_counts().to_dict())
print("rounds of the converged ones:", fps_g[fps_g.fp_status == "converged"].groupby("exp").fp_rounds.value_counts()
      .sort_index().to_dict())
for r in fps_g[fps_g.fp_status != "converged"].itertuples():
    moving = G_C[(G_C.exp == r.exp) & (G_C.section == r.section) & (G_C.model == r.model) & ~G_C.converged_c]
    print(f"  {r.exp} {r.section} {r.model}: {r.fp_status} after {r.fp_rounds} rounds; still moving at the end: "
          f"{len(moving)} conditions, classes {moving['class'].map(FR_G).value_counts().to_dict()}, "
          f"success flips {int(moving.flips.sum())}, e.g. {moving.condition.head(4).tolist()}")
fig = go.Figure()
for cls in pf.CLASSES:
    part = G_C[(G_C["class"] == cls) & G_C.converged_c]
    if len(part):
        fig.add_trace(go.Histogram(x=part.rounds_c, name=FR_G[cls], marker_color=colors_g[cls], xbins=dict(size=1)))
fig.update_layout(template="plotly_white", barmode="stack", height=360, xaxis_title="tours jusqu'à la convergence de la condition",
                  yaxis_title="cas", title="Convergence par condition, toutes expériences")
fig.show()
"""))
    cells.append(md(r"""
### 2. Écarts de vitesse et d'attitude à la référence, par classe

Pour les cas résolus des deux côtés : le plus grand $|e_V|$ et $e_A$ au tour 0 (le modèle seul) et au dernier tour,
par classe, niveau et modèle, en face du seuil $\tau$ de la classe. La figure montre chaque cas (dernier tour, couleur
de sa classe ; gris : tour 0) ; l'échelle est logarithmique, les écarts nuls sont posés à $10^{-7}$.
"""))
    cells.append(code(r"""
def gap_summary(group):
    both = group[np.isfinite(group.e)]
    return pd.Series({"compared": len(both), "max |e0| kt": both.e0.abs().max(), "max |e| kt": both.e.abs().max(),
                      "mean e kt": both.e.mean(), "max att0 deg": both.att0.max(), "max att deg": both.att.max(),
                      "tau_V": group.tau_V.max(), "tau_A": group.tau_A.max(), "passes": int(group.passes.sum()),
                      "cases": len(group)})


gap_table = G_C.groupby(["class", "level", "model"]).apply(gap_summary, include_groups=False).rename(index=FR_G, level=0)
display(gap_table.round(5))
fig = make_subplots(rows=1, cols=2, subplot_titles=["|e_V| (nd)", "e_A (°)"])
order = [FR_G[c] for c in pf.CLASSES if c != "no equilibrium"]
for col, (now, before) in enumerate((("e", "e0"), ("att", "att0")), start=1):
    both = G_C[np.isfinite(G_C[now])]
    fig.add_trace(go.Box(x=both["class"].map(FR_G), y=np.maximum(both[before].abs(), 1e-7), name="tour 0 (modèle seul)",
                         marker_color="#bbbbbb", boxpoints="all", jitter=0.4, pointpos=0, line_width=0,
                         fillcolor="rgba(0,0,0,0)", showlegend=col == 1), row=1, col=col)
    fig.add_trace(go.Box(x=both["class"].map(FR_G), y=np.maximum(both[now].abs(), 1e-7), name="dernier tour",
                         marker_color="#1f77b4", boxpoints="all", jitter=0.4, pointpos=0, line_width=0,
                         fillcolor="rgba(0,0,0,0)", showlegend=col == 1), row=1, col=col)
    fig.update_yaxes(type="log", row=1, col=col)
    fig.update_xaxes(categoryorder="array", categoryarray=order, row=1, col=col)
fig.update_layout(template="plotly_white", height=460, boxmode="group",
                  title="Écart à la référence de degré 6 : le modèle seul, puis le point fixe")
fig.show()
by_dist = G_C[np.isfinite(G_C.e)].assign(far=lambda d: d.dist_data > d.dist_data.median())
print("median |e0| / |e| (kt) near and far from the start model's data (split at the median distance):",
      by_dist.groupby("far")[["e0", "e"]].agg(lambda v: v.abs().median()).round(5).to_dict())
"""))
    cells.append(md(r"""
### 3. Quand l'ensemble actif du point fixe n'est pas celui de la référence

Un écart de classe entre l'état final du point fixe et la référence veut dire que le point fixe a convergé vers un
équilibre d'une autre nature (par exemple une borne touchée d'un côté seulement). On compte ces cas par classe, et on
liste ceux qui ne passent pas le critère.
"""))
    cells.append(code(r"""
diff = G_C[G_C.solved_ref & G_C.solved_fp & (G_C["class"] != G_C.class_fp)]
print(f"{len(diff)} cases solved on both sides whose class differs from the reference's:")
if len(diff):
    display(pd.crosstab(diff["class"].map(FR_G), diff.class_fp.map(FR_G)))
fails = G_C[G_C["class"].isin(G1_CLASSES + G2_CLASSES) & ~G_C.passes]
print(f"{len(fails)} cases with an equilibrium that do not pass:")
fails[["exp", "section", "model", "condition", "class", "class_fp", "solved_fp", "converged_c", "e", "tau_V", "att",
       "tau_A", "set_changes", "flips"]].round(5).head(40)
"""))
    cells.append(md(r"""
### 3 bis. D'où viennent les cas qui ne passent pas ? (diagnostic, hors critère)

Un cas peut échouer parce que le point fixe se trompe, ou parce que la **référence de degré 6** se trompe plus, sur
cette section, que la borne $\varepsilon$ mesurée sur les 3 sections du degré 8. Deux mesures, qui ne changent pas le
verdict :

1. **les deux modèles de départ** : à la convergence, le modèle est égal au code à l'attitude d'équilibre, quel que soit
   le modèle de départ ; si M1 et M2 donnent la même limite (à la tolérance d'arrêt près) alors que les deux s'écartent
   de la référence, l'écart vient de la référence ou des codes, pas du modèle ;
2. **une référence de degré 8** ($9^3 = 729$ calculs de niveau 1) sur chaque section qui porte un cas en échec, en plus
   des 3 sections du contrôle : l'écart du point fixe à cette référence plus fine.
"""))
    cells.append(code(r"""
extra_d8 = sorted(set(fails[fails.level == 1].section) - set(D8_NAMES))
if (fails.level == 2).any():
    print("level-2 cases fail too: no degree-8 reference at level 2 here (too costly)")
for name in extra_d8:
    REF_G[(name, 1, DEG_CHECK)] = reference_g(SECTION_G[name], 1, DEG_CHECK)
for runner in RUNNER_G.values():
    runner.close()
print("degree-8 references at level 1:", sorted(n for (n, l, d) in REF_G if l == 1 and d == DEG_CHECK),
      f"(added for this diagnostic: {extra_d8 or 'none'})")

ANG = ["cant_fp", "rake_fp", "yaw_fp"]
lim = G_C[G_C.solved_fp & G_C.converged_c].set_index(["exp", "section", "c", "model"])[["V"] + ANG].unstack("model")
lim = lim.dropna()
agree_v = (lim[("V", "M1")] - lim[("V", "M2")]).abs()
agree_a = pd.concat([(lim[(a, "M1")] - lim[(a, "M2")]).abs() for a in ANG], axis=1).max(axis=1)


def vs_d8(r):
    ref8 = REF_G.get((r.section, r.level, DEG_CHECK))
    if ref8 is None or not (r.solved_fp and ref8["states"][r.c]["success"]):
        return pd.Series({"e vs d8": np.nan, "att vs d8": np.nan})
    s8 = ref8["states"][r.c]
    return pd.Series({"e vs d8": r.V - s8["speed"],
                      "att vs d8": float(np.abs(np.array([r.cant_fp, r.rake_fp, r.yaw_fp]) - s8["attitude"]).max())})


diag_g = fails.join(fails.apply(vs_d8, axis=1).reindex(columns=["e vs d8", "att vs d8"]))
diag_g["|V M1 - V M2|"] = [agree_v.get((r.exp, r.section, r.c), np.nan) for r in diag_g.itertuples()]
diag_g["att M1 - M2"] = [agree_a.get((r.exp, r.section, r.c), np.nan) for r in diag_g.itertuples()]
print(f"all converged cases solved from both models ({len(lim)}): largest |V(M1) - V(M2)| {agree_v.max():.5f} kt, "
      f"median {agree_v.median():.6f} kt; largest attitude difference {agree_a.max():.5f} deg")
print(f"failing cases ({len(diag_g)}): largest |e| vs degree 6 {diag_g.e.abs().max():.5f} kt, vs degree 8 "
      f"{diag_g['e vs d8'].abs().max():.5f} kt; largest attitude gap vs degree 6 {diag_g.att.max():.5f} deg, vs degree 8 "
      f"{diag_g['att vs d8'].max():.5f} deg")
with8 = G_C[G_C.level == 1].copy()
with8 = with8[with8.section.isin([n for (n, l, d) in REF_G if l == 1 and d == DEG_CHECK])]
with8 = with8.join(with8.apply(vs_d8, axis=1).reindex(columns=["e vs d8", "att vs d8"]))
by8 = with8[np.isfinite(with8["e vs d8"])].groupby("class").agg(
    cases=("e", "size"), max_e_d6=("e", lambda v: v.abs().max()), max_e_d8=("e vs d8", lambda v: v.abs().max()),
    max_att_d6=("att", "max"), max_att_d8=("att vs d8", "max")).rename(index=FR_G)
print("level 1, every section with a degree-8 reference: largest gaps of the fixed point to degree 6 and to degree 8")
display(by8.round(5))
diag_g[["exp", "section", "model", "condition", "class", "e", "e vs d8", "att", "att vs d8", "|V M1 - V M2|",
        "att M1 - M2"]].round(5)
"""))
    cells.append(md(r"""
### 4. Les cas sans équilibre de référence (G3)

Ce que rend le point fixe là où la référence n'a pas d'équilibre : un échec signalé, une condition non convergée, ou
un état convergé — vérifié par la relance depuis cet état sur la surface de référence.
"""))
    cells.append(code(r"""
none = G_C[G_C["class"] == "no equilibrium"].copy()
none = none.merge(WARM_G, how="left", on=["exp", "section", "model", "c"])
tau_max = {level: max(tau(c, level)[0] for c in EPS_G) for level in (1, 2)}
taua_max = {level: max(tau(c, level)[1] for c in EPS_G) for level in (1, 2)}


def g3_kind(r):
    if not r.solved_fp:
        return "(a) failure reported"
    if not r.converged_c:
        return "(b) not converged (reported)"
    same = (r.warm_success == True and abs(r.warm_speed - r.fp_speed) <= tau_max[r.level]  # noqa: E712 (NaN: False)
            and float(np.abs(np.asarray(r.warm_attitude) - np.asarray(r.fp_attitude)).max()) <= taua_max[r.level])
    return "(c) equilibrium exists, missed by the reference" if same else "(c) SILENT WRONG VALUE"


none["kind"] = [g3_kind(r) for r in none.itertuples()] if len(none) else []
print(f"{len(none)} cases without a reference equilibrium")
if len(none):
    display(none.groupby(["level", "model", "kind"]).size().unstack("kind").fillna(0).astype(int))
    print("where they are (TWA x TWS, all sections):", none.groupby(["twa", "tws"]).size().to_dict())
    shown_none = none[none.kind.str.startswith("(c)")]
    if len(shown_none):
        display(shown_none[["exp", "section", "model", "condition", "kind", "V", "warm_success", "warm_speed"]].round(4))
"""))
    cells.append(md(r"""
### 5. Coût : point fixe contre surface complète

Par point fixe de section : calculs de codes et secondes de calcul (somme des temps des calculs) pour ses 99
conditions, contre la surface complète de degré 6 (343 calculs par niveau, valable pour toutes les conditions). Le
temps du VPP (dans ce noyau) est donné à part.
"""))
    cells.append(code(r"""
rows = []
for (exp, src, which), result in EXP_G.items():
    for rec in result["records"]:
        runs = {l: sum(len(h["x"]) for h in rec["history"] if "x" in h) for l in rec["inject_levels"]}
        sec = {l: sum(float(h["code_s"][l].sum()) for h in rec["history"] if "code_s" in h) for l in rec["inject_levels"]}
        rows.append({"exp": exp, "model": which, "section": rec["name"].split("|")[0], "status": rec["status"],
                     "rounds": rec["n_rounds"], "runs L1": runs.get(1, 0), "runs L2": runs.get(2, 0),
                     "code s L1": sec.get(1, 0.0), "code s L2": sec.get(2, 0.0),
                     "VPP s": sum(h["solve_s"] for h in rec["history"]), "size end": rec["sizes_end"]})
COST_G = pd.DataFrame(rows)
full = pd.DataFrame([{"level": l, "runs": len(r["x"]), "code s": float(np.sum(r["seconds"]))}
                     for (n, l, d), r in REF_G.items() if d == DEG_REF])
display(COST_G.groupby(["exp", "model"])[["rounds", "runs L1", "runs L2", "code s L1", "code s L2", "VPP s"]].mean().round(1))
print("full surface, degree", DEG_REF, ":", full.groupby("level")[["runs", "code s"]].mean().round(1).to_dict("index"))
print("wall time of the groups:", {"_".join(k): f"{v['wall_s'] / 60:.1f} min" for k, v in EXP_G.items()})
"""))
    cells.append(md(r"""
### Verdicts

Les critères sont ceux écrits en tête de cette partie, appliqués à tous les cas.
"""))
    cells.append(code(r"""
ORDER_G = {"tenue": 0, "partielle": 1, "non tenue": 2}

g1 = G_C[G_C["class"].isin(G1_CLASSES)]
g1_both = g1[np.isfinite(g1.e)]
g1_share = float(g1.passes.mean()) if len(g1) else np.nan
if len(g1) and g1.passes.all():
    v_g1 = "tenue"
elif len(g1) and g1_share >= 0.95 and (g1_both.e.abs() <= 0.002).all():
    v_g1 = "partielle"
else:
    v_g1 = "non tenue"
per_class = "; ".join(f"{FR_G[c]} {int(p.passes.sum())}/{len(p)}, max |e_V| {p.e.abs().max():.4f} nd, max e_A "
                      f"{p.att.max():.4f}°" for c, p in g1.groupby("class"))
n_g1 = (f"{int(g1.passes.sum())}/{len(g1)} cas passent ({100 * g1_share:.1f} %), max |e_V| {g1_both.e.abs().max():.4f} nd "
        f"sur {len(g1_both)} cas résolus des deux côtés ; par classe : {per_class}")

g2_verdicts, g2_numbers = {}, []
for cls in G2_CLASSES:
    p = G_C[G_C["class"] == cls]
    if not len(p):
        g2_verdicts[cls] = "non mesurée"
        g2_numbers.append(f"{FR_G[cls]} : aucun cas")
        continue
    both = p[np.isfinite(p.e)]
    if p.passes.all():
        g2_verdicts[cls] = "tenue"
    elif (p.solved_fp & p.converged_c).all() and len(both) == len(p) and (both.e.abs() <= 0.002).all() \
            and (both.att <= 0.01).all():
        g2_verdicts[cls] = "partielle"
    else:
        g2_verdicts[cls] = "non tenue"
    g2_numbers.append(f"{FR_G[cls]} : {g2_verdicts[cls]}, {int(p.passes.sum())}/{len(p)} passent, biais moyen "
                      f"{both.e.mean():+.4f} nd, max |e_V| {both.e.abs().max():.4f} nd, max e_A {both.att.max():.4f}°, "
                      f"{int((~p.solved_fp).sum())} non résolus, {int((~p.converged_c).sum())} non convergés")
measured = [v for v in g2_verdicts.values() if v != "non mesurée"]
if not measured:
    v_g2 = "non tenue"
else:
    v_g2 = max(measured, key=ORDER_G.get)
    if len(measured) < len(G2_CLASSES) and v_g2 == "tenue":
        v_g2 = "partielle"                           # a class never met: the promise is only partly checked

silent = int((none.kind == "(c) SILENT WRONG VALUE").sum()) if len(none) else 0
v_g3 = "tenue" if len(none) and silent == 0 else "non tenue"
n_g3 = (f"{len(none)} cas sans équilibre de référence : " + (", ".join(f"{k} {v}" for k, v in none.kind.value_counts().items())
                                                           if len(none) else "aucun (non mesurée)"))
set_verdict("G1", v_g1, f"tous les cas passent (tenue), ≥ 95 % et |e_V| ≤ 0,002 nd partout (partielle) : {n_g1}")
set_verdict("G2", v_g2, "par classe : pas de biais au-delà de τ (tenue), biais ≤ 0,002 nd et ≤ 0,01° (partielle) : "
                        + " ; ".join(g2_numbers))
set_verdict("G3", v_g3, f"aucune valeur fausse rendue en silence (tenue) : {n_g3}")
for key in ("G1", "G2", "G3"):
    print(key, "->", VERDICTS[key][0], "|", VERDICTS[key][1])
"""))
    cells.append(md(r"""
### Lecture

(exécution du 19/12 ; à une ré-exécution, les tableaux font foi)

- **La grille contient toutes les classes.** Sur les références de degré 6 (11 sections au niveau 1, 5 au niveau 2,
  99 conditions) : 823 cas *normaux*, 24 *rapides*, 216 au *plafond de gîte*, 110 sur la *borne de vitesse*, 34 avec
  le safran sur sa borne (*autre borne*), 186 avec une *inconnue libre*, 188 *sans équilibre*, mais seulement 3 avec une
  *attitude sur sa borne* (le yaw à +6°, sur deux sections du domaine libre, vers 155°). Cette dernière classe est donc
  mesurée sur très peu de cas.
- **L'erreur propre de la référence** (degré 6 contre 8, 276 conditions sur 3 sections) : au plus 0,0026 nd et 0,008°.
  Les rapports $R(c)$ entre niveaux sont sous 1 sauf pour la borne de vitesse (où l'écart de vitesse est nul) : les
  seuils du niveau 2 sont ceux du niveau 1.
- **Convergence (P1 de la partie A, rejugée)** : les 32 points fixes de section convergent, en 2 à 4 tours au niveau 1
  et 2 à 6 tours au niveau 2 ; chaque condition converge en 2 tours en médiane, y compris les inconnues libres et les
  bornes. Les changements d'ensemble actif d'un tour à l'autre sont rares (quelques cas) et n'empêchent pas la
  convergence ; les conditions sans équilibre restent en échec dès le premier tour (au plus 2 cas de bascule de succès
  par classe, niveau et modèle). Avec la règle de la partie A (tous en 5 tours au plus), P1 serait *partielle* (un point fixe de
  niveau 2 en 6 tours).
- **G1, non tenue au critère écrit** : 2382 cas sur 2414 passent (98,7 %) ; tous les cas du niveau 2 passent (au plus
  0,0018 nd) ; les 32 cas en échec sont au niveau 1, sur 4 sections, et l'écart le plus grand est 0,0041 nd (au-dessus
  du repère de 0,002 nd, d'où *non tenue* et pas *partielle*). Le modèle seul se trompait jusqu'à 0,73 nd en conditions
  normales et 1,56 nd au plafond de gîte (un autre équilibre) ; le point fixe ramène tout sous 0,0041 nd.
- **D'où viennent les échecs (diagnostic 3 bis, hors critère)** : les limites partant de M1 et de M2 sont les mêmes
  (écart médian 0,00002 nd) : le modèle de départ n'y est pour rien. Contre une référence de degré 8 sur les sections
  en cause, les écarts de la section `convexe:local1_0` à 120° tombent de 0,0041 à 0,0017 nd : sa référence de degré 6
  se trompe plus que la borne $\varepsilon$ mesurée sur 3 autres sections. Pour les cas du safran en butée
  (150°/18 nd), les degrés 6 et 8 ne sont pas d'accord entre eux et l'écart grandit (0,0013 nd, 0,010°) : ces cas
  restent indécis. Le critère est laissé tel quel ; la limite à retenir est que $\varepsilon$, mesuré sur 3 sections,
  ne borne pas l'erreur de la référence partout.
- **G2, tenue** : les 372 cas à inconnue libre passent tous (biais moyen nul à $10^{-5}$ nd près, au plus 0,0002 nd et
  0,0065°) ; le biais du second ordre attendu n'est pas visible à cette précision. Les 6 cas à attitude en butée
  passent aussi, mais c'est un échantillon très mince (3 situations de référence).
- **G3, tenue** : dans les 376 cas sans équilibre de référence (petit temps sous le vent, vent arrière fort au-delà de
  135°), le point fixe signale toujours l'échec ; il ne rend aucune valeur. La relance depuis son état n'a donc jamais
  servi.
- **Loin des données** : le modèle riche du domaine libre n'a vu qu'une condition (aucune condition de la grille n'est
  dans sa boîte d'entraînement), celui du domaine convexe 15 conditions sur 99. L'erreur du modèle seul croît avec la
  distance aux données (médiane 0,0014 contre 0,0043 nd), celle du point fixe non (0,00009 contre 0,00008 nd).
- **Coût** : pour 99 conditions, le point fixe fait 206 à 268 calculs de niveau 1 et 283 à 384 de niveau 2 par section,
  contre 343 pour la surface complète de degré 6 ; au niveau 2 il coûte donc à peu près autant que la surface complète
  (1586 à 2221 s de codes contre 1996 s), alors que la surface sert à toutes les conditions. Avec 9 conditions (partie
  A) le point fixe était bien moins cher ; ce rapport dépend du nombre de conditions.
"""))
    cells.append(md(r"""
### Limites

- **Foil rigide** partout.
- **La référence n'est pas la vérité des codes** : un polynôme de degré 6 par angle. Son erreur est bornée par le
  degré 8 seulement sur 3 sections au niveau 1 ; au niveau 2 elle est transportée par le rapport $R(c)$ des écarts
  degrés 4 / 6, une hypothèse (la décroissance de l'erreur avec le degré est supposée la même aux deux niveaux).
- **Classes rares** : une classe avec moins de 3 cas sur les sections du degré 8 prend une borne empruntée (ici la
  borne d'attitude, 3 situations de référence en tout : G2 n'y est vérifiée que sur 6 cas).
- **La borne $\varepsilon$ ne vaut pas partout** : mesurée sur 3 sections, elle est dépassée par l'erreur de la
  référence sur au moins une autre (diagnostic 3 bis) ; le degré 8 lui-même n'est pas la vérité des codes, et sur les
  cas du safran en butée les degrés 6 et 8 ne s'accordent pas.
- **Niveau 2** : aucun cas en échec, mais sa référence n'a pas de contrôle de degré 8.
- **Échantillon** : 11 sections de deux domaines, 99 conditions, 2 modèles de départ ; 5 sections au niveau 2.
- **Modèles riches** : celui du domaine libre n'a été entraîné que sur une condition ; celui du domaine convexe sur 32
  conditions de près et de travers. La distance aux données est mesurée, pas contrôlée.
- **VPP** : départ à froid, un équilibre par vent ; un équilibre manqué par la référence n'est vu que s'il est trouvé
  par le point fixe (relance depuis son état).
- **Tolérance d'arrêt** : le critère porte sur le dernier déplacement (facteur $|f|/(1-|f|)$ de la partie A).
"""))
    cells.append(code(r"""
for runner in RUNNER_G.values():
    runner.close()
VPP_G.close()
LOG_G.log("part G: end")
"""))
    return cells


# -------------------------------------------------------------------------------------------------------------------
def part_consolidation():
    cells = []
    cells.append(md(r"""
## Partie H — Le point fixe, consolidé : la référence, le niveau 1 seul, le coût

**Pourquoi cette partie.** Trois questions restent ouvertes après les parties A et G.

1. **H1.** En partie G, 32 cas de niveau 1 sur 2414 dépassent le critère de G1 (jusqu'à 0,0041 nd pour un seuil
   d'environ 0,0028 nd). Le diagnostic de G laissait penser que c'est la **référence** (le polynôme de degré 6 qui
   interpole les codes) qui se trompe, pas le point fixe. On le tranche ici en montant le degré de la référence
   jusqu'à ce qu'elle-même ne bouge plus.
2. **H2.** Dans la boucle (`loop_v2`), la règle du niveau a jusqu'ici **toujours** choisi le niveau 1 : une section
   est alors jugée par la prédiction de **haut niveau** du modèle, après des calculs de **niveau 1 seulement** à son
   équilibre. La partie A n'a validé que le point fixe avec les deux niveaux. On mesure ce que vaut le niveau 1 seul,
   contre la vérité de niveau 2 de la carte de vérité.
3. **H3.** Le point fixe coûte des calculs à chaque condition de vent ; la surface complète coûte une grille fixe,
   valable pour toutes les conditions. On écrit le modèle de coût le plus simple des deux, à partir des comptes
   mesurés, et on en tire le nombre de conditions où ils coûtent autant. **Aucun choix n'est fait ici** : un tableau
   d'options chiffrées.

En annexe : pourquoi 12 des 1878 points fixes du banc analytique (partie E) ont atteint le plafond de 10 tours.

**Foil rigide**, comme tout ce notebook. Le point fixe est celui des parties A et G (`point_fixe.FixedPoint`,
tolérances $10^{-3}$° et $10^{-4}$ nd, 10 tours au plus, conditionnement sans réajustement).
"""))
    cells.append(md(r"""
### Vocabulaire nouveau (le reste est défini en parties A, D et G)

- **Degré d'une référence** $n$ : le polynôme de degré $n$ par angle qui passe par le code aux $(n+1)^3$ nœuds de
  Chebyshev de la boîte d'attitudes. Monter le degré resserre les nœuds ; si les efforts sont des fonctions lisses de
  l'attitude, l'écart entre deux degrés successifs décroît vite (convergence de l'interpolation de Chebyshev).
- **Pas de degré** $\Delta_n = |V_n - V_{n-2}|$ : de combien la vitesse d'équilibre bouge quand on passe du degré
  $n - 2$ au degré $n$ (de même $\Delta_{A,n}$ pour l'attitude, le plus grand des trois angles).
- **Référence convergée** (pour un cas) : le dernier pas de degré est petit et ne grandit plus (critère chiffré
  ci-dessous). Son erreur est alors bornée par ce dernier pas.
- **Erreur de la référence au point** $\delta_n$ : au dernier calcul du point fixe on connaît le code $F_\text{code}(a^*)$
  à l'attitude d'équilibre $a^*$ ; la surface de degré $n$ y vaut $F_n(a^*)$. Traduit en vitesse avec les
  sensibilités exactes du VPP $\partial V / \partial C$ à l'équilibre de cette surface :
  $\delta_n = \partial V/\partial C \cdot (F_\text{code}(a^*) - F_n(a^*))$. Si le point fixe donne la vitesse des codes,
  son écart à la référence vaut $\delta_n$ (partie A, section 2 bis).
- **Vérité de niveau 2** (H2) : pour une section de la carte de vérité, le VPP résolu sur la surface de degré 4 du code
  de niveau 2 (AVL × XFOIL), aux 9 conditions de `profile_v5`. Ce n'est pas un point fixe : la carte calcule des
  surfaces complètes. Son erreur propre est celle d'une surface de degré 4 (mesurée en partie G).
- **Trois façons de juger une section** (H2) : **(a)** le modèle seul (VPP sur la prédiction de haut niveau, aucun
  calcul) ; **(b)** le point fixe avec des calculs de **niveau 1 seulement**, le VPP lisant toujours la prédiction de
  haut niveau (ce que fait la boucle quand la règle choisit le niveau 1) ; **(c)** le point fixe avec les calculs des
  **deux niveaux** à chaque équilibre.
- **Gain** : vitesse de la section moins vitesse de la **titulaire** du run (sa meilleure section), toutes deux jugées
  de la même façon ; en (b) et (c) la titulaire est résolue sur le modèle mis à jour, comme à l'étape 7 de la boucle.
- **Paire résolue** : deux sections dont les gains vrais diffèrent de plus de 0,005 nd ; **paire serrée** : entre
  0,005 et 0,05 nd.
"""))
    cells.append(md(r"""
### Les promesses et leurs critères, écrits avant la mesure

**H1** : *là où G1 échoue, l'écart restant est celui de la référence, pas du point fixe.* Cas jugés : les **32 cas
en échec de G1** (niveau 1), et **tous les cas de niveau 1 de la classe « autre borne »** (safran en butée) sur les
mêmes sections, où les degrés 6 et 8 ne s'accordaient pas. Sur les 6 sections qui ont une référence de degré 8 en
partie G (dont les 4 sections de ces cas), la référence de niveau 1 est calculée aux degrés 10 et 12, et 14 sur les 4
sections en échec (un calcul de niveau 1 coûte 0,27 s). Pour un cas, $n^*$ est le plus haut degré où le VPP trouve un
équilibre.

- La **référence est convergée** pour ce cas si $\Delta_{n^*} \le 5 \times 10^{-4}$ nd (un quart du gain minimal de
  COSA), $\Delta_{n^*} \le \Delta_{n^*-2} + 2 \times 10^{-5}$ nd (le pas ne grandit plus, à l'arrondi du solveur près)
  et $\Delta_{A,n^*} \le 5 \times 10^{-3}$° ; son erreur est bornée par $\Delta_{n^*}$ (borne prudente : pour une
  convergence géométrique, l'erreur du degré $n^*$ est plus petite que son dernier pas).
- Le **cas passe** si $|V_\text{point fixe} - V_{n^*}| \le \Delta_{n^*} + 2 \times 10^{-4}$ nd et l'écart d'attitude
  $\le \Delta_{A,n^*} + 2 \times 10^{-3}$° (erreur de la référence + deux fois la tolérance d'arrêt, la règle de G).
- *Tenue* si tous les cas jugés ont une référence convergée et passent ; *partielle* si tous les cas à référence
  convergée passent mais que la référence ne converge pas pour certains (la raison est donnée) ; *non tenue* si un cas
  à référence convergée ne passe pas. Le verdict de G1 n'est pas modifié : H1 est une ligne nouvelle.

**H2** : *un point fixe de niveau 1 seul suffit pour classer les sections.* Mesure principale : la condition du run
(80°, 10,5 nd), modèle riche M1, cas (b). On compare les gains prédits aux gains vrais (vérité de niveau 2) sur toutes
les **paires serrées** de sections : une paire est bien classée si le signe de la différence des gains prédits est
celui de la différence des gains vrais.

- Pourquoi les paires serrées : sous 0,005 nd la vérité elle-même ne sait pas classer la paire (son erreur propre,
  une surface de degré 4, va jusqu'à 0,0036 nd par condition, partie G) ; au-dessus de 0,05 nd (25 fois le gain
  minimal de COSA) n'importe quelle méthode classe juste (l'erreur du modèle seul est d'environ 0,02 nd, partie D).
  C'est entre les deux que le classement décide.
- *Tenue* si au moins 90 % des paires serrées sont bien classées ; *partielle* si au moins 75 % ; *non tenue* sinon.
  Il faut au moins 30 paires serrées, sinon « non mesurée ».
- Ce critère a été écrit **après un essai de la chaîne sur 2 sections** (contrôle, qui a montré qu'en (b) l'erreur de
  vitesse peut être bien plus grande qu'en (a)) et **avant** le calcul de toutes les sections ; il n'a pas été
  changé ensuite.

Mesures à côté du verdict (sans critère) : l'erreur de vitesse et de gain en (a), (b), (c), avec M1 et avec M2 (le
modèle du plan de départ seul) ; en fonction de la distance aux données de niveau 2 ; la couverture de l'erreur de
(b) par l'écart-type annoncé ; la corrélation de rang (Spearman) des gains ; le contrôle que (c) redonne la vérité à
l'erreur de la surface de degré 4 près ; et les 9 conditions sur un sous-ensemble.

**H3** : *un modèle de coût simple prédit le nombre de calculs du point fixe.* Modèle, par niveau : calculs d'un point
fixe $= \rho(C) \times C_s$, où $C_s$ est le nombre de conditions résolues et $\rho(C) = a + b \log_{10} C$ le nombre
moyen de calculs par condition (en pratique, le nombre de tours : chaque tour relance toutes les conditions résolues,
jusqu'à ce que la dernière ne bouge plus ; plus il y a de conditions, plus la dernière tarde). $a$ et $b$ sont ajustés
sur les médianes mesurées à $C = 1$ (H2) et $C = 99$ (partie G), puis le modèle **prédit** la médiane à $C = 9$
(partie A et H2), qu'il n'a pas vue. *Tenue* si l'erreur de prédiction est sous 20 % pour les deux sortes de point
fixe (niveau 1 seul, et niveaux 1 + 2) ; *partielle* pour une seule ; *non tenue* sinon. Le point d'équilibre des coûts
est ensuite donné avec son incertitude, sans recommandation.
"""))
    cells.append(code(r"""
import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import spearmanr
from src.operating_profile import OperatingProfile
from src.section_speed import effort_lengthscales, nearest_data_distance, section_lengthscales
import point_fixe as pf

for name in ("G_C", "REF_G", "EXP_G", "COND_G", "COND_NAMES_G", "SECTION_G", "BOX_G", "FR_G", "G1_CLASSES",
             "LEVEL_GAP_G", "RUN_G"):
    assert name in globals(), f"part H reads part G's {name}: execute part G first"
HERE_H = Path(r"__HERE__")
COSA_H = HERE_H.parents[1] / "cosa"
WORK_H = Path(r"__WORK__") / "work_lot_H"
RES_H = WORK_H / "results"
TOL_SPEED_H, TOL_ATT_H, MIN_GAIN_H = 1e-4, 1e-3, 0.002


def read_h(name):
    # a result of work_lot_H/compute_lot_H.py (launched by work_lot_H/launch_lot_H.ps1), read back
    return pickle.loads((RES_H / f"{name}.pkl").read_bytes())


status_h = (WORK_H / "status.txt").read_text(encoding="utf-8-sig") if (WORK_H / "status.txt").exists() else ""
print("computation log (work_lot_H/status.txt):\n" + status_h)
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### H1. La référence de niveau 1 aux degrés 10, 12 et 14

Pour chaque section et chaque condition de la grille de G (99 conditions) : la vitesse d'équilibre de la référence à
chaque degré, puis les pas de degré $\Delta_n$. Les degrés 6 et 8 sont ceux de la partie G (relus) ; les degrés 10,
12 et 14 sont calculés par `work_lot_H/compute_lot_H.py h1` (mêmes nœuds, même interpolation, même VPP, avec les
sensibilités exactes $\partial V/\partial C$ en plus). Première vérification : le VPP refait ici sur la surface de
degré 6 redonne exactement les équilibres de la partie G.
"""))
    cells.append(code(r"""
H1_NAMES = ["convexe:current", "convexe:incumbent", "convexe:local1_0", "libre:current", "libre:best_ref_1cond",
            "libre:sobol_0000697"]
DEG_H = [6, 8, 10, 12, 14]


def h1_states(name, degree):
    # VPP states (99 conditions) with sensitivities on the level-1 surface of that degree; None if not computed
    src, i = name.split(":")
    path = RES_H / f"h1_{src}_{i}_L1_d{degree}_states.pkl"
    if not path.exists():
        return None
    return [{k: (v if k == "unknowns" else v[0]) for k, v in s.items()} for s in pickle.loads(path.read_bytes())]


@lru_cache(maxsize=None)
def h1_coefficients(name, degree):
    if degree in (6, 8):
        return REF_G[(name, 1, degree)]["coefficients"]
    src, i = name.split(":")
    path = RES_H / f"h1_{src}_{i}_L1_d{degree}.pkl"
    return pickle.loads(path.read_bytes())["coefficients"] if path.exists() else None


ST_H1 = {(n, d): h1_states(n, d) for n in H1_NAMES for d in DEG_H}
for n in H1_NAMES:
    for d in (6, 8):
        ref, again = REF_G[(n, 1, d)]["states"], ST_H1[(n, d)]
        assert [s["success"] for s in ref] == [bool(s["success"]) for s in again]
        assert max(abs(a["speed"] - b["speed"]) for a, b in zip(ref, again) if a["success"]) < 1e-9
surfaces_h1 = {}
for n in H1_NAMES:
    for d in (10, 12, 14):
        src, i = n.split(":")
        path = RES_H / f"h1_{src}_{i}_L1_d{d}.pkl"
        if path.exists():
            s = pickle.loads(path.read_bytes())
            assert np.allclose(s["x"][0, :10], SECTION_G[n]["scores"], rtol=0, atol=1e-12)
            surfaces_h1[(n, d)] = {"runs": len(s["x"]), "failed": s["n_failed"], "code s": float(np.sum(s["seconds"]))}
print("degree 6 and 8 re-solved here: same equilibria as part G (max |dV| < 1e-9 kt)")
display(pd.DataFrame(surfaces_h1).T.rename_axis(["section", "degree"]))

rows, ATT_H1 = [], {}
for n in H1_NAMES:
    ref6 = REF_G[(n, 1, 6)]["states"]
    for d in DEG_H:
        st = ST_H1[(n, d)]
        ATT_H1[(n, d)] = (np.array([s["attitude"] if s["success"] else np.full(3, np.nan) for s in st])
                          if st is not None else np.full((len(COND_G), 3), np.nan))
    for c in range(len(COND_G)):
        row = {"section": n, "c": c, "condition": COND_NAMES_G[c], "twa": COND_G[c][0], "tws": COND_G[c][1],
               "class": pf.classify(ref6[c])}
        for d in DEG_H:
            st = ST_H1[(n, d)]
            row[f"V{d}"] = st[c]["speed"] if st is not None and st[c]["success"] else np.nan
        rows.append(row)
H1R = pd.DataFrame(rows)
for d in DEG_H[1:]:
    H1R[f"D{d}"] = (H1R[f"V{d}"] - H1R[f"V{d - 2}"]).abs()
    H1R[f"DA{d}"] = [float(np.max(np.abs(ATT_H1[(r.section, d)][r.c] - ATT_H1[(r.section, d - 2)][r.c])))
                     for r in H1R.itertuples()]


def converged_ref(r):
    # highest degree with an equilibrium, its last two steps, and the convergence test written above
    ds = [d for d in DEG_H if np.isfinite(r[f"V{d}"])]
    top = max(ds) if ds else None
    if top is None or top - 2 not in ds or top - 4 not in ds:
        return pd.Series({"n_star": top, "D_last": np.nan, "D_prev": np.nan, "DA_last": np.nan, "ref_converged": False})
    last, prev, last_a = r[f"D{top}"], r[f"D{top - 2}"], r[f"DA{top}"]
    ok = last <= 5e-4 and last <= prev + 2e-5 and last_a <= 5e-3
    return pd.Series({"n_star": top, "D_last": last, "D_prev": prev, "DA_last": last_a, "ref_converged": bool(ok)})


H1R = H1R.join(H1R.apply(converged_ref, axis=1))
steps = H1R.groupby("class")[[f"D{d}" for d in DEG_H[1:]]].max().rename(index=FR_G)
print("largest step of degree per class (kt), over the cases solved at both degrees (degree 14: 4 sections only):")
display(steps.round(5))
print("cases with a converged reference:", int(H1R.ref_converged.sum()), "of", len(H1R),
      "| highest degree per case:", H1R.n_star.value_counts().to_dict())
"""))
    cells.append(md(r"""
**Le point fixe contre la référence convergée.** Pour chaque cas des 6 sections (expérience E1 de la partie G :
niveau 1, modèles M1 et M2), l'écart du point fixe à la référence du plus haut degré, $e^* = V_\text{point fixe} -
V_{n^*}$, et le test écrit plus haut. À côté, l'erreur de la référence au point, $\delta_6$ et $\delta_{n^*}$, calculée
avec le **dernier calcul de code du point fixe** (son attitude, ses 6 efforts).
"""))
    cells.append(code(r"""
def last_code_round(name, model, c):
    # attitude and level-1 efforts of the last code run of condition c in the E1 fixed point of part G
    src = name.split(":")[0]
    rec = next(r for r in EXP_G[("E1", src, model)]["records"] if r["name"] == f"{name}|{model}")
    entry = rec["history"][-2]
    if not entry["success"][c]:
        return None, None
    row = int(entry["success"][:c].sum())
    return entry["x"][row, -3:], entry["y"][1][row, :6]


def delta_ref(name, degree, a_star, f_code, c):
    st = ST_H1[(name, degree)]
    if st is None or not st[c]["success"]:
        return np.nan
    coef = h1_coefficients(name, degree)
    return float(st[c]["gradient"] @ (f_code - pf.surface_values(coef, BOX_G, a_star)[0]))


cases_h1 = G_C[(G_C.exp == "E1") & G_C.section.isin(H1_NAMES)].merge(
    H1R[["section", "c", "n_star", "D_last", "D_prev", "DA_last", "ref_converged"] + [f"V{d}" for d in DEG_H]],
    on=["section", "c"], how="left")
v_star = np.array([r[f"V{int(r.n_star)}"] if np.isfinite(r.n_star) else np.nan for _, r in cases_h1.iterrows()])
a_star_ref = np.array([ATT_H1[(r.section, int(r.n_star))][r.c] if np.isfinite(r.n_star) else np.full(3, np.nan)
                       for r in cases_h1.itertuples()])
cases_h1["e_star"] = cases_h1.V - v_star
cases_h1["att_star"] = np.nanmax(np.abs(cases_h1[["cant_fp", "rake_fp", "yaw_fp"]].to_numpy(float) - a_star_ref), axis=1)
cases_h1["passes_H1"] = (cases_h1.ref_converged & cases_h1.solved_fp & cases_h1.converged_c
                         & (cases_h1.e_star.abs() <= cases_h1.D_last + 2 * TOL_SPEED_H)
                         & (cases_h1.att_star <= cases_h1.DA_last + 2 * TOL_ATT_H))
cases_h1["failed_G1"] = cases_h1["class"].isin(G1_CLASSES) & ~cases_h1.passes
cases_h1["judged"] = cases_h1.failed_G1 | (cases_h1["class"] == "other bound")
d6, dstar = [], []
for r in cases_h1.itertuples():
    a_k, f_k = last_code_round(r.section, r.model, r.c) if r.solved_fp else (None, None)
    d6.append(delta_ref(r.section, 6, a_k, f_k, r.c) if a_k is not None else np.nan)
    dstar.append(delta_ref(r.section, int(r.n_star), a_k, f_k, r.c) if a_k is not None and np.isfinite(r.n_star)
                 else np.nan)
cases_h1["delta_6"], cases_h1["delta_star"] = d6, dstar
# e_n = V_fp - V_n = delta_n - own, own = V_code - V_fp the fixed point's own error (first order): two estimates
cases_h1["own_6"], cases_h1["own_star"] = cases_h1.delta_6 - cases_h1.e, cases_h1.delta_star - cases_h1.e_star
assert int(cases_h1.failed_G1.sum()) == int((~G_C[G_C["class"].isin(G1_CLASSES) & (G_C.level == 1)].passes).sum()), \
    "the 32 failed G1 cases must all be on the 6 sections"
judged_h1 = cases_h1[cases_h1.judged]
print(f"judged cases: {len(judged_h1)} ({int(judged_h1.failed_G1.sum())} failed G1, "
      f"{int((judged_h1['class'] == 'other bound').sum())} of the class 'other bound')")
show = ["section", "model", "condition", "class", "e", "n_star", "e_star", "D_last", "D_prev", "att_star", "DA_last",
        "ref_converged", "passes_H1", "delta_6", "delta_star", "own_6", "own_star"]
display(judged_h1[show].sort_values(["section", "condition", "model"]).round(5))
"""))
    cells.append(code(r"""
fig = make_subplots(rows=1, cols=2, subplot_titles=["Pas de degré Δn des cas jugés (nd)",
                                                    "Écart du point fixe contre erreur de la référence au point"])
for (name, cond), g in judged_h1.groupby(["section", "condition"]):
    r = H1R[(H1R.section == name) & (H1R.condition == cond)].iloc[0]
    ds = [d for d in DEG_H[1:] if np.isfinite(r[f"D{d}"])]
    color = "#8c564b" if r["class"] == "other bound" else "#1f77b4"
    fig.add_trace(go.Scatter(x=ds, y=[max(r[f"D{d}"], 1e-7) for d in ds], mode="lines+markers",
                             line=dict(color=color, width=1), showlegend=False,
                             hovertext=f"{name} {cond} ({FR_G[r['class']]})"), row=1, col=1)
fig.add_hline(y=5e-4, line_dash="dash", line_color="grey", row=1, col=1)
for col_d, symbol, label in (("delta_6", "circle-open", "degré 6"), ("delta_star", "circle", "plus haut degré")):
    e_col = "e" if col_d == "delta_6" else "e_star"
    fig.add_trace(go.Scatter(x=judged_h1[col_d], y=judged_h1[e_col], mode="markers", name=f"référence de {label}",
                             marker=dict(symbol=symbol, size=7),
                             hovertext=judged_h1.section + " " + judged_h1.condition + " " + judged_h1.model),
                  row=1, col=2)
span = float(np.nanmax(np.abs(judged_h1[["e", "delta_6"]].to_numpy(float))))
fig.add_trace(go.Scatter(x=[-span, span], y=[-span, span], mode="lines", line=dict(color="grey", dash="dot"),
                         name="écart = δ"), row=1, col=2)
fig.update_yaxes(type="log", title_text="Δn (nd)", row=1, col=1)
fig.update_xaxes(title_text="degré n", row=1, col=1)
fig.update_xaxes(title_text="δ : erreur de la référence au point, en vitesse (nd)", row=1, col=2)
fig.update_yaxes(title_text="point fixe − référence (nd)", row=1, col=2)
fig.update_layout(template="plotly_white", height=430, width=1100,
                  title="H1 : la référence converge-t-elle, et l'écart est-il le sien ?")
fig.show()
"""))
    cells.append(code(r"""
conv_j = judged_h1[judged_h1.ref_converged]
not_conv = judged_h1[~judged_h1.ref_converged]
if len(judged_h1) and not_conv.empty and conv_j.passes_H1.all():
    v_h1 = "tenue"
elif len(conv_j) and conv_j.passes_H1.all():
    v_h1 = "partielle"
else:
    v_h1 = "non tenue"
worst = conv_j.assign(a=conv_j.e_star.abs()).sort_values("a").iloc[-1] if len(conv_j) else None
n_h1 = (f"{len(judged_h1)} cas jugés ({int(judged_h1.failed_G1.sum())} en échec de G1, "
        f"{int((judged_h1['class'] == 'other bound').sum())} « autre borne ») ; référence convergée pour {len(conv_j)}, "
        f"dont {int(conv_j.passes_H1.sum())} passent ; plus grand |e*| {conv_j.e_star.abs().max():.5f} nd "
        f"(contre {judged_h1.e.abs().max():.5f} nd au degré 6)"
        + (f", au degré {int(worst.n_star)} ({worst.section} {worst.condition}, pas {worst.D_last:.5f} nd)"
           if worst is not None else "")
        + f" ; référence non convergée : {len(not_conv)} cas"
        + (f" ({', '.join(sorted(set(not_conv.section + ' ' + not_conv.condition)))})" if len(not_conv) else ""))
set_verdict("H1", v_h1, "référence convergée (Δ ≤ 5e-4 nd, ne grandit plus) et |e*| ≤ Δ + 2e-4 nd pour tous les cas "
                        f"jugés (tenue) : {n_h1}")
print("H1 ->", v_h1, "|", n_h1)
display(judged_h1.groupby("class").agg(cases=("passes_H1", "size"), reference_converged=("ref_converged", "sum"),
                                       pass_H1=("passes_H1", "sum")).rename(index=FR_G))
"""))
    cells.append(md(r"""
**Diagnostic, hors critère : l'erreur propre du point fixe.** Le tableau montre que $\delta_n - e_n$ ne dépend presque
pas du degré : c'est l'écart entre la vitesse des codes et celle du point fixe, $V_\text{code} - V_\text{point fixe}$,
au premier ordre (la « propre erreur » du point fixe). D'où vient-il ? Deux suspects, à l'attitude d'équilibre $a^*$
où le dernier calcul de code a été injecté :

1. le **co-krigeage** lui-même ne passerait pas exactement par ce calcul (variance de bruit, « nugget ») ;
2. le VPP ne lit pas le co-krigeage mais **sa surface de Chebyshev de degré 10** (comme toute la boucle de COSA,
   `ExactVPP(degree=10)`) : si les efforts varient trop vite pour un polynôme de degré 10, cette surface ne passe pas
   par le modèle en $a^*$, exactement comme la référence ne passe pas par le code.

Pour trancher, le modèle final de chaque point fixe de E1 (partie G) est **reconstruit** (`compute_lot_H.py h1fp` : le
modèle de départ, plus les calculs enregistrés dans le point fixe, même conditionnement sans réajustement), on vérifie
qu'il redonne exactement les vitesses finales enregistrées, puis on mesure en $a^*$ les deux résidus (co-krigeage −
code, surface de degré 10 − code) et leur traduction en vitesse, $\partial V/\partial C \cdot (F_\text{code} - F)$.
Le second, ajouté à la vitesse du point fixe, donne une vitesse **corrigée au premier ordre** (une idée d'amélioration,
mesurée ici, pas une partie du point fixe actuel).
"""))
    cells.append(code(r"""
FM_H = read_h("h1_final_models")
print("rebuilt final models: max |V rebuilt - V recorded| per fixed point (kt):",
      {f"{n} {m}": float(f"{d['rebuild_gap']:.1e}") for (n, m), d in FM_H.items()})
rebuilt_ok = {key for key, d in FM_H.items() if d["rebuild_gap"] < 1e-5}
rows = []
for (name, model), d in FM_H.items():
    if (name, model) not in rebuilt_ok:
        continue
    for c in range(len(COND_G)):
        st = d["states"][c]
        if not (d["success_last_round"][c] and st["success"][0]):
            continue
        row = int(d["success_last_round"][:c].sum())
        rows.append({"section": name, "model": model, "c": c,
                     "own_kriging": float(st["gradient"][0] @ (-d["residual"][row])),
                     "own_rebuilt": float(st["gradient"][0] @ (-d["residual_surface"][row]))})
OWN_H = pd.DataFrame(rows)
diag_h1 = cases_h1.merge(OWN_H, on=["section", "model", "c"], how="inner")
diag_h1["V_corrected"] = diag_h1.V + diag_h1.own_rebuilt
diag_h1["e_corrected"] = diag_h1.V_corrected - [r[f"V{int(r.n_star)}"] for _, r in diag_h1.iterrows()]
diag_h1["passes_corrected"] = (diag_h1.ref_converged & (diag_h1.e_corrected.abs() <= diag_h1.D_last + 2 * TOL_SPEED_H))
jd = diag_h1[diag_h1.judged]
print(f"{len(rebuilt_ok)}/{len(FM_H)} fixed points rebuilt exactly; {len(diag_h1)} cases, {len(jd)} judged")
print(f"in speed, at the last code run: co-kriging residual at most {jd.own_kriging.abs().max():.5f} kt; degree-10 "
      f"surface residual at most {jd.own_rebuilt.abs().max():.5f} kt (all cases of these sections: "
      f"{diag_h1.own_rebuilt.abs().max():.5f} kt, median {diag_h1.own_rebuilt.abs().median():.6f})")
print(f"degree-10 surface residual vs the estimate delta* - e*: max |difference| "
      f"{(jd.own_rebuilt - jd.own_star).abs().max():.5f} kt, vs delta_6 - e_6: {(jd.own_rebuilt - jd.own_6).abs().max():.5f} kt")
print(f"judged cases with a converged reference: the fixed point passes {int(jd[jd.ref_converged].passes_H1.sum())}"
      f"/{int(jd.ref_converged.sum())}, the corrected fixed point {int(jd[jd.ref_converged].passes_corrected.sum())}"
      f"/{int(jd.ref_converged.sum())}; largest |e*| {jd.e_star.abs().max():.5f} -> corrected "
      f"{jd.e_corrected.abs().max():.5f} kt")
noise = {f"{n} {m}": np.round(np.array(d["noise"]).max(axis=1), 8).tolist() for (n, m), d in FM_H.items()}
print("largest noise variance of the 6 efforts' co-krigings, per level:", noise)
display(jd[["section", "model", "condition", "class", "e_star", "own_star", "own_kriging", "own_rebuilt",
            "e_corrected", "D_last", "ref_converged", "passes_H1", "passes_corrected"]].round(5))
"""))
    cells.append(md(r"""
### Lecture de H1

(exécution du 19-20/12 ; à une ré-exécution, les tableaux font foi)

- **La référence de niveau 1 converge lentement par endroits.** Les pas de degré décroissent (le plus grand pas des
  cas normaux : 2,6 mnd de 6 à 8, 1,6 de 8 à 10, 1,0 de 10 à 12, 0,7 de 12 à 14), mais lentement : c'est une
  convergence « algébrique », pas la convergence géométrique qu'on attend d'efforts très lisses. Les efforts du code de
  niveau 1 ont donc des variations rapides en attitude que les polynômes suivent mal (à 120° de TWA sur la section
  `convexe:local1_0`, à 105° / 16 nd, à 50° / 14 nd sur la titulaire). On n'a pas cherché de quel calcul elles viennent.
  Au degré 14, la référence est « convergée » au sens du critère pour 45 des 53 cas jugés, pas pour 8 (sur
  `convexe:local1_0`).
- **H1, non tenue au critère écrit** : contre la référence convergée, 29 cas sur 45 passent ; le plus grand écart tombe
  de 4,1 mnd (degré 6) à 1,1 mnd (degré 14), mais il reste au-dessus du dernier pas de degré pour 16 cas. Par classe :
  les cas du safran en butée (« autre borne », 150 à 155°) passent presque tous (23 sur les 24 à référence convergée,
  26 cas) : leur désaccord de la partie G venait de la référence ; les cas « normaux » échouent presque tous (3 sur 18
  passent), ainsi que les 2 cas « rapides » (référence non convergée).
- **D'où vient le reste (diagnostic, hors critère).** La quantité $\delta_n - e_n$ ne dépend pas du degré (à 1e-5 nd
  près entre les degrés 6 et 14) : c'est l'erreur propre du point fixe, $V_\text{code} - V_\text{point fixe}$. Le modèle
  reconstruit dit d'où elle vient : le co-krigeage passe bien par le dernier calcul (au plus 0,1 mnd en vitesse ; sa
  variance de bruit est nulle ou presque), mais la **surface de degré 10** que lit le VPP ne passe pas par lui : son
  résidu, traduit en vitesse, vaut jusqu'à 1,3 mnd sur les cas jugés (1,5 mnd sur toutes les conditions de ces
  sections) et redonne $\delta_n - e_n$ à 1e-5 nd près. C'est la même limite que celle de la référence (un polynôme
  qui suit mal des efforts qui varient vite), dans le point fixe cette fois.
- **Énoncé final sur G1.** Le plus grand écart de G1 (4,1 mnd, `convexe:local1_0`, 120° / 20 nd) se partage en environ
  2,9 mnd d'erreur de la référence de degré 6 et 1,2 mnd d'erreur propre du point fixe (sa surface de degré 10). Une
  **correction au premier ordre** avec le dernier calcul de code, $V + \partial V/\partial C \cdot (F_\text{code} -
  F_{10})(a^*)$, ramène le point fixe sur la vitesse des codes : les 39 cas jugés à référence convergée (sections
  reconstruites) passent alors tous, avec au plus 0,4 mnd d'écart. La « bonne » référence n'est donc pas un degré plus
  haut mais **la référence corrigée de la même façon**, $V_n + \delta_n$, qui ne dépend plus du degré (à 1e-5 nd près
  de 6 à 14). Ces écarts restent tous sous le gain minimal de COSA (2 mnd).
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### H2. Ce que fait vraiment la boucle : le point fixe de niveau 1 seul, jugé contre la vérité de niveau 2

**Mise en place** (`work_lot_H/compute_lot_H.py h2`). Les sections sont celles d'une **copie figée** de la carte de
vérité (`work_lot_H/carte_copy_frozen.csv`, prise une fois, la carte grandit encore), dont les deux niveaux ont réussi,
dans l'ordre de la carte (une suite de Sobol : tout début de liste couvre le domaine uniformément) ; le calcul a été
arrêté à la main juste après l'enregistrement d'une section, pour finir avant l'heure prévue (noté dans
`work_lot_H/status.txt`) : les sections calculées sont un début de liste, le tableau ci-dessous dit jusqu'où. Les modèles : **M1**, le modèle final du run
`2026-12-18_1313_ref_1cond_free_nf100` (entraîné sur **une seule** condition, 80° / 10,5 nd), et **M2**, la même classe
reconstruite sur son plan de départ seul. Chaque section est jugée seule, sur une copie du modèle.

Ce que reçoit chaque section, dans l'ordre de la liste : (a) et (b) avec M1 et M2 sur la condition du run (et (a) sur
les 9 conditions, même résolution) ; (b) sur les 9 conditions une section sur 3 ; (c) avec M1 sur la condition du run
une section sur 2, sur les 9 conditions une section sur 6. Les polaires XFOIL du niveau 2 sont celles déjà payées par
la carte (copiées : seul le coût change).
"""))
    cells.append(code(r"""
nodes_h = OperatingProfile.from_json(COSA_H / "profiles" / "profile_v5.json").nodes()
COND9_H = [(float(n["twa"]), float(n["tws"])) for n in nodes_h]
W9_H = np.array([n["weight"] for n in nodes_h])
ONE_H = COND9_H.index((80.0, 10.5))
frozen_h = pd.read_csv(WORK_H / "carte_copy_frozen.csv")
H2 = sorted((pickle.loads(p.read_bytes()) for p in (RES_H / "h2").glob("*.pkl")), key=lambda d: d["rank"])
inc_truth_h = read_h("h2_incumbent_truth")
inc_base_h = read_h("h2_incumbent_base")
assert all(d["id"] in set(frozen_h.id) for d in H2)
assert [d["order"] for d in H2] == list(range(len(H2))), "the sections done must be a prefix of the list"
for d in H2:
    assert d["truth"]["conditions"] == COND9_H or np.allclose(np.array(d["truth"]["conditions"]), np.array(COND9_H))
ok_frozen = frozen_h[(frozen_h.L1_status == "ok") & (frozen_h.L2_status == "ok") & (frozen_h.kind == "sobol")]
print(f"frozen copy of the truth map: ranks {frozen_h['rank'].min()}-{frozen_h['rank'].max()} ({len(frozen_h)} sections, "
      f"{len(ok_frozen)} Sobol sections with both levels ok); used here: the first {len(H2)} of them "
      f"(ranks {H2[0]['rank']}-{H2[-1]['rank']})")

run_h = RUN_G["libre"]
LO_H, HI_H = np.array(run_h.surrogate.bounds, dtype=float).T
L_H = section_lengthscales(effort_lengthscales(run_h.surrogate.models[:6], range(10)))   # part D's choice
n_start2 = int(re.search(r"level 2 (\d+) ok", (run_h.root / "run.log").read_text(encoding="utf-8")).group(1))
DATA2_H = {"M1": np.unique(run_h.surrogate.x_lists[1][:, :10], axis=0),
           "M2": np.unique(run_h.surrogate.x_lists[1][:n_start2, :10], axis=0)}

rows = []
for d in H2:
    t = d["truth"]
    dist = {m: float(nearest_data_distance(d["z"][None], DATA2_H[m], L_H, LO_H[:10], HI_H[:10])[0]) for m in DATA2_H}
    for (case, m, s), e in d["cases"].items():
        for s_out in (["S1", "S9"] if case == "a" else [s]):
            idx = [ONE_H] if s_out == "S1" else list(range(9))
            pos = idx if (case == "a" or s == "S9") else [0]
            st, inc = e["states"], e["inc"]
            vp, vi = st["speed"][pos], inc["speed"][pos]
            v2, v1 = t["L2"]["speed"][idx], t["L1"]["speed"][idx]
            v2i = inc_truth_h["L2"]["speed"][idx]
            w = W9_H[idx] / W9_H[idx].sum()
            ok = bool(np.all(np.isfinite(np.r_[vp, vi, v2, v1, v2i])))
            rec = e.get("record")
            runs = ({l: sum(len(h["x"]) for h in rec["history"] if "x" in h) for l in rec["inject_levels"]}
                    if rec else {})
            rows.append({"id": d["id"], "rank": d["rank"], "model": m, "case": case, "set": s_out, "ok": ok,
                         "V": float(w @ vp) if ok else np.nan, "V_true": float(w @ v2) if ok else np.nan,
                         "L1_minus_L2": float(w @ (v1 - v2)) if ok else np.nan,
                         "gain": float(w @ (vp - vi)) if ok else np.nan,
                         "gain_true": float(w @ (v2 - v2i)) if ok else np.nan,
                         "sigma": e["sigma"].get(s_out, np.nan), "distance": dist[m],
                         "status": rec["status"] if rec else "", "rounds": rec["n_rounds"] if rec else 0,
                         "runs L1": runs.get(1, 0), "runs L2": runs.get(2, 0), "wall s": e["wall_s"]})
HT = pd.DataFrame(rows)
HT["e"] = HT.V - HT.V_true
HT["e_gain"] = HT.gain - HT.gain_true
HT["z"] = (HT.gain_true - HT.gain) / HT.sigma
print("cases (section x model x way x conditions):")
display(HT.groupby(["set", "model", "case"]).agg(n=("id", "size"), solved=("ok", "sum")))
fps_h = HT[HT.case != "a"]
print("fixed points:", fps_h.groupby(["case", "set"]).status.value_counts().to_dict(),
      "| rounds:", fps_h.groupby(["case", "set"]).rounds.describe()[["50%", "max"]].to_dict("index"))
"""))
    cells.append(md(r"""
**Erreur de vitesse et de gain.** Par condition(s), modèle et façon de juger : le biais (moyenne de $e = V - V_\text{vrai}$),
l'erreur médiane et quadratique moyenne de la vitesse et du gain, et la corrélation de rang des gains. Le contrôle de
(c) : à la convergence le modèle passe par le code de niveau 2 à l'équilibre, donc (c) doit redonner la vitesse des
codes ; contre la vérité (une surface de degré 4), l'écart doit rester sous l'erreur propre d'une surface de degré 4
au niveau 2, mesurée en partie G ($\varepsilon_4$ ci-dessous, le plus grand écart degré 4 / degré 6, par condition).
"""))
    cells.append(code(r"""
def err_summary(g):
    ok = g[g.ok]
    rho = spearmanr(ok.gain, ok.gain_true)[0] if len(ok) > 2 else np.nan
    return pd.Series({"n": len(ok), "bias e [mkt]": 1e3 * ok.e.mean(), "median |e| [mkt]": 1e3 * ok.e.abs().median(),
                      "rms e [mkt]": 1e3 * np.sqrt(np.mean(ok.e ** 2)), "max |e| [mkt]": 1e3 * ok.e.abs().max(),
                      "rms gain error [mkt]": 1e3 * np.sqrt(np.mean(ok.e_gain ** 2)), "Spearman gains": rho})


ERR_H = HT.groupby(["set", "model", "case"]).apply(err_summary, include_groups=False)
display(ERR_H.round(3))
EPS4_H = float(LEVEL_GAP_G[LEVEL_GAP_G.level == 2]["dV d4-d6"].max())
cc = HT[(HT.case == "c") & HT.ok]
within = float(np.mean(cc.e.abs() <= EPS4_H + 2 * TOL_SPEED_H)) if len(cc) else np.nan
print(f"(c) against the truth: max |e| {1e3 * cc.e.abs().max():.2f} mkt over {len(cc)} cases; eps_4 (level 2, "
      f"part G) {1e3 * EPS4_H:.2f} mkt; share of (c) cases within eps_4 + 2 x tolerance: {100 * within:.0f} %")
assert len(cc) > 0
"""))
    cells.append(md(r"""
**D'où vient l'erreur de (b) ?** Le haut niveau du co-krigeage s'écrit $Z_2 = \rho Z_1 + \delta_2$. Un calcul de
niveau 1 à l'équilibre corrige $Z_1$ là où le bateau navigue, mais ne dit rien de la correction $\delta_2$ : elle reste
celle que le modèle a apprise ailleurs, avec ses données de niveau 2. Si, à cet endroit, le modèle compensait une
erreur de $Z_1$ par une erreur de $\delta_2$ en sens inverse, corriger $Z_1$ seul **découvre** l'erreur de $\delta_2$.
La figure met l'erreur de (b) en face de l'écart des deux codes à la vérité, $V_\text{niveau 1} - V_\text{niveau 2}$
(les deux surfaces de la carte), et en face de la distance aux données de niveau 2.
"""))
    cells.append(code(r"""
one = HT[(HT.set == "S1") & HT.ok]
fig = make_subplots(rows=1, cols=2, subplot_titles=["|erreur de vitesse| selon la distance aux données de niveau 2",
                                                    "erreur de (b) contre l'écart des codes niveau 1 − niveau 2"])
colors_h = {"a": "#7f7f7f", "b": "#d62728", "c": "#2ca02c"}
names_h = {"a": "(a) modèle seul", "b": "(b) niveau 1 seul", "c": "(c) niveaux 1 + 2"}
for case in ("a", "b", "c"):
    part = one[(one.model == "M1") & (one.case == case)]
    fig.add_trace(go.Scatter(x=part.distance, y=np.maximum(part.e.abs(), 1e-6), mode="markers", name=names_h[case],
                             marker=dict(color=colors_h[case], size=5, opacity=0.7), hovertext=part.id), row=1, col=1)
b1 = one[(one.model == "M1") & (one.case == "b")]
fig.add_trace(go.Scatter(x=b1.L1_minus_L2, y=b1.e, mode="markers", marker=dict(color=colors_h["b"], size=5),
                         showlegend=False, hovertext=b1.id), row=1, col=2)
lim = [float(min(b1.L1_minus_L2.min(), b1.e.min())), float(max(b1.L1_minus_L2.max(), b1.e.max()))]
fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="grey", dash="dot"), name="erreur = écart des codes"),
              row=1, col=2)
fig.add_hline(y=MIN_GAIN_H, line_dash="dash", line_color="grey", row=1, col=1)
fig.update_yaxes(type="log", title_text="|V − V vrai| (nd)", row=1, col=1)
fig.update_xaxes(title_text="distance de corrélation aux données de niveau 2 de M1", row=1, col=1)
fig.update_xaxes(title_text="V niveau 1 − V niveau 2, vérité (nd)", row=1, col=2)
fig.update_yaxes(title_text="erreur de (b) (nd)", row=1, col=2)
fig.update_layout(template="plotly_white", height=440, width=1100, title="Condition du run (80° / 10,5 nd), modèle M1")
fig.show()
for m in ("M1", "M2"):
    for case in ("a", "b"):
        part = one[(one.model == m) & (one.case == case)]
        slope, icpt = np.polyfit(part.L1_minus_L2, part.e, 1)
        r2 = np.corrcoef(part.L1_minus_L2, part.e)[0, 1] ** 2
        terc = part.groupby(pd.qcut(part.distance, 3, labels=["proche", "milieu", "loin"]), observed=True).e.apply(
            lambda v: 1e3 * v.abs().median()).round(2).to_dict()
        print(f"{m} {names_h[case]}: e = {slope:.2f} x (L1 - L2) {icpt * 1e3:+.2f} mkt, R2 {r2:.2f}; "
              f"median |e| by distance third [mkt] {terc}")
"""))
    cells.append(md(r"""
**Classer les sections.** Sur la condition du run, pour chaque modèle et façon de juger : la part des paires serrées
(gains vrais séparés de 0,005 à 0,05 nd) et des paires résolues (plus de 0,005 nd) bien classées, et la couverture
de l'erreur de gain par l'écart-type annoncé $\sigma$ (`gain_covariance`, sur le modèle mis à jour en (b) et (c)) :
part des $|z| = |\text{gain vrai} - \text{gain prédit}| / \sigma$ sous 1 et sous 2 (gaussienne : 68 % et 95 %). (c)
n'est calculé que sur une section sur deux : ses chiffres sont sur ce sous-ensemble, avec (a) et (b) sur le même
sous-ensemble à côté.
"""))
    cells.append(code(r"""
def pairs(g, lo=0.005, hi=0.05):
    g = g[g.ok]
    true, pred = g.gain_true.to_numpy(), g.gain.to_numpy()
    i, j = np.triu_indices(len(g), 1)
    dt, dp = true[i] - true[j], pred[i] - pred[j]
    tight, resolved = (np.abs(dt) > lo) & (np.abs(dt) <= hi), np.abs(dt) > lo
    good = np.sign(dp) == np.sign(dt)
    z = g.z.to_numpy()
    return pd.Series({"sections": len(g), "tight pairs": int(tight.sum()),
                      "tight well ranked [%]": 100 * good[tight].mean() if tight.any() else np.nan,
                      "resolved pairs": int(resolved.sum()), "resolved well ranked [%]": 100 * good[resolved].mean(),
                      "Spearman": spearmanr(pred, true)[0], "|z|<=1 [%]": 100 * np.mean(np.abs(z) <= 1),
                      "|z|<=2 [%]": 100 * np.mean(np.abs(z) <= 2), "median sigma [mkt]": 1e3 * np.median(g.sigma)})


RANK_H = one.groupby(["model", "case"]).apply(pairs, include_groups=False)
display(RANK_H.round(2))
with_c = set(one[(one.case == "c")].id)
RANK_C = one[one.id.isin(with_c) & (one.model == "M1")].groupby("case").apply(pairs, include_groups=False)
print(f"same measures on the {len(with_c)} sections that also have (c), model M1:")
display(RANK_C.round(2))
top_b = one[(one.model == "M1") & (one.case == "b")].sort_values("gain", ascending=False).head(5)
print("the 5 best sections by (b), M1: predicted and true gains [mkt]",
      list(zip(top_b.id, (1e3 * top_b.gain).round(1), (1e3 * top_b.gain_true).round(1))))
"""))
    cells.append(code(r"""
main = RANK_H.loc[("M1", "b")]
if main["tight pairs"] < 30:
    v_h2 = "non mesurée"
elif main["tight well ranked [%]"] >= 90:
    v_h2 = "tenue"
elif main["tight well ranked [%]"] >= 75:
    v_h2 = "partielle"
else:
    v_h2 = "non tenue"
r_a, r_b = RANK_H.loc[("M1", "a")], main
e_a, e_b = ERR_H.loc[("S1", "M1", "a")], ERR_H.loc[("S1", "M1", "b")]
n_h2 = (f"M1, 80°/10,5 nd, {int(main['sections'])} sections : paires serrées bien classées (b) "
        f"{main['tight well ranked [%]']:.0f} % sur {int(main['tight pairs'])} [modèle seul (a) "
        f"{r_a['tight well ranked [%]']:.0f} %] ; Spearman des gains (b) {main['Spearman']:.3f} [(a) {r_a['Spearman']:.3f}] ; "
        f"erreur de vitesse (b) biais {e_b['bias e [mkt]']:+.1f} mnd, rms {e_b['rms e [mkt]']:.1f} mnd [(a) biais "
        f"{e_a['bias e [mkt]']:+.1f}, rms {e_a['rms e [mkt]']:.1f}] ; |z|≤2 en (b) {main['|z|<=2 [%]']:.0f} % ; "
        f"contrôle (c) : {100 * within:.0f} % des cas sous ε4 + 2 tolérances")
set_verdict("H2", v_h2, f"≥ 90 % des paires serrées (0,005-0,05 nd) bien classées par (b) (tenue), ≥ 75 % "
                        f"(partielle) : {n_h2}")
print("H2 ->", v_h2, "|", n_h2)
"""))
    cells.append(md(r"""
**Les 8 autres conditions.** Le modèle M1 n'a été entraîné que sur une condition : aux autres, les attitudes
d'équilibre sont loin de ses données. Sur le sous-ensemble qui a (b) et (c) sur les 9 conditions : l'erreur de vitesse
par condition. Ce qu'on peut en dire est limité par la taille du sous-ensemble (une section sur 3 pour (b), une sur 6
pour (c)).
"""))
    cells.append(code(r"""
rows = []
for d in H2:
    t = d["truth"]
    for (case, m, s), e in d["cases"].items():
        if s != "S9":
            continue
        for c in range(9):
            v = e["states"]["speed"][c]
            rows.append({"id": d["id"], "model": m, "case": case, "condition": f"{COND9_H[c][0]:.0f}°/{COND9_H[c][1]:.2f}",
                         "e": v - t["L2"]["speed"][c], "L1_minus_L2": t["L1"]["speed"][c] - t["L2"]["speed"][c]})
H9 = pd.DataFrame(rows).dropna()
ids_b9 = set(H9[(H9.case == "b")].id)
per_cond = H9[H9.id.isin(ids_b9)].groupby(["condition", "model", "case"]).e.apply(
    lambda v: 1e3 * np.sqrt(np.mean(v ** 2))).unstack(["model", "case"])
print(f"rms speed error per condition [mkt], on the {len(ids_b9)} sections with (b) on 9 conditions "
      f"((c): {H9[H9.case == 'c'].id.nunique()} sections):")
display(per_cond.round(2))
display(ERR_H.loc["S9"].round(3))
"""))
    cells.append(md(r"""
### Lecture de H2

(exécution du 19-20/12, 182 sections de la carte, rangs 2 à 184 de la copie figée ; à une ré-exécution, les tableaux
font foi)

- **Le contrôle (c) tient** : avec les deux niveaux, le point fixe redonne la vérité de niveau 2 à 1,1 mnd près en
  moyenne quadratique sur la condition du run (0,3 mnd sur les 9 conditions), 99 % des cas sous l'erreur propre d'une
  surface de degré 4 ; il classe 100 % des paires serrées. C'est la référence de ce que la boucle obtiendrait avec le
  niveau 2.
- **Le niveau 1 seul corrige peu.** Sur la condition du run, avec le modèle riche M1, l'erreur de vitesse passe de
  20,2 mnd (modèle seul) à 17,4 mnd en moyenne quadratique (biais +1,4 → +3,5 mnd, plus grande erreur 88 → 66 mnd) ;
  l'erreur de gain reste de 17 mnd, huit fois le gain minimal de COSA. Avec M2 (plan de départ seul) : 25,4 → 22,4 mnd.
  Sur les 9 conditions (les 61 sections qui ont (b) sur les 9), le gain relatif est du même ordre : (b) est 25 à
  30 % sous (a) à chaque condition.
- **Pourquoi** : l'erreur de (b) suit en partie l'écart entre les deux codes (pente 0,37 sur $V_\text{niveau 1} -
  V_\text{niveau 2}$, $R^2$ = 0,36 avec M1) : corriger $Z_1$ là où le bateau navigue laisse intacte la correction
  $\delta_2$ apprise ailleurs, et l'erreur restante est celle de $\delta_2$. Elle ne dépend presque plus de la distance
  aux données de niveau 2 (médiane 9,2 → 11,5 mnd du tiers proche au tiers lointain, contre 9,9 → 14,5 pour le modèle
  seul) : c'est une erreur de **modèle de l'écart entre niveaux**, pas d'extrapolation.
- **H2, partielle** : (b) classe bien 87 % des 1471 paires serrées (le modèle seul 85 %, (c) 100 %) et 98,8 % des
  paires résolues ; corrélation de rang 0,998 (0,997 pour le modèle seul). Le classement grossier est bon (les gains
  vrais s'étalent sur plus d'un nœud), le classement fin (quelques centièmes de nœud) se trompe une fois sur huit. Sur
  les 91 sections qui ont aussi (c), (b) ne fait pas mieux que le modèle seul (85 % contre 85 %).
- **L'incertitude annoncée couvre l'erreur** de (b) : 86 % des $|z| \le 1$ et 99 % $\le 2$ (gaussienne 68 / 95 %),
  écart-type médian 24 mnd pour une erreur quadratique de 17 mnd : $\sigma$ est un peu trop grand, donc prudent. La
  boucle « sait » donc que ces sections ne sont pas jugées au niveau 2 ; c'est la règle de l'équité (étape 7 de
  `loop_v2`, un point fixe à tous les niveaux pour la gagnante ou la titulaire qui en manque) qui protège le choix de
  la titulaire, pas le point fixe de niveau 1.
- **Les 8 autres conditions** : sur le sous-ensemble mesuré, l'ordre est le même partout ((c) ≪ (b) < (a)) ; les
  erreurs sont les plus grandes à 45° / 14,2 nd et 80° / 12,1 nd (vent fort, 25 à 35 mnd pour (a) et (b)) et les plus
  petites à 130° (4 à 7 mnd). Avec une section sur 3, on ne peut pas juger le classement sur les 9 conditions.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### H3. Le coût : point fixe ou surface complète

**Les comptes mesurés.** Pour chaque point fixe déjà calculé : le nombre de conditions $C$ de sa grille, le nombre de
conditions résolues à la fin $C_s$, les calculs par niveau, les secondes de codes, de VPP (avec la construction de la
surface du modèle) et de conditionnement. Sources : partie A (9 conditions), partie G (99), H2 (1 et 9). Le temps d'un
calcul et celui d'une polaire viennent de la carte de vérité (des centaines de sections, aux deux niveaux).
"""))
    cells.append(code(r"""
def fp_counts(rec, source, kind):
    hist = rec["history"]
    runs = {l: sum(len(h["x"]) for h in hist if "x" in h) for l in (1, 2)}
    secs = {l: sum(float(np.sum(h["code_s"][l])) for h in hist if "code_s" in h and l in h["code_s"]) for l in (1, 2)}
    return {"source": source, "kind": kind, "C": len(hist[0]["success"]), "C_s": int(np.sum(hist[-1]["success"])),
            "rounds": rec["n_rounds"], "status": rec["status"], "runs L1": runs[1], "runs L2": runs[2],
            "code s L1": secs[1], "code s L2": secs[2], "solves": len(hist),
            "VPP s": sum(h["solve_s"] for h in hist), "fit s": sum(h.get("fit_s", 0.0) for h in hist)}


KIND = {(1,): "niveau 1 seul", (1, 2): "niveaux 1 + 2"}
rows = []
for key, kinds in (("E1_conditioning", (1,)), ("E2_two_levels", (1, 2))):
    for rec in pickle.loads((HERE_H / "work_point_fixe" / "results" / f"{key}.pkl").read_bytes())["records"]:
        rows.append(fp_counts(rec, "A", KIND[tuple(rec["inject_levels"])]))
for (exp, src, which), result in EXP_G.items():
    for rec in result["records"]:
        rows.append(fp_counts(rec, "G", KIND[tuple(rec["inject_levels"])]))
for d in H2:
    for (case, m, s), e in d["cases"].items():
        if case != "a":
            rows.append(fp_counts(e["record"], "H2", KIND[tuple(e["record"]["inject_levels"])]))
CT = pd.DataFrame(rows)
CT = CT[(CT.status == "converged") & (CT.C_s > 0)].copy()
CT["rho"] = CT["runs L1"] / CT.C_s                       # runs per solved condition (= per level, nested)
assert (CT[CT.kind == "niveaux 1 + 2"]["runs L2"] <= CT[CT.kind == "niveaux 1 + 2"]["runs L1"]).all()
display(CT.groupby(["kind", "C", "source"]).agg(fixed_points=("rho", "size"), rho_median=("rho", "median"),
                                                 rho_q1=("rho", lambda v: v.quantile(0.25)),
                                                 rho_q3=("rho", lambda v: v.quantile(0.75)), rho_max=("rho", "max"),
                                                 rounds_median=("rounds", "median"), C_s_median=("C_s", "median"),
                                                 VPP_s_median=("VPP s", "median"), fit_s_median=("fit s", "median")).round(2))

tm = frozen_h[(frozen_h.L1_status == "ok") & (frozen_h.L2_status == "ok")]
T1_H = float((tm.L1_code_s / tm.L1_runs).median())
T2_H = float(((tm.L2_code_s - tm.L2_polar_s) / (tm.L2_runs - 1)).median())
POLAR_H = float((tm.L2_polar_s - T2_H).median())
probe = frozen_h[frozen_h.L2_status.isin(["ok", "probe failed"])]
FAIL_H = float(np.mean(probe.L2_status == "probe failed"))
# VPP time of one solve = s0 (building the surface of the model: 11^3 predictions) + s1 x C (one solve per condition);
# least squares on parts G and H2 (part A solved in a pool of 4 processes)
own_proc = CT[CT.source != "A"]
S1V_H, S0V_H = np.polyfit(own_proc.C.to_numpy(float), (own_proc["VPP s"] / own_proc.solves).to_numpy(), 1)
print(f"truth map ({len(tm)} sections): level-1 run {T1_H:.3f} s, level-2 run {T2_H:.2f} s, level-2 polar "
      f"{POLAR_H:.0f} s (median), polar failure {100 * FAIL_H:.1f} % of {len(probe)} sections; VPP per solve "
      f"{S0V_H:.2f} s + {S1V_H:.3f} s per condition (parts G and H2)")
"""))
    cells.append(md(r"""
**Le modèle et sa vérification (H3).** $\rho(C) = a + b \log_{10} C$, par sorte de point fixe, ajusté sur les médianes
mesurées à $C = 1$ et $C = 99$, puis comparé à la médiane mesurée à $C = 9$.
"""))
    cells.append(code(r"""
def rho_fit(kind, q=0.5, use=(1, 99)):
    g = CT[CT.kind == kind]
    pts = g[g.C.isin(use)].groupby("C").rho.quantile(q)
    b, a = np.polyfit(np.log10(pts.index.to_numpy(float)), pts.to_numpy(), 1)
    return a, b


rows = []
for kind in KIND.values():
    a, b = rho_fit(kind)
    measured = float(CT[(CT.kind == kind) & (CT.C == 9)].rho.median())
    predicted = a + b * np.log10(9)
    rows.append({"kind": kind, "a": a, "b": b, "rho(9) predicted": predicted, "rho(9) measured": measured,
                 "error [%]": 100 * (predicted - measured) / measured,
                 "fixed points at C = 9": int(((CT.kind == kind) & (CT.C == 9)).sum())})
CHECK_H3 = pd.DataFrame(rows).set_index("kind")
display(CHECK_H3.round(3))
"""))
    cells.append(md(r"""
**Le point d'équilibre des coûts.** Une section, $C$ conditions, au niveau $\ell$. La polaire (niveau 2) est payée une
fois par section dans les deux cas et s'annule ; son échec (≈ 1 % des sections) aussi. Codes seuls :

- point fixe : $t_\ell \, \rho(C) \, C$ ; surface complète de degré $n$ : $t_\ell \, (n+1)^3$, quel que soit $C$ ;
- équilibre : $\rho(C^*) \, C^* = (n+1)^3$ (avec $C_s \approx C$ ; les conditions sans équilibre ne coûtent rien au
  point fixe, ce qui le favorise un peu).

Au niveau 1, le VPP et le conditionnement coûtent autant que les codes (partie G) : une résolution du VPP sur le
modèle coûte $s_0 + s_1 C$ ($s_0$ : construire la surface du modèle, $11^3$ prédictions ; $s_1$ : une condition),
ajusté sur les points fixes mesurés. La colonne « avec VPP » ajoute au point fixe $(\rho + 1)(s_0 + s_1 C)$ et ses
$\rho$ conditionnements, à la surface $s_1 C$ (une seule résolution, sur la surface des codes). Incertitude : $\rho$ pris à son premier et troisième quartile à chaque $C$ (ajusté
sur les trois tailles mesurées), et le degré $n$ que demande la précision voulue. Le degré se lit dans la mesure de
l'erreur propre de la surface selon son degré (niveau 1, pas de degré de H1 et de G, cas où les équations fixent
l'équilibre) ; au niveau 2, seule la paire de degrés 4 / 6 a été mesurée (partie G).
"""))
    cells.append(code(r"""
g46 = LEVEL_GAP_G[(LEVEL_GAP_G.level == 1) & LEVEL_GAP_G["class"].isin(G1_CLASSES)]["dV d4-d6"].dropna()
acc = [{"degree n": 4, "runs (n+1)^3": 125, "error bound: max |V_n - V_n+2| L1 [mkt]": 1e3 * g46.max(),
        "95th percentile [mkt]": 1e3 * g46.quantile(0.95), "cases": len(g46)}]     # part G, level-2 sections
for d in (8, 10, 12, 14):
    col = f"D{d}"
    part = H1R[H1R["class"].isin(G1_CLASSES) & np.isfinite(H1R[col])]
    acc.append({"degree n": d - 2, "runs (n+1)^3": (d - 1) ** 3, "error bound: max |V_n - V_n+2| L1 [mkt]": 1e3 * part[col].max(),
                "95th percentile [mkt]": 1e3 * part[col].quantile(0.95), "cases": len(part)})
ACC_H = pd.DataFrame(acc).set_index("degree n")
eps46_l2 = LEVEL_GAP_G[(LEVEL_GAP_G.level == 2) & LEVEL_GAP_G["class"].isin(G1_CLASSES)]["dV d4-d6"]
print(f"level 2, degree 4 vs 6 (part G, {len(eps46_l2.dropna())} cases): max {1e3 * eps46_l2.max():.2f} mkt, "
      f"95th percentile {1e3 * eps46_l2.quantile(0.95):.2f} mkt")
display(ACC_H.round(3))

fit_per_round = float((CT[CT.source != "A"]["fit s"] / CT[CT.source != "A"].rounds.clip(lower=1)).median())


def break_even(kind, degree, q, level, with_vpp=False):
    # smallest C where the fixed point costs as much as the full surface of this degree (bisection on log C)
    g = CT[CT.kind == kind]
    pts = g.groupby("C").rho.quantile(q)
    b, a = np.polyfit(np.log10(pts.index.to_numpy(float)), pts.to_numpy(), 1)
    t = T1_H if level == 1 else T2_H
    def gap(c):
        rho = a + b * np.log10(c)
        # fixed point: rho + 1 solves on the model (surface built each time) and rho conditionings; full surface: one
        # solve on the code surface (no model surface to build)
        fp = t * rho * c + (((rho + 1) * (S0V_H + S1V_H * c) + rho * fit_per_round) if with_vpp else 0.0)
        surface = t * (degree + 1) ** 3 + (S1V_H * c if with_vpp else 0.0)
        return fp - surface
    lo, hi = 1.0, 1e5
    if gap(lo) >= 0:
        return 1.0
    if gap(hi) < 0:
        return np.inf
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return hi


rows = []
for level, kind in ((1, "niveau 1 seul"), (2, "niveaux 1 + 2")):
    for degree in (4, 6, 8, 10, 12):
        row = {"level": level, "fixed point": kind, "surface degree": degree, "surface runs": (degree + 1) ** 3,
               "surface error [mkt]": (ACC_H.loc[degree, "error bound: max |V_n - V_n+2| L1 [mkt]"]
                                       if level == 1 and degree in ACC_H.index else
                                       (1e3 * eps46_l2.max() if level == 2 and degree == 4 else np.nan))}
        for q, name in ((0.25, "C* (rho Q1)"), (0.5, "C* (median)"), (0.75, "C* (rho Q3)")):
            row[name] = break_even(kind, degree, q, level)
        if level == 1:
            row["C* with VPP (median)"] = break_even(kind, degree, 0.5, level, with_vpp=True)
        rows.append(row)
BE_H = pd.DataFrame(rows)
display(BE_H.round(1))
fig = go.Figure()
cs = np.logspace(0, np.log10(300), 60)
for kind, color in (("niveau 1 seul", "#d62728"), ("niveaux 1 + 2", "#1f77b4")):
    for q, dash in ((0.25, "dot"), (0.5, "solid"), (0.75, "dot")):
        pts = CT[CT.kind == kind].groupby("C").rho.quantile(q)
        b, a = np.polyfit(np.log10(pts.index.to_numpy(float)), pts.to_numpy(), 1)
        fig.add_trace(go.Scatter(x=cs, y=(a + b * np.log10(cs)) * cs, mode="lines", line=dict(color=color, dash=dash),
                                 name=f"point fixe, {kind}" if q == 0.5 else None, showlegend=q == 0.5))
    meas = CT[CT.kind == kind]
    fig.add_trace(go.Scatter(x=meas.C * np.exp(np.random.default_rng(0).normal(0, 0.03, len(meas))),
                             y=meas["runs L1"], mode="markers", marker=dict(color=color, size=4, opacity=0.4),
                             name=f"mesuré, {kind}"))
for degree in (4, 6, 8, 10):
    fig.add_hline(y=(degree + 1) ** 3, line_dash="dash", line_color="grey",
                  annotation_text=f"surface de degré {degree} : {(degree + 1) ** 3} calculs")
fig.update_xaxes(type="log", title_text="nombre de conditions de vent C")
fig.update_yaxes(type="log", title_text="calculs par section et par niveau")
fig.update_layout(template="plotly_white", height=480, width=900,
                  title="Calculs d'un point fixe selon le nombre de conditions, contre une surface complète")
fig.show()
"""))
    cells.append(code(r"""
good = (CHECK_H3["error [%]"].abs() <= 20).sum()
v_h3 = "tenue" if good == len(CHECK_H3) else "partielle" if good else "non tenue"
be = BE_H.set_index(["level", "surface degree"])
n_h3 = ("; ".join(f"{k} : ρ(9) prédit {r['rho(9) predicted']:.2f}, mesuré {r['rho(9) measured']:.2f} "
                  f"({r['error [%]']:+.0f} %)" for k, r in CHECK_H3.iterrows())
        + f" ; équilibre des coûts (codes seuls, médiane [Q1-Q3]) : niveau 2, degré 4 {be.loc[(2, 4), 'C* (median)']:.0f} "
        f"[{be.loc[(2, 4), 'C* (rho Q3)']:.0f}-{be.loc[(2, 4), 'C* (rho Q1)']:.0f}], degré 6 "
        f"{be.loc[(2, 6), 'C* (median)']:.0f} [{be.loc[(2, 6), 'C* (rho Q3)']:.0f}-{be.loc[(2, 6), 'C* (rho Q1)']:.0f}], "
        f"degré 8 {be.loc[(2, 8), 'C* (median)']:.0f} conditions ; niveau 1 avec VPP, degré 6 "
        f"{be.loc[(1, 6), 'C* with VPP (median)']:.0f}")
set_verdict("H3", v_h3, f"erreur de prédiction de ρ à 9 conditions ≤ 20 % pour les deux sortes (tenue) : {n_h3}")
print("H3 ->", v_h3, "|", n_h3)
"""))
    cells.append(md(r"""
### Lecture de H3

(exécution du 19-20/12 ; à une ré-exécution, les tableaux font foi)

- **Les comptes.** Un point fixe fait en médiane 2 calculs par condition et par niveau à 1 condition, 2 à 3 à 9
  conditions, 3 (niveau 1 seul) à 3,5 (deux niveaux) à 99 conditions. Un calcul coûte 0,22 s au niveau 1 et 6,1 s au
  niveau 2 ; la polaire XFOIL, 28 s en médiane sur la carte, échoue pour 1 % des sections (elle est payée une fois par
  section dans les deux façons de juger). Au niveau 1, une résolution du VPP sur le modèle coûte 3 s (construire la
  surface du modèle) + 0,12 s par condition : plus que les calculs de code eux-mêmes.
- **H3, partielle** : ajusté sur 1 et 99 conditions, le modèle $\rho = a + b \log_{10} C$ prédit 2,72 calculs par
  condition à 9 conditions pour les deux niveaux (mesuré 3,0, −9 %), mais 2,48 pour le niveau 1 seul (mesuré 2,0,
  +24 %, au-dessus des 20 %). Le nombre de tours est un entier qui saute de 2 à 3 entre 1 et 99 conditions ; une loi
  continue ne le suit qu'à un tour près.
- **Le point d'équilibre des coûts** (codes seuls, médiane [quartiles]) : au niveau 2, contre une surface de degré 4
  (125 calculs), 38 conditions [31-47] ; de degré 6, 96 [78-119] ; de degré 8, 191 [156-240]. Au niveau 1, en comptant
  aussi le VPP et le conditionnement du point fixe, 18 conditions contre un degré 4, 67 contre un degré 6, 148 contre
  un degré 8.
- **La précision n'est pas la même.** L'erreur propre d'une surface de niveau 1 (plus grand pas de degré, cas fixés par
  les équations) vaut 6,0 mnd au degré 4, 2,6 au degré 6, 1,6 au degré 8, 1,0 au degré 10 : il faut au moins le degré
  8 (729 calculs par section) pour rester sous le gain minimal de COSA partout. Le point fixe, lui, a l'erreur de sa
  surface de degré 10 (jusqu'à 1,5 mnd, H1), qu'une correction au premier ordre enlève.
- **Options chiffrées** (aucun choix ici) : pour une condition (le run actuel de la boucle), le point fixe coûte 2 à 3
  calculs par niveau contre 125 à 729 : 50 à 300 fois moins ; pour les 9 conditions de `profile_v5`, environ 20 à 30
  contre 343 à 729 ; vers 100 conditions et plus, la surface de degré 6 devient moins chère, mais elle est moins
  précise que le point fixe corrigé ; une surface de degré 8 reste plus chère que le point fixe jusqu'à environ 190
  conditions au niveau 2.
"""))
    # ---------------------------------------------------------------------------------------------------------------
    cells.append(md(r"""
### Annexe : les 12 points fixes du banc analytique qui ont atteint le plafond de 10 tours (partie E)

On relit les enregistrements de la boucle v2 sur le banc (`work_lot_E/results/e1_v2_*.pkl`, `e2_v2_*.pkl`) : pour
chaque point fixe d'une section évaluée, l'itération de la boucle, la famille (proche / lointaine), le niveau, le
nombre de tours et de calculs, et l'écart entre le gain prédit à la sélection et le gain vu après les codes. Les tours
eux-mêmes (déplacements d'un tour à l'autre) ne sont **pas** enregistrés par la boucle.
"""))
    cells.append(code(r"""
rows = []
for path in sorted((HERE_H / "work_lot_E" / "results").glob("e[12]_v2_*.pkl")):
    r = pickle.loads(path.read_bytes())
    for u in r["updates"]:
        if "final" in u:
            continue
        for s in u["selected"]:
            if "fixed_point" in s:
                fp = s["fixed_point"]
                rows.append({"run": path.stem, "iteration": u["iteration"], "family": s["family"],
                             "status": fp["status"], "rounds": fp["rounds"], "levels": tuple(fp["levels"]),
                             "code runs": fp["code_runs"], "model size at start": tuple(fp["sizes_start"]),
                             "predicted - seen [kt]": s["predicted_minus_seen"], "sigma [kt]": s["sigma"],
                             "scores": tuple(np.round(s["scores"], 12))})
EFP = pd.DataFrame(rows)
capped = EFP[EFP.status != "converged"]
print(f"{len(EFP)} fixed points of evaluated sections; not converged: {len(capped)}; distinct sections among them: "
      f"{capped.scores.nunique()}")
display(capped.drop(columns="scores").round(4))
EFP["first iteration"] = EFP.iteration == 0
display(EFP.groupby(["first iteration", "status"]).agg(n=("rounds", "size"), rounds_median=("rounds", "median"),
                                                       rounds_max=("rounds", "max"),
                                                       abs_gap_median=("predicted - seen [kt]",
                                                                       lambda v: v.abs().median())).round(4))
print("runs whose first iteration has a capped fixed point:", sorted(capped.run.unique()))
assert set(capped.iteration) == {0}
"""))
    cells.append(md(r"""
**Lecture.** Les 12 points fixes plafonnés ne sont que **6 sections distinctes**, comptées deux fois : les exécutions
`e2_v2_s0` / `e2_v2_s1` (E2) partent du même plan et de la même graine que `e1_v2_c1.0_s0` / `s1` (E1), leur première
itération est identique. Ils ont tous la même nature :

- tous à la **première itération** de la boucle, sur le **plan de départ seul** (60 points de niveau 1, 15 de niveau 2,
  hyperparamètres ajustés sur ces 75 points), au niveau 1, et les deux conditions du banc encore en mouvement au
  10e tour (20 calculs = 2 conditions × 10 tours) ;
- à cette itération le modèle est loin des codes : l'écart entre gain prédit et gain vu après les codes vaut 0,10 nd
  en médiane pour les plafonnés et 0,04 nd pour les autres de la même itération, contre 0,0000 aux itérations
  suivantes ; même ceux qui convergent à la première itération demandent 4 tours en médiane (jusqu'à 10), contre 1
  ensuite (2 au plus) ;
- dès l'itération suivante (réajustement sur 237 points), tous les points fixes convergent en 1 ou 2 tours.

Ce sont donc des points fixes **du tout début, sur un modèle grossier très faux**, et non des cycles ou des cas de
bornes. Une cause probable, **non vérifiée** faute d'enregistrement des tours : dans la boucle, les 9 points fixes d'une
itération partagent le même modèle (un seul conditionnement par tour), si bien que les calculs injectés pour une
section déplacent aussi l'équilibre des autres tant que le modèle est grossier.
"""))
    cells.append(md(r"""
### Limites de la partie H

- **Foil rigide** partout.
- **H1** : 6 sections, niveau 1 seulement (une référence de niveau 2 au-delà du degré 6 coûterait 8 s par calcul) ;
  le critère de convergence de la référence suppose que l'erreur est bornée par le dernier pas de degré, ce qui n'est
  pas prudent quand la convergence est lente (cas observé) ; la correction au premier ordre est vérifiée sur les
  sections reconstruites (4 sections, 2 modèles), elle n'est pas dans le point fixe de COSA. On n'a pas identifié
  quelle partie du code de niveau 1 donne des efforts peu lisses en attitude.
- **H2** : la vérité est une surface de degré 4 du niveau 2 (erreur propre jusqu'à 4 mnd par condition, partie G) ;
  M1 n'a vu qu'une condition ; chaque section est jugée seule, sur une copie du modèle (dans la boucle, les points
  fixes d'une itération partagent le modèle, et la titulaire est résolue sur le modèle qui contient les calculs de
  toute l'itération) ; la titulaire elle-même n'est pas réévaluée par un point fixe (avec M1 elle a déjà des données de
  niveau 2, avec M2 non) ; (c) et les 9 conditions ne portent que sur un sous-ensemble ; les sections sont un début de
  suite de Sobol du domaine, pas des candidates choisies par l'EI (les sections que la boucle évalue sont en général
  plus proches de ses données).
- **H3** : les comptes ne sont mesurés qu'à trois tailles de grille (1, 9 et 99 conditions) ; les temps viennent d'une
  machine partagée (charge variable) ; le modèle de coût ne compte ni ce que le point fixe apporte au modèle de COSA
  (des données là où le bateau navigue), ni ce que la surface apporte (des efforts sur toute la boîte, réutilisables).
- **Annexe E** : la boucle n'enregistre pas les déplacements tour par tour ; la cause avancée n'est pas vérifiée.
"""))
    return cells


PARTS = [part_introduction, part_head_table, part_point_fixe, part_reevaluation, part_gradient, part_hf_by_section,
         part_section_speed, part_loop_v2, part_wide_validation, part_consolidation]


def build(out=OUT, quick=False, parts=PARTS):
    cells = [cell for part in parts for cell in part()]
    work = Path(out).resolve().parent
    for cell in cells:
        cell["source"] = (cell["source"].replace("__HERE__", str(HERE)).replace("__WORK__", str(work))
                          .replace("__QUICK__", "True" if quick else "False"))
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "venv-mds", "language": "python", "name": "venv-mds"},
                      "language_info": {"name": "python"}}
    nbf.write(nb, str(out))
    print("written", out, len(cells), "cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only-g", action="store_true", help="head table + part G only (its heavy computation)")
    parser.add_argument("--only-gh", action="store_true", help="head table + parts G and H (H reads part G)")
    args = parser.parse_args()
    if (args.quick or args.only_g or args.only_gh) and Path(args.out).resolve() == OUT:
        parser.error("--quick / --only-g / --only-gh write a working notebook elsewhere (--out), never the delivered one")
    build(args.out, args.quick, [part_head_table, part_wide_validation] if args.only_g else
          [part_head_table, part_wide_validation, part_consolidation] if args.only_gh else PARTS)
