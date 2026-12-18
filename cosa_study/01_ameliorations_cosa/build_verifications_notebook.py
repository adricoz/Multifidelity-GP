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


PARTS = [part_introduction, part_head_table, part_point_fixe]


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
    args = parser.parse_args()
    if args.quick and Path(args.out).resolve() == OUT:
        parser.error("--quick writes a check notebook elsewhere (--out), never the delivered one")
    build(args.out, args.quick)
