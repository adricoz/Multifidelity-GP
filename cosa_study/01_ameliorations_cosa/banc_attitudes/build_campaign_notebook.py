"""
Builds campagne_attitudes.ipynb: the campaign of the attitude bench (banc.py, jobs from make_jobs.py, records in
results/campaign/<arm>/<case id>/seed<s>.pkl). The notebook computes every table and the figure in its cells from the
records present when it runs (re-runnable while records arrive). French text, English code.
usage: python build_campaign_notebook.py   then (at most 2 BLAS threads)
       python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds
              --ExecutePreprocessor.timeout=-1 campagne_attitudes.ipynb
"""
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
cells = []
CONCLUSIONS = r"""
Écrite le 22/12 vers 10 h (648 enregistrements sur 740 ; le bloc A est complet sauf 8 runs v2 arrêtés sur erreur).
1. **Non : à 2 dimensions, la v2 ne passe pas devant les EGO quand le niveau haut coûte T par attitude.** À 4 conditions de vent (temps de codes = budget) : bassin global v2 6/10, 4/10, 4/10 pour T = 600, 3600, 10800 s (5/10 à 2 niveaux), contre 10/10, 10/10, 9/10 pour `ego` et 10/10 partout pour `ego_corr` ; perte médiane v2 0,058 nœud à T ≥ 3600 s, contre 0,0004 nœud au plus pour les EGO. Pas de croisement quand T augmente (figure).
2. À 1 condition : v2 7/9, 6/7, 6/7 contre 10/10 pour les deux EGO : 1 à 3 graines d'écart sur les runs lus, ce qui ne sépare pas ; mais 1, 3 et 3 runs v2 se sont arrêtés sur une erreur (section 4) et 0, 5 et 4 ont été arrêtés par le plafond 1 h sans dépenser leur budget.
3. Plan de départ inclus, `ego` tombe à 2/10 à 4 conditions et T ≥ 3600 s (son plan de départ coûte environ 56 T, contre 40 T pour les boucles) ; `ego_corr` reste à 10/10 : c'est le meilleur bras du bloc A dans les deux lectures.
4. Temps hors codes médian : v2 800 à 1100 s par run à 4 conditions, EGO 3 à 22 s.
5. Bloc B (5 dimensions) incomplet (5 ou 6 graines à 3 niveaux) : `ego_corr` y est dans le bassin global dans tous les runs lus sauf un, mais presque tous ses runs à 3 niveaux sont arrêtés par le plafond 1 h. Bloc C : trop peu de runs pour conclure.
"""
# key numbers of the conclusion: (case label, arm) -> (seeds read, seeds in the global basin), reading (a);
# checked by the notebook while the number of seeds is the same (records still arriving otherwise)
KEY_NUMBERS = {(4, "2 niveaux", "v2"): (10, 5), (4, "3 niv., T=600 s", "v2"): (10, 6),
               (4, "3 niv., T=3600 s", "v2"): (10, 4), (4, "3 niv., T=10800 s", "v2"): (10, 4),
               (4, "3 niv., T=600 s", "ego"): (10, 10), (4, "3 niv., T=3600 s", "ego"): (10, 10),
               (4, "3 niv., T=10800 s", "ego"): (10, 9), (4, "3 niv., T=600 s", "ego_corr"): (10, 10),
               (4, "3 niv., T=3600 s", "ego_corr"): (10, 10), (4, "3 niv., T=10800 s", "ego_corr"): (10, 10),
               (1, "3 niv., T=600 s", "v2"): (9, 7), (1, "3 niv., T=3600 s", "v2"): (7, 6),
               (1, "3 niv., T=10800 s", "v2"): (7, 6), (1, "3 niv., T=600 s", "ego"): (10, 10),
               (1, "3 niv., T=3600 s", "ego"): (10, 10), (1, "3 niv., T=10800 s", "ego"): (10, 10)}


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbformat.v4.new_code_cell(text.strip("\n").replace("__HERE__", str(HERE))
                                           .replace("__KEY__", repr(KEY_NUMBERS))))


md(r"""
# Campagne du banc « attitudes » : la boucle v2 passe-t-elle devant l'EGO quand chaque attitude coûte cher ?

**Conclusion** (les tableaux plus bas font foi)

__CONCLUSIONS__
""")

md(r"""
**Les mots utilisés, une fois.**
- *Dimension* : la dimension de l'espace des sections (2 au bloc A, 5 au bloc B). Une section = un point de cet espace.
- *Attitudes* : les 3 inconnues d'équilibre du VPP (dérive, gîte, assiette), à trouver pour chaque section et chaque
  condition de vent ; les efforts sont non linéaires en attitude.
- *Niveaux de codes* : 2 niveaux = le code bon marché (0,4 s par attitude) et le code de référence (8 s par attitude +
  220 s par section pour sa polaire). 3 niveaux = on ajoute au-dessus un code « type CFD » qui coûte **T** secondes par
  attitude et rien par section (T = 600, 3600, 10800 s) ; le niveau le plus haut est la vérité, les autres sont biaisés.
- *Budget* B : temps de codes modélisé alloué à la recherche, 4000 s à 2 niveaux, 4000 + 40 T à 3 niveaux
  (le plan de départ n'est pas compté dedans).
- *Bassin global* : la section rendue est dans le bassin du vrai optimum (une montée exacte depuis elle y arrive à
  0,001 nœud près). *Perte* : vraie vitesse de l'optimum moins vraie vitesse de la section rendue, en nœuds.
- *Lecture « départ inclus »* : on compare tous les bras au même temps de codes total B + S, S = coût du plan de départ
  des boucles dans ce cas ; un bras dont le plan de départ coûte plus cher a moins de temps pour chercher.
- *Plafond 1 h* : chaque run est arrêté après 1 h de temps réel (le même pour tous) ; un run plafonné n'a pas dépensé
  son budget : la comparaison n'est pas à coût de codes égal pour lui.
- *Temps hors codes* : temps réel de calcul de la méthode elle-même (modèles, VPP), mesuré, à part.
- Les bras : `v2` (boucle COSA : modèle des efforts + VPP), `ego` (EGO multi-fidélité sur la vitesse, chaque vitesse
  par point fixe sur le code d'un niveau), `ego_corr` (le même, mais la vitesse du niveau haut = équilibre du niveau
  en dessous + correction au premier ordre par UN calcul du niveau haut par condition), `ascent` (montée de gradient
  au niveau 1 seulement), `ego3_l1` et `ego1` (EGO au niveau 1 seulement : point fixe, ou surface en attitude),
  `ego1_mf` (surface en attitude à chaque niveau), `v1` (ancienne boucle), `v2_r2` (v2 + option R2).
""")

code(r"""
import pickle, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
warnings.simplefilter("ignore")
HERE = Path(r"__HERE__")
sys.path.insert(0, str(HERE))
import problem_att as pa                      # the analytic problem (exact optimum and basins)

RES = HERE / "results" / "campaign"
records = [pickle.loads(f.read_bytes()) for f in sorted(RES.glob("*/*/seed*.pkl"))]
PROBLEMS = {}                                  # the truth does not depend on the number of levels nor on T


def problem(r):
    key = (r["case"], r["n_cond"], r["seed"])
    if key not in PROBLEMS:
        PROBLEMS[key] = pa.make_att_problem(r["case"], r["seed"], n_att=3, n_cond=r["n_cond"], n_levels=2, nl=0.5)
    return PROBLEMS[key]


def loop_start_cost(n_cond, levels, t):
    # plan de départ des boucles (banc.loop_start + _start_design_extended): 60 + e runs niveau 1, 15 sections au
    # niveau 2 (polaire comprise) + e runs, n3 = 2 C (3 + 2) runs au niveau 3, e = max(0, n3 - 15)
    if levels == 2:
        return 60 * 0.4 + 15 * 228.0
    n3 = 2 * n_cond * 5
    e = max(0, n3 - 15)
    return (60 + e) * 0.4 + 15 * 228.0 + e * 8.0 + n3 * t


def trace_arrays(r, with_start=False):
    # (temps de codes, sections rendues) : le départ z = 0 d'abord, l'état final en dernier
    k = len(r["final"]["z"])
    t = [{"code_s": 0.0, "z": np.zeros(k)}] + list(r["trace"]) + [r["final"]]
    code_s = np.array([x["code_s"] for x in t]) + (r["start"]["code_s"] if with_start else 0.0)
    return code_s, np.array([x["z"] for x in t])


def at_cost(r, total, with_start=False):
    # la section rendue au dernier instant où le temps de codes est <= total
    code_s, z = trace_arrays(r, with_start)
    i = np.flatnonzero(np.maximum.accumulate(code_s) <= total)
    return z[i[-1]] if len(i) else z[0]


rows = []
for r in records:
    p, t = problem(r), (r["cfd_s"] or 0.0)
    block = "A" if r["case"] == "two_basins" else ("C" if r["arm"].startswith("v2") else "B")
    b, s = 4000.0 + 40.0 * t * (r["n_levels"] == 3), loop_start_cost(r["n_cond"], r["n_levels"], t)
    za, zb = at_cost(r, b), at_cost(r, b + s, with_start=True)
    rows.append({"bloc": block, "bras": r["arm"], "C": r["n_cond"],
                 "niveaux": "2 niveaux" if r["n_levels"] == 2 else f"3 niv., T={t:g} s", "T": t, "graine": r["seed"],
                 "global (a)": p.in_global_basin(za), "perte (a)": p.loss(za),
                 "global (départ inclus)": p.in_global_basin(zb), "perte (départ inclus)": p.loss(zb),
                 "départ > B+S": r["start"]["code_s"] > b + s and r["arm"] != "ascent",
                 "départ [s]": r["start"]["code_s"], "hors codes [s]": r["final"]["outside_s"],
                 "plafond 1 h": bool(r.get("stopped_by_wall", False)), "codes utilisés [s]": r["final"]["code_s"]})
RUNS = pd.DataFrame(rows)
assert (RUNS["bloc"] == "A").any(), "no record of block A"
# the start cost formula agrees with the loops' records
v2a = RUNS[(RUNS["bras"] == "v2") & (RUNS["bloc"] == "A")]
for _, x in v2a.iterrows():
    assert abs(x["départ [s]"] - loop_start_cost(x["C"], 2 if x["T"] == 0 else 3, x["T"])) < 1e-6
print(len(RUNS), "runs lus :", RUNS.groupby("bloc").size().to_dict())
""")

code(r"""
# jobs that ended without a record (launcher log): the loop stopped on an error; they count as failures of that arm
LOG = (HERE / "campaign_launcher.log").read_text(encoding="utf-8-sig")
failed = sorted(set(re.findall(r"end (\S+) \([\d.]+ min, record False", LOG)))


def key_of(r):
    t = r["cfd_s"]
    return f'{r["arm"]}_{pa.case_id(r["case"], 3, r["n_cond"], r["n_levels"], t, 0.5)}_{r["seed"]}'


present = {key_of(r) for r in records}
ERRORS = [k for k in failed if k not in present]          # still without a record now


def err_row(k):
    m = re.match(r"(\w+?)_(two_basins|k5)_a3_c(\d)_L(\d)(?:_T(\d+))?_nl0\.5_(\d+)$", k)
    arm, case, c, lv, t, s = m.groups()
    return {"bras": arm, "bloc": "A" if case == "two_basins" else "C", "C": int(c),
            "niveaux": "2 niveaux" if lv == "2" else f"3 niv., T={t} s", "graine": int(s)}


ERR = pd.DataFrame([err_row(k) for k in ERRORS], columns=["bras", "bloc", "C", "niveaux", "graine"])
ORDER = ["2 niveaux", "3 niv., T=600 s", "3 niv., T=3600 s", "3 niv., T=10800 s"]


def table(block, arms):
    # one row per (C, niveaux, bras): counts and medians; no statistic on fewer than 5 seeds
    out = []
    for (c, lv, arm), g in RUNS[(RUNS["bloc"] == block) & RUNS["bras"].isin(arms)].groupby(["C", "niveaux", "bras"]):
        n = len(g)
        e = int(((ERR["bloc"] == block) & (ERR["bras"] == arm) & (ERR["C"] == c) & (ERR["niveaux"] == lv)).sum())
        ok = n >= 5
        out.append({"C": c, "niveaux": lv, "bras": arm, "graines": n, "arrêts sur erreur": e,
                    "bassin global (a)": f'{int(g["global (a)"].sum())}/{n}' if ok else f"n={n}<5",
                    "perte méd. (a) [nd]": round(g["perte (a)"].median(), 4) if ok else np.nan,
                    "bassin global (départ inclus)": f'{int(g["global (départ inclus)"].sum())}/{n}' if ok else "",
                    "perte méd. (départ inclus)": round(g["perte (départ inclus)"].median(), 4) if ok else np.nan,
                    "départ > B+S": int(g["départ > B+S"].sum()),
                    "hors codes méd. [s]": round(g["hors codes [s]"].median()) if ok else np.nan,
                    "plafond 1 h": int(g["plafond 1 h"].sum())})
    t = pd.DataFrame(out)
    t["_o"] = t["niveaux"].map(ORDER.index)
    t["_a"] = t["bras"].map(arms.index)
    return t.sort_values(["C", "_o", "_a"]).drop(columns=["_o", "_a"]).reset_index(drop=True)


def check(tab, key_numbers):
    # the numbers quoted in the conclusion, while the number of seeds is the same
    for (c, lv, arm), (n, g) in key_numbers.items():
        row = tab[(tab["C"] == c) & (tab["niveaux"] == lv) & (tab["bras"] == arm)].iloc[0]
        if row["graines"] == n:
            assert row["bassin global (a)"] == f"{g}/{n}", (c, lv, arm, row["bassin global (a)"])
        else:
            print(f"(C={c}, {lv}, {arm}) : {row['graines']} graines au lieu de {n} : conclusion à relire")


short = RUNS.groupby(["bloc", "C", "niveaux", "bras"]).size()
print("cas avec moins de 10 graines :")
print(short[short < 10].to_string() if (short < 10).any() else "aucun")
""")

md(r"""
## 1. À 2 dimensions (bloc A) : la v2 contre l'EGO quand le niveau haut coûte T par attitude

Lecture (a) : la section rendue quand le temps de codes atteint le budget B (plan de départ non compté).
`ego3_l1` et `ego1` ne voient que le niveau 1 : un seul run par graine et par C, au budget de 2 niveaux, lu sur la
ligne « 2 niveaux ». « arrêts sur erreur » : runs sans enregistrement (section 4), qui sont des échecs du bras.
""")

code(r"""
ARMS_A = ["v2", "ego", "ego_corr", "ascent", "ego3_l1", "ego1", "ego1_mf", "v1"]
TAB_A = table("A", ARMS_A)
check(TAB_A, __KEY__)
TAB_A
""")

code(r"""
# one figure: share of seeds in the global basin (reading (a)) versus the cost of the top level
x_of = {"2 niveaux": "2 niveaux", "3 niv., T=600 s": "T=600 s", "3 niv., T=3600 s": "T=3600 s",
        "3 niv., T=10800 s": "T=10800 s"}
colors = {"v2": "#d62728", "ego": "#1f77b4", "ego_corr": "#2ca02c", "ascent": "#7f7f7f"}
fig = make_subplots(rows=1, cols=2, subplot_titles=["1 condition de vent", "4 conditions de vent"], shared_yaxes=True)
for j, c in enumerate((1, 4)):
    for arm, col in colors.items():
        g = TAB_A[(TAB_A["C"] == c) & (TAB_A["bras"] == arm) & (TAB_A["graines"] >= 5)]
        share = [int(s.split("/")[0]) / int(s.split("/")[1]) for s in g["bassin global (a)"]]
        text = [f"{s} graines, plafond 1 h : {w}, erreurs : {e}" for s, w, e in
                zip(g["bassin global (a)"], g["plafond 1 h"], g["arrêts sur erreur"])]
        fig.add_trace(go.Scatter(x=[x_of[v] for v in g["niveaux"]], y=share, mode="lines+markers", name=arm,
                                 line=dict(color=col), legendgroup=arm, showlegend=j == 0, text=text,
                                 marker=dict(size=[14 if w else 8 for w in g["plafond 1 h"]],
                                             symbol=["x" if w else "circle" for w in g["plafond 1 h"]])),
                      row=1, col=j + 1)
fig.update_yaxes(title_text="part des graines dans le bassin global", range=[-0.05, 1.05], row=1, col=1)
fig.update_layout(height=420, title="Bloc A (2 dimensions) : croix = au moins un run arrêté par le plafond 1 h")
fig.show()
""")

md(r"""
## 2. À 5 dimensions (bloc B) : les EGO et la montée, référence pour la boucle réparée ; 3. bloc C : v2 avec et sans R2
""")

code(r"""
TAB_B = table("B", ["ego", "ego_corr", "ascent", "ego3_l1", "ego1", "ego1_mf"])
TAB_B
""")

code(r"""
TAB_C = table("C", ["v2", "v2_r2"]) if (RUNS["bloc"] == "C").any() else pd.DataFrame()
print("bloc C :", len(RUNS[RUNS["bloc"] == "C"]), "runs ; v2_r2 :", int((RUNS["bras"] == "v2_r2").sum()))
TAB_C
""")

md(r"""
## 4. Les runs terminés sans enregistrement
""")

code(r"""
def last_error(k):
    f = RES / "logs" / f"{k}.err"
    lines = [l for l in f.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()] if f.exists() else []
    return lines[-1][:140] if lines else "(journal vide : run relancé ou en cours)"


print(len(failed), "jobs terminés sans enregistrement ;", len(ERRORS), "toujours sans enregistrement :")
for k in failed:
    print(" ", k, "->", "enregistré depuis" if k in present else last_error(k))
""")

nb = nbformat.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "venv-mds", "display_name": "venv-mds", "language": "python"}
for c in nb["cells"]:
    c["source"] = c["source"].replace("__CONCLUSIONS__", CONCLUSIONS.strip("\n"))
nbformat.write(nb, HERE / "campagne_attitudes.ipynb")
print("written", HERE / "campagne_attitudes.ipynb", len(cells), "cells")
