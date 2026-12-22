"""
Builds hartmann6.ipynb: the FAIR test bench on the standard case hartmann6 of the attitude bench (problem_att.StdProblem,
section space of dimension 6), 10 seeds per arm at budget 8000 s (run_std.py, launch_std_seq.ps1; records in
results/std/). The notebook computes everything in its cells from the records present when it runs (any arm found
under results/std/ enters). French text, English code.
usage (rebuild both notebooks from whatever records exist):  powershell -File rebuild_std_notebooks.ps1
"""
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent

cells = [nbformat.v4.new_markdown_cell(r"""
# Hartmann 6 : banc d'essai équitable — qui sort des bassins ?

**Conclusion d'abord** (calculée à l'exécution à partir des enregistrements présents) : voir la cellule
« Conclusion » imprimée sous le tableau (cellule 4). Règle de lecture : **un écart d'une ou deux graines sur 10 entre
deux bras ne les sépare pas** ; l'intervalle à 90 % donné à côté de chaque compte le montre.
"""),
    nbformat.v4.new_markdown_cell(r"""
## Règles d'équité (vérifiées par des `assert` dans la cellule suivante quand c'est possible)

1. **Même problème** pour tous : `hartmann6` (dimension de l'espace des sections 6 ; traînée de profil = Hartmann 6
   mise à l'échelle, vitesse vraie = $a - b\cdot$Hartmann sur 0,3 nœud ; niveau 1 = $U_1(x+0{,}05)$, niveau 2 =
   Hartmann ; 3 attitudes inconnues, non-linéarité 0,5, 1 condition de vent, 2 niveaux de codes). Même empreinte du
   problème dans chaque enregistrement.
2. **Mêmes graines (0-9) et même section de départ** $z = 0$ pour tous.
3. **Même budget de temps de codes modélisé** (8000 s ; 0,4 s par attitude au niveau 1, 220 s par section + 8 s par
   attitude au niveau 2), lu de **deux façons** : (a) le temps de la recherche seule = budget (plan de départ non
   compté) ; (b) plan de départ compris : chaque bras paie son propre plan de départ dans un total = budget + coût du
   plan de départ des boucles (3444 s). Le coût du plan de départ de chaque bras est donné dans le tableau.
   `ascent` (montée de gradient au niveau 1, sans plan de départ) a 3 x le budget, comme dans le banc ; il est lu ici
   aux mêmes temps.
4. **Même plafond de temps réel** : 1 h par run ; les runs arrêtés par le plafond sont marqués et comptés.
5. **Un réglage par défaut par méthode, rien d'ajusté** (réglages imprimés ci-dessous, identiques pour toutes les
   graines sauf la graine elle-même).
6. **La section jugée est celle que la méthode rend par sa propre règle**, jugée par la vitesse vraie exacte :
   « bassin global » = la montée locale de la vitesse vraie depuis cette section finit à l'optimum global (-3,322) ;
   « regret » = vitesse vraie optimale - vitesse vraie de cette section (nœud). Le deuxième bassin de Hartmann
   (-3,203) correspond à un regret d'environ 0,011 nœud.
7. **Temps hors codes** (calcul des modèles et des critères, mesuré) donné à part ; **nombre de décisions
   séquentielles** (mises à jour du modèle ; pour `ascent`, appels gradient) par run donné par bras.
"""),
    nbformat.v4.new_code_cell(r"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import beta

import problem_att as pa

HERE = Path(r"__HERE__")
RESULTS = HERE / "results" / "std"
CASE = "hartmann6_a3_c1_L2_nl0.5"
BUDGET, LOOP_START_S = 8000.0, 3444.0
ARMS = ["v2", "ego", "ego_corr", "ascent"]
ARMS += sorted(d.name for d in RESULTS.iterdir() if (d / CASE).is_dir() and d.name not in ARMS)
records = [pickle.loads(f.read_bytes()) for a in ARMS for f in sorted((RESULTS / a / CASE).glob("seed*.pkl"))]
p = pa.make_att_problem("hartmann6", 0, **pa.STD_DEFAULTS)

# --- fairness checks -------------------------------------------------------------------------------------------------
assert all(r["fingerprint"] == p.fingerprint() for r in records), "same problem"
assert all(r["budget_s"] == BUDGET and r["max_wall_s"] == 3600.0 for r in records), "same budget, same wall cap"
assert all(r["costs"] == p.costs for r in records), "same cost table"
for r in records:                                                    # same start section z = 0
    if r["base_arm"] == "ascent":
        assert np.all(r["points_z"][0] == 0)
    elif r["base_arm"].startswith("v"):
        assert r["settings"]["start_scores"] == [0.0] * p.k
    else:
        assert np.any(np.all(r["start"]["z"] == 0, axis=1))
for a in ARMS:                                                       # one setting per method (seed apart)
    sets = [{k: v for k, v in (r.get("settings") or {}).items() if k != "sobol_seed"} | {"options": r["options"],
            "loop": r.get("loop")} for r in records if r["arm"] == a]
    assert all(s == sets[0] for s in sets), a
    print(f"{a:9s} réglages : {sets[0]}")
loops = {}                                                           # the loops share their start design (same seed)
for r in records:
    if r["base_arm"].startswith("v"):
        loops.setdefault(r["seed"], set()).add(r["start"]["code_s"])
assert all(len(v) == 1 for v in loops.values())
assert np.allclose([p.loss(r["final"]["z"]) for r in records], [r["loss"] for r in records], atol=1e-12)


def trace(r, with_start):
    # (code time, returned section): start z = 0 first, final state last
    t = [{"code_s": 0.0, "z": np.zeros(p.k)}] + list(r["trace"]) + [r["final"]]
    code_s = np.maximum.accumulate([x["code_s"] for x in t]) + (r["start"]["code_s"] if with_start else 0.0)
    return code_s, np.array([x["z"] for x in t])


def at_cost(r, total, with_start=False):
    code_s, z = trace(r, with_start)
    i = np.flatnonzero(code_s <= total)
    return z[i[-1]] if len(i) else z[0]


rows = []
for r in records:
    row = {"bras": r["arm"], "graine": r["seed"], "départ (s)": r["start"]["code_s"],
           "hors codes (s)": r["final"]["outside_s"], "plafond 1 h": bool(r["stopped_by_wall"]),
           "décisions": r.get("n_updates") or r.get("n_calls")}
    for b in (4000.0, 8000.0):
        for tag, z in (("a", at_cost(r, b)), ("b", at_cost(r, b + LOOP_START_S, with_start=True))):
            row[f"global {b:.0f} ({tag})"], row[f"regret {b:.0f} ({tag})"] = p.in_global_basin(z), p.loss(z)
    rows.append(row)
RUNS = pd.DataFrame(rows)
assert not RUNS.duplicated(["bras", "graine"]).any() and set(RUNS["graine"]) <= set(range(10)), "seeds 0-9"
print(len(records), "runs lus :", RUNS.groupby("bras").size().to_dict())
"""),
    nbformat.v4.new_code_cell(r"""
def count_ci(x):
    # k / n with the exact (Clopper-Pearson) 90 % interval of the probability of ending in the global basin
    k, n = int(x.sum()), len(x)
    lo = beta.ppf(0.05, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.95, k + 1, n - k) if k < n else 1.0
    return f"{k}/{n} [{lo:.2f}-{hi:.2f}]"


cols = {}
for b in ("4000", "8000"):
    for tag in ("a", "b"):
        cols[f"global {b} ({tag})"] = (f"global {b} ({tag})", count_ci)
        cols[f"regret méd. {b} ({tag})"] = (f"regret {b} ({tag})", "median")
cols |= {"départ (s)": ("départ (s)", "median"), "décisions méd.": ("décisions", "median"),
         "hors codes méd. (s)": ("hors codes (s)", "median"), "plafond 1 h": ("plafond 1 h", "sum")}
TABLE = RUNS.groupby("bras").agg(**cols).reindex([a for a in ARMS if a in set(RUNS["bras"])])
print("(a) recherche seule = budget ; (b) plan de départ compris, total = budget + 3444 s ; [ ] : intervalle 90 %")
display(TABLE.round(4))
print("Conclusion : à 8000 s (lecture a), bassin global :", ", ".join(f"{a} {TABLE.loc[a, 'global 8000 (a)']}"
      for a in TABLE.index), "; les intervalles qui se recouvrent ne séparent pas les bras.")
"""),
    nbformat.v4.new_code_cell(r"""
# regret versus code time (reading a: search alone), median and quartiles over the seeds, one line per arm
grid = np.linspace(0.0, BUDGET, 161)
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f", "#9467bd", "#8c564b"]
FLOOR = 1e-5                                    # regret below 1e-5 kt drawn at 1e-5 (log axis)
fig = go.Figure()
for arm, c in zip(ARMS, COLORS):
    runs = [r for r in records if r["arm"] == arm]
    if not runs:
        continue
    reg = np.array([[max(p.loss(at_cost(r, t)), FLOOR) for t in grid] for r in runs])
    q1, med, q3 = np.percentile(reg, [25, 50, 75], axis=0)
    fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[q3, q1[::-1]], fill="toself", line=dict(width=0),
                             fillcolor=c, opacity=0.15, legendgroup=arm, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=grid, y=med, mode="lines", line=dict(color=c, width=2.5), legendgroup=arm,
                             name=f"{arm} (médiane de {len(runs)} graines ; bande : quartiles)"))
fig.add_hline(y=0.0108, line=dict(color="black", dash="dot"),
              annotation_text="deuxième bassin de Hartmann (≈ 0,011 nœud)")
fig.update_layout(xaxis_title="temps de codes de la recherche (s, plan de départ non compté)",
                  yaxis_title="regret de la section rendue (nœud)", yaxis_type="log", template="plotly_white",
                  height=480, title="Hartmann 6 : regret selon le temps de codes")
fig.show()
"""),
    nbformat.v4.new_markdown_cell(r"""
## Comment lire

* Une médiane qui reste sur le trait pointillé = la moitié des graines au moins sont restées dans le deuxième bassin ;
  une médiane nettement en dessous = la majorité en est sortie.
* **Un écart d'une ou deux graines sur 10 ne sépare pas deux bras** : avec 10 graines, l'intervalle à 90 % d'un compte
  fait environ ± 0,25 ; deux bras ne sont séparés que si leurs intervalles se recouvrent peu.
* `ascent` ne voit que le niveau 1 (décalé de 0,05 en $x$) : son regret ne descend pas sous l'écart entre l'optimum du
  niveau 1 et celui de la vérité, même dans le bon bassin.
* Un run arrêté par le plafond 1 h n'a pas dépensé tout son budget : sa section est celle rendue à l'arrêt.
"""),
]

nb = nbformat.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "venv-mds", "display_name": "venv-mds", "language": "python"}
for c in nb["cells"]:
    c["source"] = c["source"].replace("__HERE__", str(HERE))
nbformat.write(nb, HERE / "hartmann6.ipynb")
print("written", HERE / "hartmann6.ipynb", len(cells), "cells")
