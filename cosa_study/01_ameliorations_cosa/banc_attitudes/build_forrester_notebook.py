"""
Builds forrester_a_l_oeil.ipynb: the standard cases of the attitude bench (problem_att.StdProblem: Forrester in a
section space of dimension 1, Hartmann 6), read by eye. The notebook computes everything in its cells from the records
present when it runs (results/<RESULTS>/<arm>/<case id>/seed<s>.pkl; every seed in the table, one seed in the figures):
re-runnable when more seeds exist. French text, English code.
usage: python build_forrester_notebook.py [results subfolder, default std]   then (1 BLAS thread)
       python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds
              --ExecutePreprocessor.timeout=-1 forrester_a_l_oeil.ipynb
"""
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
RESULTS = sys.argv[1] if len(sys.argv) > 1 else "std"
CONCLUSIONS = r"""
Écrite le 22/12 sur 10 graines par bras (budget 4000 s de codes, plan de départ en plus ; `ascent` : 3 x le budget au
niveau 1, comme dans le banc ; le tableau de la cellule 4 est recalculé à chaque exécution, il fait foi).
1. `v2`, `ego` et `ego_corr` rendent l'optimum global dans les 10 graines (regret médian 1e-5, 2e-7 et 1e-9 nœud).
2. `ascent` rend l'optimum local dans les 10 graines (regret 0,076 nœud) : il ne voit que le niveau 1, et le niveau
   1 de Forrester est trompeur (figures).
3. Temps hors codes médian : `ascent` 1 s, `ego` 7 s, `ego_corr` 9 s, `v2` 86 s ; décisions médianes 240 (appels
   gradient), 21, 25, 8,5.
4. En dimension 1 le problème ne sépare pas les trois bras à modèle : il sert à **voir** comment chacun cherche ;
   le banc qui juge est `hartmann6.ipynb`.
"""

cells = [nbformat.v4.new_markdown_cell(r"""
# Fonctions standard à l'œil : Forrester (et Hartmann 6) dans le banc à attitudes

**Conclusion d'abord** (les figures montrent la graine 0 ; le tableau, toutes les graines présentes).
""" + CONCLUSIONS.strip("\n")),
    nbformat.v4.new_markdown_cell(r"""
## Ce qu'on a mis dans le banc

* **Paysage.** La partie de la traînée de profil qui dépend de la section est la fonction standard $g_l(x)$, avec
  $x = (z + 3)/6 \in [0, 1]^K$ :
  $c_{d0,l}(z) = 0{,}02 + 0{,}003\,\dfrac{g_l(x) - g_{max}}{g_{max} - g_{min}}$, $[g_{min}, g_{max}]$ = étendue du
  niveau haut sur le domaine. La vitesse vraie couvre donc **0,3 nœud** sur le domaine (la profondeur du bassin
  global des autres cas).
* **Niveaux.** Uniquement ceux de la fonction standard : Forrester $f_{low}$ / $f_{high}$ (dimension de l'espace des
  sections 1), Hartmann 6 $U_1(x + 0{,}05)$ / Hartmann (dimension 6). Les autres biais du banc (portance x 1,05,
  traînée induite x 0,9, pente en $z_2$) sont coupés.
* **Contrôle.** La vitesse de chaque niveau est $V_l = a - b\,g_l(x)$ avec **le même** $a$ et $b > 0$ à tous les
  niveaux (vérifié au 1e-12 nœud dans `test_banc.py`) : optimum, optima locaux et classement des sections sont ceux
  de la fonction standard, et l'EGO sur la vitesse voit le problème standard à une transformation affine près.
* Le reste est le banc : 3 attitudes inconnues (lacet, gîte, quête), non-linéarité 0,5, 1 condition de vent,
  2 niveaux de codes (0,4 s par attitude ; 220 s par section + 8 s par attitude), budget 4000 s de codes,
  point fixe sur les codes. Tout le domaine est admissible.
* « Bassin global » = la montée locale de la vitesse vraie depuis la section rendue finit à l'optimum global ;
  « regret » = vitesse vraie optimale - vitesse vraie de la section rendue (nœud).
"""),
    nbformat.v4.new_code_cell(r"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import problem_att as pa

HERE = Path(r"__HERE__")
RESULTS = HERE / "results" / "__RESULTS__"
SEED = 0                                   # the seed of the figures
ARMS = ["v2", "ego", "ego_corr", "ascent"]
ARMS += sorted(p.name for p in RESULTS.iterdir() if p.is_dir() and p.name not in ARMS + ["logs"])  # extra arms
records = [pickle.loads(f.read_bytes()) for f in sorted(RESULTS.glob("*/forrester_*/seed*.pkl"))]
print(len(records), "enregistrements dans", RESULTS)
"""),
    nbformat.v4.new_code_cell(r"""
# Forrester, every seed present: seeds in the global basin and median regret per arm
df = pd.DataFrame([{"bras": r["arm"], "graine": r["seed"], "bassin global": r["in_global"], "regret": r["loss"]}
                   for r in records if r["case"] == "forrester"])
assert not df.duplicated(["bras", "graine"]).any()
df.groupby("bras").agg(graines=("graine", "size"), bassin_global=("bassin global", "sum"),
                       regret_median_noeud=("regret", "median")).reindex(ARMS).round(6)
"""),
    nbformat.v4.new_code_cell(r"""
# Forrester, seed SEED: one figure per arm, same axes
p = pa.make_att_problem("forrester", 0, **pa.STD_DEFAULTS)
z_grid = np.linspace(-3, 3, 601)[:, None]
x_of = lambda z: (np.asarray(z) + 3) / 6                                       # noqa: E731
z_opt, v_opt = p.true_optimum()
LEVEL_STYLE = {1: dict(symbol="circle", dash="dot", name="niveau 1 (f_low)"),
               2: dict(symbol="diamond", dash="solid", name="niveau 2 = vérité (f_high)")}


def figure(r):
    fig = go.Figure()
    for lv, st in LEVEL_STYLE.items():
        fig.add_trace(go.Scatter(x=x_of(z_grid[:, 0]), y=p.level_speed(z_grid, lv), mode="lines", name=st["name"],
                                 line=dict(color="grey", dash=st["dash"])))
    curve = r.get("model_curve")
    if curve is not None:
        z, v, s = curve["z"], np.asarray(curve["speed"]), np.asarray(curve["sigma"])
        fig.add_trace(go.Scatter(x=np.r_[x_of(z), x_of(z)[::-1]], y=np.r_[v + 2 * s, (v - 2 * s)[::-1]],
                                 fill="toself", fillcolor="rgba(31,119,180,0.15)", line=dict(width=0),
                                 name="modèle ± 2 σ annoncé", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x_of(z), y=v, mode="lines", line=dict(color="rgb(31,119,180)"),
                                 name="vitesse lue sur le modèle (fin)"))
    # sections computed, first time at each level, in the order of computation
    seen, order = set(), []
    for zi, lv in zip(r["points_z"][:, 0], r["points_level"]):
        if (round(zi, 12), lv) not in seen:
            seen.add((round(zi, 12), lv))
            order.append((zi, int(lv)))
    n = len(order)
    for lv, st in LEVEL_STYLE.items():
        idx = [i for i, (_, l_) in enumerate(order) if l_ == lv]
        if not idx:
            continue
        zs = np.array([order[i][0] for i in idx])
        fig.add_trace(go.Scatter(x=x_of(zs), y=p.level_speed(zs[:, None], lv), mode="markers",
                                 name=f"sections calculées, niveau {lv} ({len(idx)})",
                                 marker=dict(symbol=st["symbol"], size=8, color=idx, colorscale="Viridis", cmin=0,
                                             cmax=max(n - 1, 1), line=dict(width=0.5, color="black"),
                                             colorbar=dict(title="ordre", x=1.02) if lv == 1 else None),
                                 text=[f"n° {i}" for i in idx]))
    z_ret = r["final"]["z"]
    fig.add_trace(go.Scatter(x=x_of(z_ret), y=p.true_speed(z_ret[None]), mode="markers", name="section rendue",
                             marker=dict(symbol="star", size=18, color="red", line=dict(width=1, color="black"))))
    fig.add_trace(go.Scatter(x=x_of(z_opt), y=[v_opt], mode="markers", name="optimum vrai",
                             marker=dict(symbol="x", size=10, color="black")))
    fig.update_layout(title=f"{r['arm']} : regret {r['loss']:.4f} nœud, bassin global {'oui' if r['in_global'] else 'non'}"
                      f", {n} calculs de section, codes {r['final']['code_s']:.0f} s",
                      xaxis_title="x = (z + 3) / 6 (variable standard de Forrester)", yaxis_title="vitesse (nœud)",
                      yaxis_range=[10.6, 11.0], template="plotly_white", height=430, legend=dict(font=dict(size=10)))
    return fig


for arm in ARMS:
    r = next((q for q in records if q["case"] == "forrester" and q["arm"] == arm and q["seed"] == SEED), None)
    if r is None:
        print(arm, ": pas d'enregistrement pour la graine", SEED)
        continue
    figure(r).show()
"""),
    nbformat.v4.new_markdown_cell(r"""
## Comment lire

* Courbes grises : la vitesse vraie de chaque niveau (pointillé : niveau 1, plein : la vérité). Le niveau 1 de
  Forrester est **trompeur** : son meilleur point ($x \approx 0{,}09$) est dans le bassin de l'optimum *local* de la
  vérité ($x \approx 0{,}14$, 0,069 nœud sous l'optimum global $x \approx 0{,}757$). Un bras qui ne regarde que le niveau 1 (`ascent`) finit donc là.
* Points : les sections que le bras a calculées (rond : niveau 1, losange : niveau 2), couleur = ordre de calcul
  (violet = tôt, jaune = tard), posés sur la courbe vraie du niveau calculé. Étoile rouge : la section rendue.
* Bande bleue : le modèle de vitesse du bras à la fin. Pour `v2`, la vitesse lue par le VPP sur le modèle des
  efforts et l'écart-type **du gain par rapport à sa section courante** qu'il annonce (nul en cette section) ; pour
  les EGO, leur processus gaussien sur la vitesse au niveau haut (réajusté sur toutes leurs données). `ascent` n'a pas
  de modèle.
"""),
]

nb = nbformat.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "venv-mds", "display_name": "venv-mds", "language": "python"}
for c in nb["cells"]:
    c["source"] = c["source"].replace("__HERE__", str(HERE)).replace("__RESULTS__", RESULTS)
nbformat.write(nb, HERE / "forrester_a_l_oeil.ipynb")
print("written", HERE / "forrester_a_l_oeil.ipynb", len(cells), "cells")
