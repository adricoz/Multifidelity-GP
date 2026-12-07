"""Builds attitudes_cibles.ipynb: where the VPP equilibria of the hypercube sections fall in the attitude box of the
response surface, how well the section geometry predicts them, and the size of the attitude region a targeted
computation of the efforts would need. Reads results/lhs_twa45 and lhs_twa90 only: no new computation.
Usage: python results/lhs_run/build_attitudes_notebook.py [--overwrite]"""
import sys
from pathlib import Path

import nbformat

TARGET = Path(__file__).resolve().parents[2] / "attitudes_cibles.ipynb"
CELLS = []


def md(text):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# Où tombent les équilibres dans l'espace des attitudes, et peut-on les prédire ?

**Pourquoi.** Aujourd'hui, pour chaque section, on calcule les efforts du foil en 125 attitudes (grille de Chebyshev
5 x 5 x 5) sur toute la boîte du VPP, on en tire une surface de réponse, puis le VPP cherche l'équilibre dedans. Si
l'on sait **où** tombent les équilibres, on peut calculer le torseur seulement là. Ce notebook mesure cette région ;
il ne propose pas encore de méthode.

| | Ce que c'est |
|---|---|
| Attitude | (cant, rake, yaw) = (gîte, assiette, dérive) du VPP, en degrés. Les réglages du foil valent 0 : ce sont aussi les angles de la surface de réponse |
| Boîte de la surface de réponse | cant 0 à 8°, rake $-1{,}5$ à $1{,}5°$, yaw $-6$ à $6°$ (les bornes du VPP) |
| Sections | l'hypercube : 1 000 sections tirées dans le domaine libre, plus MC2 |
| Conditions | TWA 45 et TWA 90, TWS de 6 à 15 nœuds par pas de 0,5 (19 vitesses de vent) |
| Chaîne | NPLLT x NeuralFoil, foil rigide, un départ du VPP |

**Seulement les états à un équilibre.** Deux équilibres du VPP n'apparaissent que voiles réduites (`Flat` < 1, README
point 1) : à TWA 45 au-dessus de 15 nœuds, hors de ces données ; à TWA 90, aucun état de ces fichiers n'a les voiles
réduites. La partie 3 vérifie qu'aucune seconde branche n'apparaît : elle se verrait comme des sections loin de la loi.

**Aucun nouveau calcul** : tout est lu dans `results/lhs_twa45_nf_llt_n5.csv` et `results/lhs_twa90_nf_llt_n5.csv`.
""")

code(r"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

import outils_sections as st

pio.renderers.default = "plotly_mimetype"

# --- parameters ---
TWAS = (45.0, 90.0)
BOX = pd.DataFrame({"min": [0.0, -1.5, -6.0], "max": [8.0, 1.5, 6.0]}, index=st.ANGLES)   # attitude box of the response surface [deg]
TWS_MAX = 15.0                                     # above it, two equilibria at TWA 45 (README point 1)
SHOWN = 5                                          # one section in SHOWN drawn in the 3-D clouds (lighter figures)
TWA_COLOUR = {45.0: "royalblue", 90.0: "crimson"}
WIDTH = (BOX["max"] - BOX["min"]).to_numpy()


def show(fig):
    # readable titles: main title alone in the top margin, smaller subplot titles under it
    fig.update_annotations(font_size=12)
    fig.update_layout(title=dict(x=0.01, xanchor="left", font_size=15), margin=dict(t=110))
    fig.show()


def equilibria(twa):
    # one row per (section, wind speed) with a single equilibrium: attitude, speed, alpha0, row in data.scores
    data = st.load(twa)
    runs = data.runs.drop_duplicates(["section_file", "tws"])
    runs = runs[runs["tws"] <= TWS_MAX]
    if "Flat [-]" in runs:
        runs = runs[runs["Flat [-]"] >= 1 - 1e-6]                   # sails not reduced
    runs = runs.assign(twa=twa, row=runs["section_file"].map(data.row_of))
    return data, runs.assign(alpha0=data.alpha0[runs["row"]])[["twa", "tws", "section_file", "row", "alpha0", "speed", *st.ANGLES]]


datas, eq = {}, []
for twa in TWAS:
    datas[twa], rows = equilibria(twa)
    eq.append(rows)
eq = pd.concat(eq, ignore_index=True)
mc2 = {twa: datas[twa].mc2_runs.loc[lambda d: d.index <= TWS_MAX, st.ANGLES] for twa in TWAS}     # MC2 at every wind speed
print(eq.groupby("twa").agg(sections=("section_file", "nunique"), states=("tws", "size"), tws_min=("tws", "min"), tws_max=("tws", "max")))
""")

md(r"""
## 1. Où tombent les équilibres

Chaque point est l'équilibre d'une section à une vitesse de vent ; la couleur est la vitesse de vent. Le cadre gris
est la boîte de la surface de réponse. Les axes sont **à l'échelle des degrés** : 1° a la même longueur sur les
trois axes. La ligne noire est MC2.
""")

code(r"""
corners = np.array(np.meshgrid(*BOX.to_numpy(), indexing="ij")).reshape(3, -1).T
box_lines = np.concatenate([[corners[a], corners[b], [np.nan] * 3]
                            for a in range(8) for b in range(a) if np.sum(corners[a] != corners[b]) == 1])
fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]], horizontal_spacing=0.02,
                    subplot_titles=[f"TWA {twa:.0f}" for twa in TWAS])
for k, twa in enumerate(TWAS):
    shown = eq[(eq["twa"] == twa) & (eq["row"] % SHOWN == 0)]
    fig.add_scatter3d(x=shown["cant"], y=shown["rake"], z=shown["yaw"], mode="markers", showlegend=False,
                      marker=dict(size=2, color=shown["tws"], colorscale="Viridis", cmin=6, cmax=TWS_MAX, showscale=k == 0,
                                  colorbar=dict(title="TWS [kt]", x=1.0)), row=1, col=k + 1)
    fig.add_scatter3d(x=mc2[twa]["cant"], y=mc2[twa]["rake"], z=mc2[twa]["yaw"], mode="lines", line=dict(color="black", width=6),
                      name="MC2", showlegend=k == 0, row=1, col=k + 1)
    fig.add_scatter3d(x=box_lines[:, 0], y=box_lines[:, 1], z=box_lines[:, 2], mode="lines", line=dict(color="grey"),
                      name="box of the response surface", showlegend=k == 0, row=1, col=k + 1)
true_scale = dict(xaxis=dict(title="cant [deg]", range=list(BOX.loc["cant"])), yaxis=dict(title="rake [deg]", range=list(BOX.loc["rake"])),
                  zaxis=dict(title="yaw [deg]", range=list(BOX.loc["yaw"])), aspectmode="manual",
                  aspectratio=dict(zip("xyz", WIDTH / WIDTH.max())))
fig.update_layout(height=620, scene=true_scale, scene2=true_scale, legend=dict(orientation="h", y=-0.02),
                  title=f"Equilibria of the hypercube sections in the attitude box (one section in {SHOWN} drawn), true scale")
show(fig)


def extent(group):
    # width of the cloud on each angle, as a share of the box [%]
    return pd.Series(100 * np.ptp(group[st.ANGLES].to_numpy(), axis=0) / WIDTH, index=st.ANGLES)


every_tws = eq.groupby("twa").apply(extent)
one_tws = eq.groupby(["twa", "tws"]).apply(extent).groupby("twa").agg(["min", "max"])
summary = pd.concat({"all wind speeds": every_tws, "one wind speed (min)": one_tws.xs("min", axis=1, level=1),
                     "one wind speed (max)": one_tws.xs("max", axis=1, level=1)}, axis=1)
print("width of the equilibria on each angle [% of the box width]:")
display(summary.round(1))
volume = eq.groupby(["twa", "tws"]).apply(lambda g: 100 * np.prod(np.ptp(g[st.ANGLES].to_numpy(), axis=0) / WIDTH))
print("box around the equilibria of ONE condition [% of the volume of the box]: "
      + "; ".join(f"TWA {twa:.0f}: {v.min():.3f} to {v.max():.3f}" for twa, v in volume.groupby(level=0)))
""")

md(r"""
**Comment lire.** Le tableau donne la largeur occupée par les équilibres sur chaque angle, en pourcentage de la
largeur de la boîte : toutes vitesses de vent ensemble, puis à **une** vitesse de vent (la plus petite et la plus
grande largeur sur les 19). La dernière ligne donne le volume de la boîte qui entoure les équilibres d'une condition.

## 2. À une condition : une ligne, qui se déplace avec le vent

À une condition fixée (TWA, TWS), les équilibres sont près d'une ligne (README point 3). La figure montre, pour chaque
vitesse de vent, l'intervalle occupé sur chaque angle par les 1 000 sections (bande colorée), MC2 (trait noir) et les
bornes de la boîte (gris).
""")

code(r"""
fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=[f"{angle} [deg]" for angle in st.ANGLES])
for twa in TWAS:
    band = eq[eq["twa"] == twa].groupby("tws")[st.ANGLES].agg(["min", "max"])
    for j, angle in enumerate(st.ANGLES):
        fig.add_scatter(x=np.r_[band.index, band.index[::-1]], y=np.r_[band[(angle, "min")], band[(angle, "max")][::-1]], fill="toself",
                        line=dict(color=TWA_COLOUR[twa], width=0.5), opacity=0.4, name=f"TWA {twa:.0f}: the 1 000 sections",
                        legendgroup=f"band {twa}", showlegend=j == 0, row=1, col=j + 1)
        fig.add_scatter(x=mc2[twa].index, y=mc2[twa][angle], mode="lines", line=dict(color=TWA_COLOUR[twa], width=2.5, dash="dash"),
                        name=f"TWA {twa:.0f}: MC2", legendgroup=f"mc2 {twa}", showlegend=j == 0, row=1, col=j + 1)
for j, angle in enumerate(st.ANGLES):
    for bound in BOX.loc[angle]:
        fig.add_hline(y=bound, line=dict(color="grey", width=1), row=1, col=j + 1)
    fig.update_xaxes(title_text="TWS [kt]", row=1, col=j + 1)
fig.update_layout(height=470, legend=dict(orientation="h", y=-0.25), title="Interval of each angle over the sections, at every wind speed (grey: the box)")
show(fig)
""")

md(r"""
**Comment lire.** La hauteur d'une bande à une vitesse de vent est ce que la forme de la section peut changer à
l'attitude d'équilibre ; son déplacement avec la vitesse de vent est ce que le vent change. Le yaw dépend surtout de
la section, le cant surtout du vent.

## 3. Prédire l'attitude d'équilibre à partir de la géométrie

Pour chaque condition et chaque angle, on ajuste l'angle d'équilibre en fonction de la section, par moindres carrés,
avec quatre jeux de variables :

| Prédicteur | Variables | Coefficients |
|---|---|---|
| $\alpha_0$, linéaire | $\alpha_0$ | 2 |
| $\alpha_0$, degré 2 | $\alpha_0$, $\alpha_0^2$ | 3 |
| 10 caractéristiques, linéaire | les 10 caractéristiques géométriques (équivalent : les 10 scores) | 11 |
| 10 caractéristiques, degré 2 | les mêmes, avec carrés et produits | 66 |

Les caractéristiques sont une transformation linéaire inversible des scores : un polynôme de degré 1 ou 2 en l'un
est un polynôme du même degré en l'autre. Les deux dernières lignes ne supposent donc rien sur le choix des variables.

**L'erreur est celle de la prédiction d'une section que la loi n'a pas vue** (« leave-one-out », formule exacte) :
on donne sa moyenne quadratique et son **maximum** sur les 1 000 sections. Le maximum est ce qui compte pour placer
une région de calcul : c'est le pire cas vu, sans hypothèse sur la loi des erreurs.
""")

code(r"""
PREDICTORS = {"alpha0, linear": lambda d, rows: st.polynomial(d.alpha0[rows][:, None], 1),
              "alpha0, degree 2": lambda d, rows: st.polynomial(d.alpha0[rows][:, None], 2),
              "10 characteristics, linear": lambda d, rows: st.polynomial(d.dz[rows], 1),
              "10 characteristics, degree 2": lambda d, rows: st.polynomial(d.dz[rows], 2)}
DASH = dict(zip(PREDICTORS, [None, "dot", "dash", "dashdot"]))


def loo_residuals(A, y):
    # error on each point when it is predicted by the least-squares law fitted WITHOUT it (exact formula)
    leverage = np.einsum("ij,ji->i", A, np.linalg.pinv(A))
    return (y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) / (1 - leverage)


residuals = []                                     # one row per (condition, predictor, angle, section)
for (twa, tws), group in eq.groupby(["twa", "tws"]):
    rows = group["row"].to_numpy()
    for name, design in PREDICTORS.items():
        A = design(datas[twa], rows)
        for angle in st.ANGLES:
            residuals.append(pd.DataFrame({"twa": twa, "tws": tws, "predictor": name, "angle": angle, "section_file": group["section_file"].to_numpy(),
                                           "value": group[angle].to_numpy(), "error": loo_residuals(A, group[angle].to_numpy())}))
residuals = pd.concat(residuals, ignore_index=True)
errors = (residuals.groupby(["twa", "tws", "predictor", "angle"])
          .agg(rms=("error", lambda e: np.sqrt(np.mean(e ** 2))), max=("error", lambda e: np.abs(e).max()), spread=("value", "std"))
          .reset_index())

fig = make_subplots(rows=2, cols=3, shared_xaxes=True, horizontal_spacing=0.07, vertical_spacing=0.1,
                    subplot_titles=[f"TWA {twa:.0f}, {angle}" for twa in TWAS for angle in st.ANGLES])
for i, twa in enumerate(TWAS):
    for j, angle in enumerate(st.ANGLES):
        mine = errors[(errors["twa"] == twa) & (errors["angle"] == angle)]
        spread = mine.drop_duplicates("tws")
        fig.add_scatter(x=spread["tws"], y=spread["spread"], mode="lines", line=dict(color="grey", width=3), name="spread over the sections (no prediction)",
                        legendgroup="spread", showlegend=i + j == 0, row=i + 1, col=j + 1)
        for name, colour in zip(PREDICTORS, ["crimson", "crimson", "royalblue", "royalblue"]):
            p = mine[mine["predictor"] == name]
            fig.add_scatter(x=p["tws"], y=p["max"], mode="lines", line=dict(color=colour, dash=DASH[name]), name=f"{name}: max error",
                            legendgroup=name, showlegend=i + j == 0, row=i + 1, col=j + 1)
        fig.update_yaxes(type="log", row=i + 1, col=j + 1)
fig.update_xaxes(title_text="TWS [kt]", row=2)
fig.update_yaxes(title_text="error [deg]", col=1)
fig.update_layout(height=720, legend=dict(orientation="h", y=-0.12),
                  title="Largest error of the predicted equilibrium angle over the 1 000 sections (section left out of the fit)")
show(fig)

table = errors.groupby(["twa", "predictor", "angle"])[["rms", "max"]].max().unstack("angle")
table.columns = [f"{stat} {angle} [deg]" for stat, angle in table.columns]
print("error of the prediction, the worst of the 19 wind speeds:")
display(table.round(3))
print("spread of the angles over the sections (the error with no prediction), the largest of the 19 wind speeds [deg]:")
display(errors.drop_duplicates(["twa", "tws", "angle"]).groupby(["twa", "angle"])["spread"].max().unstack().round(3))
""")

md(r"""
**Comment lire.** En gris, la dispersion de l'angle sur les sections : l'erreur qu'on ferait sans rien savoir de la
section. En rouge, les prédicteurs qui n'utilisent que $\alpha_0$ ; en bleu, ceux qui utilisent toute la géométrie.
Les courbes sont des **maximums** sur 1 000 sections.

**Qui fait l'erreur maximale ?** Une seconde branche se verrait ici : les deux équilibres observés à 16/45 diffèrent
d'environ 1,7° de cant, et une section passée sur l'autre branche **sauterait** d'une vitesse de vent à la suivante.
Une section seulement mal décrite par la loi resterait loin à toutes les vitesses, sans saut. Le tableau donne les
sections les plus loin de la loi de degré 2, la place de leur $\alpha_0$ dans l'hypercube (rang en %), et leur plus
grand saut de cant d'une vitesse de vent à la suivante, comparé à celui de la section médiane.
""")

code(r"""
alpha0 = eq.drop_duplicates("section_file").set_index("section_file")["alpha0"]
jump = (eq.sort_values("tws").groupby(["twa", "section_file"])["cant"].diff().abs()
        .groupby(eq["section_file"]).max())                         # largest cant step between consecutive wind speeds, both TWA
far = (residuals[residuals["predictor"] == "10 characteristics, degree 2"].assign(error=lambda d: d["error"].abs())
       .groupby("section_file").agg(**{"largest error [deg]": ("error", "max"),
                                       "conditions with error > 0.1 deg": ("error", lambda e: int((e > 0.1).sum()))}))
far = far.sort_values("largest error [deg]", ascending=False).head(10)
far["alpha0 [deg]"] = alpha0[far.index]
far["alpha0 rank [%]"] = 100 * alpha0.rank(pct=True)[far.index]
far["largest cant jump [deg]"] = jump[far.index]
print(f"alpha0 of the hypercube: {alpha0.min():.2f} to {alpha0.max():.2f} deg; largest cant jump of the median section: {jump.median():.3f} deg")
display(far.round(3))
""")

md(r"""
**Combien de sections faut-il pour ajuster la loi ?** Ci-dessus, la loi est ajustée sur 1 000 sections : c'est le
coût qu'on veut éviter. On l'ajuste maintenant sur $n$ sections tirées au hasard, et on mesure l'erreur maximale sur
toutes les autres (médiane de 5 tirages, pire condition des 19 vitesses de vent).
""")

code(r"""
# --- parameters ---
N_FIT = (5, 10, 15, 25, 50, 100, 200, 400)        # sections used to fit the law
DRAWS = 5
rng = np.random.default_rng(0)


def held_out_error(A, y, n_fit):
    # largest error on the sections NOT used for the fit, median over random draws of the fitted sections
    worst = []
    for _ in range(DRAWS):
        order = rng.permutation(len(y))
        fit, test = order[:n_fit], order[n_fit:]
        worst.append(np.abs(A[test] @ np.linalg.lstsq(A[fit], y[fit], rcond=None)[0] - y[test]).max())
    return np.median(worst)


curves = []
for (twa, tws), group in eq.groupby(["twa", "tws"]):
    rows = group["row"].to_numpy()
    for name in ("alpha0, linear", "10 characteristics, linear", "10 characteristics, degree 2"):
        A = PREDICTORS[name](datas[twa], rows)
        for n_fit in N_FIT:
            if n_fit > A.shape[1]:                                       # at least one section more than coefficients
                curves += [{"twa": twa, "tws": tws, "predictor": name, "angle": angle, "n": n_fit,
                            "max": held_out_error(A, group[angle].to_numpy(), n_fit)} for angle in st.ANGLES]
curves = pd.DataFrame(curves).groupby(["twa", "predictor", "angle", "n"])["max"].max().reset_index()     # worst wind speed

fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07, subplot_titles=[f"{angle}" for angle in st.ANGLES])
for twa in TWAS:
    for name in curves["predictor"].unique():
        for j, angle in enumerate(st.ANGLES):
            c = curves[(curves["twa"] == twa) & (curves["predictor"] == name) & (curves["angle"] == angle)]
            fig.add_scatter(x=c["n"], y=c["max"], mode="lines+markers", line=dict(color=TWA_COLOUR[twa], dash=DASH[name]),
                            name=f"TWA {twa:.0f}, {name}", legendgroup=f"{twa} {name}", showlegend=j == 0, row=1, col=j + 1)
fig.update_xaxes(type="log", title_text="sections used for the fit")
fig.update_yaxes(type="log", title_text="largest error [deg]", col=1)
fig.update_yaxes(type="log")
fig.update_layout(height=500, legend=dict(orientation="h", y=-0.3),
                  title="Largest error on the sections not used for the fit, against the number of sections used (worst wind speed)")
show(fig)
display(curves.pivot_table(index=["twa", "predictor"], columns=["angle", "n"], values="max").round(3))
""")

md(r"""
**Comment lire.** Plus une courbe descend vite, moins il faut de sections calculées pour connaître la loi. Une loi en
$\alpha_0$ seul a 2 coefficients : quelques sections suffisent, mais son erreur ne descend pas sous un plancher (ce
que $\alpha_0$ ne dit pas de la forme). Une loi sur toute la géométrie descend plus bas, mais demande plus de
sections.

## 4. La taille de la région à calculer

**Définition.** Pour une section et une condition, la région à calculer est la boîte centrée sur l'attitude
prédite, de demi-largeur sur chaque angle égale à **l'erreur maximale** de la partie 3 (loi ajustée sur les 1 000
sections). On la compare à la boîte de la surface de réponse :

- **par condition** : le volume de cette petite boîte ;
- **par section**, sur toutes ses conditions (les 19 vitesses de vent d'une TWA, ou des deux TWA) : la boîte qui
  contient toutes ses petites boîtes, puisque les efforts ne dépendent que de l'attitude, pas du vent.
""")

code(r"""
half = errors.set_index(["twa", "tws", "predictor", "angle"])["max"].unstack("angle")[st.ANGLES]      # half-widths [deg]
per_condition = 100 * np.prod(2 * half.to_numpy() / WIDTH, axis=1)
print("region of ONE condition [% of the volume of the box], the largest of the 19 wind speeds:")
display(pd.Series(per_condition, index=half.index).groupby(["twa", "predictor"]).max().unstack("twa").round(4))


def section_region(group, name, twas):
    # box [deg] containing the regions of one section at all its conditions of the TWA in `twas`, clipped to the box
    g = group[group["twa"].isin(twas)]
    h = half.xs(name, level="predictor").loc[list(zip(g["twa"], g["tws"]))].to_numpy()
    a = g[st.ANGLES].to_numpy()
    low, high = np.maximum((a - h).min(axis=0), BOX["min"]), np.minimum((a + h).max(axis=0), BOX["max"])
    return low, high


rows = []
for name in PREDICTORS:
    for label, twas in (("TWA 45", (45.0,)), ("TWA 90", (90.0,)), ("TWA 45 and 90", TWAS)):
        shares = [100 * np.prod((high - low) / WIDTH) for low, high in
                  (section_region(g, name, twas) for _, g in eq.groupby("section_file") if g["twa"].isin(twas).any())]
        rows.append({"predictor": name, "conditions": label, "median [% of the box]": np.median(shares), "largest [% of the box]": np.max(shares)})
print("box containing the regions of one section over all its wind speeds [% of the volume of the box], over the sections:")
display(pd.DataFrame(rows).set_index(["predictor", "conditions"]).round(2))
""")

md(r"""
**La figure.** Trois sections : MC2 et les deux sections de l'hypercube aux $\alpha_0$ extrêmes. Pour chacune, ses
équilibres aux 19 vitesses de vent des deux TWA, et autour de chacun la région de calcul du prédicteur le plus
simple ($\alpha_0$, linéaire : barres d'erreur). Axes à l'échelle des degrés, dans la boîte.
""")

code(r"""
# --- parameters ---
REGION_PREDICTOR = "alpha0, linear"

chosen = {"MC2": datas[45.0].names[0], f"lowest alpha0 ({alpha0.min():.1f} deg)": alpha0.idxmin(),
          f"highest alpha0 ({alpha0.max():.1f} deg)": alpha0.idxmax()}
fig = go.Figure()
fig.add_scatter3d(x=box_lines[:, 0], y=box_lines[:, 1], z=box_lines[:, 2], mode="lines", line=dict(color="grey"), name="box of the response surface")
for (label, name), colour in zip(chosen.items(), ["black", "seagreen", "darkorange"]):
    for twa in TWAS:
        if name == datas[45.0].names[0]:
            g = mc2[twa].reset_index().assign(twa=twa)
        else:
            g = eq[(eq["section_file"] == name) & (eq["twa"] == twa)]
        h = half.xs(REGION_PREDICTOR, level="predictor").loc[list(zip(g["twa"], g["tws"]))]
        fig.add_scatter3d(x=g["cant"], y=g["rake"], z=g["yaw"], mode="lines+markers", name=f"{label}, TWA {twa:.0f}",
                          line=dict(color=colour, width=4, dash="solid" if twa == 45.0 else "dash"), marker=dict(size=2, color=colour),
                          error_x=dict(array=h["cant"], color=colour, thickness=1), error_y=dict(array=h["rake"], color=colour, thickness=1),
                          error_z=dict(array=h["yaw"], color=colour, thickness=1))
fig.update_layout(height=650, scene=true_scale, legend=dict(orientation="h", y=-0.02),
                  title=f"Equilibria of three sections at every wind speed, with the region to compute ({REGION_PREDICTOR}); solid TWA 45, dashed TWA 90")
show(fig)
""")

md(r"""
**Comment lire.** Chaque trait est le chemin d'une section dans l'espace des attitudes quand le vent monte ; les
barres sont la région à calculer autour de chaque équilibre.

## 5. Donner au VPP les efforts dont il a besoin, et pas plus

Au lieu de construire la surface de réponse, on donne au VPP les efforts **exacts** aux attitudes qu'il demande. Quatre
façons de faire, comparées sur MC2 et 10 sections de l'hypercube (réparties en $\alpha_0$, les deux extrêmes compris),
à TWA 45 et 90 et 7 vitesses de vent de 6 à 15 nœuds (14 conditions par section) :

| Méthode | Ce qu'elle fait |
|---|---|
| A. Couplage direct, départ fixe | le VPP demande au code chaque attitude dont il a besoin, depuis son départ habituel |
| B. Couplage direct, départ prédit | le même, depuis l'attitude prédite par $\alpha_0$ (partie 3) |
| C. Couplage direct, continuation | le même, depuis l'équilibre de la section au vent précédent ; les attitudes déjà calculées pour la section sont réutilisées |
| D. Bande de confiance | les efforts sont pris **linéaires** autour d'un centre (4 calculs : le centre et un pas de 0,1° sur chaque angle) ; l'équilibre est gardé s'il tombe dans la bande du centre (l'erreur maximale de la prédiction par $\alpha_0$ à cette condition, partie 3) ; sinon un nouveau centre est posé là où il est tombé. Un centre sert à toutes les conditions de la section dont l'attitude prédite tombe dans sa bande |

**Le « code » de ce test est la surface de réponse de chaque section** (exacte en ses 125 attitudes) : aucun calcul
aéro, on compte les appels qu'un code aussi lisse demanderait. Les résolutions directes dérivent avec un pas de
$10^{-3}$ (un vrai code est bruité au pas par défaut de $1{,}5\times10^{-8}$).

**La référence** : la surface complète, l'équilibre convergé le plus rapide entre le départ fixe (celui de l'étude) et
le départ prédit. Le coût de la surface est de **125 calculs par section, quel que soit le nombre de conditions**.

Script : `results/lhs_run/attitude_trust_test.py` ; résultats : `results/attitude_trust_test.csv`.
""")

code(r"""
METHOD_COLOUR = {"A direct, fixed start": "grey", "B direct, predicted start": "darkorange", "C direct, continuation": "royalblue",
                 "D trust band": "seagreen"}
SURFACE_RUNS = 125                                 # code runs of the whole response surface, for any number of conditions

test = pd.read_csv(st.OUT / "attitude_trust_test.csv")
test["speed error [kt]"] = test["speed"] - test["ref_speed"]
test["attitude error [deg]"] = np.abs(test[st.ANGLES].to_numpy() - test[[f"ref_{a}" for a in st.ANGLES]].to_numpy()).max(axis=1)
per_section = test.groupby(["method", "section_file"]).agg(runs=("new_code_runs", "sum"), conditions=("tws", "size")).reset_index()
print(f"{test['section_file'].nunique()} sections x {per_section['conditions'].max()} conditions; "
      f"the whole response surface: {SURFACE_RUNS} code runs per section")
display(test.groupby("method").agg(**{"converged [%]": ("converged", lambda c: 100 * c.mean()),
                                      "code runs per condition (mean)": ("new_code_runs", "mean"),
                                      "largest |speed error| [kt]": ("speed error [kt]", lambda e: e.abs().max()),
                                      "largest attitude error [deg]": ("attitude error [deg]", "max")})
        .join(per_section.groupby("method")["runs"].agg(**{"code runs per section (mean)": "mean", "code runs per section (max)": "max"}))
        .round(4))

fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                    subplot_titles=("Code runs of one section, its 14 conditions", "Code runs as the conditions of a section are solved (mean)"))
for method, colour in METHOD_COLOUR.items():
    runs = per_section[per_section["method"] == method]
    fig.add_box(y=runs["runs"], name=method.split(" ")[0], marker_color=colour, boxpoints="all", showlegend=False, row=1, col=1)
    mine = test[test["method"] == method].sort_values(["section_file", "twa", "tws"])
    cumulative = mine.groupby("section_file")["new_code_runs"].cumsum().groupby(mine.groupby("section_file").cumcount()).mean()
    fig.add_scatter(x=cumulative.index + 1, y=cumulative, mode="lines+markers", line_color=colour, name=method, row=1, col=2)
for col in (1, 2):
    fig.add_hline(y=SURFACE_RUNS, line=dict(color="black", dash="dash"), row=1, col=col)
fig.update_yaxes(type="log", title_text="code runs", col=1)
fig.update_yaxes(type="log", col=2)
fig.update_xaxes(title_text="conditions solved (TWA 45 by rising wind, then TWA 90)", row=1, col=2)
fig.update_layout(height=500, legend=dict(orientation="h", y=-0.25),
                  title="Cost in code runs (dashed: the whole response surface, 125 runs for any number of conditions)")
show(fig)
""")

md(r"""
**Comment lire.** À gauche, le coût total d'une section pour ses 14 conditions, par méthode. À droite, comment ce coût
monte quand on résout ses conditions l'une après l'autre : une méthode qui réutilise ses calculs monte moins vite que
le nombre de conditions. La ligne en tirets est la surface complète.

**La précision.** L'écart à la référence, en vitesse et en attitude, de la méthode D ; et les conditions où, **dans ce
test**, le départ fixe est tombé sur un équilibre plus lent que celui trouvé depuis l'attitude prédite. Le résultat
d'un départ dépend aussi de l'état laissé dans MDS par les résolutions précédentes (`IntensSYVPP.solve`) : pour ces
sections, le fichier de l'hypercube a le bon équilibre (vérifié le 04/12), les parties 1 à 4 ne sont pas touchées.
""")

code(r"""
trust = test[test["method"] == "D trust band"]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=("Speed: trust band - reference [kt]", "Centres built per condition"))
for twa in TWAS:
    mine = trust[trust["twa"] == twa]
    fig.add_scatter(x=mine["tws"] + (0.15 if twa == 90.0 else -0.15), y=mine["speed error [kt]"], mode="markers", marker=dict(color=TWA_COLOUR[twa], size=7),
                    text=mine["section_file"], name=f"TWA {twa:.0f}", row=1, col=1)
    fig.add_scatter(x=mine["tws"] + (0.15 if twa == 90.0 else -0.15), y=mine["centres_built"], mode="markers", marker=dict(color=TWA_COLOUR[twa], size=7),
                    text=mine["section_file"], showlegend=False, row=1, col=2)
fig.update_xaxes(title_text="TWS [kt]")
fig.update_layout(height=430, legend=dict(orientation="h", y=-0.2), title="The trust band against the whole response surface")
show(fig)

slower = test.drop_duplicates(["section_file", "twa", "tws"])
slower = slower[(slower["ref_from"] == "predicted") & (slower["ref_speed"] - slower["fixed_start_speed"] > 0.01)]
print(f"conditions where the fixed start of the study ends on a slower equilibrium than the predicted start: {len(slower)} of "
      f"{len(test.drop_duplicates(['section_file', 'twa', 'tws']))}")
display(slower[["section_file", "alpha0", "twa", "tws", "fixed_start_speed", "ref_speed"]].round(3))
""")

md(r"""
**Les limites de ce test.**

- Le « code » est une surface lisse et exacte. Un vrai code (NPLLT x NeuralFoil) a un bruit de convergence : le pas
  des dérivées et le pas de 0,1° du modèle linéaire devront être choisis au-dessus de ce bruit.
- La bande vient de l'hypercube (1 000 sections) ; avec moins de sections pour l'ajuster, elle serait plus large
  (partie 3).
- 11 sections, 14 conditions, foil rigide, états à un seul équilibre.

## 6. La bande de confiance avec le vrai code

La même méthode D, avec **NPLLT x NeuralFoil** (la chaîne de l'étude) à la place de la surface : MC2 et deux sections
de l'hypercube (aux quartiles de $\alpha_0$), à TWA 45 / TWS 14 (un seul équilibre). Trois contrôles :

1. **Le bruit du code.** Le code au centre prédit, deux fois ; puis un pas de 0,01°, 0,1° et 0,3° sur chaque angle.
   Si le code était bruité, les pentes changeraient avec le pas.
2. **La méthode D** avec le code (modèle linéaire, pas de 0,1°).
3. **Le contrôle à l'équilibre.** Le code calculé exactement à l'attitude trouvée ; les 6 équations du VPP avec ces
   efforts exacts (résidu ; le VPP déclare un équilibre en dessous de $10^{-4}$) ; puis une passe de plus, le modèle
   recentré sur cette attitude (valeur exacte du code, mêmes pentes).

Script : `results/lhs_run/attitude_trust_code.py` ; résultats : `results/attitude_trust_code*.csv`.
""")

code(r"""
OUTPUTS = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]

real = pd.read_csv(st.OUT / "attitude_trust_code.csv")
noise = pd.read_csv(st.OUT / "attitude_trust_code_noise.csv")
runs = pd.read_csv(st.OUT / "attitude_trust_code_runs.csv")
print(f"code runs: {len(runs)}, {runs['seconds'].mean():.2f} s each on average; the same run twice differs by "
      f"{noise.loc[noise['check'] == 'repeat', 'difference'].max():.1e} (deterministic code)")
real["attitude gap to the surface [deg]"] = np.abs(real[st.ANGLES].to_numpy() - real[[f"ref_{a}" for a in st.ANGLES]].to_numpy()).max(axis=1)
display(real.set_index("section_file")[["alpha0", "centres_built", "residual_with_exact_efforts", "recentred_converged", "recentred_move_deg",
                                        "speed", "recentred_speed", "ref_speed", "attitude gap to the surface [deg]"]]
        .rename(columns={"speed": "speed D [kt]", "recentred_speed": "speed D recentred [kt]", "ref_speed": "speed whole surface [kt]"}).round(4))

slopes = noise[noise["check"] == "slope"].copy()
for j, name in enumerate(OUTPUTS):
    slopes[name] = (slopes[f"code_y{j}"] - slopes[f"surface_y{j}"]) / slopes[f"surface_y{j}"].abs()
print("slope of the code against the slope of the surface, (code - surface) / |surface|, for each step [deg]:")
display(slopes.pivot_table(index=["angle", "step"], values=OUTPUTS, aggfunc=lambda v: v.abs().max())[OUTPUTS].round(3))
""")

md(r"""
**Comment lire.** Le premier tableau : pour chaque section, le nombre de centres construits, le résidu des équations
avec les efforts exacts à l'équilibre trouvé, ce que change une passe recentrée, et la vitesse comparée à celle de
la surface complète. Le second : l'écart relatif entre la pente du code et celle de la surface, au pire sur les trois
sections. **Si l'écart ne dépend pas du pas, ce n'est pas du bruit du code** : c'est la surface qui se trompe sur la
pente.

## 7. Le profil entier : 48 nœuds, avec le vrai code

La méthode D avec NPLLT x NeuralFoil (rigide) sur les 48 nœuds de `profile_v2` où MC2 a un équilibre, pour MC2 et
quatre sections au hasard du profil (réparties en $\alpha_0$). **La référence** est celle de l'étude : la surface
complète, règle « le plus rapide » (`results/profile_profile_v2_nf_llt_fastest.csv`).

- **La prédiction, nœud par nœud** : la loi attitude $= a + b\,\alpha_0$ ajustée sur les **100 sections au hasard** du
  profil (sans les sections testées) ; la bande est sa plus grande erreur « leave-one-out » sur elles.
- **Le partage** : les nœuds d'une section sont résolus par TWA puis TWS croissants ; un modèle linéaire (4 calculs)
  sert à tous les nœuds dont le départ tombe dans sa bande.
- **Les nœuds à plusieurs équilibres** (10 nœuds) : la méthode part aussi des départs supplémentaires de la règle
  « le plus rapide » et garde le plus rapide.
- **À chaque nœud** : le code calculé à l'équilibre trouvé (1 calcul), le résidu des équations avec ces efforts
  exacts, et une passe recentrée.

**Le gain sur le profil** est l'objectif de COSA : $\sum_c w_c\,(V_c - V_c^{MC2})$, sur les nœuds où la section et
MC2 ont un équilibre dans les deux méthodes ; MC2 est calculé par la même méthode que la section.

Script : `results/lhs_run/attitude_trust_profile.py` ; résultats : `results/attitude_trust_profile.csv`.
""")

code(r"""
profile_test = pd.read_csv(st.OUT / "attitude_trust_profile.csv")
reference = pd.read_csv(st.OUT / "profile_profile_v2_nf_llt_fastest.csv")[["section_file", "node", "converged", "speed"]]
both = profile_test.merge(reference, on=["section_file", "node"], suffixes=("", "_ref"))
both = both[both["converged"] & (both["converged_ref"] == True)]                                      # noqa: E712
both["final speed"] = both["recentred_speed"].fillna(both["speed"])                                    # after the recentred pass
both["final - surface [kt]"] = both["final speed"] - both["speed_ref"]
mc2_name = profile_test["section_file"].iloc[0]


def profile_gain(column):
    # sum of w (V - V_MC2) over the nodes where the section and MC2 both have an equilibrium
    mc2_speed = both[both["section_file"] == mc2_name].set_index("node")[column]
    d = both[both["node"].isin(mc2_speed.index)]
    return (d["weight"] * (d[column] - d["node"].map(mc2_speed))).groupby(d["section_file"]).sum()


table = profile_test.groupby("section_file").agg(**{"alpha0 [deg]": ("alpha0", "first"), "nodes": ("node", "size"),
                                                    "converged": ("converged", "sum"),
                                                    "code runs, linear models": ("code_runs_d", "sum"),
                                                    "code runs, with the check at each node": ("code_runs_total", "sum"),
                                                    "centres": ("centres_of_section", "max"),
                                                    "residual > 1e-4 after D [nodes]": ("residual_with_exact_efforts", lambda r: int((r > 1e-4).sum()))})
table["largest |final - surface| [kt]"] = both.groupby("section_file")["final - surface [kt]"].apply(lambda e: e.abs().max())
table["nodes with |final - surface| > 0.05 kt"] = both.groupby("section_file")["final - surface [kt]"].apply(lambda e: int((e.abs() > 0.05).sum()))
table["gain, surface [kt]"] = profile_gain("speed_ref")
table["gain, trust band + recentred [kt]"] = profile_gain("final speed")
print(f"the whole response surface: {SURFACE_RUNS} code runs per section, for the 48 nodes")
display(table.round(4))

order = profile_test.drop_duplicates("node").reset_index(drop=True)[["node", "twa", "tws"]]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, column_widths=[0.6, 0.4],
                    subplot_titles=("Speed: trust band (recentred) - whole surface, at every node [kt]", "Code runs as the nodes are solved"))
for k, (name, mine) in enumerate(profile_test.groupby("section_file", sort=False)):
    colour = ["black", "crimson", "royalblue", "seagreen", "darkorange", "purple"][k % 6]
    gaps = both[both["section_file"] == name].set_index("node")["final - surface [kt]"].reindex(order["node"])
    label = "MC2" if name == mc2_name else f"alpha0 {mine['alpha0'].iloc[0]:.2f}"
    fig.add_scatter(x=order.index, y=gaps, mode="markers", marker=dict(color=colour, size=6), name=label, legendgroup=name,
                    text=[f"node {n}: TWA {a:.0f} / TWS {s:.1f}" for n, a, s in zip(order["node"], order["twa"], order["tws"])], row=1, col=1)
    fig.add_scatter(x=np.arange(1, len(mine) + 1), y=mine["code_runs_total"].cumsum(), mode="lines", line_color=colour, legendgroup=name,
                    showlegend=False, row=1, col=2)
several = order.index[order["node"].isin(profile_test.loc[profile_test["several_starts"], "node"])]
for x in several:
    fig.add_vline(x=x, line=dict(color="lightgrey", width=6), opacity=0.5, row=1, col=1)
fig.add_hline(y=SURFACE_RUNS, line=dict(color="black", dash="dash"), row=1, col=2)
fig.update_xaxes(title_text="node (by TWA, then TWS; grey: several equilibria)", row=1, col=1)
fig.update_xaxes(title_text="nodes solved", row=1, col=2)
fig.update_layout(height=480, legend=dict(orientation="h", y=-0.25), title="The trust band with the real code on the profile (dashed: the whole surface)")
show(fig)
""")

md(r"""
**Comment lire.** Le tableau : par section, les calculs de code (pour les modèles linéaires seuls, puis avec le
contrôle à chaque nœud), les nœuds dont le résidu dépasse le seuil du VPP avant recentrage, l'écart de vitesse à la
surface complète, et le gain sur le profil par les deux méthodes. À gauche, l'écart nœud par nœud (bandes grises :
les nœuds à plusieurs équilibres, où un écart peut être un changement d'équilibre et non une erreur) ; à droite, le
coût cumulé, comparé aux 125 calculs de la surface.

**Ce que ce notebook mesure.**

- La place occupée par les équilibres dans la boîte de la surface de réponse, par condition et en tout (partie 1).
- L'erreur, au pire sur 1 000 sections, d'une prédiction de l'attitude d'équilibre par la géométrie, et le nombre de
  sections qu'il faut pour ajuster cette prédiction (partie 3).
- La taille des régions qui en découlent (partie 4).
- Le nombre de calculs d'efforts que demandent le couplage direct et la bande de confiance, et l'écart à la surface
  complète, avec une surface lisse à la place du code (partie 5).
- La même méthode avec le vrai code, sur une condition et trois sections : bruit, résidu, écart à la surface
  (partie 6).
- La même méthode sur le profil entier de 48 nœuds, avec le vrai code, sur cinq sections (partie 7).

**Ce qu'il ne dit pas.**

- Le comportement sur beaucoup de sections, en particulier celles loin du nuage (les meilleures sections des
  recherches), et avec la déformation du foil.
- Ce qui se passe hors de ces données : autres TWA, vent au-dessus de 15 nœuds, états à deux équilibres, sections
  hors du domaine libre, foil déformable, autre code aéro.
- Les erreurs maximales sont les pires **vues** sur 1 000 sections, pas une garantie.
""")

assert not TARGET.exists() or "--overwrite" in sys.argv, "the notebook exists: pass --overwrite"
nb = nbformat.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"display_name": ".venv-mds (3.10.14)", "language": "python", "name": "python3"},
                                                     "language_info": {"name": "python"}})
nbformat.write(nb, TARGET)
print(f"written {TARGET} {len(CELLS)} cells")
