"""Report page of the 26/12 evening measures: which structure for the speed EGO and for the effort model?

usage: python build_rapport_modeles.py [--partial]   ->  rapport_modeles.html
Nothing is recomputed: the page reads
  1. the runs of case U (one speed level) and case L (two speed levels), cosa/runs/*_r9_<case>_s<seed>, through
     build_rapport.read_run;
  2. mesures/ecart_<run>_<design>.csv of mesure_ecart.py (level difference learned on the efforts or on the speed);
  3. mesures/points_<run>_summary.csv of mesure_points.py (how many effort-model points are needed);
  4. the runs of case M (case L launched with --no-memory, launch_sansmemoire.ps1) against the same runs of case L;
  5. the same case M on the campaign's wind profile (launch_sansmemoire_p1.ps1, cosa/runs/*_p1_M_s<seed>) against
     01_ameliorations_cosa/rapport_campagne/campagne.csv.
Without --partial every part must be there.
"""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

import build_rapport as br          # reads the finished runs of cases F, L, R (module level), no page written
from build_rapport import BUDGET, HERE, SEEDS, V0, WALL_MIN, figure, fr, style

PARTIAL = "--partial" in sys.argv
MES = HERE / "mesures"
COLORS = {"L": "#1f77b4", "U": "#2ca02c", "M": "#d62728", "A": "#1f77b4", "B": "#d62728", "C": "#7f7f7f", "B_floor": "#000000"}
NAMES = {"L": "L : EGO à deux niveaux de vitesse", "U": "U : EGO à un seul niveau de vitesse",
         "M": "M : comme L, le modèle des efforts oublie les sections précédentes",
         "A": "A : écart appris sur la vitesse (EGO actuel)", "B": "B : écart appris sur les efforts",
         "C": "C : écart moyen constant", "B_floor": "plancher : B avec les calculs de niveau 2 de la section"}
MARGIN = 0.0035                     # hand-set before the no-memory runs: the spread of the three judged L runs (kt)
TARGET = 0.01                       # hand-set: the bar asked of a predicted level-2 speed (kt), the gap between good sections


def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.nanmean(x ** 2))) if len(x) else np.nan


# ------------------------------------------------------------------------------------------------ 1. one level or two
runs = {(c, s): r for c in ("L", "U", "M") for s in SEEDS if (r := br.read_run(c, s)) is not None}


def top_evaluations(run):
    """Number of top-level (code level 2) speeds of a run: start plan + search."""
    ego = pd.read_csv(br.RUNS / run["folder"] / "results" / "evaluations_ego.csv")
    return int((ego.level == ego.level.max()).sum()), int(((ego.level == ego.level.max()) & np.isfinite(ego.speed)).sum())


def low_count(run):
    """Number of speeds of a run asked below the top level."""
    ego = pd.read_csv(br.RUNS / run["folder"] / "results" / "evaluations_ego.csv")
    return int((ego.level < ego.level.max()).sum())


def fig_levels(cases=("L", "U"), column="code_s", scale=1.0, unit="s de codes", limit=BUDGET,
               title="Vitesse tenue en fonction du temps de codes : un niveau de vitesse contre deux"):
    fig = make_subplots(rows=1, cols=len(SEEDS), shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=[f"graine {s}" for s in SEEDS])
    shown = set()
    for j, s in enumerate(SEEDS, start=1):
        for c in cases:
            r = runs.get((c, s))
            if r is None:
                continue
            ok = np.isfinite(r["held"])
            fig.add_trace(go.Scatter(x=r["trace"][column][ok] / scale, y=r["held"][ok], mode="lines", line=dict(color=COLORS[c], width=2.2, shape="hv"),
                                     name=NAMES[c], legendgroup=c, showlegend=c not in shown,
                                     hovertemplate="%{y:.4f} nd après %{x:.0f} " + unit + "<extra>" + c + "</extra>"), row=1, col=j)
            fig.add_trace(go.Scatter(x=[r["trace"][column].iloc[-1] / scale], y=[r["held"][-1]], mode="markers", marker=dict(color=COLORS[c], size=9), showlegend=False,
                                     hoverinfo="skip"), row=1, col=j)
            shown.add(c)
        fig.add_hline(y=V0, line=dict(color="#000", dash="dash", width=1), row=1, col=j)
        fig.add_vline(x=limit, line=dict(color="#999", dash="dot", width=1), row=1, col=j)
        fig.update_xaxes(title_text=f"temps ({unit})", rangemode="tozero", row=1, col=j)
    style(fig, title, height=470, legend_rows=1)
    fig.update_yaxes(title_text="meilleure vitesse observée au niveau 2 (nd)", row=1, col=1)
    return fig


def table_levels():
    head = ("<tr><th>Run</th><th>Arrêt</th><th>Codes (s)</th><th>Horloge (min)</th><th>Vitesses de niveau 2 demandées (finies)</th>"
            "<th>Vitesses de niveau 1</th><th>Annoncé (nd)</th><th>Jugé niveau 2 (nd)</th></tr>")
    rows = []
    for (c, s), r in sorted(((k, r) for k, r in runs.items() if k[0] != "M"), key=lambda kv: (kv[0][1], kv[0][0])):
        n_top, n_fin = top_evaluations(r)
        rows.append(f"<tr><td>{c}, graine {s}</td><td>{'budget de codes' if r['stop'] == 'budget' else 'limite d' + chr(39) + 'horloge'}</td>"
                    f"<td>{r['code']:.0f}</td><td>{r['wall'] / 60:.0f}</td><td>{n_top} ({n_fin})</td><td>{low_count(r)}</td>"
                    f"<td>{fr(r['final'])}</td><td>{fr(r['judged'])}</td></tr>")
    return "<table class='tab'>" + head + "".join(rows) + "</table>"


# ------------------------------------------------------------------------- 2. where the level difference is learned
def read_ecart(design):
    frames = []
    for path in sorted(MES.glob(f"ecart_*_{design}.csv")):
        m = re.search(r"_r9_([A-Z])_s(\d+)_", path.name)
        frames.append(pd.read_csv(path).assign(case=m.group(1), seed=int(m.group(2))))
    return pd.concat(frames) if frames else pd.DataFrame()


chrono, kfold, curve = read_ecart("chrono"), read_ecart("kfold"), read_ecart("curve")


def fig_chrono():
    seeds = sorted(chrono.seed.unique())
    fig = make_subplots(rows=1, cols=len(seeds), shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=[f"run L, graine {s}" for s in seeds])
    for j, s in enumerate(seeds, start=1):
        d = chrono[chrono.seed == s]
        for p in ("C", "A", "B", "B_floor"):
            e = d[d.predictor == p].sort_values("n_train")
            fig.add_trace(go.Scatter(x=e.n_train, y=e.error, mode="lines+markers", name=NAMES[p], legendgroup=p, showlegend=j == 1,
                                     line=dict(color=COLORS[p], width=1.6, dash="dot" if p == "B_floor" else "solid"), marker=dict(size=7),
                                     hovertemplate="%{y:+.4f} nd avec %{x} sections connues<extra>" + p + "</extra>"), row=1, col=j)
        fig.add_hrect(y0=-TARGET, y1=TARGET, fillcolor="#2ca02c", opacity=0.10, line_width=0, row=1, col=j)
        fig.update_xaxes(title_text="sections déjà connues au niveau 2", row=1, col=j)
    style(fig, "Prédire la vitesse de niveau 2 de la section suivante, dans l'ordre du run", height=470, legend_rows=2)
    fig.update_yaxes(title_text="vitesse prédite − vitesse observée (nd)", row=1, col=1)
    return fig


def fig_curve():
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=[
        "erreur quadratique moyenne selon le nombre de sections connues (nd)", f"erreurs section par section, {kfold.n_train.median():.0f} sections connues (nd)"
        if len(kfold) else "validation croisée"])
    for p in ("C", "A", "B"):
        if len(curve):
            g = curve[curve.predictor == p].groupby("n_train").error.apply(rms)
            fig.add_trace(go.Scatter(x=g.index, y=g.values, mode="lines+markers", name=NAMES[p], legendgroup=p, line=dict(color=COLORS[p], width=2),
                                     hovertemplate="%{y:.4f} nd avec %{x} sections<extra>" + p + "</extra>"), row=1, col=1)
        if len(kfold):
            e = kfold[kfold.predictor == p]
            fig.add_trace(go.Box(y=e.error, name=p, marker_color=COLORS[p], boxpoints="all", jitter=0.5, pointpos=0, legendgroup=p,
                                 showlegend=not len(curve), hovertemplate="%{y:+.4f} nd<extra>" + p + "</extra>"), row=1, col=2)
    fig.add_hline(y=TARGET, line=dict(color="#2ca02c", dash="dash", width=1), row=1, col=1)
    fig.add_hrect(y0=-TARGET, y1=TARGET, fillcolor="#2ca02c", opacity=0.10, line_width=0, row=1, col=2)
    fig.update_xaxes(title_text="sections connues au niveau 2", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    return style(fig, "Sections étalées dans tout le domaine (plan de niveau 2 du run F, graine 0)", height=470, legend_rows=1)


# ------------------------------------------------------------------------------------- 3. how many points are needed
points = sorted(p for p in MES.glob("points_*_summary.csv") if "smoke" not in p.name)
summary = pd.read_csv(points[-1]) if points else pd.DataFrame()
meta = json.loads(Path(str(points[-1]).replace("_summary.csv", "_meta.json")).read_text(encoding="utf-8")) if points else {}
SUBSETS = {"all": "tous les points", "last_round": "dernier tour seulement", "seed_only": "amorce seule",
           "random_sections": "une fraction des sections, tirée au hasard", "nearest": "les sections les plus proches seulement"}


def family(subset):
    return next(k for k in SUBSETS if subset.startswith(k))


def label(subset):
    """French name of a subset key of mesure_points.py."""
    tail = subset.rsplit("_", 1)[-1]
    return {"random_sections": f"{100 * float(tail):.0f} % des sections, au hasard" if subset.startswith("random") else "",
            "nearest": f"les {tail} sections les plus proches"}.get(family(subset)) or SUBSETS[family(subset)]


def txt_points():
    if not len(summary) or "all" not in set(summary.subset):
        return "Mesure en attente."
    d = summary.assign(points=summary.n_l1_mean + summary.n_l2).set_index("subset")
    tol = meta["fixed_point"]["tol_speed_kt"]
    def one(k):
        return f"{label(k)} ({d.points[k]:.0f} points, ajustement {d.fit_s_mean[k]:.0f} s) : {fr(d.speed_rms_kt[k])} nd"
    return ("Erreur du premier essai sur la vitesse (moyenne quadratique sur les 15 sections) — " + " ; ".join(map(one, (
        "all", "last_round", "nearest_40", "nearest_15", "nearest_5", "seed_only"))) + f". La tolérance du point fixe est {fr(tol)} nd : "
        f"le meilleur premier essai en est à {d.speed_rms_kt.min() / tol:.0f} fois.")


def fig_points():
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=[
        "erreur du premier essai sur la vitesse (nd)", "erreur du premier essai sur l'attitude (°)", "temps d'ajustement du modèle (s)"])
    d = summary.assign(points=summary.n_l1_mean + summary.n_l2, fam=summary.subset.map(family),
                       att=summary[["cant_rms_deg", "rake_rms_deg", "yaw_rms_deg"]].max(axis=1))
    for (fam, name), col in zip(SUBSETS.items(), ("#000000", "#ff7f0e", "#7f7f7f", "#9467bd", "#17becf")):
        e = d[d.fam == fam].sort_values("points")
        for k, y in enumerate((e.speed_rms_kt, e.att, e.fit_s_mean), start=1):
            fig.add_trace(go.Scatter(x=e.points, y=y, mode="lines+markers", name=name, legendgroup=fam, showlegend=k == 1, text=e.subset.map(label),
                                     line=dict(color=col, width=1.5), marker=dict(size=10),
                                     hovertemplate="%{text} : %{y:.3g} avec %{x:.0f} points<extra></extra>"), row=1, col=k)
    tol = meta.get("fixed_point", {})
    fig.add_hline(y=tol.get("tol_speed_kt", np.nan), line=dict(color="#d62728", dash="dash", width=1), row=1, col=1)
    fig.add_hline(y=tol.get("tol_attitude_deg", np.nan), line=dict(color="#d62728", dash="dash", width=1), row=1, col=2)
    fig.update_xaxes(type="log", title_text="points dans le modèle des efforts", tickvals=[300, 500, 1000, 2000, 3000])
    fig.update_yaxes(type="log", dtick=1, exponentformat="none")
    return style(fig, "Deviner l'équilibre d'une section nouvelle avec moins de points", height=470, legend_rows=2)


def table_points():
    head = ("<tr><th>Points gardés</th><th>Points</th><th>Ajustement (s)</th><th>Erreur de vitesse, moyenne quadratique (nd)</th>"
            "<th>Erreur de vitesse, pire cas (nd)</th><th>Erreur d'attitude (°)</th><th>Conditions sans équilibre</th></tr>")
    d = summary.assign(points=summary.n_l1_mean + summary.n_l2, att=summary[["cant_rms_deg", "rake_rms_deg", "yaw_rms_deg"]].max(axis=1))
    rows = [f"<tr><td>{label(r.subset)}</td><td>{r.points:.0f}</td><td>{r.fit_s_mean:.0f}</td><td>{fr(r.speed_rms_kt)}</td><td>{fr(r.speed_max_kt)}</td>"
            f"<td>{fr(r.att)}</td><td>{r.n_conditions_no_equilibrium:.0f}</td></tr>" for r in d.sort_values("points").itertuples()]
    return "<table class='tab'>" + head + "".join(rows) + "</table>"


# ------------------------------------------------------------------------------------- 4. keep the effort model or not
OUTSIDE = re.compile(r"VPP ([\d.]+) s, effort model ([\d.]+) s")
PROMESSE = (f"Sur chacune des 3 graines, le run sans mémoire finit à une vitesse jugée au niveau 2 au moins égale à celle du run L de la "
            f"même graine, moins {fr(MARGIN)} nd.")


def diffs(rows):
    return ", ".join(f"{r['diff']:+.4f}".replace(".", ",") for r in rows)


def memory_rows():
    """Per seed with both runs judged: the L and M runs and what the page compares."""
    out = []
    for s in SEEDS:
        l, m = runs.get(("L", s)), runs.get(("M", s))
        if l is None or m is None or not np.isfinite(m["judged"]):
            continue
        row = dict(seed=s, L=l, M=m, diff=m["judged"] - l["judged"])
        for c, r in (("L", l), ("M", m)):
            summary = (br.RUNS / r["folder"] / "results" / "summary.txt").read_text(encoding="utf-8", errors="replace")
            vpp, model = map(float, OUTSIDE.search(summary).groups())
            rounds = r["trace"].rounds[r["trace"].phase == "search"]
            row[c + "_x"] = dict(vpp=vpp, model=model, rounds=float(rounds.mean()), n1=low_count(r), n2=top_evaluations(r))
        # the speed M held when it had spent the code time of L (L may have stopped on the wall clock before its budget)
        row["M_at_L"] = float(m["held"][m["trace"].code_s <= l["code"]][-1])
        out.append(row)
    return out


def table_memory(rows):
    head = ("<tr><th>Run</th><th>Arrêt</th><th>Codes (s)</th><th>Horloge (min)</th><th>dont modèle des efforts (min)</th><th>dont VPP (min)</th>"
            "<th>Tours de point fixe par vitesse (moyenne)</th><th>Vitesses de niveau 1</th><th>Vitesses de niveau 2 (finies)</th>"
            "<th>Jugé niveau 2 (nd)</th><th>M − L (nd)</th><th>Promesse</th></tr>")
    body = []
    for row in rows:
        for c in ("L", "M"):
            r, x = row[c], row[c + "_x"]
            last = (f"<td>{row['diff']:+.4f}</td><td><b>{'tenue' if row['diff'] >= -MARGIN else 'non tenue'}</b></td>".replace(".", ",")
                    if c == "M" else "<td></td><td></td>")
            body.append(f"<tr><td>{c}, graine {row['seed']}</td><td>{'budget de codes' if r['stop'] == 'budget' else 'limite d' + chr(39) + 'horloge'}</td>"
                        f"<td>{r['code']:.0f}</td><td>{r['wall'] / 60:.0f}</td><td>{x['model'] / 60:.0f}</td><td>{x['vpp'] / 60:.0f}</td>"
                        f"<td>{fr(x['rounds'], 1)}</td><td>{x['n1']}</td><td>{x['n2'][0]} ({x['n2'][1]})</td><td>{fr(r['judged'])}</td>{last}</tr>")
    return "<table class='tab'>" + head + "".join(body) + "</table>"


def txt_memory(rows):
    if not rows:
        return "Runs en attente."
    span = lambda v, nd=0: fr(min(v), nd) if fr(min(v), nd) == fr(max(v), nd) else f"{fr(min(v), nd)} à {fr(max(v), nd)}"
    kept = sum(r["diff"] >= -MARGIN for r in rows)
    out = ("Dans le cas L, chaque calcul de codes de niveau 1 entre dans le modèle des efforts et y reste : le modèle grossit pendant toute "
           "la recherche. Dans le cas <b>M</b>, avant chaque nouvelle section, le modèle revient à son amorce (256 points de niveau 1 et 8 de "
           "niveau 2) ; il n'apprend que la section en cours, le temps de son point fixe. Tout le reste est identique à L (EGO à deux niveaux "
           f"de vitesse, mêmes graines, même budget de codes). <b>Promesse écrite avant la mesure</b> : « {PROMESSE} » "
           f"({fr(MARGIN)} nd : écart entre les trois runs L, posé à la main.) <b>Tenue sur {kept} graines sur {len(rows)}</b> : M − L = "
           f"{diffs(rows)} nd. "
           f"Tours de point fixe par vitesse : M {span([r['M_x']['rounds'] for r in rows], 1)}, L {span([r['L_x']['rounds'] for r in rows], 1)}. "
           f"Horloge : M {span([r['M']['wall'] / 60 for r in rows])} min, L {span([r['L']['wall'] / 60 for r in rows])} min, dont modèle des "
           f"efforts M {span([r['M_x']['model'] / 60 for r in rows])} min, L {span([r['L_x']['model'] / 60 for r in rows])} min.")
    for r in rows:
        if r["L"]["stop"] != "budget":
            out += (f" Graine {r['seed']} : L a été arrêté par l'horloge après {r['L']['code']:.0f} s de codes ; à ce même temps de codes, "
                    f"M tenait {fr(r['M_at_L'])} nd (observé), L {fr(r['L']['final'])} nd.")
    return out


# ------------------------------------------------------ 5. the no-memory version on the campaign's wind profile
CAMPAIGN = HERE.parent / "01_ameliorations_cosa" / "rapport_campagne" / "campagne.csv"
P1_SEEDS = (0, 1, 2, 3, 4)
P1_FLOOR = 12.5425                  # hand-set before the runs (launch_sansmemoire_p1.ps1): lowest judged speed of the campaign's leading group
JUDGED = re.compile(r"weighted over the map's conditions: L1 ([\d.]+) kt, L2 ([\d.]+) kt")
STOPPED = re.compile(r"code ([\d.]+) s of the [\d.]+ s budget, wall ([\d.]+) min")
ASKED = re.compile(r"speeds asked at level (\d): (\d+), finite (\d+).*?fixed-point rounds median (\d+)")
METHODS = {"p1_M": ("version actuelle : plan léger, sans mémoire (28/12)", "#d62728"), "ego_corrige": ("EGO corrigé de la campagne", "#1f77b4"),
           "ego_classique": ("EGO classique", "#17becf"), "v2": ("COSA v2", "#ff7f0e"), "montee": ("montée de gradient (niveau 1)", "#2ca02c"),
           "ego2": ("EGO 2", "#9467bd"), "ego2_import": ("EGO 2 importé", "#8c564b"), "ego1": ("EGO 1", "#7f7f7f")}


def p1_rows():
    """The judged runs of launch_sansmemoire_p1.ps1 (cosa/runs/*_p1_M_s<seed>), one row per seed."""
    out = []
    for seed in P1_SEEDS:
        for folder in sorted(br.RUNS.glob(f"*_p1_M_s{seed}")):
            judge, summary = folder / "results" / "judge.txt", folder / "results" / "summary.txt"
            if not judge.exists():
                continue
            config = json.loads((folder / "results" / "reprise.json").read_text(encoding="utf-8"))
            assert config["case"] == "L" and config["no_memory"] and config["search_profile"].replace("\\", "/").endswith("profiles/profile_v5.json"), folder.name
            text = summary.read_text(encoding="utf-8", errors="replace")
            code, wall = map(float, STOPPED.search(text).groups())
            asked = {int(a[0]): tuple(map(int, a[1:])) for a in ASKED.findall(text)}
            out.append(dict(seed=seed, L2=float(JUDGED.search(judge.read_text(encoding="utf-8")).group(2)), code=code, wall=wall, asked=asked))
    return out


def campaign():
    """Judged level-2 speed of each campaign run (set-aside runs out), plus the runs of this page as method p1_M."""
    c = pd.read_csv(CAMPAIGN)
    c = c[~c.set_aside][["method", "seed", "L2", "code_s", "wall_min"]]
    mine = pd.DataFrame([dict(method="p1_M", seed=r["seed"], L2=r["L2"], code_s=r["code"], wall_min=r["wall"]) for r in p1_rows()])
    return pd.concat([mine, c], ignore_index=True)


def fig_campaign(c):
    fig = go.Figure()
    for m, (name, color) in METHODS.items():
        d = c[(c.method == m) & c.L2.notna()].sort_values("seed")
        fig.add_trace(go.Scatter(x=d.seed, y=d.L2, mode="markers", name=name,
                                 marker=dict(color=color, size=16 if m == "p1_M" else 10, symbol="star" if m == "p1_M" else "circle",
                                             line=dict(width=1, color="black"))))
    fig.add_hline(y=P1_FLOOR, line=dict(dash="dash", color="black"), annotation_text="promesse", annotation_position="bottom left")
    fig.update_xaxes(title="graine", tickvals=list(P1_SEEDS))
    fig.update_yaxes(title="vitesse jugée au niveau 2 (nd)", range=[P1_FLOOR - 0.012, c.L2.max() + 0.002])
    fig.update_layout(title="La version actuelle et les méthodes de la campagne, même profil de vent, jugées au niveau 2", height=480)
    return fig


def table_campaign(c):
    cell = lambda m, s: "".join(fr(v) for v in c[(c.method == m) & (c.seed == s)].L2.dropna()) or "–"
    head = "<tr><th>Méthode</th>" + "".join(f"<th>Graine {s}</th>" for s in P1_SEEDS) + "<th>Codes (s)</th><th>Horloge (min)</th></tr>"
    body = []
    for m, (name, _) in METHODS.items():
        d = c[c.method == m]
        body.append(f"<tr><td>{'<b>' + name + '</b>' if m == 'p1_M' else name}</td>" + "".join(f"<td>{cell(m, s)}</td>" for s in P1_SEEDS)
                    + f"<td>{d.code_s.min():.0f} à {d.code_s.max():.0f}</td><td>{d.wall_min.min():.0f} à {d.wall_min.max():.0f}</td></tr>")
    return "<table class='tab'>" + head + "".join(body) + "</table>"


def txt_campaign(c):
    rows = p1_rows()
    if not rows:
        return "Runs en attente."
    kept = sum(r["L2"] >= P1_FLOOR for r in rows)
    others = c[(c.method != "p1_M") & c.L2.notna()]
    best = [others[others.seed == r["seed"]].sort_values("L2").iloc[-1] for r in rows]
    gaps = ", ".join(f"{r['L2'] - b.L2:+.4f}".replace(".", ",") for r, b in zip(rows, best))
    below = ", ".join(f"{METHODS[x.method][0]} graine {x.seed} ({fr(x.L2)})" for x in others[others.L2 < P1_FLOOR - 0.012].itertuples())
    fails = ", ".join(str(r["asked"][2][0] - r["asked"][2][1]) + " sur " + str(r["asked"][2][0]) for r in rows)
    return ("La version actuelle (cas M : plan de départ léger, modèle des efforts sans mémoire) n'avait tourné que sur le second profil. "
            "Ici elle tourne sur le profil de la campagne du 23 au 25/12 (9 conditions, 5 graines), avec le même budget de codes et le même "
            f"juge que les méthodes de la campagne. <b>Promesse écrite avant la mesure</b> : « sur chacune des 5 graines, vitesse jugée au niveau 2 "
            f"au moins égale à {fr(P1_FLOOR)} nd » (posé à la main : la plus basse vitesse jugée du groupe de tête de la campagne). "
            f"<b>Tenue sur {kept} graines sur {len(rows)}</b> : {', '.join(fr(r['L2']) for r in rows)} nd. Écart avec la meilleure méthode de la "
            f"campagne sur la même graine : {gaps} nd. Horloge : {min(r['wall'] for r in rows):.0f} à {max(r['wall'] for r in rows):.0f} min. "
            f"Vitesses de niveau 2 qui échouent et gardent leur vitesse de niveau 1 : {fails}. Hors cadre de la figure (plus bas) : {below}.")



# ------------------------------------------------------------------------------------------------------- the page
def txt_levels():
    both = [s for s in SEEDS if ("L", s) in runs and ("U", s) in runs and np.isfinite(runs[("U", s)]["judged"])]
    if not both:
        return "Runs en attente."
    diff = [runs[("U", s)]["judged"] - runs[("L", s)]["judged"] for s in both]
    n_u = [top_evaluations(runs[("U", s)])[0] for s in both]
    n_l = [top_evaluations(runs[("L", s)])[0] for s in both]
    n_1 = [low_count(runs[("L", s)]) for s in both]
    w_u, w_l = [runs[("U", s)]["wall"] / 60 for s in both], [runs[("L", s)]["wall"] / 60 for s in both]
    j_l = [runs[("L", s)]["judged"] for s in both]
    return (f"Même problème, même budget ({BUDGET:.0f} s de codes), même limite d'horloge ({WALL_MIN:.0f} min), 3 graines. "
            "<b>U</b> : le processus gaussien de vitesse n'a qu'un niveau, chaque section choisie est évaluée au niveau 2 (point fixe au "
            "niveau 1, un calcul de niveau 2 par condition, correction au premier ordre). <b>L</b> : l'EGO à deux niveaux de l'étude de "
            f"reprise. Jugé au niveau 2, U moins L : {', '.join(f'{d:+.4f}'.replace('.', ',') for d in diff)} nd (graines "
            f"{', '.join(map(str, both))}). U a demandé {min(n_u)} à {max(n_u)} vitesses de niveau 2 par run, L {min(n_l)} à {max(n_l)} "
            f"plus {min(n_1)} à {max(n_1)} vitesses de niveau 1. Horloge : U {min(w_u):.0f} à {max(w_u):.0f} min, L {min(w_l):.0f} à "
            f"{max(w_l):.0f} min. Écart entre les trois runs L : {fr(max(j_l) - min(j_l))} nd.")


def txt_ecart():
    if not len(kfold):
        return "Mesure en attente."
    r = {p: rms(kfold[kfold.predictor == p].error) for p in ("A", "B", "C", "B_floor")}
    last = chrono[chrono.n_train >= 5] if len(chrono) else chrono
    c = {p: rms(last[last.predictor == p].error) for p in ("A", "B", "C")} if len(last) else {}
    out = (f"Sections étalées (validation croisée, {kfold[kfold.predictor == 'A'].shape[0]} sections) : erreur quadratique moyenne "
           f"A {fr(r['A'])}, B {fr(r['B'])}, C {fr(r['C'])} nd ; plancher {fr(r['B_floor'])} nd. ")
    if c:
        out += (f"Sections choisies par l'EGO (ordre du run, à partir de 5 sections connues, {last[last.predictor == 'A'].shape[0]} prédictions) : "
                f"A {fr(c['A'])}, B {fr(c['B'])}, C {fr(c['C'])} nd. ")
    if len(curve):
        g = curve.groupby(["predictor", "n_train"]).error.apply(rms)
        ns = sorted(curve.n_train.unique())
        out += (f"Avec {ns[0]} puis {ns[-1]} sections connues au niveau 2 (sections étalées) : A {fr(g['A'][ns[0]])} puis {fr(g['A'][ns[-1]])}, "
                f"B {fr(g['B'][ns[0]])} puis {fr(g['B'][ns[-1]])}, C {fr(g['C'][ns[0]])} puis {fr(g['C'][ns[-1]])} nd. ")
    return out + f"La barre visée est {fr(TARGET, 2)} nd : l'écart entre deux bonnes sections."


def bref():
    """The summary list at the top of the page: computed numbers, then one reading labelled as such."""
    both = [s for s in SEEDS if ("L", s) in runs and ("U", s) in runs and np.isfinite(runs[("U", s)]["judged"])]
    items = []
    if both:
        diff = [runs[("U", s)]["judged"] - runs[("L", s)]["judged"] for s in both]
        items.append(f"<b>Un niveau de vitesse (U) contre deux (L)</b> : U finit {'sous' if max(diff) < 0 else 'au-dessus de' if min(diff) > 0 else 'de part et d' + chr(39) + 'autre de'} "
                     f"L sur {sum(d < 0 for d in diff)} graines sur {len(diff)} (U − L = {', '.join(f'{d:+.3f}'.replace('.', ',') for d in diff)} nd, jugé au niveau 2).")
    if len(kfold) and len(chrono):
        k = {q: rms(kfold[kfold.predictor == q].error) for q in "ABC"}
        last = chrono[chrono.n_train >= 5]
        c = {q: rms(last[last.predictor == q].error) for q in "ABC"}
        items.append(f"<b>Apprendre l'écart entre niveaux sur les efforts (B) ou sur la vitesse (A)</b> : sections étalées, B {fr(k['B'], 3)} nd, "
                     f"A {fr(k['A'], 3)} nd, écart constant {fr(k['C'], 3)} nd ; sections choisies par l'EGO, B {fr(c['B'], 3)} nd, A {fr(c['A'], 3)} nd, "
                     f"écart constant {fr(c['C'], 3)} nd. Barre visée : {fr(TARGET, 2)} nd.")
    if len(summary) and "all" in set(summary.subset):
        d = summary.assign(points=summary.n_l1_mean + summary.n_l2).set_index("subset")
        items.append(f"<b>Points du modèle des efforts</b> : garder le dernier tour de chaque point fixe ({d.points['last_round']:.0f} points sur "
                     f"{d.points['all']:.0f}) donne le même premier essai ({fr(d.speed_rms_kt['last_round'])} contre {fr(d.speed_rms_kt['all'])} nd) "
                     f"pour un ajustement {d.fit_s_mean['all'] / d.fit_s_mean['last_round']:.0f} fois plus court ; les 40 sections les plus proches "
                     f"({d.points['nearest_40']:.0f} points) aussi ({fr(d.speed_rms_kt['nearest_40'])} nd).")
    mem = memory_rows()
    if mem:
        items.append(f"<b>Garder ou non le modèle des efforts d'une section à l'autre (M contre L)</b> : promesse tenue sur "
                     f"{sum(r['diff'] >= -MARGIN for r in mem)} graines sur {len(mem)} (M − L = "
                     f"{diffs(mem)} nd, jugé au niveau 2), en "
                     f"{np.mean([r['M']['wall'] for r in mem]) / 60:.0f} min d'horloge en moyenne contre {np.mean([r['L']['wall'] for r in mem]) / 60:.0f}.")
    p1 = p1_rows()
    if p1:
        items.append(f"<b>La version actuelle (M) sur le profil de la campagne</b> : promesse (au moins {fr(P1_FLOOR)} nd) tenue sur "
                     f"{sum(r['L2'] >= P1_FLOOR for r in p1)} graines sur {len(p1)} ({', '.join(fr(r['L2']) for r in p1)} nd, jugé au niveau 2).")
    cost = np.mean([runs[("U", s)]["code"] / top_evaluations(runs[("U", s)])[0] for s in both]) if both else np.nan
    return "<ul class='bref'>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>" + LECTURE.format(cost=cost) if items else ""


LECTURE = """<p><b>Lecture (la mienne, à discuter)</b>. Avec ces codes, une vitesse de niveau 2 a coûté en moyenne
{cost:.0f} s de codes dans les runs U (amorce du modèle comprise ; l'essentiel est la polaire XFOIL de la section), une vitesse de niveau 1
moins de 10 s : un EGO qui ne voit que le niveau 2 regarde une vingtaine de sections dans un espace de
dimension 10, c'est trop peu. Et prédire le niveau 2 d'une section depuis l'écart appris ailleurs n'est pas plus juste en passant par les
efforts qu'en passant par la vitesse : dans les deux cas l'erreur est de l'ordre de la différence qu'on cherche entre deux bonnes
sections. Ce soir, la structure qui tient le mieux reste l'EGO à deux niveaux de vitesse ; le modèle des efforts, lui, peut être
allégé de moitié sans dégrader son premier essai sur les 15 sections testées. Le cas U n'est pas encore la structure complète
discutée le 26/12 (voir les limites).</p>
<p><b>Ajout du 28/12, partie 4 (lecture, la mienne)</b>. Sur ce problème, garder en mémoire les calculs des sections précédentes
économise environ un tour de point fixe par section, soit quelques secondes de codes de niveau 1, et coûte des heures d'ajustement du
modèle. La vitesse finale ne s'en ressent pas. Ce que la mesure ne dit pas : l'amorce du modèle reste nécessaire (le VPP a besoin d'un
modèle au premier tour), et avec un niveau bas cher (ou la FSI) un tour économisé vaudrait davantage.</p>"""


LIMITES = """<ul>
<li><b>Foil rigide</b>, un seul profil de vent (le second, 9 conditions), codes rapides.</li>
<li>Cas U : les calculs de niveau 2 n'entrent pas dans le modèle des efforts (correction au premier ordre, comme dans L). Ce n'est pas
encore la structure complète « co-krigeage des efforts à deux niveaux + processus gaussien de vitesse à un niveau ». 11 vitesses de
départ : nombre posé à la main (dimension 10 + 1).</li>
<li>Les runs U ont partagé la machine avec les deux mesures hors ligne (7 fils chacune) ; les runs L l'avaient partagée avec 3 autres
runs. Le temps de codes dépend de cette charge.</li>
<li>Mesure de l'écart, prédicteur B : le co-krigeage est emboîté, il lui faut une valeur de niveau 1 au point exact de chaque calcul de
niveau 2. Aucun code n'a tourné à ce point exact (le dernier tour du point fixe est à moins de 1e-4° de là) : on y met la prédiction du
modèle de niveau 1, celle que le run a lui-même utilisée pour sa correction. Dans l'algorithme réel on lancerait le code de niveau 1.</li>
<li>Mesure de l'écart : les données de niveau 1 de toutes les sections sont connues des trois prédicteurs, y compris celles de la section
à prédire (l'algorithme lance toujours le niveau 1 avant le niveau 2). La vitesse « observée » est la vitesse corrigée du run.</li>
<li>Mesure des points : un seul run (L, graine 2), 15 sections de fin de recherche, donc dans la zone où l'EGO se concentre. Elle mesure
la qualité du premier essai, pas le nombre de tours du point fixe ; il faudrait relancer les codes pour le mesurer.</li>
<li>Temps d'ajustement : mesurés à 6 fils pendant que d'autres calculs tournaient sur la machine (les runs U, l'autre mesure) ; leur
rapport est indicatif.</li>
<li>Partie 4 : les runs M ont tourné à 3 sur la machine, les runs L à 6 ; les temps d'horloge et les temps de codes (mesurés à l'horloge
des codes) dépendent de cette charge, leur rapport est indicatif. Le nombre de tours de point fixe n'en dépend pas. Un run M s'arrête
après l'évaluation qui dépasse le budget, comme L. Les écarts M − L sont de l'ordre de l'écart entre runs L (0,0035 nd) : la mesure dit
« pas moins bien », pas « mieux ». Ce qui est retiré est la mémoire d'une section à l'autre ; l'amorce et les tours de la section en
cours restent dans le modèle.</li>
<li>Partie 5 : les runs de la campagne ont tourné sous une autre charge de la machine (pleine puissance, jusqu'à 16 processus) ; les runs du 28/12 à 3 puis 2 à la fois. Les temps d'horloge ne se comparent donc qu'en ordre de grandeur. La précision du juge n'a jamais été chiffrée ; l'écart entre vitesse annoncée et vitesse jugée est de 0,0006 à 0,0017 nd sur les runs L et M. La mesure dit « dans le groupe de tête », pas « meilleure ». La cause des échecs de niveau 2 n'a pas été regardée.</li>
<li>Nombres posés à la main : barre de 0,01 nd, 15 sections de test, fractions 10/25/50 %, 5/15/40 sections voisines, 5 blocs de
validation croisée, 3 tirages par taille.</li>
</ul>"""


def main():
    need = {"runs U": len([k for k in runs if k[0] == "U" and np.isfinite(runs[k]["judged"])]) == len(SEEDS),
            "ecart chrono": len(chrono) and chrono.seed.nunique() == 3, "ecart kfold": bool(len(kfold)), "ecart curve": bool(len(curve)),
            "points": bool(len(summary)) and "all" in set(summary.subset), "runs M": len(memory_rows()) == len(SEEDS),
            "runs p1": len(p1_rows()) == len(P1_SEEDS)}
    missing = [k for k, ok in need.items() if not ok]
    assert PARTIAL or not missing, missing
    body = []
    if missing:
        body.append(f"<p class='warn'><b>Page provisoire</b>, en attente de : {', '.join(missing)}.</p>")
    body.append("<p>Trois questions posées le 26/12, après l'étude de reprise. (1) L'EGO de vitesse a-t-il besoin de deux niveaux ? "
                "(2) La différence entre les niveaux de codes s'apprend-elle mieux sur les efforts que sur la vitesse ? (3) Le modèle des "
                "efforts a-t-il besoin de tous ses points ? Niveau 1 = NPLLT × NeuralFoil, niveau 2 = AVL × XFOIL. 1 nd = 1 nœud.</p>")
    body.append(bref())
    n, mem, camp = 0, memory_rows(), campaign()
    parts = [("1. Un niveau de vitesse ou deux", txt_levels(), [fig_levels()] if runs else [], table_levels() if runs else "",
              "Un panneau par graine. En abscisse le temps de codes dépensé, en ordonnée la meilleure vitesse observée au niveau 2 ; un point "
              f"marque la fin du run. Tirets : la section de l'Intens ({fr(V0)} nd). Pointillés : le budget. <b>À regarder</b> : quand "
              "chaque courbe démarre, et laquelle est au-dessus à budget égal."),
             ("2. Où apprendre la différence entre les niveaux", "Peut-on prédire la vitesse de niveau 2 d'une section à partir de son "
              "niveau 1 et d'un écart appris sur d'autres sections ? Trois façons : <b>A</b> l'écart est appris sur la vitesse (ce que fait "
              "l'EGO à deux niveaux) ; <b>B</b> l'écart est appris sur les 6 efforts, par le co-krigeage du modèle des efforts, puis le VPP "
              "donne la vitesse ; <b>C</b> un écart moyen constant. " + txt_ecart(),
              ([fig_chrono()] if len(chrono) else []) + ([fig_curve()] if len(kfold) or len(curve) else []), "",
              ["Un panneau par run L. Chaque point : on connaît au niveau 2 les k premières sections que l'EGO a évaluées, et on prédit la "
               "suivante. Bande verte : ± 0,01 nd. Pointillés noirs : le plancher, c'est-à-dire B quand on lui donne aussi les calculs de "
               "niveau 2 de la section. <b>À regarder</b> : quelle courbe entre dans la bande, et à partir de combien de sections.",
               "À gauche : erreur selon le nombre de sections connues au niveau 2 (3 tirages par taille, test sur les autres). À droite : "
               "validation croisée en 5 blocs, un point par section. Tirets et bande verte : 0,01 nd. <b>À regarder</b> : B descend-il "
               "sous A quand les sections sont étalées dans tout le domaine ?"]),
             ("3. Combien de points dans le modèle des efforts", "Le modèle des efforts sert à deviner l'équilibre d'une section nouvelle "
              "avant d'y lancer les codes. On reconstruit le modèle du run L (graine 2) avec une partie de ses points, et on regarde le "
              "premier essai sur 15 sections qu'il ne connaît pas. " + txt_points(), [fig_points()] if len(summary) else [], table_points() if len(summary) else "",
              "Chaque point : une règle de choix des points. En abscisse le nombre de points gardés (échelle logarithmique). À gauche "
              "l'erreur du premier essai sur la vitesse, au milieu sur l'attitude, à droite le temps d'ajustement. Tirets rouges : les "
              "tolérances du point fixe. <b>À regarder</b> : la distance de chaque point aux tirets (au-dessus, il faut au moins un tour "
              "de codes de plus), et ce que coûte en précision un modèle plus petit."),
             ("4. Garder ou non le modèle des efforts d'une section à l'autre", txt_memory(mem),
              [fig_levels(("L", "M"), title="Vitesse tenue en fonction du temps de codes : avec (L) et sans (M) mémoire des sections précédentes"),
               fig_levels(("L", "M"), "wall_s", 60.0, "min d'horloge", WALL_MIN, "La même en fonction du temps d'horloge")] if mem else [],
              table_memory(mem) if mem else "",
              ["Un panneau par graine. En abscisse le temps de codes dépensé, en ordonnée la meilleure vitesse observée au niveau 2 ; un point "
               "marque la fin du run. Tirets : la section de l'Intens. Pointillés : le budget. <b>À regarder</b> : les deux courbes "
               "montent-elles au même rythme à temps de codes égal ?",
               "Mêmes runs, en fonction du temps d'horloge (codes + VPP + ajustements du modèle). Pointillés : la limite d'horloge. "
               "<b>À regarder</b> : l'instant où chaque run s'arrête."]),
             ("5. La version actuelle sur le profil de la campagne", txt_campaign(camp), [fig_campaign(camp)] if len(p1_rows()) else [],
              table_campaign(camp) if len(p1_rows()) else "",
              "Un point par run. En abscisse la graine, en ordonnée la vitesse de la section rendue, jugée au niveau 2 par le même juge pour "
              "tous. Étoiles rouges : la version actuelle. Tirets : la promesse. <b>À regarder</b> : les étoiles sont-elles dans le groupe "
              "de tête sur chaque graine ? Les écarts à l'intérieur du groupe sont de l'ordre de la précision du juge."),
             ("6. Limites", LIMITES, [], "", "")]
    for title, intro, figs, table, captions in parts:
        body.append(f"<h2>{html.escape(title)}</h2><div class='intro'>{intro}</div>")
        for k, fig in enumerate(figs):
            body.append(figure(n, fig, captions[k] if isinstance(captions, list) else captions))
            n += 1
        body.append(table)
    page = br.PAGE.replace("Réutilisation du modèle des efforts sur un second profil de vent", "Quelle structure pour l'EGO de vitesse et le modèle des efforts")
    out = HERE / "rapport_modeles.html"
    out.write_text(page.format(plotly=get_plotlyjs(), body="".join(body)), encoding="utf-8")
    print(f"{len(runs)} runs, chrono {len(chrono)}, kfold {len(kfold)}, curve {len(curve)}, points {len(summary)} rows, {n} figures; missing {missing} -> {out}")


if __name__ == "__main__":
    main()
