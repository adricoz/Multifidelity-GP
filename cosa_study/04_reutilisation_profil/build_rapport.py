"""Report page of the reuse test (26/12): does an optimisation on a second wind profile go faster when it starts from
the effort model of a first one?

usage: python build_rapport.py [--partial]   ->  rapport_reutilisation.html
Nothing is recomputed: every number is read in the run folders cosa/runs/*_r9_<case>_s<seed> (results/trace.csv,
summary.txt, design.json, reprise.json, judge.txt, judge_map_*/carte.csv, sections/best_section.dat, run.log).
Without --partial the 9 runs (cases F, L, R x seeds 0, 2, 4) must be finished and judged.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_ameliorations_cosa"))
from build_avancement_page import style  # noqa: E402  (same layout as the other pages)

RUNS = HERE.parents[1] / "cosa" / "runs"
SEEDS = (0, 2, 4)
CASES = {"F": ("F : de zéro, réglages de la campagne", "#7f7f7f"), "L": ("L : de zéro, plan léger", "#1f77b4"),
         "R": ("R : reprise du modèle des efforts", "#d62728")}
BUDGET, WALL_MIN, MAP = 6181.614, 360.0, "judge_map_profile_v5_fort"
PARTIAL = "--partial" in sys.argv
CONDITION = re.compile(r"^\s*(\d+)_([\d.]+) \(run condition\): L1 [\d.nan]+ kt, L2 ([\d.]+|nan) kt", re.M)
WEIGHTED = re.compile(r"weighted over the map's conditions: L1 ([\d.nan]+) kt, L2 ([\d.nan]+) kt")
REFIT = re.compile(r"\[\s*([\d.]+) min\] effort model: hyperparameters refitted on (\d+) points")
THREADS = re.compile(r"effort model: (\d+) threads of \d+ at (\d+) points")


def fr(x, nd=4):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def finished(pattern):
    """The last run folder matching the pattern that has a summary, or None."""
    done = sorted(p for p in RUNS.glob(pattern) if (p / "results" / "summary.txt").exists())
    return done[-1] if done else None


def read_run(case, seed):
    """Everything the page needs from one finished run (None if it is not finished)."""
    folder = finished(f"*_r9_{case}_s{seed}")
    if folder is None:
        return None
    res = folder / "results"
    trace = pd.read_csv(res / "trace.csv")
    top = trace.level.max()
    # speed held after each row: the best top-level observation so far (the trace stores the one held before the row)
    held = trace.best_speed.to_numpy(dtype=float).copy()
    for i in range(1, len(trace)):
        row = trace.iloc[i]
        gain = row.speed if row.phase == "search" and row.level == top and np.isfinite(row.speed) else -np.inf
        held[i] = np.nanmax([held[i - 1], held[i], gain])
    final = trace[trace.phase == "final"].iloc[-1]
    assert abs(held[-1] - final.best_speed) < 1e-9, (folder.name, held[-1], final.best_speed)
    design, reprise = (json.loads((res / n).read_text(encoding="utf-8")) for n in ("design.json", "reprise.json"))
    # case M = case L launched with --no-memory (launch_sansmemoire.ps1)
    assert reprise["case"] == ("L" if case == "M" else case) and reprise.get("no_memory", False) == (case == "M"), folder.name
    assert abs(reprise["budget_code_s"] - BUDGET) < 1e-6 and reprise["max_refit_size"] == 3500
    assert abs(reprise["wall_limit_s"] - 60 * WALL_MIN) < 1e-6 and reprise["search_profile"].endswith("profile_v5_fort.json")
    log = (folder / "run.log").read_text(encoding="utf-8", errors="replace")
    summary = (res / "summary.txt").read_text(encoding="utf-8", errors="replace")
    # level-1 speeds of the EGO's start plan (first in its data); the search ones are in the trace
    low = -np.array(json.loads((folder / "data" / "ego_state.json").read_text(encoding="utf-8"))["Y_dict"]["1"], dtype=float)
    n1 = design["ego_sizes"][0]
    found = trace.speed[(trace.phase == "search") & (trace.level == 1)] if "speed" in trace else pd.Series(dtype=float)
    assert len(low) >= n1, (folder.name, len(low))
    run = dict(case=case, seed=seed, folder=folder.name, trace=trace, held=held, final=float(final.best_speed),
               low_plan=float(np.nanmax(low[:n1])) if n1 else np.nan, low_search=float(found.max()),
               code=float(final.code_s), wall=float(final.wall_s), stop=re.search(r"stopped by: (\w+)", summary).group(1),
               scores=np.array([final[f"best_z{k}"] for k in range(10)]), design=design, reprise=reprise,
               refits=[(float(t), int(n)) for t, n in REFIT.findall(log)], threads=[(int(t), int(n)) for t, n in THREADS.findall(log)],
               shape=np.loadtxt(res / "sections" / "best_section.dat", skiprows=1), judged=np.nan, cond={}, carte=None)
    if (res / "judge.txt").exists():
        text = (res / "judge.txt").read_text(encoding="utf-8", errors="replace")
        run["judged"] = float(WEIGHTED.search(text).group(2))
        run["cond"] = {(int(a), float(w)): float(v) for a, w, v in CONDITION.findall(text)}
        run["carte"] = pd.read_csv(res / MAP / "carte.csv").set_index("id")
    return run


def reach(run, speed):
    """(code s, wall s) at which the run first holds at least that speed, or None."""
    hit = np.flatnonzero(run["held"] >= speed - 1e-9)
    return None if not len(hit) else (float(run["trace"].code_s[hit[0]]), float(run["trace"].wall_s[hit[0]]))


def search_rows(run, level=1):
    """Per search evaluation of a level: code s, time outside the codes s, fixed-point rounds (a run that never searched has no such column)."""
    t = run["trace"]
    d = pd.DataFrame(dict(code=t.code_s.diff(), outside=t.outside_s.diff(), rounds=t.get("rounds", np.nan), level=t.level, phase=t.phase))
    return d[(d.phase == "search") & (d.level == level)]


runs = {(c, s): read_run(c, s) for c in CASES for s in SEEDS}
runs = {k: r for k, r in runs.items() if r is not None}
judged = {k: r for k, r in runs.items() if r["carte"] is not None}
if not PARTIAL:
    assert len(runs) == 9 and len(judged) == 9, (sorted(runs), sorted(judged))
assert runs, "no finished run"
start_shape = np.loadtxt(finished("*_c9_ego1_s0") / "results" / "sections" / "best_section.dat", skiprows=1)
previous = {s: finished(f"*_c9_ego_corrige_s{s}") for s in SEEDS}          # the first optimisation of each seed
previous_shape = {s: np.loadtxt(p / "results" / "sections" / "best_section.dat", skiprows=1) for s, p in previous.items()}
xc = start_shape[:, 0]


def named(seed, name):
    """Judged level-2 record of a named section (Intens = 'current', or '<run>_best') under the second profile."""
    for (c, s), r in judged.items():
        if s == seed and name in r["carte"].index:
            return r["carte"].loc[name]
    return None


conditions = sorted(next(iter(judged.values()))["cond"]) if judged else []
intens = named(SEEDS[0], "current") if judged else None
for s in SEEDS:                                  # the Intens section is judged the same in every map
    rec = named(s, "current")
    assert rec is None or abs(rec.L2_V_weighted - intens.L2_V_weighted) < 1e-9
V0 = float(intens.L2_V_weighted) if intens is not None else np.nan
old = {s: named(s, f"{previous[s].name}_best") for s in SEEDS}


def cond_speeds(rec):
    return np.array([rec[f"L2_{a}_{w:.2f}_V"] for a, w in conditions], dtype=float)


# ------------------------------------------------------------------------------------------------ 1. the promise
def verdicts():
    out = []
    for s in SEEDS:
        low, res = runs.get(("L", s)), runs.get(("R", s))
        if low is None or res is None:
            out.append(dict(seed=s, text="en attente", kept=None))
            continue
        t_low, t_res = reach(low, low["final"]), reach(res, low["final"])
        kept = t_res is not None and t_res[0] < t_low[0]
        out.append(dict(seed=s, kept=kept, target=low["final"], t_low=t_low, t_res=t_res, low=low, res=res,
                        text="tenue" if kept else "non tenue"))
    return out


def table_promesse(v):
    head = ("<tr><th>Graine</th><th>Vitesse finale de L (nd)</th><th>L la tient après (codes)</th><th>R l'atteint après (codes)</th>"
            "<th>Rapport R / L</th><th>Horloge L → R</th><th>Vitesse finale de R (nd)</th><th>Jugé niveau 2 : L / R (nd)</th>"
            "<th>Promesse</th></tr>")
    rows = []
    for d in v:
        if d["kept"] is None:
            rows.append(f"<tr><td>{d['seed']}</td>" + "<td>–</td>" * 7 + "<td>en attente</td></tr>")
            continue
        hit = d["t_res"]
        rows.append(
            f"<tr><td>{d['seed']}</td><td>{fr(d['target'])}</td><td>{d['t_low'][0]:.0f} s</td>"
            f"<td>{'jamais' if hit is None else f'{hit[0]:.0f} s'}</td>"
            f"<td>{'–' if hit is None else fr(hit[0] / d['t_low'][0], 2)}</td>"
            f"<td>{d['t_low'][1] / 60:.0f} min → {'–' if hit is None else f'{hit[1] / 60:.0f} min'}</td>"
            f"<td>{fr(d['res']['final'])}</td><td>{fr(d['low']['judged'])} / {fr(d['res']['judged'])}</td>"
            f"<td class='{'ok' if d['kept'] else 'ko'}'>{d['text']}</td></tr>")
    return "<table class='tab'>" + head + "".join(rows) + "</table>"


# --------------------------------------------------------------------------------------- 2-3. speed held against time
def fig_progress(column, unit, scale, title, limit):
    fig = make_subplots(rows=1, cols=len(SEEDS), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[f"graine {s}" for s in SEEDS])
    shown = set()
    for j, s in enumerate(SEEDS, start=1):
        for c, (name, col) in CASES.items():
            r = runs.get((c, s))
            if r is None:
                continue
            ok = np.isfinite(r["held"])
            fig.add_trace(go.Scatter(x=r["trace"][column][ok] / scale, y=r["held"][ok], mode="lines", line=dict(color=col, width=2.2, shape="hv"),
                                     name=name, legendgroup=c, showlegend=c not in shown,
                                     hovertemplate="%{y:.4f} nd après %{x:.0f} " + unit + "<extra>" + name + "</extra>"), row=1, col=j)
            fig.add_trace(go.Scatter(x=[r["trace"][column].iloc[-1] / scale], y=[r["held"][-1]], mode="markers", showlegend=False,
                                     marker=dict(color=col, size=9), hoverinfo="skip"), row=1, col=j)
            shown.add(c)
        if np.isfinite(V0):
            fig.add_hline(y=V0, line=dict(color="#000", dash="dash", width=1), row=1, col=j)
        fig.add_vline(x=limit, line=dict(color="#999", dash="dot", width=1), row=1, col=j)
        fig.update_xaxes(title_text=f"temps ({unit})", rangemode="tozero", row=1, col=j)
    style(fig, title, height=470, legend_rows=1)
    fig.update_yaxes(title_text="meilleure vitesse observée au niveau 2 (nd)", row=1, col=1)
    return fig


# ------------------------------------------------------------------------------- 4. before the first search decision
def fig_before_search():
    labels, parts = [], {k: [] for k in ("amorce du modèle (codes)", "premier ajustement du modèle", "plan de niveau 1", "plan de niveau 2")}
    wall = {k: [] for k in parts}
    for s in SEEDS:
        for c in CASES:
            r = runs.get((c, s))
            if r is None:
                continue
            labels.append(f"{c}, graine {s}")
            d, t = r["design"], r["trace"].set_index("phase")
            seed_code = sum(d["seed_code_s"].values()) if d["seed_code_s"] else 0.0
            l1, l2 = t.loc["design_l1"], t.loc["design_l2"]
            for key, value in zip(parts, (seed_code, 0.0, l1.code_s - seed_code, l2.code_s - l1.code_s)):
                parts[key].append(value)
            fit_end = 60 * r["refits"][0][0] if r["refits"] else d["seed_wall_s"]
            for key, value in zip(wall, (d["seed_wall_s"], fit_end - d["seed_wall_s"], l1.wall_s - fit_end, l2.wall_s - l1.wall_s)):
                wall[key].append(value / 60)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=["temps de codes (s)", "temps d'horloge (min)"])
    for (key, values), col in zip(parts.items(), ("#8c564b", "#e377c2", "#17becf", "#bcbd22")):
        fig.add_trace(go.Bar(y=labels, x=values, name=key, orientation="h", marker_color=col, legendgroup=key,
                             hovertemplate="%{y} : %{x:.0f} s<extra>" + key + "</extra>"), row=1, col=1)
        fig.add_trace(go.Bar(y=labels, x=wall[key], orientation="h", marker_color=col, legendgroup=key, showlegend=False,
                             hovertemplate="%{y} : %{x:.0f} min<extra>" + key + "</extra>"), row=1, col=2)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    return style(fig, "Ce qui est payé avant la première décision de recherche", height=470, legend_rows=1)


# --------------------------------------------------------------------------------- 5. cost of one search evaluation
def fig_search_cost():
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["temps d'une évaluation de recherche de niveau 1 (s)", "tours de point fixe par évaluation"])
    labels, code, outside, rounds = [], [], [], []
    for s in SEEDS:
        for c in CASES:
            r = runs.get((c, s))
            if r is None or not len(search_rows(r)):
                continue
            d = search_rows(r)
            labels.append(f"{c}, graine {s} ({len(d)} éval.)")
            code.append(d.code.median()), outside.append(d.outside.median()), rounds.append(d.rounds.mean())
    fig.add_trace(go.Bar(y=labels, x=code, name="dans les codes", orientation="h", marker_color="#17becf"), row=1, col=1)
    fig.add_trace(go.Bar(y=labels, x=outside, name="hors des codes (modèle des efforts, VPP)", orientation="h", marker_color="#e377c2"), row=1, col=1)
    fig.add_trace(go.Bar(y=labels, x=rounds, orientation="h", marker_color="#9e9e9e", showlegend=False), row=1, col=2)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, row=1, col=2)             # same runs, same order as the left panel
    return style(fig, "Coût d'une évaluation de recherche au niveau 1 (médiane par run)", height=440, legend_rows=1)


# ------------------------------------------------------------------------------------------------ 6. judged speeds
def fig_judged():
    fig = make_subplots(rows=1, cols=2, column_widths=[0.38, 0.62], horizontal_spacing=0.1,
                        subplot_titles=["vitesse moyenne jugée au niveau 2 (nd)", "gain par condition de vent (médiane des graines, nd)"])
    names = [f"{a}° / {fr(w, 2)} nd" for a, w in conditions]
    for c, (name, col) in CASES.items():
        t = [r for (cc, _), r in judged.items() if cc == c]
        if not t:
            continue
        fig.add_trace(go.Scatter(x=[r["judged"] for r in t], y=[c] * len(t), mode="markers", marker=dict(color=col, size=12, line=dict(color="white", width=1)),
                                 text=[f"graine {r['seed']}" for r in t], hovertemplate="%{text} : %{x:.4f} nd<extra></extra>", showlegend=False), row=1, col=1)
        gain = np.median([[r["cond"][k] for k in conditions] - cond_speeds(intens) for r in t], axis=0)
        fig.add_trace(go.Bar(x=names, y=gain, name=name, marker_color=col, hovertemplate="%{x} : %{y:+.3f} nd<extra></extra>"), row=1, col=2)
    known = [(s, o) for s, o in old.items() if o is not None]
    if known:
        fig.add_trace(go.Scatter(x=[o.L2_V_weighted for _, o in known], y=["ancien optimum"] * len(known), mode="markers",
                                 marker=dict(color="#000", size=11, symbol="diamond"), text=[f"graine {s}" for s, _ in known],
                                 hovertemplate="%{text} : %{x:.4f} nd<extra></extra>", showlegend=False), row=1, col=1)
        gain = np.median([cond_speeds(o) - cond_speeds(intens) for _, o in known], axis=0)
        fig.add_trace(go.Bar(x=names, y=gain, name="ancien optimum (premier profil)", marker_color="#000"), row=1, col=2)
    fig.add_vline(x=V0, line=dict(color="#000", dash="dash"), row=1, col=1)
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    return style(fig, "Sections rendues, jugées sous le second profil", height=470, legend_rows=2)


# ------------------------------------------------------------------------------------------------- 7. the sections
def fig_sections():
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    curves = [(f"ancien optimum, graine {s}", "#000", "dash", previous_shape[s], "old") for s in SEEDS]
    curves += [(f"{c}, graine {s} : {fr(r['judged'])} nd", CASES[c][1], "solid", r["shape"], c) for (c, s), r in runs.items()]
    seen = set()
    for label, col, dash, s, group in curves:
        common = dict(mode="lines", line=dict(color=col, width=1.4, dash=dash), legendgroup=group, text=[label] * len(xc),
                      hovertemplate="%{text}<extra></extra>")
        name = "ancien optimum (premier profil)" if group == "old" else CASES[group][0]
        fig.add_trace(go.Scatter(x=xc, y=100 * s[:, 1], name=name, showlegend=group not in seen, **common), row=1, col=1)
        fig.add_trace(go.Scatter(x=xc, y=100 * (s[:, 1] - start_shape[:, 1]), showlegend=False, **common), row=2, col=1)
        seen.add(group)
    fig.add_trace(go.Scatter(x=xc, y=100 * start_shape[:, 1], mode="lines", line=dict(color="#000", width=2.5), name="section de l'Intens",
                             hoverinfo="skip"), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="#000", width=2.5), row=2, col=1)
    style(fig, "Les sections rendues, comparées à la section de l'Intens", height=700, legend_rows=2)
    fig.update_xaxes(title_text="position le long de la corde x/c", row=2, col=1)
    fig.update_yaxes(title_text="y/c (%), échelle dilatée", row=1, col=1)
    fig.update_yaxes(title_text="écart à l'Intens (% de corde)", row=2, col=1)
    return fig


def table_runs():
    head = ("<tr><th>Run</th><th>Arrêt</th><th>Codes (s)</th><th>Horloge (min)</th><th>Recherche : niv. 1 / niv. 2</th>"
            "<th>Meilleur niveau 1 : plan / recherche (nd)</th><th>Points du modèle au départ</th><th>Ajustements du modèle (points)</th><th>Fils du modèle</th></tr>")
    rows = []
    for (c, s), r in runs.items():
        sizes = r["reprise"]["inherited_model_sizes"] or r["design"]["seed_sizes"]
        threads = "7" if not r["threads"] else " → ".join(dict.fromkeys(str(t) for t, _ in r["threads"]))
        rows.append(f"<tr><td>{c}, graine {s}</td><td>{'budget de codes' if r['stop'] == 'budget' else 'limite d' + chr(39) + 'horloge'}</td>"
                    f"<td>{r['code']:.0f}</td><td>{r['wall'] / 60:.0f}</td><td>{len(search_rows(r, 1))} / {len(search_rows(r, 2))}</td>"
                    f"<td>{fr(r['low_plan'])} / {fr(r['low_search'])}</td>"
                    f"<td>{' + '.join(str(n) for n in sizes)}</td><td>{', '.join(str(n) for _, n in r['refits'])}</td><td>{threads}</td></tr>")
    return "<table class='tab'>" + head + "".join(rows) + "</table>"


PAGE = """<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Réutilisation du modèle des efforts sur un second profil de vent</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1080px;margin:28px auto;padding:0 18px;color:#222;line-height:1.5}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:20px;margin-top:46px;border-bottom:1px solid #ccc;padding-bottom:4px}}
.intro{{color:#333;margin:6px 0 4px}} figure{{margin:18px 0 26px}}
figcaption{{font-size:14.5px;color:#333;background:#f6f6f6;border-left:3px solid #bbb;padding:8px 12px;margin-top:2px}}
.resume{{background:#f3f7fb;border:1px solid #d5e2ef;padding:10px 18px 10px 34px}} .resume li{{margin:3px 0}}
.warn{{background:#fff4e5;border:1px solid #f0c98a;padding:8px 14px}}
table.tab{{border-collapse:collapse;font-size:14px;margin:12px 0}} table.tab th,table.tab td{{border:1px solid #ddd;padding:5px 9px;text-align:right}}
table.tab th{{background:#f0f0f0}} table.tab td:first-child,table.tab th:first-child{{text-align:left}}
td.ok{{color:#1a7f37;font-weight:600}} td.ko{{color:#b42318;font-weight:600}}
</style><script>{plotly}</script></head><body>
<h1>Réutilisation du modèle des efforts sur un second profil de vent</h1>
{body}
</body></html>"""


def figure(n, fig, caption):
    return (f"<figure><div id='f{n}'></div><figcaption>{caption}</figcaption></figure><script>(function(){{var f={fig.to_json()};"
            f"Plotly.newPlot('f{n}',f.data,f.layout,{{responsive:true,displaylogo:false,displayModeBar:'hover'}});}})();</script>")


def sections(v):
    """The page, in order: (title, text above, key of the table or figure, caption)."""
    done = [d for d in v if d["kept"] is not None]
    kept = sum(d["kept"] for d in done)
    med = lambda c, f: np.median([f(r) for (cc, _), r in runs.items() if cc == c] or [np.nan])  # noqa: E731
    first_search = lambda r: r["trace"].set_index("phase").loc["design_l2"]                      # noqa: E731
    returned_old = sum(np.allclose(r["scores"], runs_old_scores(s), atol=1e-9) for (c, s), r in runs.items() if c == "R")
    return [
        ("", "<p>Une première optimisation de la section du foil a été faite sur un profil de vent (9 conditions). On en refait une sur "
         "un <b>second profil</b>, plus venté (mêmes allures 45°, 80°, 130° ; vents de 13,5 à 15,3 nd au près et au portant, 10,9 à "
         "12,5 nd au travers). Question : repartir du <b>modèle des efforts</b> appris pendant la première optimisation fait-il gagner "
         "du temps ? Trois cas, 3 graines chacun, même méthode (EGO sur des vitesses observées), même budget "
         f"({BUDGET:.0f} s de temps de codes) et même limite d'horloge ({WALL_MIN:.0f} min). <b>Foil rigide</b>. 1 nd = 1 nœud.</p>"
         "<ul class='resume'><li><b>F</b> : départ de zéro, réglages de la campagne (amorce du modèle 256 + 8 calculs, plan de "
         "60 vitesses au niveau 1 et environ 30 au niveau 2).</li><li><b>L</b> : départ de zéro, plan léger (2 vitesses au niveau 2 "
         "au lieu de 30).</li><li><b>R</b> : reprise. Pas d'amorce : le modèle des efforts et les polaires XFOIL du premier run sont "
         "repris ; plan léger, avec l'ancien optimum comme deuxième point de départ.</li></ul>", None, ""),
        ("1. La promesse", "Écrite avant la mesure : <i>« Sur chacune des 3 graines, la reprise R atteint la vitesse finale du départ "
         f"de zéro L en moins de temps de codes que lui. »</i> Résultat : <b>tenue sur {kept} graine(s) sur {len(done)}</b>.", "promesse",
         ""),
        ("", "Lecture du tableau : la vitesse finale de L est sa meilleure vitesse observée au niveau 2 (AVL × XFOIL) ; on lit dans "
         "l'historique de chaque run le temps de codes dépensé quand il tient cette vitesse pour la première fois. Les deux dernières "
         "colonnes de vitesse sont celles du juge, qui recalcule la section rendue indépendamment du run.", None, ""),
        ("", bref(), None, ""),
        ("2. La vitesse tenue au fil du temps", "", "codes",
         "Un panneau par graine. En abscisse le temps de codes dépensé (s), en ordonnée la meilleure vitesse observée au niveau 2 ; "
         "un point marque la fin du run. Tirets noirs : la section de l'Intens "
         f"({fr(V0)} nd). Pointillés gris : le budget. <b>À regarder</b> : R démarre sa courbe après {med('R', lambda r: first_search(r).code_s):.0f} s "
         f"de codes (médiane), L après {med('L', lambda r: first_search(r).code_s):.0f} s et F après {med('F', lambda r: first_search(r).code_s):.0f} s ; "
         f"R finit à {med('R', lambda r: r['code']):.0f} s de codes, loin du budget, parce que c'est l'horloge qui l'arrête."),
        ("", "", "horloge",
         "Les mêmes courbes en fonction du temps d'horloge (min). Pointillés gris : la limite de 360 min. <b>À regarder</b> : l'ordre "
         f"change. R ne prend sa première décision de recherche qu'après {med('R', lambda r: first_search(r).wall_s) / 60:.0f} min, contre "
         f"{med('L', lambda r: first_search(r).wall_s) / 60:.0f} min pour L."),
        ("3. Où va le temps avant de chercher", "", "avant",
         "Une barre par run, découpée en étapes. À gauche le temps de codes, à droite le temps d'horloge. <b>À regarder</b> : à gauche, "
         "R ne paie ni l'amorce ni les polaires du plan de niveau 2 ; à droite, R paie le premier ajustement de son modèle hérité "
         f"({med('R', lambda r: r['reprise']['inherited_model_sizes'][0]):.0f} points, médiane) et un plan de niveau 1 bien plus long, "
         "alors qu'il y dépense moins de temps de codes."),
        ("4. Le coût d'une évaluation de recherche", "", "recherche",
         "À gauche : temps médian d'une évaluation de recherche de niveau 1, découpé entre les codes et le reste (mise à jour du modèle "
         "des efforts et VPP). À droite : nombre moyen de tours de point fixe. <b>À regarder</b> : une évaluation coûte "
         f"{eval_wall_of('R'):.0f} s d'horloge dans R contre {eval_wall_of('L'):.0f} s dans L (médianes), pour "
         f"{fr(med('R', lambda r: search_rows(r).code.median()), 1)} s et {fr(med('L', lambda r: search_rows(r).code.median()), 1)} s de codes : "
         "le modèle hérité coûte plus cher à tenir à jour que les codes qu'il évite. Le nombre de tours de point fixe dit si le modèle "
         f"hérité aide sur des sections nouvelles : {fr(med('R', lambda r: search_rows(r).rounds.mean()), 2)} tours dans R contre "
         f"{fr(med('L', lambda r: search_rows(r).rounds.mean()), 2)} dans L (médiane des moyennes par run)."),
        ("5. Les sections rendues, jugées", "", "juge",
         "À gauche : vitesse moyenne jugée au niveau 2 sous le second profil, un point par run ; losanges noirs : les optimums de la "
         f"première optimisation, rejugés sous le second profil ; tirets : l'Intens ({fr(V0)} nd). À droite : gain par condition de "
         "vent par rapport à l'Intens. <b>À regarder</b> : l'écart entre les cas, comparé à l'écart entre graines d'un même cas. "
         f"L moins F, rapporté et non promis : {', '.join(both('L', 'F'))} nd (graines {', '.join(str(s) for s in SEEDS if ('L', s) in judged and ('F', s) in judged)})."),
        ("", "", "sections",
         "En haut la forme des sections rendues, en bas leur écart à la section de l'Intens. Tirets noirs : les optimums de la première "
         f"optimisation. <b>À regarder</b> : {returned_old} run(s) R sur {sum(c == 'R' for c, _ in runs)} rendent exactement l'ancien "
         "optimum, c'est-à-dire leur deuxième point de départ."),
        ("6. Les runs, un par un", "<b>À regarder</b> : la colonne « meilleur niveau 1 ». Dans R, la recherche trouve au niveau 1 "
         "(NPLLT × NeuralFoil) des sections plus rapides que tout son plan de départ, ancien optimum compris, de "
         f"{', '.join(fr(r['low_search'] - r['low_plan'], 3) for (c, _), r in runs.items() if c == 'R')} nd selon la graine, et monte à "
         f"{fr(med('R', lambda r: r['low_search']))} nd (médiane) contre {fr(med('L', lambda r: r['low_search']))} nd pour L. Mais elle "
         f"fait {sum(len(search_rows(r, 2)) for (c, _), r in runs.items() if c == 'R')} évaluation de niveau 2 en tout, contre "
         f"{' à '.join(str(n) for n in sorted({min(l2_of('L')), max(l2_of('L'))}))} par run pour L : la vitesse tenue, qui ne compte que des "
         "observations de niveau 2, ne peut donc pas dépasser celle de l'ancien optimum. Le critère de l'EGO reçoit les mêmes coûts par "
         "niveau dans les trois cas. " + diagnostic(), "runs", ""),
        ("7. Limites et écarts au plan", LIMITES, None, ""),
    ]


def both(a, b):
    """Judged speed of case a minus case b, seed by seed (seeds where both are judged)."""
    return [f"{judged[(a, s)]['judged'] - judged[(b, s)]['judged']:+.3f}".replace(".", ",") for s in SEEDS if (a, s) in judged and (b, s) in judged]


def bref():
    """The four things to keep, numbers computed from the runs."""
    res = [r for (c, _), r in runs.items() if c == "R"]
    gap = [max(r["judged"] for (_, ss), r in judged.items() if ss == s) - o.L2_V_weighted for s, o in old.items() if o is not None]
    return ("<ul class='resume'>"
            f"<li><b>R est arrêté par l'horloge, pas par le budget</b> : {min(r['code'] for r in res):.0f} à {max(r['code'] for r in res):.0f} s de "
            f"codes dépensés sur {BUDGET:.0f}. Une évaluation de recherche lui coûte {eval_wall_of('R'):.0f} s d'horloge, contre "
            f"{eval_wall_of('L'):.0f} s pour L, presque tout hors des codes (figure 4).</li>"
            f"<li><b>R cherche, mais ne confirme pas</b> : {sum(len(search_rows(r, 2)) for r in res)} évaluation de niveau 2 pendant la recherche. "
            "Il rend donc son point de départ, l'ancien optimum (partie 6).</li>"
            f"<li><b>L contre F</b> (rapporté, pas promis) : le plan léger finit {', '.join(both('L', 'F'))} nd au-dessus des réglages de la "
            "campagne, au juge, selon la graine.</li>"
            f"<li><b>Ce qui se réutilise ici, c'est la section</b> : l'ancien optimum, rejugé sous le second profil, est à "
            f"{fr(min(gap), 3)} – {fr(max(gap), 3)} nd du meilleur résultat de sa graine, et à {fr(min(o.L2_V_weighted for o in old.values() if o is not None) - V0, 2)} nd "
            "au moins au-dessus de l'Intens.</li></ul>")


def diagnostic():
    """Why R never asks for level 2: the numbers of diag_niveau.py (the EGO's speed model rebuilt from its saved state)."""
    path = HERE / "mesures" / "diag_niveau.json"
    if not path.exists():
        return "La raison pour laquelle il ne choisit jamais le niveau 2 dans R <b>n'est pas établie</b>."
    rows = json.loads(path.read_text(encoding="utf-8"))
    gap = {c: sorted(r["std_gap_median_kt"] for r in rows if r["case"] == c) for c in ("R", "L")}
    return ("<b>Pourquoi</b> (diag_niveau.py, modèle de vitesse de l'EGO reconstruit depuis son état sauvegardé) : l'EGO décide du "
            "niveau avec un modèle de l'écart entre niveau 2 et niveau 1, appris sur les seules vitesses de niveau 2 du plan. Dans R "
            "ce sont l'Intens et l'ancien optimum, deux bonnes sections dont l'écart est presque le même : l'incertitude de ce modèle "
            f"d'écart vaut {fr(gap['R'][0], 4)} à {fr(gap['R'][-1], 4)} nd (médiane sur le domaine, selon la graine), contre "
            f"{fr(gap['L'][0], 3)} à {fr(gap['L'][-1], 3)} nd dans L juste avant sa première évaluation de niveau 2. L'EGO de R croit "
            "donc connaître l'écart et juge le niveau 2 sans intérêt. C'est un effet du plan de départ à 2 points, pas de la reprise "
            "du modèle des efforts. Limite : ce calcul ne rejoue pas la décision exacte de l'EGO (hyperparamètres réajustés, pas de "
            "contrainte de faisabilité).")


def l2_of(case):
    return [len(search_rows(r, 2)) for (c, _), r in runs.items() if c == case] or [0]


def runs_old_scores(seed):
    return np.array(json.loads((previous[seed] / "results" / "best_section.json").read_text(encoding="utf-8"))["scores"])


def eval_wall_of(case):
    values = [(search_rows(r).code + search_rows(r).outside).median() for (c, _), r in runs.items() if c == case and len(search_rows(r))]
    return np.median(values) if values else np.nan


LIMITES = """<ul>
<li><b>Écart 1.</b> Au-delà de 3500 points, le modèle des efforts n'est plus réajusté (il est seulement complété), dans les trois cas :
un réajustement à 3432 points prend 55 min et 20 Go.</li>
<li><b>Écart 2.</b> 3 runs à la fois au lieu de 4, pour la mémoire.</li>
<li><b>Incident.</b> Le premier run R de la graine 0 s'est arrêté sur un manque de mémoire à 280 min (modèle à 5259 points : chaque
mise à jour demande 8 Go par fil, sur 6 fils). Le run R de la graine 2 a été arrêté à la main à 85 min. Les deux ont été relancés
avec une règle qui réduit le nombre de fils du modèle selon la mémoire libre (mêmes résultats, horloge plus lente) ; le run R de la
graine 4 a tourné avec la même règle. Les runs perdus sont gardés à part, ils ne sont pas dans les figures.</li>
<li>R contre L ne sépare pas le modèle hérité de l'ancien optimum : R reçoit l'ancien optimum comme deuxième point de départ, L une
section tirée au hasard. La vitesse que R tient dès le début vient de cette section, pas du modèle.</li>
<li>Le run R de la graine 0 relancé a tourné l'après-midi, seul sur la machine à partir de 15 h : son temps d'horloge n'est pas comparable
à celui de L et F de la même graine.</li>
<li>Le plan de niveau 2 de R (Intens + ancien optimum) empêche à lui seul le niveau 2 d'être choisi (partie 6) : le test ne dit
donc pas ce que vaudrait une reprise dont le plan de niveau 2 serait plus étalé.</li>
<li>Dans R, le plan de niveau 1 reprend les mêmes 60 sections que la première optimisation (même graine) : c'est le cas le plus
favorable à la reprise.</li>
<li>Les codes de ce test sont rapides (0,25 s et quelques secondes par calcul). Le test ne dit rien d'un niveau haut cher (CFD), où
le temps de codes dominerait le temps du modèle.</li>
<li>Un seul second profil, 3 graines, foil rigide. Le temps de codes dépend de la charge de la machine.</li>
<li>Nombres posés à la main : 60 vitesses au niveau 1, 2 au niveau 2, plafond de 3500 points, limite de 360 min, quart de la
mémoire libre par run.</li>
</ul>"""


def main():
    v = verdicts()
    figs = dict(promesse=table_promesse(v), runs=table_runs(),
                codes=fig_progress("code_s", "s de codes", 1.0, "Vitesse tenue en fonction du temps de codes", BUDGET),
                horloge=fig_progress("wall_s", "min d'horloge", 60.0, "Vitesse tenue en fonction du temps d'horloge", WALL_MIN),
                avant=fig_before_search(), recherche=fig_search_cost(), sections=fig_sections())
    if judged:
        figs["juge"] = fig_judged()
    body, n = [], 0
    if PARTIAL:
        body.append(f"<p class='warn'><b>Page provisoire</b> : {len(runs)} runs finis sur 9, {len(judged)} jugés.</p>")
    for title, intro, key, caption in sections(v):
        if title:
            body.append(f"<h2>{html.escape(title)}</h2>")
        body.append(f"<div class='intro'>{intro}</div>")
        item = figs.get(key)
        if isinstance(item, str):
            body.append(item)
        elif item is not None:
            body.append(figure(n, item, caption))
            n += 1
    out = HERE / "rapport_reutilisation.html"
    out.write_text(PAGE.format(plotly=get_plotlyjs(), body="".join(body)), encoding="utf-8")
    print(f"{len(runs)} runs, {len(judged)} judged, {n} figures -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    for d in v:
        if d["kept"] is not None:
            print(f"seed {d['seed']}: L final {d['target']:.4f} at {d['t_low'][0]:.0f} s; R reaches it at {d['t_res']}; "
                  f"R final {d['res']['final']:.4f}; judged L {d['low']['judged']:.4f} R {d['res']['judged']:.4f}; promise {d['text']}")


if __name__ == "__main__":
    main()
