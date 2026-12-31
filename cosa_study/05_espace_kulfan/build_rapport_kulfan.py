"""Report page of the Kulfan search-space study: the section-search methods on the 10 Kulfan weights of espace_kulfan.py
against the same methods on the 10 PCA parameters of the campaign.

usage: ..\\..\\.venv-mds\\Scripts\\python build_rapport_kulfan.py [--require-all] [--require-equal]   ->  rapport_kulfan.html
Nothing is recomputed (no code, no VPP): every number is read in
  cosa/runs/<date>_<time>_kf03_<tag>_s<seed>, tags M corrige classique ego1 montee v2, seeds 0..4, and the equal-cost test
    cosa/runs/<date>_<time>_kf03e_<tag>_s<seed>, tags classique ego1 v2 (same layout; for one name the latest
    folder with results/summary.txt; *_stopped and smoke folders do not match the pattern): summary.txt, stop.json,
    trace.csv, design.json, ego_timings.json, judge.txt, judge_map/carte.csv, best_section.json, config.json,
    kulfan_space.json, confidence.json (montee), data/evaluations.csv + updates.json (v2, the campaign's reading rule of
    01_ameliorations_cosa/rapport_campagne/build_tables.py);
  logs/kf03_montee_s<seed>.out (launcher's stdout: the ascent's "code failure taken as a failed speed" lines);
  mesures/largeur.csv (acceptable share of the box, mesure_largeur.py);
  cosa/runs/*_p1_M_s<seed> (COSA v3 on the PCA space) and
  01_ameliorations_cosa/rapport_campagne/campagne.csv (the campaign's methods on the PCA space, set-aside rows dropped).
A run not finished or not judged yet is shown as "en cours" and listed on stdout; --require-all (the 30 kf03 runs) and
--require-equal (the 15 kf03e runs) fail instead.
"""
import argparse
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

import espace_kulfan as ek          # Intens weights, trailing edge, decode, surface_matrix (NeuralFoil is not imported)

HERE = Path(__file__).resolve().parent
RUNS = ek.COSA / "runs"
CAMPAIGN = HERE.parent / "01_ameliorations_cosa" / "rapport_campagne" / "campagne.csv"
SEEDS = (0, 1, 2, 3, 4)
BUDGET = 6181.614                   # the study's code budget (launch scripts), asserted in every run's config
HALF_WIDTH = 0.3                    # the study's box half-width (KULFAN_HALF_WIDTH of the launch scripts), asserted per run
BOUND = 0.299                       # hand-set: |z_i| from which a returned section is said to sit on the box bound
PROMISE = float(re.search(r"at least ([\d.]+) kt", (HERE / "launch_kulfan.ps1").read_text(encoding="utf-8")).group(1))
# tag -> (name, short name, colour, method key on the PCA space); names and colours of 04/build_rapport_modeles.METHODS
METHODS = {"M": ("COSA v3 : EGO à deux niveaux, plan léger, sans mémoire", "COSA v3", "#d62728", "p1_M"),
           "corrige": ("EGO corrigé de la campagne", "EGO corrigé", "#1f77b4", "ego_corrige"),
           "classique": ("EGO classique", "EGO classique", "#17becf", "ego_classique"),
           "ego1": ("EGO 1 : modèle des efforts fixe, construit d'avance", "EGO 1", "#7f7f7f", "ego1"),
           "montee": ("montée de gradient au niveau 1", "montée", "#2ca02c", "montee"),
           "v2": ("COSA v2", "COSA v2", "#ff7f0e", "v2")}
EGO = ("M", "corrige", "classique", "ego1")
EQUAL = ("classique", "ego1", "v2")   # methods rerun in the equal-cost test (kf03e_ runs); COSA v3 comes from its kf03_ runs
SEED_COLORS = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e")

JUDGE = re.compile(r"L1 (.+?), L2 (.+?); weighted over the map's conditions: L1 ([\d.]+|nan) kt, L2 ([\d.]+|nan) kt")
OUTSIDE = re.compile(r"time outside the codes ([\d.]+) s of ([\d.]+) s wall; VPP ([\d.]+) s(?:, effort model ([\d.]+) s)?")
EGO_PLAN = re.compile(r"EGO start design \[(\d+), (\d+)\] speeds; search evaluations (\d+)")
PLAN_L2 = re.compile(r"start design level 2\.0: (\d+) speeds, code ([\d.]+) s per speed")
STOPPED = re.compile(r"code ([\d.]+) s of the [\d.]+ s budget, wall ([\d.]+) min")


def fr(x, nd=4):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def num(s):
    return float("nan") if s == "nan" else float(s)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latest(pattern):
    """The last run folder matching the pattern that has results/summary.txt, or None."""
    done = sorted(p for p in RUNS.glob(pattern) if (p / "results" / "summary.txt").exists())
    return done[-1] if done else None


def judge(folder):
    """Judged speeds of a run's returned section (L2 NaN when the level-2 probe failed); None if not judged yet."""
    path = folder / "results" / "judge.txt"
    if not path.exists():
        return None
    _, status2, l1, l2 = JUDGE.search(path.read_text(encoding="utf-8")).groups()
    assert (status2 == "ok") == np.isfinite(num(l2)), (folder.name, status2, l2)
    return dict(L1=num(l1), L2=num(l2), status2=status2)


# ------------------------------------------------------------------------------------------- one run on the Kulfan space
def ego_costs(f, res, summ):
    stop, trace, design = read_json(res / "stop.json"), pd.read_csv(res / "trace.csv"), read_json(res / "design.json")
    n1, n2, n_search = map(int, EGO_PLAN.search(summ).groups())
    assert n_search == int((trace.phase == "search").sum()), f.name
    search2 = trace[(trace.phase == "search") & (trace.level == 2)]
    outside, wall_s, vpp, model = OUTSIDE.search(summ).groups()
    outside, wall_s, timings = float(outside), float(wall_s), read_json(res / "ego_timings.json")
    parts = {"codes": wall_s - outside, "VPP": float(vpp), "modèle des efforts": float(model or 0.0),
             "GP de vitesse : ajustement": timings["model_fit"], "GP de vitesse : acquisition": timings["acquisition"]}
    parts["autre"] = wall_s - sum(parts.values())
    assert parts["autre"] > -0.01 * wall_s, (f.name, parts)
    return dict(code=stop["code_s"], wall=stop["wall_s"] / 60, stopped=stop["stopped_by"], parts=parts,
                design_code=float(trace[trace.phase.str.startswith("design")].code_s.max()), plan=(n1, n2), n_search=n_search,
                l2_search=len(search2), l2_search_ok=int(search2["speed"].notna().sum()) if "speed" in search2 else 0,   # no column without search rows
                cost_l2_est=design["speed_costs"][1],
                cost_l2_obs=plan_cost(f),
                claim=float(re.search(r"returned section: speed ([\d.]+) kt", summ).group(1)))


def ascent_costs(f, res, summ, seed):
    stop, trace = read_json(res / "stop.json"), pd.read_csv(res / "trace.csv")
    computed = trace[trace.kind.isin(["start", "candidate"])]        # refused candidates cost no code call
    conf = read_json(f / "confidence.json")
    out = HERE / "logs" / f"kf03_montee_s{seed}.out"
    return dict(code=stop["code_s"], wall=stop["wall_s"] / 60, stopped=stop["stopped_by"],
                parts={"codes": stop["wall_s"] - stop["outside_s"], "autre": stop["outside_s"]}, design_code=0.0,
                n_search=len(computed), n_starts=int((trace.kind == "start").sum()), l2_search=0, l2_search_ok=0,
                n_speed_failed=int(computed.speed.isna().sum()),
                n_code_failed=out.read_text(encoding="utf-8", errors="replace").count("code failure taken as a failed speed")
                if out.exists() else np.nan,
                claim=float(re.search(r"returned section: ([\d.]+) kt \(level 1\)", summ).group(1)),
                conf_min=conf["min_confidence"], confident=conf["confident_0.9"])


def v2_costs(f, res, summ):
    """COSA v2: the campaign's reading rule (build_tables.one_run)."""
    ev = pd.read_csv(f / "data" / "evaluations.csv")
    loop = ev[~ev.tag.astype(str).str.startswith("validation")]
    code = float(loop.time_s.sum())
    assert abs(code - float(re.search(r"\(code (\d+) s", summ).group(1))) < 1.0, f.name
    upd = read_json(res / "updates.json")
    its = [u for u in upd if not u.get("final")]
    t = {k: sum(u["times"][k] for u in its) for k in ("model_fit", "vpp", "criteria", "codes", "total")}
    wall = float(re.search(r"steps in ([\d.]+) min", summ).group(1))
    parts = {"plan de départ": 60 * upd[-1]["elapsed_min"] - t["total"], "codes": t["codes"], "VPP": t["vpp"],
             "modèle : ajustement": t["model_fit"], "critères": t["criteria"]}
    parts["autre"] = 60 * wall - sum(parts.values())
    l2 = (loop.level == 2) & (loop.tag != "start")
    return dict(code=code, wall=wall, stopped=re.search(r"loop stopped by: (\w+)", summ).group(1), parts=parts,
                design_code=float(loop[loop.tag == "start"].time_s.sum()), n_search=len(its), l2_search=int(l2.sum()),
                l2_search_ok=int((l2 & loop.ok.astype(bool)).sum()),
                probes=int(re.search(r"high level by section: (\d+) probes", summ).group(1)),
                claim=float(re.search(r"best ([\d.]+) kt", summ).group(1)))


def read_run(tag, seed, prefix="kf03"):
    """Everything the page needs from one finished Kulfan run (None if not finished); asserts the study's settings."""
    f = latest(f"*_{prefix}_{tag}_s{seed}")
    if f is None:
        return None
    res = f / "results"
    summ = (res / "summary.txt").read_text(encoding="utf-8", errors="replace")
    space, cfg, best = read_json(f / "kulfan_space.json"), read_json(f / "config.json"), read_json(res / "best_section.json")
    assert space["half_width"] == HALF_WIDTH and space["best_weights_equal_E_c"] is True, f.name
    assert cfg["search_profile"].replace("\\", "/").endswith("profiles/profile_v5.json") and cfg.get("fsi", False) is False, f.name
    assert round(cfg.get("budget_code_s") or cfg.get("budget_s"), 3) == BUDGET, f.name
    assert "RIGID foil" in summ.splitlines()[0], f.name
    z, w = np.asarray(best["scores"], dtype=float), np.asarray(best["kulfan_upper"] + best["kulfan_lower"], dtype=float)
    assert np.allclose(ek.decode(z)[0], w, rtol=0.0, atol=1e-12), f.name
    r = dict(tag=tag, seed=seed, folder=f, z=z, w=w, judge=judge(f), accept=space.get("acceptability") or {},
             intens=bool(np.all(z == 0.0)), space=space)
    r.update(v2_costs(f, res, summ) if tag == "v2" else ascent_costs(f, res, summ, seed) if tag == "montee"
             else ego_costs(f, res, summ))
    return r


def level1_best(r):
    """(best level-1 speed observed, level-1 speed of the Intens) of an EGO run, from results/evaluations_ego.csv."""
    ev = pd.read_csv(r["folder"] / "results" / "evaluations_ego.csv")
    l1 = ev[ev.level == 1]
    assert (l1.iloc[0][[f"z{i}" for i in range(10)]] == 0.0).all(), r["folder"].name     # first level-1 row = the Intens
    return float(l1.speed.max()), float(l1.speed.iloc[0])


def intens_judged(runs):
    """(L1, L2) of the Intens section ('current' row of every judge map; asserted identical in all of them)."""
    vals = set()
    for r in runs.values():
        carte = r["folder"] / "results" / "judge_map" / "carte.csv"
        if r["judge"] and carte.exists():
            c = pd.read_csv(carte).set_index("id").loc["current"]
            vals.add((round(float(c.L1_V_weighted), 9), round(float(c.L2_V_weighted), 9)))
    assert len(vals) == 1, vals
    return vals.pop()


# --------------------------------------------------------------------------------------------- the PCA-space references
def p1_runs():
    """The current version on the PCA space (cosa/runs/*_p1_M_s<seed>), judged runs only."""
    out = {}
    for seed in SEEDS:
        f = latest(f"*_p1_M_s{seed}")
        j = judge(f) if f else None
        if j is None:
            continue
        config = read_json(f / "results" / "reprise.json")
        assert config["case"] == "L" and config["no_memory"] and config["search_profile"].replace("\\", "/").endswith(
            "profiles/profile_v5.json"), f.name
        code, wall = map(float, STOPPED.search((f / "results" / "summary.txt").read_text(encoding="utf-8", errors="replace")).groups())
        trace = pd.read_csv(f / "results" / "trace.csv")
        out[seed] = dict(L2=j["L2"], code_s=code, wall_min=wall, design_code_s=float(trace[trace.phase.str.startswith("design")].code_s.max()),
                         cost_l2_obs=plan_cost(f))
    return out


def plan_cost(folder):
    """Observed code time of one level-2 speed of an EGO's start design (summary.txt), NaN if the run has none."""
    m = PLAN_L2.search((folder / "results" / "summary.txt").read_text(encoding="utf-8", errors="replace"))
    return float(m.group(2)) if m else np.nan


def pca_table():
    """One row per (method key, seed) on the PCA space: L2, code_s, wall_min, design_code_s, cost_l2_obs."""
    c = pd.read_csv(CAMPAIGN)
    c = c[~c.set_aside]
    c = c[["method", "seed", "L2", "code_s", "wall_min", "design_code_s", "steps"]].assign(cost_l2_obs=[plan_cost(RUNS / f) for f in c.folder])
    mine = pd.DataFrame([dict(method="p1_M", seed=s, **v) for s, v in p1_runs().items()])
    return pd.concat([mine, c], ignore_index=True)


# ----------------------------------------------------------------------------------------------------------- page bits
def style(fig, title, height=440, legend_rows=1):
    """Layout of the other study pages (01_ameliorations_cosa/build_avancement_page.style)."""
    fig.update_layout(template="plotly_white", height=height, title=dict(text=title, x=0.01, font=dict(size=17)),
                      font=dict(family="Segoe UI, Arial, sans-serif", size=14, color="#222"),
                      margin=dict(l=75, r=30, t=70, b=100 + 24 * legend_rows), separators=", ",
                      legend=dict(orientation="h", x=0, y=-0.18, yanchor="top", font=dict(size=13)))
    fig.update_xaxes(showline=True, linecolor="#999", gridcolor="#eee")
    fig.update_yaxes(showline=True, linecolor="#999", gridcolor="#eee")
    return fig


PAGE = """<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Nouvel espace de recherche : 10 poids de Kulfan</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1080px;margin:28px auto;padding:0 18px;color:#222;line-height:1.5}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:20px;margin-top:46px;border-bottom:1px solid #ccc;padding-bottom:4px}}
.intro{{color:#333;margin:6px 0 4px}} figure{{margin:18px 0 26px}}
figcaption{{font-size:14.5px;color:#333;background:#f6f6f6;border-left:3px solid #bbb;padding:8px 12px;margin-top:2px}}
.bref{{background:#f3f7fb;border:1px solid #d5e2ef;padding:10px 18px 10px 34px}} .bref li{{margin:3px 0}}
.warn{{background:#fff4e5;border:1px solid #f0c98a;padding:8px 14px}}
table.tab{{border-collapse:collapse;font-size:14px;margin:12px 0}} table.tab th,table.tab td{{border:1px solid #ddd;padding:5px 9px;text-align:right;vertical-align:top}}
table.tab th{{background:#f0f0f0}} table.tab td:first-child,table.tab th:first-child{{text-align:left}}
table.left td{{text-align:left}} table.tab td:first-child{{white-space:nowrap}} table.left td:first-child{{white-space:normal}}
td.ok{{color:#1a7f37;font-weight:600}} td.ko{{color:#b42318;font-weight:600}} td.wait{{color:#8a6d3b;font-style:italic}}
</style><script>{plotly}</script></head><body>
<h1>Nouvel espace de recherche des sections : 10 poids de Kulfan au lieu de 10 paramètres d'ACP</h1>
{body}
</body></html>"""


def figure(n, fig, caption):
    return (f"<figure><div id='f{n}'></div><figcaption>{caption}</figcaption></figure><script>(function(){{var f={fig.to_json()};"
            f"Plotly.newPlot('f{n}',f.data,f.layout,{{responsive:true,displaylogo:false,displayModeBar:'hover'}});}})();</script>")


def table(head, rows, cls="tab"):
    return (f"<table class='{cls}'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(c if c.startswith("<td") else f"<td>{c}</td>" for c in row) + "</tr>" for row in rows) + "</table>")


def span(values, nd=4):
    v = [x for x in values if np.isfinite(x)]
    if not v:
        return "–"
    return fr(min(v), nd) if fr(min(v), nd) == fr(max(v), nd) else f"{fr(min(v), nd)} à {fr(max(v), nd)}"


def l2_cell(r):
    """Table cell of a run's judged level-2 speed."""
    if r is None:
        return "<td class='wait'>en cours</td>"
    if r["judge"] is None:
        return "<td class='wait'>jugement en cours</td>"
    return fr(r["judge"]["L2"]) if np.isfinite(r["judge"]["L2"]) else "<td class='ko'>juge niv. 2 en échec</td>"


def judged(runs, tag):
    return [r for s in SEEDS if (r := runs.get((tag, s))) and r["judge"]]


# ------------------------------------------------------------------------------------------------------------- figures
def fig_judged(runs, v0, fail_y, top, tags=tuple(METHODS),
               title="Espace de Kulfan : vitesse jugée au niveau 2 de la section rendue, par graine et par méthode"):
    fig = go.Figure()
    offsets = dict(zip(tags, np.linspace(-0.3, 0.3, len(tags))))
    for tag in tags:
        name, short, col, _ = METHODS[tag]
        rows = judged(runs, tag)
        ok = [r for r in rows if np.isfinite(r["judge"]["L2"])]
        ko = [r for r in rows if not np.isfinite(r["judge"]["L2"])]
        fig.add_trace(go.Scatter(x=[r["seed"] + offsets[tag] for r in ok] or [None], y=[r["judge"]["L2"] for r in ok] or [None],
                                 mode="markers", name=name if rows else name + " (en cours)", legendgroup=tag,
                                 marker=dict(color=col, size=16 if tag == "M" else 11, symbol="star" if tag == "M" else "circle",
                                             line=dict(width=1, color="black")),
                                 hovertemplate=f"{short}, graine %{{customdata}} : %{{y:.4f}} nd<extra></extra>",
                                 customdata=[r["seed"] for r in ok]))
        if ko:
            fig.add_trace(go.Scatter(x=[r["seed"] + offsets[tag] for r in ko], y=[fail_y] * len(ko), mode="markers", legendgroup=tag,
                                     showlegend=False, marker=dict(color=col, size=14, symbol="x", line=dict(width=1, color="black")),
                                     customdata=[[r["seed"], r["judge"]["L1"]] for r in ko],
                                     hovertemplate=f"{short}, graine %{{customdata[0]}} : juge de niveau 2 en échec "
                                                   "(niveau 1 : %{customdata[1]:.4f} nd)<extra></extra>"))
    fig.add_hline(y=v0, line=dict(color="#000", width=1.5), annotation_text="section de l'Intens", annotation_position="bottom right")
    fig.add_hline(y=PROMISE, line=dict(color="#000", dash="dash", width=1.2), annotation_text="promesse (COSA v3)",
                  annotation_position="top left")
    fig.add_hline(y=fail_y, line=dict(color="#999", dash="dot", width=1), annotation_text="juge de niveau 2 en échec",
                  annotation_position="top left")
    fig.update_xaxes(title_text="graine", tickvals=list(SEEDS), range=[-0.5, 4.5])
    fig.update_yaxes(title_text="vitesse jugée au niveau 2 (nd)", range=[fail_y - 0.008, top])
    for s in SEEDS[1:]:
        fig.add_vline(x=s - 0.5, line=dict(color="#ddd", width=1))
    return style(fig, title, height=560, legend_rows=3)


def fig_paired(runs, pca, v0, fail_y, top):
    tags = list(METHODS)
    fig = make_subplots(rows=2, cols=3, shared_yaxes=True, horizontal_spacing=0.04, vertical_spacing=0.14,
                        subplot_titles=[METHODS[t][1] for t in tags])
    for k, tag in enumerate(tags):
        row, col = k // 3 + 1, k % 3 + 1
        name, short, color, key = METHODS[tag]
        p = pca[pca.method == key].sort_values("seed")
        kf = judged(runs, tag)
        pts = [(0, s, v, "ACP (campagne)") for s, v in zip(p.seed, p.L2)] + \
              [(1, r["seed"], r["judge"]["L2"], "Kulfan") for r in kf]
        for filled in (False, True):
            sel = [q for q in pts if (q[0] == 1) == filled]
            ok = [q for q in sel if np.isfinite(q[2])]
            ko = [q for q in sel if not np.isfinite(q[2])]
            common = dict(mode="markers", showlegend=False, hovertemplate="%{customdata}<extra></extra>")
            fig.add_trace(go.Scatter(x=[q[0] + 0.07 * (q[1] - 2) for q in ok], y=[q[2] for q in ok],
                                     marker=dict(color=color if filled else "white", size=10, line=dict(width=1.5, color=color if not filled else "black")),
                                     customdata=[f"{q[3]}, graine {q[1]} : {fr(q[2])} nd" for q in ok], **common), row=row, col=col)
            if ko:
                fig.add_trace(go.Scatter(x=[q[0] + 0.07 * (q[1] - 2) for q in ko], y=[fail_y] * len(ko),
                                         marker=dict(color=color, size=12, symbol="x", line=dict(width=1, color="black")),
                                         customdata=[f"{q[3]}, graine {q[1]} : juge de niveau 2 en échec" for q in ko], **common), row=row, col=col)
        if not kf:
            fig.add_annotation(x=1, y=(v0 + top) / 2, text="Kulfan :<br>en cours", showarrow=False, font=dict(color="#8a6d3b"),
                               row=row, col=col)
        fig.add_hline(y=v0, line=dict(color="#000", width=1), row=row, col=col)
        fig.add_hline(y=fail_y, line=dict(color="#999", dash="dot", width=1), row=row, col=col)
        if tag == "M":
            fig.add_hline(y=PROMISE, line=dict(color="#000", dash="dash", width=1), row=row, col=col)
        fig.update_xaxes(tickvals=[0, 1], ticktext=["ACP", "Kulfan"], range=[-0.5, 1.5], row=row, col=col)
    fig.update_yaxes(range=[fail_y - 0.008, top])
    fig.update_yaxes(title_text="vitesse jugée niv. 2 (nd)", col=1)
    style(fig, "Chaque méthode sur les deux espaces : vitesse jugée au niveau 2, un point par graine", height=640, legend_rows=0)
    fig.update_layout(margin=dict(b=50))
    return fig


def fig_cost(runs, pca):
    tags = list(METHODS)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=["temps de codes (s)", "temps d'horloge (min)"])
    for k, tag in enumerate(tags):
        name, short, color, key = METHODS[tag]
        p = pca[pca.method == key]
        rs = [r for s in SEEDS if (r := runs.get((tag, s)))]
        for j, (kcol, pcol) in enumerate((("code", "code_s"), ("wall", "wall_min")), start=1):
            fig.add_trace(go.Scatter(x=[k - 0.15] * len(p), y=p[pcol], mode="markers", name="espace ACP (campagne)", legendgroup="pca",
                                     showlegend=k == 0 and j == 1, marker=dict(color="white", size=9, line=dict(width=1.5, color=color)),
                                     customdata=p.seed, hovertemplate=f"{short}, ACP, graine %{{customdata}} : %{{y:.0f}}<extra></extra>"),
                          row=1, col=j)
            fig.add_trace(go.Scatter(x=[k + 0.15] * len(rs), y=[r[kcol] for r in rs], mode="markers", name="espace de Kulfan",
                                     legendgroup="kf", showlegend=k == 0 and j == 1,
                                     marker=dict(color=color, size=10, line=dict(width=1, color="black")), customdata=[r["seed"] for r in rs],
                                     hovertemplate=f"{short}, Kulfan, graine %{{customdata}} : %{{y:.0f}}<extra></extra>"), row=1, col=j)
    fig.add_hline(y=BUDGET, line=dict(color="#000", dash="dash", width=1), annotation_text="budget", annotation_position="bottom right",
                  row=1, col=1)
    fig.update_xaxes(tickvals=list(range(len(tags))), ticktext=[METHODS[t][1].replace(" ", "<br>", 1) for t in tags], tickangle=0)
    fig.update_yaxes(rangemode="tozero")
    return style(fig, "Ce que coûte un run : temps de codes et temps d'horloge", height=500, legend_rows=1)


PART_COLORS = {"codes": "#4c72b0", "VPP": "#dd8452", "modèle des efforts": "#55a868", "GP de vitesse : ajustement": "#8172b3",
               "GP de vitesse : acquisition": "#c44e52", "plan de départ": "#937860", "modèle : ajustement": "#8172b3",
               "critères": "#c44e52", "autre": "#bbbbbb"}


def fig_wall(runs):
    rs = [r for tag in METHODS for s in SEEDS if (r := runs.get((tag, s)))]
    labels = [f"{METHODS[r['tag']][1]}, g{r['seed']}" for r in rs]
    fig = go.Figure()
    for part, color in PART_COLORS.items():
        x = [r["parts"].get(part, 0.0) / 60 for r in rs]
        if any(x):
            fig.add_trace(go.Bar(y=labels, x=x, orientation="h", name=part, marker_color=color,
                                 hovertemplate="%{y} : %{x:.0f} min<extra>" + part + "</extra>"))
    acc = [(lab, r["accept"]["seconds"] / 60) for lab, r in zip(labels, rs) if r["accept"].get("seconds")]
    fig.add_trace(go.Scatter(y=[a[0] for a in acc], x=[a[1] for a in acc], mode="markers", name="test d'acceptabilité (déjà compté dans les barres)",
                             marker=dict(symbol="diamond", size=9, color="#000"), hovertemplate="%{y} : %{x:.0f} min<extra>test d'acceptabilité</extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=12))
    fig.update_xaxes(title_text="temps d'horloge (min)")
    return style(fig, "Où passe le temps d'horloge, run par run", height=max(500, 22 * len(rs) + 220), legend_rows=3)


def fig_plan(runs, pca):
    tags = [t for t in METHODS if t != "montee"]
    fig = go.Figure()
    for k, tag in enumerate(tags):
        name, short, color, key = METHODS[tag]
        p = pca[(pca.method == key) & pca.design_code_s.notna()]
        rs = [r for s in SEEDS if (r := runs.get((tag, s)))]
        fig.add_trace(go.Scatter(x=[k - 0.15] * len(p), y=100 * p.design_code_s / BUDGET, mode="markers", name="espace ACP (campagne)",
                                 legendgroup="pca", showlegend=k == 0, marker=dict(color="white", size=9, line=dict(width=1.5, color=color)),
                                 customdata=p.seed, hovertemplate=f"{short}, ACP, graine %{{customdata}} : %{{y:.0f}} %<extra></extra>"))
        fig.add_trace(go.Scatter(x=[k + 0.15] * len(rs), y=[100 * r["design_code"] / BUDGET for r in rs], mode="markers", name="espace de Kulfan",
                                 legendgroup="kf", showlegend=k == 0, marker=dict(color=color, size=10, line=dict(width=1, color="black")),
                                 customdata=[r["seed"] for r in rs], hovertemplate=f"{short}, Kulfan, graine %{{customdata}} : %{{y:.0f}} %<extra></extra>"))
        if not rs:
            fig.add_annotation(x=k + 0.15, y=50, text="Kulfan :<br>en cours", showarrow=False, font=dict(color="#8a6d3b"))
    fig.add_hline(y=100, line=dict(color="#000", dash="dash", width=1), annotation_text="tout le budget", annotation_position="top left")
    fig.update_xaxes(tickvals=list(range(len(tags))), ticktext=[METHODS[t][1] for t in tags])
    fig.update_yaxes(title_text="plan de départ (% du budget)", rangemode="tozero")
    return style(fig, "Part du budget de codes dépensée avant la recherche (plan de départ)", height=470, legend_rows=1)


def fig_ascent(runs, v0, fail_y):
    rs = [r for s in SEEDS if (r := runs.get(("montee", s)))]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.12,
                        subplot_titles=["vitesse de la section rendue (nd)", "confiance minimale de NeuralFoil"])
    series = [("vitesse annoncée par la montée (niveau 1)", lambda r: r["claim"], "#2ca02c", "circle-open"),
              ("jugée au niveau 1", lambda r: r["judge"]["L1"] if r["judge"] else np.nan, "#2ca02c", "circle"),
              ("jugée au niveau 2", lambda r: r["judge"]["L2"] if r["judge"] else np.nan, "#000000", "diamond")]
    for k, (name, get, color, symbol) in enumerate(series):
        fig.add_trace(go.Scatter(x=[r["seed"] + 0.12 * (k - 1) for r in rs], y=[get(r) for r in rs], mode="markers", name=name,
                                 marker=dict(color=color, size=11, symbol=symbol, line=dict(width=1.5, color=color if "open" in symbol else "black")),
                                 hovertemplate="graine %{x:.0f} : %{y:.4f} nd<extra>" + name + "</extra>"), row=1, col=1)
    ko = [r for r in rs if r["judge"] and not np.isfinite(r["judge"]["L2"])]
    fig.add_trace(go.Scatter(x=[r["seed"] + 0.12 for r in ko], y=[fail_y] * len(ko), mode="markers", name="juge de niveau 2 en échec",
                             marker=dict(color="#000", size=13, symbol="x"), hovertemplate="graine %{x:.0f} : juge de niveau 2 en échec<extra></extra>"),
                  row=1, col=1)
    fig.add_hline(y=v0, line=dict(color="#000", width=1), row=1, col=1)
    fig.add_hline(y=fail_y, line=dict(color="#999", dash="dot", width=1), row=1, col=1)
    fig.add_trace(go.Bar(x=[r["seed"] for r in rs], y=[r["conf_min"] for r in rs], marker_color=["#2ca02c" if r["confident"] else "#b42318" for r in rs],
                         name="confiance minimale (rouge : sous le seuil)", hovertemplate="graine %{x} : %{y:.3f}<extra></extra>"), row=1, col=2)
    fig.add_hline(y=ek.CONFIDENCE, line=dict(color="#000", dash="dash", width=1), annotation_text=f"seuil {fr(ek.CONFIDENCE, 1)}",
                  annotation_position="top left", row=1, col=2)
    fig.update_xaxes(title_text="graine", tickvals=list(SEEDS))
    fig.update_yaxes(range=[0, 1], row=1, col=2)
    return style(fig, "Montée de gradient : ce qu'elle annonce, ce que le juge trouve, et la confiance de NeuralFoil", height=480, legend_rows=2)


def section_xy(w, x):
    a, b = ek.surface_matrix(x, ek.N_HIGH, ek.TE)
    y = a @ w + b
    return y[:len(x)], y[len(x):]


def fig_sections(runs):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 241)))
    up0, lo0 = section_xy(ek.W_INTENS, x)
    tags = list(METHODS)
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.05, vertical_spacing=0.07,
                        subplot_titles=[METHODS[t][1] for t in tags])
    for k, tag in enumerate(tags):
        row, col = k // 2 + 1, k % 2 + 1
        for surf in (up0, lo0):
            fig.add_trace(go.Scatter(x=x, y=100 * surf, mode="lines", line=dict(color="#000", width=3), name="section de l'Intens",
                                     legendgroup="intens", showlegend=k == 0 and surf is up0, hoverinfo="skip"), row=row, col=col)
        rs = [r for s in SEEDS if (r := runs.get((tag, s)))]
        for r in rs:
            up, lo = section_xy(r["w"], x)
            for surf in (up, lo):
                fig.add_trace(go.Scatter(x=x, y=100 * surf, mode="lines", line=dict(color=SEED_COLORS[r["seed"]], width=1.4),
                                         name=f"graine {r['seed']}", legendgroup=f"s{r['seed']}", showlegend=k == 0 and surf is up,
                                         hovertemplate=f"{METHODS[tag][1]}, graine {r['seed']}<extra></extra>"), row=row, col=col)
        if not rs:
            fig.add_annotation(x=0.5, y=3, text="en cours", showarrow=False, font=dict(color="#8a6d3b", size=15), row=row, col=col)
    fig.update_xaxes(title_text="x/c", row=3)
    fig.update_yaxes(title_text="y/c (%)", col=1)
    return style(fig, "Sections rendues (couleur = graine) superposées à l'Intens ; échelle verticale dilatée", height=900, legend_rows=1)


# ---------------------------------------------------------------------------------------------------------------- text
def on_bound(r):
    names = [f"{'extrados' if i < ek.N_LOW else 'intrados'} {i % ek.N_LOW + 1} ({r['z'][i]:+.3f})".replace(".", ",")
             for i in np.flatnonzero(np.abs(r["z"]) >= BOUND)]
    return ", ".join(names) or "–"


def tmax(w):
    up, lo = section_xy(w, ek.THICKNESS_STATIONS)
    return float((up - lo).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require-all", action="store_true", help="fail if any of the 30 runs or judges is missing")
    parser.add_argument("--require-equal", action="store_true", help="fail if any of the 15 equal-cost runs or judges is missing")
    args = parser.parse_args()
    runs = {(t, s): r for t in METHODS for s in SEEDS if (r := read_run(t, s)) is not None}
    missing = [f"kf03_{t}_s{s}" + ("" if (t, s) not in runs else " (juge)") for t in METHODS for s in SEEDS
               if (t, s) not in runs or runs[(t, s)]["judge"] is None]
    if args.require_all and missing:
        raise SystemExit(f"--require-all: missing {missing}")
    eq = {(t, s): r for t in EQUAL for s in SEEDS if (r := read_run(t, s, "kf03e")) is not None}
    missing_eq = [f"kf03e_{t}_s{s}" + ("" if (t, s) not in eq else " (juge)") for t in EQUAL for s in SEEDS
                  if (t, s) not in eq or eq[(t, s)]["judge"] is None]
    if args.require_equal and missing_eq:
        raise SystemExit(f"--require-equal: missing {missing_eq}")
    eq.update({k: r for k, r in runs.items() if k[0] == "M"})       # COSA v3 is not rerun: its first-test runs have the light plan
    l1_0, v0 = intens_judged(runs)
    assert (round(v0, 4), round(l1_0, 4)) == (12.4104, 12.4203), (v0, l1_0)        # the Intens as judged in the campaign
    pca = pca_table()
    p1 = {int(r.seed): r for r in pca[pca.method == "p1_M"].itertuples()}
    finite = [r["judge"]["L2"] for r in [*runs.values(), *eq.values()] if r["judge"] and np.isfinite(r["judge"]["L2"])] + list(pca.L2.dropna())
    fail_y, top = v0 - 0.02, max(finite) + 0.01
    n_fail = sum(1 for r in runs.values() if r["judge"] and not np.isfinite(r["judge"]["L2"]))
    n_fail_pca = int(pca.L2.isna().sum())
    share = pd.read_csv(HERE / "mesures" / "largeur.csv")
    share = share[share.half_width == HALF_WIDTH].acceptable_share.dropna().unique()
    assert len(share) == 1, share
    domain = read_json(ek.DOMAIN_JSON)
    space = next(iter(runs.values()))["space"]
    pending = sorted({METHODS[m.split("_")[1]][1] for m in missing})

    # ---------------------------------------------------------------------------------------------- 0. en bref
    m_rows = judged(runs, "M")
    kept = [r for r in m_rows if r["judge"]["L2"] >= PROMISE]
    bref = [f"<b>Promesse de COSA v3</b> (vitesse jugée au niveau 2 d'au moins {fr(PROMISE)} nd sur chaque graine) : "
            f"tenue sur {len(kept)} graines sur {len(m_rows)} ({', '.join(fr(r['judge']['L2']) for r in m_rows)} nd)."]
    both = [r for r in m_rows if r["seed"] in p1 and np.isfinite(p1[r["seed"]].L2)]
    if both:
        d = [r["judge"]["L2"] - p1[r["seed"]].L2 for r in both]
        bref.append(f"<b>Même version, Kulfan moins ACP</b>, graine par graine : {', '.join(f'{x:+.4f}'.replace('.', ',') for x in d)} nd.")
    ret0 = {t: [r for s in SEEDS if (r := runs.get((t, s))) and r["intens"]] for t in EGO}
    nosearch = {t: [r for s in SEEDS if (r := runs.get((t, s))) and r["n_search"] == 0] for t in EGO}
    done = {t: len([1 for s in SEEDS if (t, s) in runs]) for t in EGO}
    pca_zero = {t: (int((p_.steps == 0).sum()), len(p_)) for t in EGO if len(p_ := pca[pca.method == METHODS[t][3]].dropna(subset=["steps"]))}
    bref.append("<b>Les EGO de la campagne rendent souvent l'Intens</b> : " + " ; ".join(
        f"{METHODS[t][1]} {len(ret0[t])} runs sur {done[t]}" for t in ("corrige", "classique", "ego1"))
        + ". Runs sans aucune évaluation de recherche, leur plan de départ ayant dépensé tout le budget (partie 6) : " + " ; ".join(
        f"{METHODS[t][1]} {len(nosearch[t])} sur {done[t]} (sur ACP : {pca_zero[t][0]} sur {pca_zero[t][1]})" for t in ("corrige", "classique", "ego1")) + ".")
    asc = judged(runs, "montee")
    if asc:
        bref.append(f"<b>Montée de gradient</b> : elle annonce {span([r['claim'] for r in asc])} nd au niveau 1 ; le juge de niveau 2 "
                    f"donne {span([r['judge']['L2'] for r in asc])} nd et échoue sur {sum(not np.isfinite(r['judge']['L2']) for r in asc)} "
                    f"sections sur {len(asc)} ; {sum(not r['confident'] for r in asc)} sections rendues sur {len(asc)} sont sous le seuil de "
                    f"confiance {fr(ek.CONFIDENCE, 1)} de NeuralFoil (condition absente de son espace).")
    rng = [f"{METHODS[t][1]} {span([r['judge']['L2'] for r in judged(runs, t)])}" for t in METHODS if judged(runs, t)]
    bref.append("<b>Vitesses jugées au niveau 2 sur Kulfan</b> (plus basse à plus haute des graines finies) : " + " ; ".join(rng) + " nd.")
    if missing:
        bref.append(f"<b>En cours</b> : {len(missing)} runs ou jugements sur 30 ({', '.join(pending)}). La page se refait sans changement quand ils arrivent.")

    # ---------------------------------------------------------------------------------------------- 1. the two spaces
    rules_pca = ["boîte sur les 16 poids de Kulfan (" + fr(domain["box_scale"], 0) + " fois la boîte de génération)",
                 "les surfaces ne se croisent pas", f"bord d'attaque rond (rayon minimal, facteur {fr(domain['le_factor'], 1)} de celui de l'Intens)",
                 f"Ixx/v ≥ {fr(1.0, 1)} × Intens (réglage des runs)", "règles de courbure : " + ("oui" if domain["curvature"] else "non appliquées")]
    rules_kf = ["boîte ±" + fr(space["half_width"], 1) + " sur chaque poids (écart à l'Intens)", "les surfaces ne se croisent pas",
                f"Ixx/v ≥ {fr(space['ixx_v_factor'], 1)} × Intens", f"confiance de NeuralFoil ≥ {fr(space['confidence_threshold'], 1)} (incidences 0, 2, 4, 6°)"]
    t_spaces = table(["", "ACP (campagne, COSA v3 du 28/12)", "Kulfan (cette page)"], [
        ["Paramètres", "10 composantes d'une analyse en composantes principales (ACP) des 16 poids de Kulfan d'une famille de sections",
         f"10 poids de Kulfan ({ek.N_LOW} extrados + {ek.N_LOW} intrados, polynômes de degré {ek.N_LOW - 1}), écrits en écart z à l'Intens ; "
         f"les codes reçoivent les mêmes courbes en {ek.N_HIGH} + {ek.N_HIGH} poids"],
        ["Règles d'une section acceptable", "<br>".join(rules_pca), "<br>".join(rules_kf)],
        ["Part acceptable de la boîte", "– (le domaine est échantillonné directement)",
         f"{100 * share[0]:.1f} % des sections tirées au hasard dans la boîte ".replace(".", ",") + " (<code>mesures/largeur.csv</code>)"]], cls="tab left")

    # ---------------------------------------------------------------------------------------------- 2. the promise
    prom_rows = []
    for s in SEEDS:
        r, q = runs.get(("M", s)), p1.get(s)
        l2 = r["judge"]["L2"] if r and r["judge"] else np.nan
        verdict = ("<td class='wait'>en cours</td>" if not np.isfinite(l2) else
                   "<td class='ok'>tenue</td>" if l2 >= PROMISE else "<td class='ko'>non tenue</td>")
        prom_rows.append([f"graine {s}", l2_cell(r), fr(q.L2) if q is not None else "–",
                          f"{l2 - q.L2:+.4f}".replace(".", ",") if q is not None and np.isfinite(l2) else "–", verdict])
    t_prom = table(["Graine", "Kulfan : jugé niv. 2 (nd)", "ACP : jugé niv. 2 (nd)", "Kulfan − ACP (nd)", f"Promesse (≥ {fr(PROMISE)} nd)"], prom_rows)
    t_all = table(["Méthode"] + [f"Graine {s}" for s in SEEDS], [[METHODS[t][0]] + [l2_cell(runs.get((t, s))) for s in SEEDS] for t in METHODS])

    # ---------------------------------------------------------------------------------------------- 6. plan table
    plan_rows = []
    for t in EGO + ("v2",):
        for s in SEEDS:
            r = runs.get((t, s))
            if r is None:
                plan_rows.append([f"{METHODS[t][1]}, graine {s}", "<td class='wait' colspan='7'>en cours</td>"])   # 8 columns
                continue
            plan = f"{r['plan'][0]} + {r['plan'][1]}" if "plan" in r else "256 + 64 (calculs)"
            q = pca[(pca.method == METHODS[t][3]) & (pca.seed == s)].cost_l2_obs
            cost = f"{fr(r['cost_l2_est'], 0)} / {fr(q.iloc[0] if len(q) else np.nan, 0)} / {fr(r['cost_l2_obs'], 0)}" if "plan" in r else "–"
            l2s = (f"{r['l2_search']} ({r['l2_search_ok']})" if t != "v2" else f"{r['l2_search']} calculs ({r['l2_search_ok']}), {r['probes']} sections")
            plan_rows.append([f"{METHODS[t][1]}, graine {s}", plan, cost, f"{100 * r['design_code'] / BUDGET:.0f} %", str(r["n_search"]), l2s,
                              "oui" if r["intens"] else "non", l2_cell(r)])
    t_plan = table(["Run", "Plan de départ : vitesses niv. 1 + niv. 2", "Coût d'une vitesse niv. 2 du plan (s) : prévu / observé ACP (même graine) / observé Kulfan", "Plan / budget",
                    "Évaluations de recherche", "Vitesses niv. 2 pendant la recherche (finies)", "Rend l'Intens", "Jugé niv. 2 (nd)"], plan_rows)

    # ---------------------------------------------------------------------------------------------- 7. ascent table
    asc_rows = []
    for s in SEEDS:
        r = runs.get(("montee", s))
        if r is None:
            asc_rows.append([f"graine {s}", "<td class='wait' colspan='8'>en cours</td>"])
            continue
        j = r["judge"] or {}
        asc_rows.append([f"graine {s}", fr(r["claim"]), fr(j.get("L1", np.nan)), l2_cell(r), fr(r["conf_min"], 3),
                         "<td class='ok'>oui</td>" if r["confident"] else "<td class='ko'>non</td>",
                         f"{r['n_search']} ({r['n_starts']} départs)", f"{r['n_speed_failed']} ({r['n_code_failed']})", on_bound(r)])
    t_asc = table(["Graine", "Annoncée niv. 1 (nd)", "Jugée niv. 1 (nd)", "Jugée niv. 2 (nd)", "Confiance minimale de NeuralFoil",
                   f"Confiance ≥ {fr(ek.CONFIDENCE, 1)}", "Sections calculées", "Vitesses en échec (dont échecs de code)", "Sur la borne de la boîte"], asc_rows)

    # ---------------------------------------------------------------------------------------------- 8. sections table
    t0 = tmax(ek.W_INTENS)
    sec_rows = []
    for t in METHODS:
        for s in SEEDS:
            r = runs.get((t, s))
            if r is not None:
                sec_rows.append([f"{METHODS[t][1]}, graine {s}", f"{100 * tmax(r['w']):.2f}".replace(".", ","), on_bound(r)])
    n_bound = sum(1 for r in runs.values() if np.any(np.abs(r["z"]) >= BOUND))
    t_sec = table(["Run", "Épaisseur maximale (% de corde)", f"Poids sur la borne (|z| ≥ {fr(BOUND, 3)})"], sec_rows)

    def costs(tag):
        kf = [r["cost_l2_obs"] for s in SEEDS if (r := runs.get((tag, s)))]
        return f"{METHODS[tag][1]} {span(pca[pca.method == METHODS[tag][3]].cost_l2_obs.tolist(), 0)} s sur ACP, {span(kf, 0)} s sur Kulfan"
    txt_plan = ("Coût observé d'une vitesse de niveau 2 du plan (plus bas à plus haut des graines) : "
                + " ; ".join(costs(t) for t in EGO if any((t, s) in runs for s in SEEDS)) + ".")

    # ---------------------------------------------------------------------------------------------- 9. equal-cost test
    eq_tags = ("M",) + EQUAL
    t_eq = table(["Méthode"] + [f"Graine {s}" for s in SEEDS], [[METHODS[t][0]] + [l2_cell(eq.get((t, s))) for s in SEEDS] for t in eq_tags])
    eq_rows = []
    for t in eq_tags:
        for s in SEEDS:
            r = eq.get((t, s))
            if r is None:
                eq_rows.append([f"{METHODS[t][1]}, graine {s}", "<td class='wait' colspan='5'>en cours</td>"])   # 6 columns
                continue
            plan = f"{r['plan'][0]} + {r['plan'][1]}" if "plan" in r else " + ".join(map(str, read_json(r["folder"] / "config.json")["n_design"]))
            l2s = f"{r['l2_search']} ({r['l2_search_ok']})" if t != "v2" else "–"
            eq_rows.append([f"{METHODS[t][1]}, graine {s}", plan, f"{100 * r['design_code'] / BUDGET:.0f} %", str(r["n_search"]), l2s,
                            fr(r["wall"], 0)])
    t_eq_cost = table(["Run", "Plan de départ : niv. 1 + niv. 2", "Plan / budget", "Évaluations de recherche (EGO) ou itérations (COSA v2)",
                       "Vitesses niv. 2 pendant la recherche (finies)", "Temps d'horloge (min)"], eq_rows)
    l1_rows, l1_hidden, l1j_rows = [], [], []
    for t in ("M", "classique", "ego1"):
        cells, hidden, jcells = [], 0, []
        for s in SEEDS:
            r = eq.get((t, s))
            if r is None:
                cells.append("<td class='wait'>en cours</td>")
                continue
            best1, intens1 = level1_best(r)
            cells.append(f"{fr(best1)} ({fr(intens1)})")
            hidden += r["intens"] and best1 > intens1
            # that section judged at level 2: folders written by l1best_sections.py, judged by judge_kulfan.py
            l1best = HERE / "l1best" / f"{r['folder'].name}_l1best"
            jcells.append(l2_cell({"judge": judge(l1best)}) if l1best.exists() else "–")
        l1_rows.append([METHODS[t][0]] + cells)
        if any(c != "–" for c in jcells):
            l1j_rows.append([METHODS[t][0]] + jcells + ["–"] * (len(SEEDS) - len(jcells)))
        l1_hidden.append(f"{METHODS[t][1]} {hidden} sur {len([1 for s in SEEDS if (t, s) in eq])}")
    t_eq_l1 = table(["Méthode"] + [f"Graine {s} : meilleure (Intens)" for s in SEEDS], l1_rows)
    t_eq_l1j = table(["Méthode"] + [f"Graine {s}" for s in SEEDS], l1j_rows) if l1j_rows else ""
    txt_eq = ("Graines où la méthode rend l'Intens alors qu'une vitesse de niveau 1 au-dessus de celle de l'Intens a été observée "
              "(runs finis) : " + " ; ".join(l1_hidden) + ". Une méthode EGO rend la meilleure section observée au niveau le plus haut ; "
              "une section vue seulement au niveau 1 n'est donc jamais rendue.")

    # the equal-cost launcher is stopped (31/12): a missing run is not "en cours"
    t_eq, t_eq_cost, t_eq_l1 = (t.replace("en cours", "pas de run fini") for t in (t_eq, t_eq_cost, t_eq_l1))
    f_eq = fig_judged(eq, v0, fail_y, top, eq_tags, "Test à coût égal : vitesse jugée au niveau 2 de la section rendue, par graine et par méthode")
    for trace in f_eq.data:
        trace.name = (trace.name or "").replace("(en cours)", "(pas de run fini)") or None

    # ---------------------------------------------------------------------------------------------- page
    ego_parts =[r for r in runs.values() if r["tag"] in EGO]
    body = []
    if missing:
        body.append(f"<p class='warn'><b>Page provisoire</b> : {len(missing)} runs ou jugements sur 30 en cours ({', '.join(missing)}).</p>")
    body.append(
        "<p>On cherche la section du foil (sa forme en coupe) qui maximise la vitesse moyenne du bateau sur les 9 conditions de vent du profil "
        "<code>profile_v5</code>. <b>Foil rigide partout</b> (pas de couplage fluide-structure). Deux niveaux de codes : niveau 1 = NPLLT × "
        "NeuralFoil (rapide), niveau 2 = AVL × XFOIL (cher). Chaque run a le même budget de temps de codes, "
        f"{fr(BUDGET, 3)} s, et 5 graines (0 à 4 ; la graine fixe le hasard du run). À la fin, la section rendue est re-évaluée par un "
        "<b>juge</b> indépendant (carte de vérité, niveaux 1 et 2) : c'est la « vitesse jugée ». La question de la page : que deviennent les "
        "méthodes de la campagne du 23 au 25/12 quand on change l'espace de recherche, la façon d'écrire une section avec 10 nombres "
        "(la <b>dimension de l'espace des sections</b> reste 10) ? 1 nd = 1 nœud. "
        "COSA v3 est le nom donné le 30/12 à ce qui s'appelait jusque-là « version actuelle ».</p>")
    body.append("<h2>En bref</h2><ul class='bref'>" + "".join(f"<li>{b}</li>" for b in bref) + "</ul>")
    n = 0
    parts = [
        ("1. Les deux espaces de recherche", "Une section est décrite par 16 poids de Kulfan (8 par surface), le format de NeuralFoil. "
         "L'ancien espace en garde 10 combinaisons, celles qui varient le plus dans une famille de sections (ACP), avec des règles de forme. "
         f"Le nouveau garde 10 poids de Kulfan d'un polynôme plus court, dans une boîte de demi-largeur {fr(HALF_WIDTH, 1)} autour de l'Intens "
         "(<b>nombre posé à la main</b> d'après une mesure du taux d'échec des codes, à confirmer), avec seulement trois règles.", [], t_spaces, ""),
        ("2. La promesse de COSA v3", "La promesse a été écrite avant la mesure (en-tête de <code>launch_kulfan.ps1</code>) : "
         f"« sur chacune des 5 graines, la vitesse jugée au niveau 2 de la section rendue est d'au moins {fr(PROMISE)} nd ». "
         f"{fr(PROMISE)} nd est un <b>nombre posé à la main</b> : la plus basse vitesse jugée de la même version sur l'espace ACP. "
         "Tenue ou non graine par graine, rien n'a été réglé ensuite.", [], t_prom, ""),
        ("3. Toutes les méthodes sur l'espace de Kulfan", "Mêmes runs que dans la campagne, sur le nouvel espace (détails et écarts : "
         "partie 10). Un point par run.", [fig_judged(runs, v0, fail_y, top)], t_all,
         "Un point par run : en abscisse la graine (les méthodes sont décalées à l'intérieur de chaque graine), en ordonnée la vitesse de la "
         "section rendue jugée au niveau 2. Étoiles : COSA v3. Trait plein : la section de l'Intens "
         f"({fr(v0)} nd). Tirets : la promesse ({fr(PROMISE)} nd). Une croix sur la ligne pointillée du bas (position conventionnelle, "
         f"pas une vitesse) : le juge de niveau 2 a échoué sur cette section (son calcul AVL × XFOIL n'aboutit pas) — {n_fail} sections ici. "
         + (f"Méthodes en cours : {', '.join(pending)}. " if pending else "")
         + "<b>À regarder</b> : quelles méthodes quittent la ligne de l'Intens, et l'écart entre graines d'une même méthode."),
        ("4. Chaque méthode sur l'ancien et le nouvel espace", "Les vitesses jugées de la campagne (espace ACP, même profil, même budget, même "
         "juge) à côté de celles de cette page.", [fig_paired(runs, pca, v0, fail_y, top)], "",
         "Un panneau par méthode. À gauche (ronds vides) les 5 runs sur l'espace ACP, à droite (ronds pleins) les 5 runs sur l'espace de "
         "Kulfan ; les graines sont décalées de gauche à droite (0 à 4). Les graines ne sont pas appariées entre les deux espaces (le hasard "
         "ne tire pas les mêmes sections). Trait plein : l'Intens ; tirets (panneau de COSA v3) : la promesse ; croix sur la ligne "
         f"pointillée : juge de niveau 2 en échec ({n_fail_pca} sur l'espace ACP, {n_fail} sur Kulfan). <b>À regarder</b> : pour chaque "
         "méthode, le nuage de droite est-il au-dessus, au même niveau ou en dessous de celui de gauche ?"),
        ("5. Le coût", "Le temps de codes est celui que compte le budget (temps des calculs NPLLT, NeuralFoil, AVL, XFOIL). Un run s'arrête "
         "après l'évaluation qui dépasse le budget, d'où des temps au-dessus. Le temps d'horloge ajoute tout le reste (VPP, modèles, "
         "choix de la section suivante).", [fig_cost(runs, pca), fig_wall(runs)], "",
         ["Un point par run. À gauche le temps de codes (tirets : le budget), à droite le temps d'horloge. Ronds vides : la même méthode sur "
          "l'espace ACP (campagne), ronds pleins : sur Kulfan. <b>À regarder</b> : les dépassements du budget, et les écarts d'horloge "
          "(qui dépendent aussi de la charge de la machine, partie 10).",
          "Une barre par run (« g » = graine), découpée en parties du temps d'horloge lues dans le run : codes, VPP (l'équilibre du bateau), "
          "modèle des efforts (ajustements), processus gaussien (GP) de vitesse de l'EGO (ajustement et acquisition, c'est-à-dire le choix "
          "de la section suivante), autre (le reste). COSA v2 : plan de départ, codes, VPP, ajustement du modèle, critères. Losanges : temps "
          "total du test d'acceptabilité (croisement, Ixx/v, confiance de NeuralFoil) lu dans <code>kulfan_space.json</code> ; il est "
          "déjà compté dans les barres, le run ne dit pas dans laquelle (absent pour la montée, qui ne fait pas ce test). <b>À regarder</b> : "
          "la part des codes, et ce que coûtent le modèle des efforts et l'acquisition selon la méthode."]),
        ("6. Plan de départ et recherche", "Un EGO commence par un <b>plan de départ</b> : des sections tirées au hasard, calculées pour "
         "construire les modèles. Ensuite seulement viennent les évaluations de <b>recherche</b>, choisies par le critère. La taille du plan "
         "est fixée d'avance à partir d'un coût prévu par vitesse (<code>design.json</code> ; les mêmes valeurs que dans la campagne). Si "
         "une vitesse de niveau 2 coûte plus que prévu, le plan dépasse le budget et la recherche n'a jamais lieu ; le run rend alors la "
         "meilleure section de son plan, parfois l'Intens, qui en fait partie. " + txt_plan, [fig_plan(runs, pca)], t_plan,
         "Un point par run : la part du budget de codes dépensée avant la première évaluation de recherche (amorce du modèle des efforts "
         "comprise). Ronds vides : espace ACP (campagne), ronds pleins : Kulfan. Tirets : 100 %. La montée de gradient n'a pas de plan de "
         "départ (absente). <b>À regarder</b> : les runs à 100 % ou plus n'ont fait aucune évaluation de recherche (colonne du tableau). "
         "Tableau : « vitesses niv. 2 pendant la recherche » = nombre de vitesses de niveau 2 calculées après le plan (entre parenthèses "
         "celles qui ont abouti) ; pour COSA v2, calculs de niveau 2 (un par condition) et nombre de sections qui en ont reçu."),
        ("7. La montée de gradient", "La montée suit le gradient exact de la vitesse de niveau 1 et repart d'un nouveau point (suite de "
         "Sobol) quand elle ne progresse plus. Elle tourne <b>sans la condition de confiance de NeuralFoil</b> (décision de l'utilisateur : "
         "cette condition n'a pas de dérivée), et un calcul de codes qui échoue y compte comme une vitesse en échec. Tableau : « vitesses en "
         "échec » = sections calculées dont la vitesse n'a pas abouti (trace du run) ; entre parenthèses, celles dues à un calcul de codes qui "
         "échoue (journal du lanceur) ; la cause des autres n'a pas été regardée.", [fig_ascent(runs, v0, fail_y)], t_asc,
         "À gauche, pour chaque graine : la vitesse que la montée annonce (son propre niveau 1, rond vide), la vitesse jugée au niveau 1 (rond "
         "plein) et au niveau 2 (losange) ; croix sur la ligne pointillée : juge de niveau 2 en échec ; trait plein : l'Intens au niveau 2. "
         f"À droite, la plus petite confiance de NeuralFoil sur les 4 incidences pour la section rendue ; tirets : le seuil "
         f"{fr(ek.CONFIDENCE, 1)} des autres méthodes. <b>À regarder</b> : l'écart entre le niveau 1 et le niveau 2, et si les sections sous le "
         "seuil sont celles où le juge de niveau 2 échoue."),
        ("8. Les sections rendues", f"{n_bound} sections rendues sur {len(runs)} ont au moins un poids sur la borne de la boîte "
         f"(|z| ≥ {fr(BOUND, 3)}, <b>seuil posé à la main</b>). Épaisseur maximale de l'Intens : {fr(100 * t0, 2)} % de corde.",
         [fig_sections(runs)], t_sec,
         "Un panneau par méthode, une couleur par graine ; trait noir épais : l'Intens. En abscisse la position le long de la corde x/c, en "
         "ordonnée la hauteur y/c en % de corde, dilatée par rapport à x pour rendre l'épaisseur visible. Les sections qui rendent l'Intens "
         "sont cachées sous le trait noir. <b>À regarder</b> : où l'épaisseur et la cambrure changent par rapport à l'Intens. Tableau : épaisseur "
         "maximale et poids sur la borne (extrados / intrados, numéro du poids du bord d'attaque au bord de fuite)."),
        ("9. Test à coût égal (30/12)", "Dans le premier test, les méthodes de la campagne ont dépensé à peu près tout leur budget de codes "
         "dans leur plan de départ (partie 6) : ce test ne classait donc pas leur recherche. Les trois méthodes ont été relancées avec le "
         f"même problème, le même budget ({fr(BUDGET, 3)} s de codes) et les graines 0 à 4 ; seul le plan de départ change. EGO classique "
         "et EGO 1 prennent le plan de COSA v3 : 60 vitesses de niveau 1 + 2 vitesses de niveau 2, la première de chaque niveau étant la "
         "section de l'Intens (EGO classique garde l'amorce de son modèle des efforts, 256 + 8 points). COSA v2 prend un plan de départ de "
         "256 points de niveau 1 + 16 de niveau 2 au lieu de 256 + 64 (16 = la taille qui fait coûter au plan 30 % du budget, aux coûts "
         "mesurés dans le premier test). COSA v3 n'est pas relancée : ses runs du premier test ont déjà ce plan. La montée de gradient n'a "
         "pas de plan de départ et n'est pas relancée. <b>Limite</b> : COSA v2 a tourné avec 4 processus de codes + 3 processus de VPP côte "
         "à côte au lieu de 10 + 6 (mémoire de la machine) ; cela change le temps d'horloge, pas la méthode ni son budget de codes."
         # fixed facts of 31/12 (kulfan_equitable.log, run.log and evaluations.csv of 2026-12-30_2351_kf03e_v2_s0_stopped)
         + "</p><p><b>État au 31/12, 8 h : seul l'EGO 1 a fini.</b> COSA v2, graine 0, s'est arrêté sur une erreur de mémoire après 469 min "
         "d'horloge : 17 itérations, toutes au niveau 1, 2758 s de codes dépensées sur 6182 (45 %), 3997 points dans son modèle des "
         "efforts, 33 Go pour son processus principal (la mémoire libre de la machine est descendue à 0,7 Go). Sa section en tête n'est "
         "pas enregistrée avant la fin du run : rien à juger. Les quatre autres graines n'ont pas été lancées. EGO classique n'a pas "
         "tourné jusqu'au bout non plus : la graine 0 s'est arrêtée sur la même erreur pendant son plan de départ (2396 points, quatre "
         "runs côte à côte), les autres ont attendu une mémoire qui ne s'est pas libérée. Ces deux méthodes gardent tous leurs calculs "
         "de codes dans un modèle des efforts dont le coût (mémoire et réajustements) croît avec le carré du nombre de points : dès "
         "qu'elles ont du budget pour chercher, c'est ce modèle, et non les codes, qui fixe leur durée."
         + (f" Runs manquants : {', '.join(missing_eq)}." if missing_eq else ""),
         [f_eq],
         "<h3>Vitesse jugée au niveau 2 (nd)</h3>" + t_eq + "<h3>Coût de chaque run</h3>" + t_eq_cost
         + "<h3>Meilleure vitesse observée au niveau 1 (nd), méthodes EGO</h3>" + t_eq_l1 + f"<p>{txt_eq}</p>"
         + ("<h3>Cette meilleure section de niveau 1, jugée au niveau 2 (nd)</h3>" + t_eq_l1j + "<p>Mesure ajoutée pour lire ce que la "
            "recherche a trouvé : ce n'est pas le résultat du run, la règle de rendu ne change pas. « Juge niv. 2 en échec » : XFOIL ne "
            "converge pas sur cette section (dépassement de 120 s), elle n'a donc pas de vitesse de niveau 2.</p>" if t_eq_l1j else ""),
         "Un point par run, comme en partie 3, sur les quatre méthodes du test à coût égal (COSA v3 : runs du premier test). Trait plein : "
         f"l'Intens ({fr(v0)} nd) ; tirets : la promesse de COSA v3 ; croix sur la ligne pointillée : juge de niveau 2 en échec. "
         "<b>À regarder</b> : avec un plan léger, les autres méthodes quittent-elles la ligne de l'Intens, et rejoignent-elles COSA v3 ? "
         "Tableau des coûts : « vitesses niv. 2 pendant la recherche » = vitesses de niveau 2 demandées après le plan (entre parenthèses "
         "celles qui ont abouti). Tableau du niveau 1 : meilleure vitesse de niveau 1 observée dans le run, entre parenthèses celle de "
         "l'Intens (première vitesse de niveau 1 du run)."),
        ("10. Différences avec la campagne et limites", LIMITES, [], "", ""),
    ]
    for title, intro, figs, tab, captions in parts:
        body.append(f"<h2>{html.escape(title)}</h2><div class='intro'>{intro}</div>")
        for k, fig in enumerate(figs):
            body.append(figure(n, fig, captions[k] if isinstance(captions, list) else captions))
            n += 1
        body.append(tab)
    out = HERE / "rapport_kulfan.html"
    out.write_text(PAGE.format(plotly=get_plotlyjs(), body="".join(body)), encoding="utf-8")
    n_j = sum(1 for r in runs.values() if r["judge"])
    print(f"{len(runs)} runs read ({n_j} judged) of {len(METHODS) * len(SEEDS)}; missing {len(missing)}: {missing}; "
          f"equal-cost: {len(eq) - len([k for k in eq if k[0] == 'M'])} runs read of {len(EQUAL) * len(SEEDS)}, missing {len(missing_eq)}: {missing_eq}; "
          f"PCA references: {len(p1)} p1_M runs, {int((pca.method != 'p1_M').sum())} campaign rows; {n} figures -> {out}")


LIMITES = """<ul>
<li><b>Foil rigide</b>, un seul profil de vent (9 conditions), 5 graines par méthode : les écarts de quelques 0,001 nd entre méthodes
sont de l'ordre de l'écart entre graines d'une même méthode. La précision du juge n'a jamais été chiffrée.</li>
<li><b>Demi-largeur de la boîte 0,3</b> : posée à la main d'après une mesure du taux d'échec des codes sur des plans de départ
(<code>mesures/largeur.csv</code>), la plus grande largeur mesurée avant que les échecs ne montent ; à confirmer par l'utilisateur.</li>
<li><b>Montée de gradient</b> : sans la condition de confiance de NeuralFoil (décision de l'utilisateur), et un calcul de codes qui échoue
compte comme une vitesse en échec (règle absente de la montée de la campagne, dont l'espace ne faisait jamais échouer un code).</li>
<li><b>Rayons de COSA v2 et de la montée</b> : nombres réglés pour l'espace ACP, repris tels quels en unités de z ; une unité de z ne
représente pas la même variation de forme qu'une unité d'ACP.</li>
<li><b>COSA v2</b> : chaque graine, graine 0 comprise, a le budget de codes ; dans la campagne la graine 0 était le run de référence sans
budget (240 min d'horloge).</li>
<li>Pas de juge à mi-budget ici (la campagne en avait un ; <code>judge_kulfan.py</code> ne le propose pas). EGO 2 et EGO 2 importé, mis de
côté, n'ont pas tourné.</li>
<li>Temps d'horloge : jusqu'à 4 runs côte à côte (16 processus au plus), une autre charge que pendant la campagne ; ils ne se comparent
qu'en ordre de grandeur.</li>
<li>Le coût prévu d'une vitesse de niveau 2, qui fixe la taille du plan de départ des EGO de la campagne, vient de l'espace ACP ; il
n'a pas été mesuré à nouveau sur Kulfan avant les runs.</li>
<li>Le décompte des échecs de code de la montée vient du journal du lanceur (<code>logs/kf03_montee_s&lt;graine&gt;.out</code>), réécrit
à chaque relance ; les vitesses en échec viennent de la trace du run.</li>
</ul>"""


if __name__ == "__main__":
    main()
