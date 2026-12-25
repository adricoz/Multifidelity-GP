"""
Tables, figures and values of rapport_campagne.tex, read from the run folders of the 9-condition campaign only
(cosa/runs/*_c9_<method>_s<seed>, launched by cosa/runs/launch_2026-12-23_campaign.ps1). Nothing is computed again:
no code, no VPP, no judge. Writes, next to this file:
  campagne.csv          one row per run folder (37: 35 runs + 2 set aside), every number used in the report;
  tables/*.tex          LaTeX fragments \\input by the report;
  valeurs.tex           one \\newcommand per number quoted in the text;
  figures/*.pdf         the three figures.
Usage (from anywhere): ..\\..\\..\\.venv-mds\\Scripts\\python.exe build_tables.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                       # Multifidelity-GP-Clean
RUNS = ROOT / "cosa" / "runs"
sys.dont_write_bytecode = True               # import judge_run without writing a .pyc outside this folder
sys.path.insert(0, str(ROOT / "cosa" / "scripts"))
from judge_run import held_section  # noqa: E402  (the judge's own reading of "section held at code time T")

B_FACT = 6181.614                            # facts given with the request, checked against the files below
V_START = (12.4203, 12.4104)
METHODS = ["v2", "montee", "ego2", "ego_classique", "ego_corrige", "ego1"]       # main comparison, report order
LABEL = {"v2": "COSA v2", "montee": "montée", "ego2": "EGO 2", "ego_classique": "EGO classique",
         "ego_corrige": "EGO corrigé", "ego1": "EGO 1", "ego2_import": "EGO 2 importé"}
CLAIM_KIND = {"v2": "validée (modèle corrigé N2)", "montee": "niveau 1", "ego2": "moyenne du modèle (N2)",
              "ego2_import": "moyenne du modèle (N2)", "ego_classique": "observation N2",
              "ego_corrige": "observation N2", "ego1": "observation N2"}
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def num(s):
    return float("nan") if s in (None, "nan") else float(s)


def judge(path):
    """(L1, L2, held the start section) of a judge file; None if the file does not exist."""
    if not path.exists():
        return None
    txt = read(path)
    m = re.search(r"L1 ([\d.]+|nan) kt, L2 ([\d.]+|nan) kt", txt)
    return num(m.group(1)), num(m.group(2)), "map section 'current'" in txt


def one_run(d: Path) -> dict:
    m = re.match(r"(\d{4}-\d\d-\d\d_\d{4})_c9_(.+?)_s(\d)(_loadbias)?$", d.name)
    method, seed = m.group(2), int(m.group(3))
    res = d / "results"
    summ = read(res / "summary.txt")
    best = json.loads(read(res / "best_section.json"))
    r = {"folder": d.name, "start": m.group(1), "method": method, "seed": seed, "set_aside": bool(m.group(4))}
    r["L1"], r["L2"], _ = judge(res / "judge.txt")
    r["L1_half"], r["L2_half"], r["half_is_start"] = judge(res / "judge_at_code_3090s.txt")
    strict = judge(res / "judge_at_code_6182s.txt")
    r["L2_atB_file"] = strict[1] if strict else np.nan
    z_b, origin_b = held_section(d, B_FACT)
    r["returned_held_at_B"] = bool(np.allclose(z_b, best["scores"], rtol=0.0, atol=1e-9))
    r["held_at_B_is_start"] = bool(np.allclose(z_b, best["start_scores"], rtol=0.0, atol=1e-9))
    r["held_at_B_origin"] = origin_b
    if method == "v2":
        cfg = json.loads(read(d / "config.json"))
        ev = pd.read_csv(d / "data" / "evaluations.csv")
        loop = ev[~ev.tag.astype(str).str.startswith("validation")]
        r["code_s"] = loop.time_s.sum()
        r["code_s_l1"], r["code_s_l2"] = (loop[loop.level == lv].time_s.sum() for lv in (1, 2))
        r["runs_l1"], r["runs_l2"] = (int((loop.level == lv).sum()) for lv in (1, 2))
        r["design_code_s"] = loop[loop.tag == "start"].time_s.sum()
        r["l1_median_s"] = loop[(loop.level == 1) & (loop.tag != "start")].time_s.median()
        upd = json.loads(read(res / "updates.json"))
        its = [u for u in upd if not u.get("final")]
        r["steps"] = len(its)
        r["loop_wall_min"] = upd[-1]["elapsed_min"]
        for key in ("model_fit", "vpp", "criteria", "codes", "total"):          # wall seconds per part of the loop
            r[f"{key}_s"] = sum(u["times"][key] for u in its)
        r["design_wall_s"] = 60 * r["loop_wall_min"] - r["total_s"]             # start design (before iteration 0)
        r["l2_runs_per_it_max"] = int(max(np.diff([0] + [u["n_l2"] for u in its])[1:], default=0))
        r["wall_min"] = float(re.search(r"steps in ([\d.]+) min", summ).group(1))
        r["stopped_by"] = re.search(r"loop stopped by: (\w+)", summ).group(1)
        code_sum = float(re.search(r"\(code (\d+) s", summ).group(1))
        assert abs(code_sum - r["code_s"]) < 1.0, (d.name, code_sum, r["code_s"])
        assert abs(its[-1]["code_s"] - r["code_s"]) < 1.0, d.name
        r["claim"] = float(re.search(r"best ([\d.]+) kt", summ).group(1))
        r["workers"], r["vpp_workers"], r["time_limit_min"] = cfg["workers"], cfg["vpp_workers"], cfg["time_limit_min"]
        r["curve"] = [(u["code_s"], u["incumbent_speed"]) for u in its]
    else:
        stop = json.loads(read(res / "stop.json"))
        trace = pd.read_csv(res / "trace.csv")
        r["code_s"], r["code_s_l1"] = stop["code_s"], stop["code_s_l1"]
        r["code_s_l2"] = stop.get("code_s_l2", 0.0)
        r["wall_min"] = stop["wall_s"] / 60.0
        r["stopped_by"] = stop["stopped_by"]
        if method == "montee":
            computed = trace[trace.kind.isin(["start", "candidate"])]   # refused candidates cost no code call
            assert (np.diff(computed.code_s) > 0).all(), d.name
            r["steps"] = len(computed)
            r["runs_l1"], r["runs_l2"] = 125 * len(computed), 0    # 125 Chebyshev attitudes per section (docstring)
            r["design_code_s"] = 0.0
            r["claim"] = float(re.search(r"returned section: ([\d.]+) kt \(level 1\)", summ).group(1))
            r["l1_median_s"] = np.nan                             # its clock includes the exact derivatives
            r["curve"] = list(zip(trace.code_s, trace.best_speed))
        else:
            runs = re.search(r"runs \{1: (\d+), 2: (\d+)\}", summ)
            r["runs_l1"], r["runs_l2"] = int(runs.group(1)), int(runs.group(2))
            r["steps"] = int((trace.phase == "search").sum())
            assert r["steps"] == int(re.search(r"search evaluations (\d+)", summ).group(1)), d.name
            design = trace[trace.phase.str.startswith("design")]
            r["design_code_s"] = (design.code_s.max() if len(design) else 0.0) if method not in ("ego2",) \
                else trace.code_s.iloc[0]                          # ego2: the force model's design is all its code
            r["ego_design"] = re.search(r"EGO start design (\[[\d, ]+\])", summ).group(1)
            r["claim"] = float(re.search(r"returned section: speed ([\d.]+) kt", summ).group(1))
            evp = d / "data" / "evaluations.csv"
            if evp.exists():
                ev = pd.read_csv(evp)
                r["l1_median_s"] = ev[(ev.level == 1) & (ev.tag != "start")].time_s.median()
                if method != "ego2":
                    assert len(ev[ev.level == 1]) == r["runs_l1"] and len(ev[ev.level == 2]) == r["runs_l2"], d.name
            else:
                r["l1_median_s"] = np.nan
            ok = trace[trace.best_speed.notna() & (trace.phase != "final")]
            r["curve"] = list(zip(ok.code_s, ok.best_speed))
    r["l1_mean_s"] = r["code_s_l1"] / r["runs_l1"] if r["runs_l1"] and method != "montee" else np.nan
    r["l2_mean_s"] = r["code_s_l2"] / r["runs_l2"] if r["runs_l2"] else np.nan
    r["overshoot_pct"] = 100.0 * (r["code_s"] / B_FACT - 1.0) if method != "ego2_import" else np.nan
    r["claim_minus_L2"] = r["claim"] - r["L2"]
    r["claim_minus_L1"] = r["claim"] - r["L1"]
    return r


# ---------------------------------------------------------------------------------------------------------- data
folders = sorted(p for p in RUNS.glob("*_c9_*") if p.is_dir() and (p / "results" / "summary.txt").exists())
rows = [one_run(p) for p in folders]
df = pd.DataFrame(rows)
main = df[~df.set_aside]
assert len(main) == 35 and df.set_aside.sum() == 2, (len(main), df.set_aside.sum())
assert sorted(main.groupby("method").size().to_dict().items()) == sorted({m: 5 for m in METHODS + ["ego2_import"]}.items())
ref = main[(main.method == "v2") & (main.seed == 0)].iloc[0]
assert round(ref.code_s, 3) == B_FACT, ref.code_s                         # B = the reference's loop code time
assert ref.workers == 10 and ref.vpp_workers == 6 and ref.time_limit_min == 240, (ref.workers, ref.time_limit_min)
for col, value in (("L1", V_START[0]), ("L2", V_START[1])):               # the start section, as judged
    starts = df[df.half_is_start][f"{col}_half"].round(4).unique()
    assert list(starts) == [value], (col, starts)
for p in folders:                                                         # every run was given the same budget
    cfg = json.loads(read(p / "config.json"))
    if cfg.get("method", "v2") != "v2":
        assert cfg["budget_code_s"] == B_FACT, p.name
        assert cfg["search_profile"].endswith("profile_v5.json") and cfg["k"] == 10, p.name
        assert cfg["ixx_v_factor"] == 1.0 and cfg["ixx_v_rule"] == "neutral_fibre" and cfg["xtr"] == [0.03, 0.03]
    else:
        assert cfg["k"] == 10 and cfg["ixx_v_factor"] == 1.0 and cfg["search_profile"].endswith("profile_v5.json")
        assert cfg["no_xtr_fallback"] if "no_xtr_fallback" in cfg else True
cfg0 = json.loads(read(RUNS / main[main.method == "ego_classique"].iloc[0].folder / "config.json"))
assert np.allclose(cfg0["condition_weights"], 1 / 9) and len(cfg0["conditions"]) == 9
assert cfg0["vpp"] == "exact" and cfg0["fsi"] is False

# facts of the request checked against the files (a mismatch stops the script: it is then reported, not hidden)
FACT_L2 = {"v2": [12.5489, 12.5491, 12.5562, 12.5489, 12.5445],
           "montee": [12.5544, None, 12.5563, 12.5558, 12.5452],
           "ego2": [12.5503, None, 12.5495, 12.5557, 12.5433],
           "ego_classique": [12.5425, 12.4745, 12.5513, 12.5546, 12.5566],
           "ego_corrige": [12.5475, 12.5062, 12.5496, 12.4564, 12.5549],
           "ego1": [12.4104, 12.4541, 12.4104, 12.4104, 12.4695],
           "ego2_import": [12.5480, 12.5185, 12.5220, 12.5259, 12.5479]}
for meth, vals in FACT_L2.items():
    got = main[main.method == meth].sort_values("seed").L2.round(4).tolist()
    assert [None if np.isnan(g) else g for g in got] == vals, (meth, got)
got = main[main.method == "montee"].sort_values("seed").L2_half.round(4).tolist()
assert [None if np.isnan(g) else g for g in got] == [12.5544, 12.5569, None, None, 12.5496], got
assert main[main.method.isin(["v2", "ego2", "ego_classique", "ego_corrige", "ego1"])].half_is_start.all()
aside = df[df.set_aside].sort_values("method")
assert aside.L2.round(4).tolist() == [12.4982, 12.4916], aside.L2.tolist()
assert round(ref.loop_wall_min) == 292

# ---------------------------------------------------------------------------------------------------------- output
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)
df.drop(columns=["curve"]).to_csv(HERE / "campagne.csv", index=False, float_format="%.6g")


def fr(x, nd=4):
    """French decimal comma; '--' for a missing value."""
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", "{,}")


def frs(x, nd=1):
    """Signed, French decimal comma."""
    return ("+" if x >= 0 else "$-$") + fr(abs(x), nd)


def spd(x):
    return r"\textit{aucune}" if np.isnan(x) else fr(x)


def by(meth, src=main):
    return src[src.method == meth].sort_values("seed")


def write(name, text):
    (HERE / "tables" / name).write_text(text, encoding="utf-8")


# main table: judged level-2 speed per seed
lines = []
for meth in METHODS:
    t = by(meth)
    v = t.L2.to_numpy()
    lines.append(f"{LABEL[meth]} & " + " & ".join(spd(x) for x in v)
                 + f" & {np.isfinite(v).sum()}/5 & {fr(np.nanmedian(v))} & {fr(np.nanmax(v) - np.nanmin(v))} \\\\")
write("tab_resultats.tex", "\n".join(lines) + "\n")

# cost table per method: ranges over the seeds


def rng(s, nd=0, signed=False):
    lo, hi = np.nanmin(s), np.nanmax(s)
    f = (lambda x: frs(x, nd)) if signed else (lambda x: fr(x, nd))
    return f(lo) if f(lo) == f(hi) else f"{f(lo)} à {f(hi)}"


lines = []
for meth in METHODS:
    t = by(meth)
    ov = t[t.seed != 0] if meth == "v2" else t                   # the reference spends B by definition
    lines.append(f"{LABEL[meth]} & {rng(t.code_s)} & {rng(ov.overshoot_pct, 1, True)} & {rng(t.wall_min)} & "
                 f"{rng(t.steps)} & {rng(t.runs_l1)} & {rng(t.runs_l2)} \\\\")
write("tab_cout.tex", "\n".join(lines) + "\n")

# readings at B/2 and strictly at B, and own claim minus judge, per run
lines = []
for meth in METHODS:
    t = by(meth)
    half = [("départ" if h else spd(x)) for h, x in zip(t.half_is_start, t.L2_half)]
    strict = []
    for _, r in t.iterrows():
        if r.returned_held_at_B:
            strict.append("idem")
        elif (RUNS / r.folder / "results" / "judge_at_code_6182s.txt").exists():
            strict.append(spd(r.L2_atB_file))
        elif r.held_at_B_is_start:
            strict.append("départ")
        else:
            strict.append("n.j.")
    lines.append(f"{LABEL[meth]} & " + " & ".join(half) + " & " + " & ".join(strict) + " \\\\")
write("tab_lectures.tex", "\n".join(lines) + "\n")

lines = []
for meth in METHODS:
    t = by(meth)
    d = [("--" if np.isnan(x) else frs(x, 4)) for x in t.claim_minus_L2]
    lines.append(f"{LABEL[meth]} & {CLAIM_KIND[meth]} & " + " & ".join(d) + " \\\\")
write("tab_ecart.tex", "\n".join(lines) + "\n")

# annex: ego2_import, set-aside runs, every run folder
t = by("ego2_import")
write("tab_import.tex", "\n".join(
    f"{r.seed} & {fr(r.L2)} & {fr(r.L1)} & {fr(r.claim)} & {r.steps} & {fr(r.wall_min, 0)} \\\\" for _, r in t.iterrows()) + "\n")
pairs = []
for meth in ("ego_classique", "ego_corrige"):
    for _, r in pd.concat([df[(df.method == meth) & (df.seed == 1) & df.set_aside], by(meth)[by(meth).seed == 1]]).iterrows():
        when = f"{r.start[8:10]}/{r.start[5:7]} {r.start[11:13]} h {r.start[13:15]}"
        pairs.append(f"{LABEL[meth]} & {'écartée' if r.set_aside else 'retenue'} & {when} & "
                     f"{fr(r.l1_mean_s, 2)} & {fr(r.code_s, 0)} & {r.steps} & {fr(r.L2)} \\\\")
write("tab_ecartes.tex", "\n".join(pairs) + "\n")
order = {m: i for i, m in enumerate(METHODS + ["ego2_import"])}
allr = df.assign(o=df.method.map(order)).sort_values(["o", "seed", "set_aside"])
write("tab_runs.tex", "\n".join(
    f"\\texttt{{{r.folder.replace('_', chr(92) + '_')}}} & {fr(r.code_s, 0)} & {fr(r.code_s_l1, 0)} & "
    f"{fr(r.code_s_l2, 0)} & {fr(r.design_code_s, 0)} & {fr(r.wall_min, 0)} & {r.stopped_by} & "
    f"{fr(r.l1_mean_s, 2)} \\\\" for _, r in allr.iterrows()) + "\n")

# values quoted in the text
cc = main[main.method.isin(["ego_classique", "ego_corrige"])]
v2 = by("v2")
top = main[main.method.isin(["v2", "montee", "ego2", "ego_classique", "ego_corrige"])]
quiet = main[main.method.isin(["v2", "ego_classique", "ego_corrige"])]
strict_same = main[main.method != "ego2_import"].returned_held_at_B
vals = {
    "Bud": fr(B_FACT, 3), "Budh": fr(B_FACT / 3600, 1), "Bhalf": "3090",
    "VstartOne": fr(V_START[0]), "VstartTwo": fr(V_START[1]),
    "nRuns": str(len(main)), "nAside": str(int(df.set_aside.sum())),
    "OvVtwo": rng(v2[v2.seed != 0].overshoot_pct, 1, True), "OvMontee": rng(by("montee").overshoot_pct, 1, True),
    "OvCC": rng(cc.overshoot_pct, 1, True), "OvEgoOne": rng(by("ego1").overshoot_pct, 0, True),
    "OvEgoTwo": rng(by("ego2").overshoot_pct, 0, True),
    "DesignCC": rng(cc.design_code_s), "nCCzero": str(int((cc.steps == 0).sum())),
    "DesignEgoOne": rng(by("ego1").design_code_s),
    "WallVtwo": rng(v2.wall_min), "ItVtwo": rng(v2.steps), "RefLoopWall": fr(ref.loop_wall_min, 0),
    "RefWall": fr(ref.wall_min, 0), "RefIt": str(ref.steps),
    "FitShareVtwo": rng(100 * v2.model_fit_s / (60 * v2.loop_wall_min), 0),
    "RefFitShare": fr(100 * ref.model_fit_s / (60 * ref.loop_wall_min), 0),
    "VtwoSthreeCode": fr(by("v2")[by("v2").seed == 3].code_s.iloc[0], 0),
    "VtwoSthreeOv": frs(by("v2")[by("v2").seed == 3].overshoot_pct.iloc[0], 0),
    "VtwoSthreeLtwo": str(int(by("v2")[by("v2").seed == 3].l2_runs_per_it_max.iloc[0])),
    "ECzeroCode": fr(by("ego_classique")[by("ego_classique").seed == 0].code_s.iloc[0], 0),
    "ECzeroOv": frs(by("ego_classique")[by("ego_classique").seed == 0].overshoot_pct.iloc[0], 0),
    "ClaimVtwo": fr(np.nanmax(np.abs(v2.claim_minus_L2)), 4),
    "ClaimEgoTwo": rng(by("ego2").claim_minus_L2, 3, True),
    "ClaimMontee": rng(by("montee").claim_minus_L2, 3, True),
    "ClaimMonteeLone": fr(np.nanmax(np.abs(by("montee").claim_minus_L1)), 4),
    "LoneQuiet": rng(quiet.l1_mean_s, 2),
    "LoneAside": rng(df[df.set_aside].l1_mean_s, 2),
    "nStrictSame": str(int(strict_same.sum())), "nStrictAll": str(len(strict_same)),
    "TopSpread": fr(top.L2.max() - top[top.method == "v2"].L2.min(), 4),
    "TopMax": fr(top.L2.max()), "TopMedians": rng(top.groupby("method").L2.median(), 4),
    "VtwoRange": fr(v2.L2.max() - v2.L2.min(), 4),
    "nLtwoFail": str(int(main[main.method != "ego2_import"].L2.isna().sum())),
    "GainTop": rng(top.groupby("method").L2.median() - V_START[1], 3),
    "ImportCode": fr(by("ego2_import").code_s.max(), 0),
    "DesignCCsearch": rng(cc[cc.steps > 0].design_code_s),
    "nStrictFile": str(int(main.folder.map(lambda f: (RUNS / f / "results" / "judge_at_code_6182s.txt").exists()).sum())),
    "nStrictStart": str(int((~strict_same & main[main.method != "ego2_import"].held_at_B_is_start).sum())),
    "EgoTwoLoneRatio": fr(by("ego2").l1_mean_s.max() / by("ego2").l1_mean_s.min(), 1),
    "EgoTwoLone": rng(by("ego2").l1_mean_s, 2),
    "EgoTwoLtwo": rng(by("ego2").l2_mean_s, 0),
    "EgoOneLone": rng(by("ego1").l1_mean_s, 2),
    "CodesShareVtwo": rng(100 * v2.codes_s / (60 * v2.loop_wall_min), 0),
    "ModelShareVtwo": rng(100 * (v2.model_fit_s + v2.vpp_s + v2.criteria_s) / (60 * v2.loop_wall_min), 0),
    "RefModelShare": fr(100 * (ref.model_fit_s + ref.vpp_s + ref.criteria_s) / (60 * ref.loop_wall_min), 0),
    "DesignWallVtwo": rng(v2.design_wall_s / 60, 0),
    "DesignVtwo": rng(v2.design_code_s),
    "OvVtwoMax": frs(v2.overshoot_pct.max(), 0), "OvEgoOneMax": frs(by("ego1").overshoot_pct.max(), 0),
    "ClaimCC": fr(np.nanmax(np.abs(cc.claim_minus_L2)), 4),
    "MonteeFourHalf": fr(by("montee").L2_half.iloc[4]), "MonteeFourFinal": fr(by("montee").L2.iloc[4]),
    "WallCC": rng(cc.wall_min), "WallMontee": rng(by("montee").wall_min), "WallEgoTwo": rng(by("ego2").wall_min),
    "WallEgoOne": rng(by("ego1").wall_min),
    "SpreadCC": rng(cc.groupby("method").L2.agg(lambda s: s.max() - s.min()), 3),
    "SpreadSteady": rng(main[main.method.isin(["v2", "montee", "ego2"])].groupby("method").L2.agg(
        lambda s: s.max() - s.min()), 4),
}
# runs whose section held strictly at B differs from the returned one and was not judged: their own estimate then
nj = main[(main.method != "ego2_import") & ~main.returned_held_at_B & ~main.held_at_B_is_start
          & ~main.folder.map(lambda f: (RUNS / f / "results" / "judge_at_code_6182s.txt").exists())]
assert sorted(zip(nj.method, nj.seed)) == [("ego_classique", 3), ("v2", 4)], list(zip(nj.method, nj.seed))
for _, r in nj.iterrows():
    own = float(re.search(r"(?:best speed|incumbent) ([\d.]+)", r.held_at_B_origin).group(1))
    code = float(re.search(r"code (\d+) s", r.held_at_B_origin).group(1))
    key = {"ego_classique": "ECthree", "v2": "VtwoFour"}[r.method]
    vals[key + "OwnB"], vals[key + "CodeB"] = fr(own), fr(code, 0)
    vals[key + "Code"], vals[key + "Ov"] = fr(r.code_s, 0), frs(r.overshoot_pct, 1)
for meth in ("ego_classique", "ego_corrige", "ego1"):                    # EGO start designs, level-2 part, over seeds
    n2 = [json.loads(x)[1] for x in by(meth).ego_design]
    vals["NtwoDesign" + {"ego_classique": "EC", "ego_corrige": "ECo", "ego1": "EOne"}[meth]] = \
        str(min(n2)) if min(n2) == max(n2) else f"{min(n2)} à {max(n2)}"
assert all(json.loads(x)[0] == 60 for x in main[main.method.str.startswith("ego")].ego_design)


def config_set(methods, key):
    """The single value of a config key over the main runs of these methods (asserted single)."""
    got = {json.dumps(json.loads(read(RUNS / f / "config.json"))[key]) for f in main[main.method.isin(methods)].folder}
    assert len(got) == 1, (methods, key, got)
    return json.loads(got.pop())


sd, ed, nd = config_set(["ego_classique", "ego_corrige"], "seed_design"), config_set(["ego2"], "seed_design"), \
    config_set(["v2"], "n_design")
vals.update({"nStrictDiff": str(len(strict_same) - int(strict_same.sum())),
             "SeedDesign": f"{sd[0]} + {sd[1]}", "EgoTwoDesign": f"{ed[0]} + {ed[1]}", "NdesignVtwo": f"{nd[0]} + {nd[1]}",
             "NdesignVtwoOne": str(nd[0]), "NdesignVtwoTwo": str(nd[1]), "SeedOne": str(sd[0]), "SeedTwo": str(sd[1]),
             "EgoTwoOne": str(ed[0]), "EgoTwoTwo": str(ed[1]),
             "MeritTol": f"{config_set(['ego2'], 'merit_tol'):.0e}".replace("1e-0", "10^{-") + "}",
             "RefWallLimit": fr(ref.time_limit_min, 0), "RefWorkers": str(int(ref.workers)), "RefVppWorkers": str(int(ref.vpp_workers)),
             "LtwoVtwo": rng(v2.l2_mean_s, 0), "nModes": str(cfg0["k"]),
             "Weight": "1/" + str(round(1 / cfg0["condition_weights"][0]))})
for twa in sorted({a for a, _ in cfg0["conditions"]}):                       # the 9 conditions: TWS per TWA
    vals["Tws" + {45: "A", 80: "B", 130: "C"}[int(twa)]] = " ; ".join(fr(s, 2) for a, s in cfg0["conditions"] if a == twa)

# v2: where its wall time goes (seconds of wall clock, not of code)
write("tab_vtwo.tex", "\n".join(
    f"{r.seed} & {r.steps} & {r.runs_l2} & {fr(r.code_s, 0)} & {fr(r.loop_wall_min, 0)} & {fr(r.design_wall_s / 60, 0)} & "
    f"{fr(r.model_fit_s / 60, 0)} & {fr((r.vpp_s + r.criteria_s) / 60, 0)} & {fr(r.codes_s / 60, 0)} \\\\"
    for _, r in v2.iterrows()) + "\n")
# how early the ascent reaches its level: its OWN level-1 best after 2 % of B against the end of the run (not judged)
mo = by("montee")
early = np.array([max(v for c, v in cur if c <= 0.02 * B_FACT and np.isfinite(v)) for cur in mo.curve])
share = 100 * (early - V_START[0]) / (mo.claim.to_numpy() - V_START[0])
assert (share > 80).all() and (early < mo.claim.to_numpy()).all(), share
vals.update({"MonteeEarlyCode": fr(0.02 * B_FACT, 0), "MonteeEarly": rng(early, 4), "MonteeFinalOne": rng(mo.claim, 4),
             "MonteeEarlyShare": rng(share, 0), "MonteeLate": rng(mo.claim.to_numpy() - early, 3, True)})
(HERE / "valeurs.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in vals.items()), encoding="utf-8")

# ---------------------------------------------------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
offs = np.linspace(-0.24, 0.24, 5)

# (a) judged level-2 speed by method and seed
fig, ax = plt.subplots(figsize=(6.3, 3.0))
for i, meth in enumerate(METHODS):
    t = by(meth)
    y = len(METHODS) - 1 - i
    for s, v in zip(t.seed, t.L2):
        if np.isfinite(v):
            ax.plot(v, y + offs[s], "o", ms=5, color=BLUE, mec="white", mew=0.8, zorder=3)
        else:
            ax.plot(12.572, y, "x", ms=6, mew=1.6, color=ORANGE, zorder=3)
            ax.text(12.575, y, f"s{s} : aucune valeur\n(N2 échoue)", va="center", fontsize=7.5, color=INK)
ax.axvline(V_START[1], color=INK2, lw=1, ls="--")
ax.text(V_START[1] + 0.001, len(METHODS) - 0.45, "section de départ", fontsize=7.5, color=INK2, va="bottom")
ax.set_yticks(range(len(METHODS)))
ax.set_yticklabels([LABEL[m] for m in METHODS[::-1]])
ax.set_xlim(12.405, 12.62)
ax.set_xticks(np.arange(12.41, 12.57, 0.02))
ax.set_ylim(-0.5, len(METHODS) - 0.2)
ax.set_xlabel("vitesse moyenne jugée au niveau 2 (nd)")
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig_vitesse.pdf")
plt.close(fig)

# (b) cost: code time and wall time per seed
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
for i, meth in enumerate(METHODS):
    t = by(meth)
    y = len(METHODS) - 1 - i
    axes[0].plot(t.code_s, y + offs[t.seed], "o", ms=5, color=BLUE, mec="white", mew=0.8)
    axes[1].plot(t.wall_min, y + offs[t.seed], "o", ms=5, color=BLUE, mec="white", mew=0.8)
axes[0].axvline(B_FACT, color=INK2, lw=1, ls="--")
axes[0].text(B_FACT + 60, len(METHODS) - 0.45, "B", fontsize=8, color=INK2)
axes[0].set_xlabel("temps de code cumulé (s)")
axes[1].set_xscale("log")
axes[1].set_xticks([20, 50, 100, 200, 300])
axes[1].set_xticklabels(["20", "50", "100", "200", "300"])
axes[1].set_xlabel("temps de calcul écoulé (min, échelle log)")
axes[0].set_yticks(range(len(METHODS)))
axes[0].set_yticklabels([LABEL[m] for m in METHODS[::-1]])
for a in axes:
    a.grid(axis="x", color="#e6e6e6", lw=0.6)
    a.set_ylim(-0.5, len(METHODS) - 0.2)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig_cout.pdf")
plt.close(fig)

# (c) each method's own best speed versus cumulated code time
fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.2), sharex=True, sharey=True)
for a, meth in zip(axes.flat, METHODS):
    for _, r in by(meth).iterrows():
        c = np.array(r.curve, dtype=float)
        if len(c):
            a.step(c[:, 0], c[:, 1], where="post", color=BLUE, lw=1.2, alpha=0.75)
            a.plot(c[-1, 0], c[-1, 1], "o", ms=3.5, color=BLUE)
    a.axvline(B_FACT, color=INK2, lw=0.9, ls="--")
    a.axhline(V_START[1], color=INK2, lw=0.6, ls=":")
    a.set_title(LABEL[meth], fontsize=9, color=INK)
    a.grid(color="#eeeeee", lw=0.5)
axes[0, 0].set_ylim(12.40, 12.61)
axes[0, 0].set_xlim(0, 9500)
for a in axes[1]:
    a.set_xlabel("code cumulé (s)")
for a in axes[:, 0]:
    a.set_ylabel("vitesse annoncée (nd)")
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig_trajectoires.pdf")
plt.close(fig)

# console check
pd.set_option("display.width", 250)
print(df[["method", "seed", "set_aside", "L2", "L2_half", "returned_held_at_B", "held_at_B_is_start", "L2_atB_file",
          "code_s", "overshoot_pct", "wall_min", "steps", "runs_l1", "runs_l2", "design_code_s", "l1_mean_s",
          "l1_median_s", "claim_minus_L2"]].round(4).to_string())
print("\n".join(f"{k} = {v}" for k, v in vals.items()))
print(df[~df.returned_held_at_B][["method", "seed", "set_aside", "held_at_B_origin"]].to_string())
print(df[["method", "seed", "l2_mean_s", "start"]].round(1).to_string())
