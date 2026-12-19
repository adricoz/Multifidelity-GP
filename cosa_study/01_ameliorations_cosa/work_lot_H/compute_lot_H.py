"""
Heavy computations of part H of verifications_boucle_cosa.ipynb (the notebook reads work_lot_H/results/ and computes
the measures and verdicts from these raw data). ONE process each (codes and VPP in this process, 2 BLAS threads).

    ..\\..\\..\\.venv-mds\\Scripts\\python compute_lot_H.py h1 [--test]
    ..\\..\\..\\.venv-mds\\Scripts\\python compute_lot_H.py h2 [--test] [--until 2026-12-20T03:15]

h1: level-1 code surfaces of degree 10 and 12 (and 14 on the sections that failed G1) of part G's degree-8 sections,
    and the VPP with sensitivities on every degree (6, 8, 10, 12, 14) for part G's 99 conditions.
h2: sections of a FROZEN copy of the truth map (work_lot_H/carte_copy_frozen.csv), the rich model M1 of the run
    2026-12-18_1313_ref_1cond_free_nf100 and its start-design model M2: (a) the VPP on the model alone, (b) a fixed point
    with level-1 runs only (the VPP reads the TOP level, as in the loop), (c) a fixed point with runs at levels 1 and 2;
    on the run's condition (80 deg / 10.5 kt) and, on a subset, on the 9 conditions of profile_v5. Resumable: one file
    per section in results/h2/.
"""
import argparse
import copy
import os
import pickle
import re
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"                                  # shared machine
os.environ["VPP_FOIL_XTR"] = "0.03,0.03"                  # the codes of both runs (checked below)
os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"
warnings.filterwarnings("ignore", message=r".*np\.dot\(\) is faster")

WORK_H = Path(__file__).resolve().parent
HERE = WORK_H.parent
COSA = HERE.parents[1] / "cosa"
for _p in (COSA.parent / "mfego", COSA, COSA / "validation_experiments", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from experiments import FinishedRun  # noqa: E402
from src import foil_codes  # noqa: E402
from src.foil_codes import CODE_LEVELS  # noqa: E402
from src.operating_profile import OperatingProfile  # noqa: E402
from src.run_dir import RunDir  # noqa: E402
from src.section_speed import gain_covariance  # noqa: E402
from src.vpp_optimize import CodeRunner, RealFoilProblem  # noqa: E402
from src.vpp_targeted import TorsorCoKriging  # noqa: E402
import point_fixe as pf  # noqa: E402

RES = WORK_H / "results"
RUNS = {"convexe": COSA / "runs" / "2026-12-17_1837_vpp_exact_rigid_profile_v3_k10",
        "libre": COSA / "runs" / "2026-12-18_1313_ref_1cond_free_nf100"}
LOT_A, WORK_G, MAP = HERE / "work_point_fixe" / "results", HERE / "work_lot_G", HERE / "carte_verite"
K = 10
TOL_ATT, TOL_SPEED, MAX_ITER = 1e-3, 1e-4, 10             # the fixed point of parts A and G
LOG = RunDir(WORK_H / "codes")                            # data/evaluations.csv (every run), run.log (progress)


def log(message):
    LOG.log(message)
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(value))
    os.replace(tmp, path)


def cached(name, compute):
    path = RES / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = compute()
    save(path, value)
    return value


def load_run(src):
    r = FinishedRun(RUNS[src])
    assert r.config["levels"] == ["nf_llt", "avl"] and r.config["xtr"] == [0.03, 0.03] and r.config["no_xtr_fallback"]
    assert r.config["fsi"] is False and r.config["vpp"] == "exact" and r.k == K
    return r


def make_runner(r):
    # n_workers=1: the runs go in THIS process (no pool)
    return CodeRunner(RealFoilProblem(r.pca, r.family), LOG, n_workers=1,
                      levels=[CODE_LEVELS[name][0] for name in ("nf_llt", "avl")])


def codes_of(runner, tag):
    def run(x, level):
        y, infos = runner.run_tasks(x, level, tag=tag)
        return y, np.array([info["time_s"] for info in infos])
    return run


def light_record(rec):
    # a fixed-point record without the full state dicts (speeds, attitudes, moves, runs and gaps are kept)
    out = dict(rec)
    out["history"] = [{k: v for k, v in h.items() if k != "states"} for h in rec["history"]]
    out["dof_last"] = [s["dof"] for s in rec["history"][-1]["states"]]
    out["active_last"] = [s["active_bounds"] + s["active_inequalities"] for s in rec["history"][-1]["states"]]
    return out


def light_states(states):
    return {"success": np.array([bool(s["success"]) for s in states]),
            "speed": np.array([s["speed"] if s["success"] else np.nan for s in states], dtype=float),
            "attitude": np.array([s["attitude"] for s in states], dtype=float),
            "gradient": np.array([s.get("gradient", np.full(6, np.nan)) for s in states], dtype=float),
            "dof": [s["dof"] for s in states],
            "active": [s["active_bounds"] + s["active_inequalities"] for s in states]}


# -------------------------------------------------------------------------------------------------------------------
# H1: the level-1 reference at higher degrees
# -------------------------------------------------------------------------------------------------------------------
TWA_G = [40, 50, 60, 75, 90, 105, 120, 135, 145, 150, 155]
TWS_G = [6, 7, 8, 10, 12, 14, 16, 18, 20]
COND_G = [(float(a), float(s)) for a in TWA_G for s in TWS_G]
H1_SECTIONS = [("convexe", "current"), ("convexe", "incumbent"), ("convexe", "local1_0"), ("libre", "current"),
               ("libre", "best_ref_1cond"), ("libre", "sobol_0000697")]
H1_FAILED = [("convexe", "current"), ("convexe", "incumbent"), ("convexe", "local1_0"), ("libre", "current")]


def h1_scores(src, i):
    if src == "convexe":
        return pickle.loads((LOT_A / f"ref_{i}_L1_d4.pkl").read_bytes())["x"][0, :K]
    carte = pd.read_csv(WORK_G / "carte_copy.csv")
    return carte.loc[carte.id == i, [f"z{j}" for j in range(K)]].to_numpy(float)[0]


def h1_old_surface(src, i, degree):
    # degree 6 / 8 of parts A and G (read only)
    for path in (LOT_A / f"ref_{i}_L1_d{degree}.pkl" if src == "convexe" else None,
                 WORK_G / "results" / f"ref_{src}_{i}_L1_d{degree}.pkl"):
        if path is not None and path.exists():
            return pickle.loads(path.read_bytes())
    return None


def h1(test=False):
    vpp = pf.VPPSolver(WORK_H / "vpp_h1", COND_G, n_workers=0, degree=10)
    runs = {src: load_run(src) for src in RUNS}
    runners = {src: make_runner(r) for src, r in runs.items()}
    plan = ([(s, d) for d in (10, 12) for s in H1_FAILED] + [(s, d) for d in (10, 12) for s in H1_SECTIONS
                                                            if s not in H1_FAILED] + [(s, 14) for s in H1_FAILED])
    old = [(s, d) for s in H1_SECTIONS for d in (6, 8)]
    if test:
        plan, old = [(H1_FAILED[0], 4)], [(H1_FAILED[0], 6)]
    for (src, i), degree in old + plan:
        key = f"h1_{src}_{i}_L1_d{degree}"
        if degree in (6, 8):
            surface = h1_old_surface(src, i, degree)
            assert surface is not None, key
            assert np.allclose(surface["x"][0, :K], h1_scores(src, i), rtol=0, atol=1e-12)
        else:
            def compute(src=src, i=i, degree=degree, key=key):
                started = time.perf_counter()
                out = pf.code_surface(codes_of(runners[src], key), h1_scores(src, i), 1, vpp.box, degree)
                out["wall_s"] = time.perf_counter() - started
                return out
            log(f"h1 {key}: {(degree + 1) ** 3} runs")
            surface = cached(key, compute)
            log(f"h1 {key}: surface done ({surface['n_failed']} failed runs, {surface.get('wall_s', 0):.0f} s)")
        if surface["coefficients"] is None:
            continue
        cached(f"{key}_states", lambda c=surface["coefficients"]: [
            {**light_states([s]), "unknowns": s["unknowns"]} for s in pf.solve_surface(vpp.vpp, c, COND_G,
                                                                                      with_gradient=True)])
        log(f"h1 {key}: VPP with sensitivities done")
    log("h1: end")


def h1_final_models():
    """The final model of part G's E1 fixed points (level 1), rebuilt from the start model and the runs recorded in
    the record (conditioning with the same hyperparameters: same posterior whatever the order of the fits), on the
    sections with judged H1 cases: the VPP on it (with sensitivities, checked against the recorded final speeds), and
    the model-minus-code residual of the 6 efforts at the last code run of each condition."""
    vpp = pf.VPPSolver(WORK_H / "vpp_h1", COND_G, n_workers=0, degree=10)
    runs = {src: load_run(src) for src in RUNS}
    out = {}
    for src, r in runs.items():
        m1 = copy.copy(r.surrogate)
        m1.models = [copy.deepcopy(x) for x in r.surrogate.models[:6]]
        m1.x_lists = [x.copy() for x in r.surrogate.x_lists]
        m1.y_lists = [y.copy() for y in r.surrogate.y_lists]
        m1.n_models, m1.n_threads = 6, 2
        n = start_sizes(r)
        m2 = TorsorCoKriging(r.surrogate.bounds, costs=r.surrogate.costs, seed=r.surrogate.seed, n_models=6,
                             n_threads=2, share_lengthscales=r.surrogate.share_lengthscales,
                             n_outputs=r.surrogate.n_outputs)
        for level in (1, 2):
            m2.add(level, r.surrogate.x_lists[level - 1][:n[level]], r.surrogate.y_lists[level - 1][:n[level]])
        m2.fit(refit=True)
        for which, base in (("M1", m1), ("M2", m2)):
            records = pickle.loads((WORK_G / "results" / f"E1_{src}_{which}.pkl").read_bytes())["records"]
            for rec in records:
                name = rec["name"].split("|")[0]
                if (src, name.split(":")[1]) not in H1_FAILED:
                    continue
                model = copy.deepcopy(base)
                for h in rec["history"]:
                    if "x" in h:
                        entered = np.all(np.isfinite(h["y"][1]), axis=1)
                        model.add(1, h["x"][entered], h["y"][1][entered])
                model.fit(refit=False)
                predict = lambda x, m=model: m.predict(x, level=1)            # noqa: E731  (E1: level 1)
                coefficients = vpp.surface(predict, rec["scores"])          # what the VPP reads: degree 10
                states = pf.solve_surface(vpp.vpp, coefficients, COND_G, with_gradient=True)
                last = rec["history"][-1]
                gap = max((abs(s["speed"] - v) for s, v, ok in zip(states, last["speed"], last["success"])
                           if ok and s["success"]), default=np.nan)
                entry = rec["history"][-2]
                residual = model.predict(entry["x"], level=1)[:, :6] - entry["y"][1][:, :6]
                residual_surface = pf.surface_values(coefficients, vpp.box, entry["x"][:, -3:]) - entry["y"][1][:, :6]
                out[(name, which)] = {"states": [{**light_states([s]), "unknowns": s["unknowns"]} for s in states],
                                      "rebuild_gap": gap, "x_last": entry["x"], "residual": residual,
                                      "residual_surface": residual_surface,
                                      "success_last_round": entry["success"],
                                      "noise": [[float(m.gps[l].get_noise_variance()) for m in model.models]
                                                for l in range(len(model.models[0].gps))]}
                log(f"h1fp {name} {which}: rebuilt, max |V rebuilt - V recorded| {gap:.2e} kt")
    return out


# -------------------------------------------------------------------------------------------------------------------
# H2: level-1-only fixed point against the level-2 truth
# -------------------------------------------------------------------------------------------------------------------
FROZEN = WORK_H / "carte_copy_frozen.csv"
ONE = (80.0, 10.5)                                       # the condition the rich model's run searched


def start_sizes(r):
    logged = [int(v) for v in re.search(r"start design: level 1 (\d+) ok / (\d+), level 2 (\d+) ok / (\d+)",
                                        (r.root / "run.log").read_text(encoding="utf-8")).groups()]
    return {1: logged[0], 2: logged[2]}


def models_h2(r):
    m1 = copy.copy(r.surrogate)
    m1.models = [copy.deepcopy(x) for x in r.surrogate.models[:6]]
    m1.x_lists = [x.copy() for x in r.surrogate.x_lists]
    m1.y_lists = [y.copy() for y in r.surrogate.y_lists]
    m1.n_models, m1.n_threads = 6, 2
    n = start_sizes(r)
    m2 = TorsorCoKriging(r.surrogate.bounds, costs=r.surrogate.costs, seed=r.surrogate.seed, n_models=6, n_threads=2,
                         share_lengthscales=r.surrogate.share_lengthscales, n_outputs=r.surrogate.n_outputs)
    for level in (1, 2):
        m2.add(level, r.surrogate.x_lists[level - 1][:n[level]], r.surrogate.y_lists[level - 1][:n[level]])
    m2.fit(refit=True)
    return {"M1": m1, "M2": m2}


def copy_polars():
    # XFOIL polars already paid by the truth map (same section, same settings: only the cost changes), and by part G
    target = LOG.path("data", "codes", "polar_cache")
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for source in [next(MAP.glob("codes/**/polar_cache"), None), WORK_G / "codes" / "data" / "codes" / "polar_cache"]:
        for entry in (source.iterdir() if source is not None and source.exists() else []):
            files = [entry / "polar.csv", entry / "meta.json"]
            if (entry.is_dir() and not (target / entry.name).exists() and all(f.exists() for f in files)
                    and time.time() - max(f.stat().st_mtime for f in files) > 60):
                shutil.copytree(entry, target / entry.name)
                copied += 1
    return copied


def section_list(test):
    if not FROZEN.exists():
        shutil.copy(MAP / "carte.csv", FROZEN)
    carte = pd.read_csv(FROZEN)
    ok = carte[(carte.L1_status == "ok") & (carte.L2_status == "ok")].sort_values("rank")
    inc = ok[ok.id == "best_ref_1cond"]
    sobol = ok[ok.kind == "sobol"]
    assert len(inc) == 1
    return inc.iloc[0], (sobol.iloc[:2] if test else sobol)


def truth_of(i):
    d = pickle.loads((MAP / "sections" / f"{i}.pkl").read_bytes())
    assert d["degree"] == 4
    return {"scores": np.asarray(d["scores"], dtype=float), "conditions": d["conditions"],
            **{f"L{level}": light_states(d["levels"][level]["states"]) for level in (1, 2)},
            "L2_polar_s": d["levels"][2].get("polar_s"),
            "code_s": {level: float(np.nansum(d["levels"][level]["surface"]["seconds"])) for level in (1, 2)},
            "runs": {level: len(d["levels"][level]["surface"]["x"]) for level in (1, 2)}}


def sigma_of(models, z, st, inc, weights):
    # posterior standard deviation of the gain over the incumbent (src/section_speed.gain_covariance), on the
    # conditions solved for both, each at its own equilibria and sensitivities
    both = st["success"] & inc["success"] & np.isfinite(st["gradient"]).all(1) & np.isfinite(inc["gradient"]).all(1)
    if not both.any():
        return np.nan, both
    s = gain_covariance(models, z[None], st["attitude"][both][None], st["gradient"][both][None], weights[both],
                        inc["z"], inc["attitude"][both], inc["gradient"][both])
    return float(s[0]), both


def h2(test=False, until=None):
    deadline = time.time() + 1e9 if until is None else datetime.fromisoformat(until).timestamp()
    (RES / "h2").mkdir(parents=True, exist_ok=True)
    r = load_run("libre")
    assert r.config["conditions"] == [list(ONE)]
    assert foil_codes.FLOW["xtr"] == [0.03, 0.03] and foil_codes.XTR_FALLBACK is None
    nodes = OperatingProfile.from_json(COSA / "profiles" / "profile_v5.json").nodes()
    cond9 = [(float(n["twa"]), float(n["tws"])) for n in nodes]
    w9 = np.array([n["weight"] for n in nodes])
    one = cond9.index(ONE)
    sets = {"S1": ([ONE], np.ones(1), [one]), "S9": (cond9, w9, list(range(9)))}
    vpps = {name: pf.VPPSolver(WORK_H / f"vpp_h2_{name}", c, n_workers=0, degree=10) for name, (c, _, _) in sets.items()}
    log(f"h2: polars copied {copy_polars()}")
    runner = make_runner(r)
    base = models_h2(r)
    log(f"h2: models {[(k, m.sizes) for k, m in base.items()]}")
    inc_row, sobol = section_list(test)
    z_inc = inc_row[[f"z{j}" for j in range(K)]].to_numpy(float)
    assert np.allclose(z_inc, r.best, rtol=0, atol=1e-12)

    def solve(name, model, sections):
        vpp = vpps[name]
        return [light_states(st) for st in vpp.solve_coefficients([vpp.surface(model.predict, z) for z in sections],
                                                                  with_gradient=True)]

    # the incumbent on each base model (case a) and its truth
    inc_a = cached("h2_incumbent_base", lambda: {m: {**solve("S9", model, [z_inc])[0], "z": z_inc}
                                                  for m, model in base.items()})
    cached("h2_incumbent_truth", lambda: truth_of("best_ref_1cond"))
    log(f"h2: {len(sobol)} sections in the frozen copy (ranks {int(sobol['rank'].min())}-{int(sobol['rank'].max())})")
    for j, row in enumerate(sobol.itertuples()):
        if time.time() > deadline:
            log(f"h2: deadline reached after {j} sections")
            break
        path = RES / "h2" / f"{row.id}.pkl"
        if path.exists():
            continue
        started = time.perf_counter()
        truth = truth_of(row.id)
        z = truth["scores"]
        out = {"id": row.id, "rank": int(row.rank), "order": j, "z": z, "truth": truth, "cases": {}}
        # which cases this section gets (the 9-condition and level-2 cases on a subset, in the order of the list)
        todo = [("a", m, "S9") for m in base] + [("b", m, "S1") for m in base]
        if j % 3 == 0:
            todo += [("b", m, "S9") for m in base]
        if j % 2 == 0:
            todo += [("c", "M1", "S1")]
        if j % 6 == 0:
            todo += [("c", "M1", "S9")]
        for case, m, s in todo:
            t0 = time.perf_counter()
            conds, weights, idx = sets[s]
            entry = {}
            if case == "a":
                st = solve(s, base[m], [z])[0]
                inc = inc_a[m]
                entry["sigma"] = {}
                for name, (_, w, ix) in sets.items():      # S1 is one of the 9 conditions: same solve
                    sub = {k: (v[ix] if isinstance(v, np.ndarray) else [v[q] for q in ix]) for k, v in st.items()}
                    sub_inc = {k: (v[ix] if isinstance(v, np.ndarray) and k != "z" else v) for k, v in inc.items()}
                    entry["sigma"][name] = sigma_of(base[m].models[:6], z, sub, sub_inc, w)[0]
                entry.update(states=st, inc=inc)
            else:
                model = copy.deepcopy(base[m])
                model.n_threads = 2
                fp = pf.FixedPoint(f"{row.id}|{m}|{case}|{s}", model, z, None, (1,) if case == "b" else (1, 2),
                                   refit=False, max_iter=MAX_ITER, tol_attitude=TOL_ATT, tol_speed=TOL_SPEED)
                rec = pf.run_fixed_points([fp], vpps[s].solve_many, codes_of(runner, f"h2_{case}_{s}"), lambda _: None)[0]
                st, inc = solve(s, model, [z, z_inc])
                inc["z"] = z_inc
                entry.update(states=st, inc=inc, record=light_record(rec),
                             sigma={s: sigma_of(model.models[:6], z, st, inc, weights)[0]})
            entry["wall_s"] = time.perf_counter() - t0
            out["cases"][(case, m, s)] = entry
        out["wall_s"] = time.perf_counter() - started
        save(path, out)
        log(f"h2 {row.id} (#{j}): {out['wall_s']:.0f} s, cases {[(c, m, s, round(e['wall_s'])) for (c, m, s), e in out['cases'].items()]}")
    log("h2: end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["h1", "h1fp", "h2"])
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--until", default=None, help="h2: no new section after this ISO time")
    args = parser.parse_args()
    if args.test:
        RES = WORK_H / "results_test"                    # noqa: F811  (never the delivered caches)
    RES.mkdir(parents=True, exist_ok=True)
    if args.what == "h1fp":
        cached("h1_final_models", h1_final_models)
        log("h1fp: end")
    else:
        h1(args.test) if args.what == "h1" else h2(args.test, args.until)
