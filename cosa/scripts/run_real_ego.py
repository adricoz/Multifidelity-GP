"""
EGO reference methods on the REAL section problem, in the conditions of a reference run of run_real_vpp.py
(src/section_methods.py for the methods):
  ego_classique  mfego's EGO on the speed; a speed at level l = fixed point VPP <-> codes at level l;
  ego_corrige    the same, but the top-level speed = level L-1 fixed point + ONE level-L run per condition at its
                 equilibrium + first-order correction.
Same problem as the reference run, read from its config.json: search space (domain, k, box, Ixx/v rule and factor),
codes (levels, xtr, no xtr fallback), conditions and weights, exact rigid VPP and its degree, fixed-point settings,
the model's refit rule, the start section, the 2 h wall limit, 10 code workers, 6 VPP workers.

Budget = cumulated CODE time (sum of the recorded run times, every level), start design included, by default the
reference's loop code time (its evaluations.csv without the final validation rows); wall limit from the run start.
Start design, in two parts:
  1. the effort model's seed (the VPP needs a model before any fixed point): the loops' nested start design
     (vpp_optimize.start_design), --seed-design sizes, default 256 level-1 points and 8 level-2 points;
  2. the EGO start design of speeds: level 1 --n-l1-speeds (default 60, as banc.py's EGO arms), level l >= 2
     max(2, round(B_l / c_l)), B_l = the reference's start-design code time at level l minus the seed's, c_l = the
     estimated code cost of one speed at level l (mfego's cost too): so that the whole design costs about the loops'.
c_l: from the reference's run times: level 1 = ROUNDS x C x (median level-1 run); level l >= 2, fixed point:
polar + ROUNDS x C runs of levels 1..l; corrected: level L-1 fixed point + polar + C level-L runs (C = conditions,
polar = mean first run - median run at that level, ROUNDS = 3).

Records (results/): trace.csv (one row per evaluation: code time per level, wall time, time outside the codes,
EGO model time, section returned so far and its speed), evaluations_ego.csv (every speed), history.csv (every code
run), best_section.json, sections/best_section.dat, summary.txt; data/evaluations.csv, data/ego_state.json.

Usage (from cosa/, MDS environment):
  ..\\.venv-mds\\Scripts\\python scripts\\run_real_ego.py --method ego_corrige --seed 0
      --reference-run runs/2026-12-20_0721_v2_1cond_free_nf100 --name ego_corrige_1cond_s0
  ... --smoke   (seed design 256 + 8, EGO design 4 + 2 speeds, budget = seed + 600 s of code, wall 15 min, 3 + 2 workers)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VPP_DIR = Path(__file__).resolve().parents[1]
for path in (VPP_DIR, VPP_DIR.parent / "mfego", VPP_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
# pylint: disable=wrong-import-position
from src import foil_codes  # noqa: E402
from src.foil_codes import CODE_LEVELS  # noqa: E402
from src.run_dir import RunDir  # noqa: E402
from src.section_domain import load_search_space  # noqa: E402
from src.vpp_optimize import CodeRunner, RealFoilProblem, VPPPool, start_design  # noqa: E402

METHODS = ("ego_classique", "ego_corrige")
ROUNDS = 3                      # fixed-point rounds assumed in the cost estimates (measured by the smoke)
# --smoke effort-model seed = the run's: with 30 + 2 points the level-2 co-kriging is degenerate and the level-2 fixed
# points never settle (10 rounds, moves 0.002-0.17 deg, 22/12); with 256 + 8 they converge in 3 rounds (3 sections)
SMOKE_SEED = [256, 8]
REFERENCE = "runs/2026-12-20_0721_v2_1cond_free_nf100"


def reference_costs(ref_root: Path, n_levels: int) -> dict:
    """From the reference's data/evaluations.csv: its loop code time (no validation rows), its start-design code time
    per level, and per level the median run time and the polar time (mean start run - median run, >= 0)."""
    ev = pd.read_csv(ref_root / "data" / "evaluations.csv")
    ev = ev[~ev.tag.astype(str).str.startswith("validation")]
    k = int(json.loads((ref_root / "config.json").read_text(encoding="utf-8"))["k"])
    section = ev[[f"x{j}" for j in range(k)]].round(10).astype(str).agg("|".join, axis=1)
    start = ev[ev.tag == "start"]
    out = {"loop_code_s": float(ev.time_s.sum()), "design_s": {}, "run_s": {}, "polar_s": {}}
    for level in range(1, n_levels + 1):
        at = ev[ev.level == level]
        later = at[section[at.index].duplicated()]                 # not the first run of its section at that level
        st = start[start.level == level]
        out["design_s"][level] = float(st.time_s.sum())
        out["run_s"][level] = float((later if len(later) else at).time_s.median())
        out["polar_s"][level] = max(float(st.time_s.mean()) - out["run_s"][level], 0.0) if level > 1 else 0.0
    return out


def speed_costs(method, costs, n_levels, n_conditions) -> list:
    """Estimated code cost [s] of one speed per EGO level (module docstring)."""
    run, polar, c = costs["run_s"], costs["polar_s"], n_conditions

    def fixed(level):
        return polar.get(level, 0.0) + ROUNDS * c * sum(run[j] for j in range(1, level + 1))

    est = [fixed(level) for level in range(1, n_levels + 1)]
    if method == "ego_corrige" and n_levels > 1:
        est[-1] = fixed(n_levels - 1) + polar[n_levels] + c * run[n_levels]
    return est


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--reference-run", default=REFERENCE, help="run folder of run_real_vpp.py (relative to cosa/)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--workers", type=int, default=None, help="code workers (default: the reference's)")
    parser.add_argument("--vpp-workers", type=int, default=None, help="VPP workers (default: the reference's)")
    parser.add_argument("--time-limit-min", type=float, default=None, help="wall limit (default: the reference's)")
    parser.add_argument("--budget-s", type=float, default=None, help="code-time budget, start design included "
                        "(default: the reference's loop code time)")
    parser.add_argument("--seed-design", type=int, nargs="+", default=None, help="effort-model seed sizes per level")
    parser.add_argument("--n-l1-speeds", type=int, default=60, help="EGO start design, level-1 speeds")
    parser.add_argument("--ego-design", type=int, nargs="+", default=None, help="EGO start design per level (overrides)")
    parser.add_argument("--max-evals", type=int, default=10 ** 6)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    ref_root = (VPP_DIR / args.reference_run).resolve()
    ref = json.loads((ref_root / "config.json").read_text(encoding="utf-8"))
    if ref.get("vpp") != "exact" or ref.get("fsi"):
        raise SystemExit("the reference must use the exact rigid VPP (--vpp exact, no --fsi)")
    levels, n_levels = list(ref["levels"]), len(ref["levels"])
    conditions = [tuple(map(float, c)) for c in ref["conditions"]]
    condition_weights = list(map(float, ref["condition_weights"]))
    costs = reference_costs(ref_root, n_levels)
    workers = int(ref["workers"]) if args.workers is None else args.workers
    vpp_workers = int(ref["vpp_workers"]) if args.vpp_workers is None else args.vpp_workers
    wall_limit_s = 60.0 * (args.time_limit_min or float(ref["time_limit_min"]))
    budget_s = args.budget_s or costs["loop_code_s"]
    seed_sizes = args.seed_design or [256, 8] + [4] * (n_levels - 2)
    if args.smoke:                     # small by default; --seed-design, --time-limit-min, --budget-s still apply
        seed_sizes = args.seed_design or SMOKE_SEED + [SMOKE_SEED[-1]] * (n_levels - 2)
        wall_limit_s = 60.0 * (args.time_limit_min or 15.0)
        workers, vpp_workers = min(workers, 3), min(vpp_workers, 2)
    est = speed_costs(args.method, costs, n_levels, len(conditions))

    # the codes of the reference (as run_real_vpp.main)
    if ref.get("no_xtr_fallback"):
        foil_codes.XTR_FALLBACK = None
        os.environ[foil_codes.XTR_FALLBACK_ENV] = "off"
    if ref.get("xtr") is not None:
        foil_codes.FLOW["xtr"] = list(ref["xtr"])
        os.environ[foil_codes.XTR_ENV] = ",".join(str(v) for v in ref["xtr"])
    config = {"method": args.method, "seed": args.seed, "reference_run": str(ref_root), "smoke": args.smoke,
              "budget_code_s": budget_s, "wall_limit_s": wall_limit_s, "workers": workers, "vpp_workers": vpp_workers,
              "seed_design": seed_sizes, "speed_costs_estimated": est, "rounds_assumed": ROUNDS,
              "reference_costs": costs, "levels": levels, "conditions": conditions,
              "condition_weights": condition_weights, "vpp": "exact", "vpp_degree": ref["vpp_degree"], "fsi": False,
              "vpp_foil": "RIGID (no FSI correction)", "fp_max_iter": ref.get("fp_max_iter", 10),
              "refit_growth": ref["optimizer"].get("refit_growth"), "max_refit_size": ref.get("max_refit_size"),
              **{key: ref[key] for key in ("search_box", "k", "search_box_name", "ixx_v_rule", "ixx_v_factor", "xtr",
                                           "no_xtr_fallback", "costs")},
              "ego": "mfego EGOOptimizer.run + AcquisitionFunction + MultifidelityModel(SquaredExponentialKernel, "
                     "MAP), unchanged; known constraint = admissible domain"}
    name = args.name or f"{'smoke_' if args.smoke else ''}{args.method}_s{args.seed}"
    run = RunDir.create(name, config)
    t_run = time.perf_counter()

    family, pca, z_current = load_search_space(VPP_DIR / ref["search_box"], int(ref["k"]), ref["search_box_name"],
                                               ref["ixx_v_rule"], ref["ixx_v_factor"])
    pca.save(run.path("data", "pca.json"))
    problem = RealFoilProblem(pca, family)
    if not family.contains(pca.decode(z_current[None]))[0]:
        raise SystemExit("the current section is not admissible: the reference rule would start elsewhere")
    best_ref = ref_root / "results" / "best_section.json"
    if best_ref.exists():
        assert np.allclose(json.loads(best_ref.read_text(encoding="utf-8"))["start_scores"], z_current, atol=1e-10)
    run.log(f"method {args.method}, seed {args.seed}; problem of {ref_root.name}: {ref['search_box']} k {ref['k']} "
            f"box {ref['search_box_name']}, Ixx/v >= {family.domain.ixx_v_factor:g} x current "
            f"({family.domain.ixx_v_rule}), levels {levels}, conditions {conditions}; RIGID exact VPP; budget "
            f"{budget_s:.0f} s of code (start design included), wall {wall_limit_s / 60:.0f} min, workers "
            f"{workers} + {vpp_workers} VPP")

    # 1. the effort model's seed
    runner = CodeRunner(problem, run, n_workers=workers, levels=[CODE_LEVELS[name][0] for name in levels])
    t0 = time.perf_counter()
    surrogate = start_design(problem, runner, seed_sizes, args.seed, costs=ref["costs"], n_threads=7)
    seed_wall = time.perf_counter() - t0
    seed_code = {int(level): float(s) for level, s in runner.time.items()}
    from src.vpp_exact import ExactVPP  # noqa: PLC0415
    from src.loop_v2 import LoopV2  # noqa: PLC0415
    from src.section_methods import Clock, SpeedOracle, run_ego  # noqa: PLC0415
    work = str(run.path("data", "vpp_exact"))
    vpp = ExactVPP(None, work, *ref["vpp_degree"])
    vpp_pool = VPPPool(run, vpp_workers, {"foil": "CFoilFSI", "with_hvol": False, "fsi": False, "solver": "engine",
                                          "vpp": "exact", "work_dir": work, "degree": ref["vpp_degree"]}) \
        if vpp_workers > 1 else None
    loop = LoopV2(problem, surrogate, runner, vpp, conditions, run, time_limit_s=wall_limit_s, seed=args.seed,
                  start_scores=z_current, vpp_pool=vpp_pool, condition_weights=condition_weights,
                  fp_max_iter=config["fp_max_iter"], refit_growth=config["refit_growth"],
                  max_refit_size=config["max_refit_size"])

    def refit():
        size = sum(loop.surrogate.sizes)
        if loop.fitted_size is None or (loop.refit_growth and size >= loop.refit_growth * loop.fitted_size
                                        and loop.refit_allowed(size)):
            loop.fit_now(refit=True)
            loop.fitted_size = size
            run.log(f"effort model: hyperparameters refitted on {size} points")

    # 2. the EGO start design and the search
    if args.ego_design:
        sizes = list(args.ego_design)
    elif args.smoke:
        sizes = [4] + [2] * (n_levels - 1)
    else:
        sizes = [args.n_l1_speeds] + [max(2, int(round((costs["design_s"][level] - seed_code[level]) / est[level - 1])))
                                      for level in range(2, n_levels + 1)]
    if args.smoke:
        budget_s = args.budget_s or sum(seed_code.values()) + 600.0
    run.log(f"effort-model seed: {seed_sizes} points, code {sum(seed_code.values()):.0f} s, wall {seed_wall:.0f} s; "
            f"EGO start design {sizes} speeds at estimated costs {np.round(est, 1).tolist()} s per speed "
            f"(reference start design {sum(costs['design_s'].values()):.0f} s of code)")
    run.write_json("results/design.json", {"seed_sizes": seed_sizes, "seed_code_s": seed_code, "seed_wall_s": seed_wall,
                                           "ego_sizes": sizes, "speed_costs": est, "budget_code_s": budget_s})
    oracle = SpeedOracle(loop, "corrected" if args.method == "ego_corrige" else "fixed", log=run.log)
    clock = Clock(runner, run, lambda: seed_wall + loop.times.get("codes", 0.0))
    k = problem.n_scores
    trace_path = run.path("results", "trace.csv")

    trace_rows = []

    def on_trace(row):
        trace_rows.append(row)                     # rewritten whole: the design rows have fewer columns
        pd.DataFrame(trace_rows).to_csv(trace_path, index=False)
        if row["phase"] == "search" or row["phase"].startswith("design"):
            run.log(f"{row['phase']} {row['evaluation']} level {row['level']}: speed {row.get('speed', np.nan):.4f} "
                    f"({row.get('status')}, {row.get('rounds')} rounds); code {row['code_s']:.0f} s, outside "
                    f"{row['outside_s']:.0f} s, best {row['best_speed']:.4f} kt")

    result = run_ego(oracle, problem.bounds()[:k], loop.admissible, z_current, sizes, est, clock, budget_s,
                     wall_limit_s, seed=args.seed, max_evals=args.max_evals,
                     state_path=run.path("data", "ego_state.json"), refit=refit, log=run.log, on_trace=on_trace)

    # 3. results
    rows = [{"level": r["level"], "speed": r["speed"], "status": r["status"], "rounds": r["rounds"],
             "failed_level": r["failed_level"], "fallback_level": r["fallback"][0] if r["fallback"] else None,
             "fallback_speed": r["fallback"][1] if r["fallback"] else None,
             **{f"z{j}": v for j, v in enumerate(r["z"])}} for r in result["results"]]
    pd.DataFrame(rows).to_csv(run.path("results", "evaluations_ego.csv"), index=False)
    pd.DataFrame(loop.history).to_csv(run.path("results", "history.csv"), index=False)
    best = result["best"]
    w = problem.weights(best[None])[0]
    best_json = {"scores": best.tolist(), "start": "current_section", "start_scores": z_current.tolist(),
                 "kulfan_upper": w[:8].tolist(), "kulfan_lower": w[8:].tolist(), "te_thickness": family.te_thickness,
                 "mean_speed": result["best_speed"], "speed_level": n_levels, "method": args.method}
    run.write_json("results/best_section.json", best_json)
    from real_run_figures import write_section_files  # noqa: PLC0415
    write_section_files(run.root, pca, best_json, [])
    run.write_json("results/ego_timings.json", result["ego"].timings)
    args.budget_used, args.wall_used = budget_s, wall_limit_s
    run.write_json("results/stop.json", {"stopped_by": result["stopped_by"], **result["trace"][-1]})
    summary = summarize(run, args, result, rows, runner, costs, sizes, seed_code, loop, time.perf_counter() - t_run)
    run.path("results", "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    runner.close()
    if vpp_pool is not None:
        vpp_pool.close()
    run.log("done")


def summarize(run, args, result, rows, runner, costs, sizes, seed_code, loop, wall) -> str:
    trace = pd.DataFrame(result["trace"])
    ev = pd.DataFrame(rows)
    search = trace[trace.phase == "search"]
    last = result["trace"][-1]
    lines = [f"run {run.root.name}: {args.method}, seed {args.seed}, {wall / 60:.1f} min wall -- VPP: RIGID foil",
             f"stopped by: {result['stopped_by']} (code {last['code_s']:.0f} s of the {args.budget_used:.0f} s budget, "
             f"wall {last['wall_s'] / 60:.1f} min of the {args.wall_used / 60:.0f} min limit)",
             f"returned section: speed {result['best_speed']:.4f} kt at the top level (best observation), scores "
             f"{np.round(result['best'], 4).tolist()}",
             f"code time per level {[round(s, 1) for s in runner.time.values()]} s (total {sum(runner.time.values()):.0f}"
             f" s; effort-model seed {sum(seed_code.values()):.0f} s; reference loop {costs['loop_code_s']:.0f} s, its "
             f"start design {sum(costs['design_s'].values()):.0f} s); runs {runner.n_runs}",
             f"EGO start design {sizes} speeds; search evaluations {len(search)}",
             f"EGO own model per search evaluation: fit {result['ego'].timings['model_fit'] / max(len(search), 1):.1f} s,"
             f" acquisition {result['ego'].timings['acquisition'] / max(len(search), 1):.1f} s",
             f"time outside the codes {trace['outside_s'].iloc[-1]:.0f} s of {trace['wall_s'].iloc[-1]:.0f} s wall; "
             f"VPP {loop.times.get('vpp', 0.0):.0f} s, effort model {loop.times.get('model_fit', 0.0):.0f} s"]
    # code seconds per speed, from the clock differences (a design row: one batch of n_sections speeds)
    prev = trace["code_s"].shift(1).fillna(sum(seed_code.values()))
    design = trace[trace.phase.str.startswith("design")]
    for _, r in design.iterrows():
        lines.append(f"  start design level {r['level']}: {r['n_sections']} speeds, code "
                     f"{(r['code_s'] - prev[r.name]) / r['n_sections']:.1f} s per speed (side by side)")
    if len(search):
        per = (trace["code_s"] - prev)[trace.phase == "search"]
        for level, group in per.groupby(search["level"]):
            lines.append(f"  level {level}: {len(group)} speeds, code {group.median():.1f} s median "
                         f"({group.mean():.1f} s mean) per speed")
    for level, group in ev.groupby("level"):
        lines.append(f"speeds asked at level {level}: {len(group)}, finite {int(np.isfinite(group.speed).sum())}, "
                     f"level failures {int(group.failed_level.notna().sum())}, fallbacks kept "
                     f"{int(group.fallback_level.notna().sum())}, fixed-point rounds median {group.rounds.median():.0f}"
                     f" (max {group.rounds.max():.0f}), statuses {group.status.value_counts().to_dict()}")
    lines.append(f"high level by section: {len(loop.hf_failed)} failed probes")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
