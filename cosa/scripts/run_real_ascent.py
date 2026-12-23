"""
"montee": the exact gradient ascent of the speed, multi-start, on the problem of a reference run of run_real_vpp.py,
in the SAME search space as the other methods: the k PCA scores, the score box and the admissible domain of the
reference (family.contains of the decoded section, the function the loops and EGO use).

Reused unchanged from cosa_study/02_domaine_convergence/results/lhs_run/exact_ascent.py (imported): Evaluator (the
level-1 chain NPLLT x NeuralFoil = cosa FoilCodes "nf_llt" at the 125 Chebyshev attitudes, the degree-4 surface, MDS's
VPP vpp_v3.SectionVPP at each condition, and the EXACT gradient dV/dw: NeuralFoil by CasADi, NPLLT by the implicit
function theorem, the VPP by its multipliers), stiffness (Ixx/v and its exact gradient), and the trust-region constants
(T0, T_MIN, T_MAX, ETA, MIN_PREDICTED). The trust-region step is exact_ascent's (model g.d - 1/2 d^T B d, damped BFGS,
SLSQP in the ball and the constraints, radius rules), written here in the scores: w = decode(z) = w_mean + B_z z
(affine), so the gradient in z is dV/dw . B_z (the gradient projected on the modes) and the constraints are the
score box, the domain's linear rules on decode(z) and Ixx/v >= the domain's minimum, linearised in the step; every
candidate is then checked with family.contains (refused without a code call if outside, radius / 4).
No XFOIL cavitation rule, no NeuralFoil confidence guard: the reference problem has neither (same rules for every
method). Conditions and weights: the reference's, or those of --search-profile (any number; vpp_v3 solves any wind
from a cold start); speed = the weighted mean, NaN (a failed candidate) if the VPP fails at any condition.

Starts: the current section (the reference's start), then the admissible points of ONE scrambled Sobol sequence over
the score box (seed --seed), in sequence order. A start ends when the model predicts less than MIN_PREDICTED in the
ball, the radius falls below T_MIN, or after --iterations candidates; restarts until the budget or the wall limit.
Code clock: the time of Evaluator.chain_surface (the 125 chain runs and their exact derivatives, level 1); the VPP
solves and the steps are outside the codes. Budget (code time) and wall limit as run_real_ego.py.

Records (results/): trace.csv (one row per section computed: code time, wall time, time outside the codes, speed, the
section returned so far), starts.csv, best_section.json, sections/best_section.dat and optimum_region_<start>.dat,
stop.json, summary.txt.

Usage (from cosa/): ..\\.venv-mds\\Scripts\\python scripts\\run_real_ascent.py --seed 0 [--smoke] [--time-limit-min 360]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

VPP_DIR = Path(__file__).resolve().parents[1]
LHS = VPP_DIR.parent / "cosa_study" / "02_domaine_convergence" / "results" / "lhs_run"
REFERENCE = "runs/2026-12-20_0721_v2_1cond_free_nf100"


def sobol_starts(family, pca, seed, n_scan=4096):
    """Admissible scores of one scrambled Sobol sequence over the score box, in sequence order (generator)."""
    from scipy.stats import qmc  # noqa: PLC0415
    sobol = qmc.Sobol(len(family.lower), scramble=True, seed=seed)
    lo, hi = np.asarray(family.lower), np.asarray(family.upper)
    while True:
        z = lo + sobol.random(n_scan) * (hi - lo)
        for zi in z[family.contains(pca.decode(z))]:
            yield zi


def affine_basis(pca, k):
    """(w_mean, B (16, k)) with decode(z) = w_mean + B z; checked affine."""
    w0 = pca.decode(np.zeros((1, k)))[0]
    basis = np.column_stack([pca.decode(np.eye(k)[j][None])[0] - w0 for j in range(k)])
    z = np.linspace(-1.0, 1.0, k)
    assert np.allclose(pca.decode(z[None])[0], w0 + basis @ z, rtol=0, atol=1e-12), "decode is not affine"
    return w0, basis


def trust_step(g, hess, t, z, cons):
    """exact_ascent's step: the best d of g.d - 1/2 d^T B d with |d| <= t inside the linearised constraints
    cons = [(value(z + d), jacobian)] (SLSQP from 0.1 t g/|g|), pulled back inside if the solver left a violation."""
    from scipy.optimize import minimize  # noqa: PLC0415
    found = minimize(lambda d: -(g @ d - 0.5 * d @ hess @ d), 0.1 * t * g / max(np.linalg.norm(g), 1e-300),
                     jac=lambda d: -(g - hess @ d), method="SLSQP", options=dict(maxiter=500, ftol=1e-14),
                     constraints=[{"type": "ineq", "fun": lambda d: t ** 2 - d @ d, "jac": lambda d: -2 * d}]
                     + [{"type": "ineq", "fun": f, "jac": j} for f, j in cons])
    d = found.x * min(1.0, t / max(np.linalg.norm(found.x), 1e-15))
    for _ in range(40):
        if all(np.all(f(d) >= -1e-10) for f, _ in cons):
            break
        d *= 0.7
    return d


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference-run", default=REFERENCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--budget-s", type=float, default=None, help="code time; default: the reference's loop code time")
    parser.add_argument("--time-limit-min", type=float, default=None, help="default: the reference's")
    parser.add_argument("--iterations", type=int, default=120, help="candidates per start at most (exact_ascent's)")
    parser.add_argument("--max-starts", type=int, default=1000)
    parser.add_argument("--search-profile", default=None, help="operating profile (JSON, relative to cosa/) whose "
                        "nodes and weights replace the reference's conditions (run_real_ego.search_conditions)")
    parser.add_argument("--smoke", action="store_true", help="budget 300 s of code, wall 10 min, 2 starts at most")
    args = parser.parse_args(argv)
    ref_root = (VPP_DIR / args.reference_run).resolve()
    ref = json.loads((ref_root / "config.json").read_text(encoding="utf-8"))
    # the reference's codes, read by src.foil_codes when it is imported (exact_ascent's chain imports it)
    os.environ["VPP_FOIL_XTR"] = ",".join(str(v) for v in ref["xtr"])
    if ref.get("no_xtr_fallback"):
        os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"
    for path in (VPP_DIR, VPP_DIR.parent / "mfego", VPP_DIR / "scripts", LHS, LHS.parents[1]):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # pylint: disable=import-outside-toplevel
    from src.run_dir import RunDir
    from src.section_domain import load_search_space
    from run_real_ego import reference_costs, search_conditions
    budget = args.budget_s or reference_costs(ref_root, len(ref["levels"]))["loop_code_s"]
    wall_limit = 60.0 * (args.time_limit_min or ref["time_limit_min"])
    if args.smoke:
        budget, wall_limit, args.max_starts = args.budget_s or 300.0, 60.0 * (args.time_limit_min or 10.0), 2
    conditions, weights = search_conditions(ref, args.search_profile)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    config = {"method": "montee", "seed": args.seed, "reference_run": str(ref_root), "budget_code_s": budget,
              "search_profile": args.search_profile,
              "wall_limit_s": wall_limit, "conditions": conditions, "condition_weights": weights.tolist(),
              "search_box": ref["search_box"], "k": ref["k"], "search_box_name": ref["search_box_name"],
              "ixx_v_rule": ref["ixx_v_rule"], "ixx_v_factor": ref["ixx_v_factor"], "xtr": ref["xtr"],
              "no_xtr_fallback": ref["no_xtr_fallback"], "level": 1, "iterations_per_start": args.iterations,
              "space": "k PCA scores, score box, family.contains (as the loops and EGO)",
              "rules": "no cavitation rule, no confidence guard (none in the reference problem)",
              "code_clock": "exact_ascent.Evaluator.chain_surface time (125 chain runs + exact derivatives)",
              "smoke": args.smoke}
    run = RunDir.create(args.name or f"{'smoke_' if args.smoke else ''}montee_s{args.seed}", config)
    k = int(ref["k"])
    family, pca, z_current = load_search_space(VPP_DIR / ref["search_box"], k, ref["search_box_name"],
                                               ref["ixx_v_rule"], ref["ixx_v_factor"])
    domain = family.domain
    w_mean, basis = affine_basis(pca, k)

    cwd = os.getcwd()
    import exact_ascent as ea                       # its module-level setup changes nothing on disk
    import vpp_multipliers as vm
    from src import foil_codes
    os.chdir(cwd)
    assert foil_codes.FLOW["xtr"] == list(ref["xtr"]), (foil_codes.FLOW["xtr"], ref["xtr"])
    ea.V_DEF = ref["ixx_v_rule"]
    s_ref = ea.stiffness(pca.decode(z_current[None])[0])[0]
    run.log(f"Ixx/v of the current section: exact_ascent {s_ref:.6e}, domain reference {domain.ixx_v_reference:.6e}; "
            f"minimum {domain.ixx_v_min:.6e} ({ref['ixx_v_rule']})")

    class TimedEvaluator(ea.Evaluator):
        code_s = 0.0

        def chain_surface(self, w, gradient):
            start = time.perf_counter()
            try:
                return super().chain_surface(w, gradient)
            finally:
                TimedEvaluator.code_s += time.perf_counter() - start

    mc2 = pd.read_csv(vm.MC2_FILE)
    grid = np.load(ea.st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")["attitudes"]
    rows = []
    for twa, tws in conditions:                     # the solver's columns from the nearest node (unused by vpp_v3)
        near = ((mc2["twa"] - twa) ** 2 + (mc2["tws"] - tws) ** 2).idxmin()
        rows.append(mc2.loc[near].to_dict() | {"twa": twa, "tws": tws, "node": -1})
    nodes = pd.DataFrame(rows).reset_index(drop=True)
    work = run.path("data", "ascent")
    work.mkdir(parents=True, exist_ok=True)
    shared_out, ea.st.OUT = ea.st.OUT, work         # the chain's FoilCodes folder (st.OUT / "work"): one per run, so
    try:                                            # that runs in parallel never write the same file
        evaluate = TimedEvaluator(nodes, grid, vpp="v3", work=work)
    finally:
        ea.st.OUT = shared_out
        os.chdir(cwd)

    t0 = time.perf_counter()
    trace, starts_rows, optima, state = [], [], [], {"stop": "max starts", "best": (np.nan, z_current.copy())}

    def clock():
        wall = time.perf_counter() - t0
        return {"code_s_l1": TimedEvaluator.code_s, "code_s": TimedEvaluator.code_s, "wall_s": wall,
                "outside_s": wall - TimedEvaluator.code_s}

    def stop_due():
        c = clock()
        if c["code_s"] >= budget:
            state["stop"] = "budget"
        elif c["wall_s"] >= wall_limit:
            state["stop"] = "wall"
        else:
            return False
        return True

    def speed_of(z):
        res = evaluate(w_mean + basis @ z, evaluate.first, gradient=True)
        speed = float(weights @ res["V"]) if res["ok"] else np.nan
        return speed, (weights @ res["dV"]) @ basis, res

    def record(start, iteration, kind, z, speed, accepted, t, extra=None):
        if accepted and np.isfinite(speed) and not speed <= state["best"][0]:
            state["best"] = (speed, z.copy())
        trace.append({"start": start, "iteration": iteration, "kind": kind, "accepted": accepted, "speed": speed,
                      "radius": t, **clock(), "best_speed": state["best"][0], **(extra or {}),
                      **{f"z{j}": v for j, v in enumerate(z)},
                      **{f"best_z{j}": v for j, v in enumerate(state["best"][1])}})
        pd.DataFrame(trace).to_csv(run.path("results", "trace.csv"), index=False)

    def constraints(z):
        """Linearised at z + d: score box, linear rules of the domain, Ixx/v."""
        a_rules = domain.g @ basis
        b_rules = domain.h - domain.g @ w_mean
        near = a_rules @ z - b_rules < 1.5 * 8.0 * np.linalg.norm(a_rules, axis=1) + 1e-9     # rows within T_MAX
        a, b = a_rules[near], b_rules[near]
        s, ds = ea.stiffness(w_mean + basis @ z)
        g_s = ds @ basis
        return [(lambda d: z + d - family.lower, lambda d: np.eye(k)),
                (lambda d: family.upper - z - d, lambda d: -np.eye(k)),
                (lambda d: a @ (z + d) - b, lambda d: a),
                (lambda d: np.atleast_1d((s + g_s @ d) / domain.ixx_v_min - 1.0), lambda d: (g_s / domain.ixx_v_min)[None])]

    sobol = sobol_starts(family, pca, args.seed)
    for i in range(args.max_starts):
        if stop_due():
            break
        z_k = z_current.copy() if i == 0 else next(sobol)
        speed_k, g_k, res = speed_of(z_k)
        record(i, 0, "start", z_k, speed_k, bool(np.isfinite(speed_k)), ea.T0)
        if not np.isfinite(speed_k):
            run.log(f"start {i}: the VPP fails at the start section, next start")
            continue
        hess = np.eye(k) * np.linalg.norm(g_k) / (4 * ea.T0)
        t, best_i, n_cand, end = ea.T0, (speed_k, z_k.copy()), 0, "iterations"
        while n_cand < args.iterations:
            if stop_due():
                end = state["stop"]
                break
            if t < ea.T_MIN:
                end = "radius below T_MIN"
                break
            d = trust_step(g_k, hess, t, z_k, constraints(z_k))
            predicted = float(g_k @ d - 0.5 * d @ hess @ d)
            if predicted < ea.MIN_PREDICTED:
                end = "converged (model predicts nothing in the ball)"
                break
            z = z_k + d
            if not family.contains(pca.decode(z[None]))[0]:
                record(i, n_cand + 1, "refused: outside the domain", z, np.nan, False, t)
                t /= 4
                continue
            n_cand += 1
            speed, g_new, res = speed_of(z)
            rho = (speed - speed_k) / predicted if np.isfinite(speed) else np.nan
            accepted = bool(np.isfinite(rho) and rho > ea.ETA and speed > speed_k and res["out_of_box"] == 0)
            record(i, n_cand, "candidate", z, speed, accepted, t, {"predicted": predicted, "rho": rho})
            if np.isfinite(speed):                                   # damped BFGS from both exact gradients
                y, bs = -(g_new - g_k), hess @ d
                sbs, sy = d @ bs, d @ y
                if sbs > 0:
                    theta = 1.0 if sy >= 0.2 * sbs else 0.8 * sbs / (sbs - sy)
                    y = theta * y + (1 - theta) * bs
                    hess = hess - np.outer(bs, bs) / sbs + np.outer(y, y) / (d @ y)
            if accepted:
                on_edge = np.linalg.norm(d) > 0.95 * t
                z_k, speed_k, g_k = z, speed, g_new
                best_i = max(best_i, (speed, z.copy()), key=lambda p: p[0])
                t = min(ea.T_MAX, 2 * t) if rho > 0.75 and on_edge else (t / 2 if rho < 0.25 else t)
            else:
                t /= 4
        optima.append({"region": i, "scores": best_i[1].tolist(), "speed": best_i[0]})
        starts_rows.append({"start": i, "best_speed": best_i[0], "candidates": n_cand, "end": end, **clock()})
        pd.DataFrame(starts_rows).to_csv(run.path("results", "starts.csv"), index=False)
        run.log(f"start {i}: {end}, {n_cand} candidates, best {best_i[0]:.4f} kt; code {clock()['code_s']:.0f} / "
                f"{budget:.0f} s, wall {clock()['wall_s'] / 60:.1f} min")

    # results
    from real_run_figures import write_section_files
    best_speed, best = state["best"]
    w = pca.decode(best[None])[0]
    best_json = {"scores": best.tolist(), "start": "current_section", "start_scores": z_current.tolist(),
                 "kulfan_upper": w[:8].tolist(), "kulfan_lower": w[8:].tolist(), "te_thickness": family.te_thickness,
                 "mean_speed": best_speed, "speed_level": 1, "method": "montee"}
    run.write_json("results/best_section.json", best_json)
    others = [o for o in optima if not np.allclose(o["scores"], best)]
    write_section_files(run.root, pca, best_json, others)
    run.write_json("results/optima.json", optima)
    c = clock()
    run.write_json("results/stop.json", {"stopped_by": state["stop"], **c})
    candidates = [r for r in trace if r["kind"] == "candidate"]
    per = np.diff([0.0] + [r["code_s"] for r in trace if r["kind"] in ("start", "candidate")])
    lines = [f"run {run.root.name}: montee (exact gradient ascent in the {k} scores), seed {args.seed} -- VPP: RIGID foil, "
             f"level 1 only (degree-4 surface of 125 chain runs)",
             f"stopped by: {state['stop']} (code {c['code_s']:.0f} s of the {budget:.0f} s budget, wall "
             f"{c['wall_s'] / 60:.1f} min of the {wall_limit / 60:.0f} min limit; outside the codes {c['outside_s']:.0f} s)",
             f"returned section: {best_speed:.4f} kt (level 1), scores {np.round(best, 4).tolist()}",
             f"{len(starts_rows)} starts, {len(candidates)} candidates, "
             f"{sum(r['kind'].startswith('refused') for r in trace)} refused outside the domain; code per section "
             f"{np.median(per):.1f} s median",
             f"per start: {[{key: (round(v, 4) if isinstance(v, float) else v) for key, v in r.items() if key in ('start', 'best_speed', 'candidates', 'end')} for r in starts_rows]}"]
    run.path("results", "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    run.log("done")


if __name__ == "__main__":
    main()
