"""
Axis 4 of the audit 2026-12-17: executable falsification of COSA on a synthetic problem with a KNOWN truth.
The real classes are used unchanged: RealFoilProblem, start_design, TorsorCoKriging, VPPSectionOptimizer.
Only the codes, the VPP and the section family are analytic stand-ins.

Truth (x = z1, z2, cant, rake, yaw):
    Fy = S0 (yaw - y0(z)),  y0(z) = -C z1          zero-lift yaw moves with the section (C deg / score)
    Fx = -[cd0(z) + KI Fy^2]                         profile drag with TWO basins + induced drag
VPP of condition T: yaw* solves Fy(z, yaw) = T (side-force balance), speed V = V0 + G Fx(z, yaw*).
Hence V_true(z) = V0 - G [cd0(z) + KI T^2]: the optimum is argmin cd0, known exactly.

Importable: run(c_shift, seed, n_batches, mode) -> dict (tests/test_two_basins.py); run_v2(c_shift, seed, budget_s)
-> dict, the loop v2 of src/loop_v2.py on the same problem (tests/test_loop_v2.py, notebook part E).
Code time (opt-in, times=CODE_TIMES): each run takes the measured mean time of the real codes of its level (a polar
level pays its polar once per section) and the run's clock is the code time of the loop (start design excluded):
time_limit_s is then a budget of code seconds, the same for both loops. Default (times=None): one batch = one unit.
usage: python two_basins.py <C> <seed> [n_batches] [mode]
mode: pool = base re-solved (vpp_optimize._vpp_task); nopool = as VPPSectionOptimizer.sensitivities without a pool
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

COSA_DIR = Path(__file__).resolve().parents[1]
if str(COSA_DIR) not in sys.path:                   # run as a script; under pytest conftest.py did it
    sys.path[:0] = [str(COSA_DIR.parent / "mfego"), str(COSA_DIR)]
from src.vpp_optimize import RealFoilProblem, VPPSectionOptimizer, start_design  # noqa: E402

STEPS = np.array([5e-4, 1e-2, 1e-2, 2e-2, 3e-3, 3e-3])      # vpp_coupling.SENSITIVITY_STEPS
K, BOX = 2, 3.0
S0, KI, G, V0 = 0.1, 0.05, 100.0, 13.0
Z_LOCAL, Z_GLOBAL = np.array([-1.0, 0.0]), np.array([2.0, 1.0])
A_LOCAL, A_GLOBAL, WIDTH = 0.002, 0.003, 0.8            # 0.2 kt and 0.3 kt basins
CONDITIONS = [(45.0, 12.0), (60.0, 16.0)]
TARGET = {12.0: 0.1, 16.0: 0.2}                          # side force asked by each condition
CANT, RAKE = 4.0, 0.0
# mean times of the real codes [s] (plan_boucle_v2.md, 18/12): NPLLT x NeuralFoil 0.4 s; AVL x XFOIL 8 s per attitude
# after its polar, computed once per section, 220 s
CODE_TIMES = {"run": {1: 0.4, 2: 8.0}, "polar": {2: 220.0}}


def cd0(z):
    z = np.atleast_2d(z)
    return 0.02 - A_LOCAL * np.exp(-np.sum((z - Z_LOCAL) ** 2, 1) / (2 * WIDTH ** 2)) \
        - A_GLOBAL * np.exp(-np.sum((z - Z_GLOBAL) ** 2, 1) / (2 * WIDTH ** 2))


def truth(x, level, c_shift):
    x = np.atleast_2d(x)
    z, cant, rake, yaw = x[:, :K], x[:, K], x[:, K + 1], x[:, K + 2]
    lift_bias, ki = (1.05, 0.9 * KI) if level == 1 else (1.0, KI)
    fy = lift_bias * S0 * (yaw + c_shift * z[:, 0]) * (1 + 0.02 * (cant - 4.0))
    fx = -(cd0(z) + ki * fy ** 2) - 0.002 * rake ** 2 - (0.0005 * z[:, 1] if level == 1 else 0.0)
    return np.column_stack([fx, fy, 0.5 * fy + 0.01 * z[:, 1], 0.3 * fy, 0.05 * z[:, 0] + 0.01 * yaw,
                            0.2 * fx, -1.0 - 0.1 * (yaw + c_shift * z[:, 0]) ** 2])


def true_speed(z, c_shift):
    """Exact weighted speed of sections z (m, K); NaN where a condition has no equilibrium in the yaw box."""
    z = np.atleast_2d(z)
    speeds = []
    for _, tws in CONDITIONS:
        yaw = -c_shift * z[:, 0] + TARGET[tws] / S0
        v = V0 - G * (cd0(z) + KI * TARGET[tws] ** 2)
        speeds.append(np.where(np.abs(yaw) <= 6.0, v, np.nan))
    return np.mean(speeds, axis=0)


class Pca:
    n_modes = K
    encode = staticmethod(np.atleast_2d)
    decode = staticmethod(np.atleast_2d)


class Family:
    te_thickness = 0.0
    score_bounds = [(-BOX, BOX)] * K

    def sample(self, n, seed):
        return np.random.default_rng(seed).uniform(-BOX, BOX, (n, K))

    def contains(self, w):
        return np.all(np.abs(np.atleast_2d(w)) <= BOX, axis=1)


class Run:
    def __init__(self):
        self.t, self.lines = 0.0, []

    def log(self, message):
        self.lines.append(message)

    def elapsed(self):
        return self.t


class Runner:
    """Stand-in of CodeRunner: the truth. One batch (one tag "batch<n>", one or more calls) = one unit of 'time'.
    fail_region: None (no failure) or (centre (K,), radius): every run above level 1 of a section closer than
    radius to centre fails (NaN row, as an XFOIL polar failure of the real codes, lot C).
    times: None, or CODE_TIMES-like {"run": {level: s}, "polar": {level: s}}: info["time_s"] is then the run's time
    (its polar included at the first run of a section at a polar level, success or not) and the clock of `run` is the
    code time of every call but the start design's (instead of one unit per batch). With None, the same seconds by
    CODE_TIMES are only recorded (self.seconds, one per run of the loop), for the budget comparisons."""

    def __init__(self, run, c_shift, fail_region=None, times=None):
        self.run, self.c_shift, self.points = run, c_shift, []
        self.fail_region, self.failures, self.last_tag = fail_region, [], None
        self.times, self.polared, self.seconds = times, {}, []
        self.time = {1: 0.0, 2: 0.0}            # CodeRunner.time: the info["time_s"] of every run, per level

    def run_tasks(self, points, levels, tag=""):
        points = np.atleast_2d(points)
        levels = np.broadcast_to(np.asarray(levels, dtype=int), (len(points),))
        y = np.vstack([truth(p[None], int(level), self.c_shift) for p, level in zip(points, levels)])
        infos = [{"error": "", "time_s": 0.0} for _ in points]
        if self.fail_region is not None:
            centre, radius = self.fail_region
            bad = (levels > 1) & (np.linalg.norm(points[:, :K] - np.asarray(centre), axis=1) < radius)
            y[bad] = np.nan
            for i in np.flatnonzero(bad):
                infos[i] = {"error": "PolarError (stand-in failure region)", "time_s": 0.0}
                if tag.startswith("batch"):
                    self.failures.append((points[i].copy(), int(levels[i])))
        # code seconds of every run (CODE_TIMES when times is None: recorded only, not seen by the loop)
        times, seconds = self.times or CODE_TIMES, []
        for i, (p, level) in enumerate(zip(points, levels)):
            seconds.append(times["run"].get(int(level), np.nan))       # NaN: a level without a time
            if int(level) in times["polar"]:
                done = self.polared.setdefault(int(level), [])
                if not any(np.allclose(q, p[:K]) for q in done):
                    seconds[-1] += times["polar"][int(level)]
                    done.append(p[:K].copy())
            if self.times is not None:
                infos[i]["time_s"] = seconds[-1]
                if tag != "start":
                    self.run.t += seconds[-1]
            self.time[int(level)] = self.time.get(int(level), 0.0) + infos[i]["time_s"]
        if tag.startswith("batch"):
            self.points.extend((p.copy(), int(level)) for p, level in zip(points, levels))
            self.seconds.extend(seconds)
            if tag != self.last_tag and self.times is None:
                self.run.t += 1.0
            self.last_tag = tag
        return y, infos

    evaluate = run_tasks


class Vpp:
    """Side-force balance in yaw, speed linear in Fx; finite-difference sensitivities as IntensSYVPP."""
    fsi = None

    def __init__(self, mode):
        self.mode, self.d_log = mode, []

    def set_foil(self, predict, scores, stiffness_ratio=1.0):
        self.predict, self.scores = predict, np.asarray(scores, dtype=float)

    def _c(self, yaw):
        return self.predict(np.concatenate([self.scores, [CANT, RAKE, yaw]])[None])[0]

    def solve(self, twa, tws, guess=None, extra_guesses=()):
        residual = lambda yaw: self._c(yaw)[1] - TARGET[tws]       # noqa: E731
        state = {"twa": twa, "tws": tws, "Cant_Eff": CANT, "Rake_Eff": RAKE}
        if residual(-6.0) * residual(6.0) > 0:
            return {**state, "success": False, "speed": np.nan, "Yaw_Eff": 0.0, "unknowns": np.zeros(1)}
        yaw = brentq(residual, -6.0, 6.0, xtol=1e-10)
        return {**state, "success": True, "speed": V0 + G * self._c(yaw)[0], "Yaw_Eff": yaw,
                "unknowns": np.array([yaw])}

    def speed_sensitivities(self, predict, scores, twa, tws, base_state, stiffness_ratio=1.0, outputs=None):
        """As IntensSYVPP.speed_sensitivities: forward differences against base_state["speed"]."""
        if self.mode == "pool":                       # vpp_optimize._vpp_task: the base solved again, same model
            self.set_foil(predict, scores)
            base_state = self.solve(twa, tws)
        out = np.full(6, np.nan)
        for k in range(6):
            shift = np.zeros(7)
            shift[k] = STEPS[k]
            self.set_foil(lambda x, s=shift: predict(x) + s, scores)
            state = self.solve(twa, tws)
            out[k] = (state["speed"] - base_state["speed"]) / STEPS[k] if state["success"] else np.nan
        self.set_foil(predict, scores)
        exact = np.array([G, 2 * G * KI * TARGET[tws], 0, 0, 0, 0])
        self.d_log.append(np.abs(out - exact) / np.array([G, 1, 1, 1, 1, 1]))   # dFx relative, the others absolute
        return out


class ExactVpp:
    """Stand-in of vpp_exact.ExactVPP (loop v2): the same side-force balance as Vpp, with its exact sensitivities by
    the implicit-function theorem: dV/dFx = G, dV/dFy = -G (dFx/dyaw) / (dFy/dyaw) at the equilibrium (slopes of the
    model, centred differences of step 1e-5 deg), 0 for the other efforts (they enter no equation)."""
    exact, fsi = True, None

    def solve_section(self, predict, scores, ratio, conditions, with_gradient=False, guesses=None,
                      extra_guesses=None):
        vpp = Vpp("nopool")
        vpp.set_foil(predict, scores)
        states = []
        for twa, tws in conditions:
            state = vpp.solve(twa, tws)
            if with_gradient:
                state["gradient"] = np.full(6, np.nan)
                if state["success"]:
                    h = 1e-5
                    slope = (vpp._c(state["Yaw_Eff"] + h) - vpp._c(state["Yaw_Eff"] - h)) / (2 * h)
                    state["gradient"] = np.array([G, -G * slope[0] / slope[1], 0.0, 0.0, 0.0, 0.0])
            states.append(state)
        return states


def run(c_shift, seed, n_batches=40, mode="pool", fail_region=None, times=None, **optimizer_options) -> dict:
    """One COSA run on the two-basin problem; what it found against the truth (loss: true speed lost, kt).
    fail_region: Runner's failure rule (None = no failure). times: Runner's code times (None: n_batches batches;
    given: n_batches is the budget of code seconds). optimizer_options: extra keyword arguments of
    VPPSectionOptimizer (the opt-in additions of 2026-12-18)."""
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_log = Run()
        problem = RealFoilProblem(Pca(), Family())
        runner, vpp = Runner(run_log, c_shift, fail_region, times), Vpp(mode)
        surrogate = start_design(problem, runner, [60, 15], seed, costs=(1.0, 6.0), n_threads=7)
        start_x = [x.copy() for x in surrogate.x_lists]
        # the settings of the real runs since 2026-10-27 (run_real_vpp.py, config.json of the runs)
        optimizer = VPPSectionOptimizer(
            problem, surrogate, runner, vpp, CONDITIONS, run_log, time_limit_s=n_batches, seed=seed,
            start_scores=np.zeros(K), batch_size=16, screen_seed=1000 + seed,
            n_per_state=16, n_local=512, refit_every=10, update_every=1, refit_growth=1.25,
            sensitivities_every=3, n_screen=256, n_top=3, kappa=1.0, local_fraction=0.5, radius=1.0,
            min_gain=0.002, convergence=(10, 0.01), max_restarts=3, restart_distance=2.0,
            sensitivity_memory=3, **optimizer_options)
        optimizer.run_loop()

        axis = np.linspace(-BOX, BOX, 241)
        grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
        v_grid = true_speed(grid, c_shift)
        best_true = grid[np.nanargmax(v_grid)]
        v_best = np.nanmax(v_grid)
        v_found = true_speed(optimizer.incumbent, c_shift)[0]
        batch_points = np.array([p for p, _ in runner.points])
        in_global = np.linalg.norm(batch_points[:, :K] - Z_GLOBAL, axis=1) < WIDTH
        in_local = np.linalg.norm(batch_points[:, :K] - Z_LOCAL, axis=1) < WIDTH
        # coverage of the section domain by the code runs of the loop: 6 x 6 cells of side 1
        cells = set(map(tuple, np.floor((batch_points[:, :K] + BOX)).astype(int).clip(0, 5)))
        half = len(batch_points) // 2
        cells_half = set(map(tuple, np.floor((batch_points[:half, :K] + BOX)).astype(int).clip(0, 5)))
        # the screening score of the true optimum against the VPP on the SAME surrogate (no truth involved)
        probe = np.vstack([optimizer.incumbent[None], Z_GLOBAL[None], Z_LOCAL[None]])
        mu, sigma = optimizer.first_order_scores(probe)
        states = optimizer.solve_sections(list(probe))
        model_speed = [np.mean([s["speed"] for s in st]) for st in states]
        # which part of the section domain can enter the top n_top of a screening, final state
        pool = problem.sample_sections(4096, 99)
        local = problem.local_sections(optimizer.incumbent, optimizer.radius, 128, 98)
        g_all, s_all = optimizer.first_order_scores(np.vstack([optimizer.incumbent[None], pool, local]))
        score = (g_all + optimizer.kappa * s_all)[1:]
        third_local = np.sort(score[len(pool):])[-3]
        excluded = score[:len(pool)] < third_local
        margin = (third_local - score[:len(pool)]) / np.maximum(s_all[1:1 + len(pool)], 1e-12)
        d = np.array(vpp.d_log)
    return {
        "c_shift": c_shift, "seed": seed, "mode": mode, "loss": v_best - v_found,
        "incumbent": optimizer.incumbent.copy(), "true_optimum": best_true,
        "v_best": v_best, "v_found": v_found,
        "v_local": true_speed(Z_LOCAL, c_shift)[0], "v_start": true_speed(np.zeros(K), c_shift)[0],
        "distance": np.linalg.norm(optimizer.incumbent - best_true),
        "n_batches": optimizer.n_batches, "n_updates": optimizer.n_updates, "regions": optimizer.region + 1,
        "design": surrogate.sizes, "n_code_runs": len(batch_points),
        "runs_in_global_basin": int(in_global.sum()), "runs_in_local_basin": int(in_local.sum()),
        "distinct_sections": len(np.unique(batch_points[:, :K].round(8), axis=0)),
        "cells_half": len(cells_half), "cells_end": len(cells),
        "mu": mu[1], "sigma": sigma[1], "model_gain": model_speed[1] - model_speed[0],
        "exact_gain": true_speed(Z_GLOBAL, c_shift)[0] - v_found,
        "radius": optimizer.radius, "third_local_score": third_local,
        "share_below_third_local": excluded.mean(), "share_below_by_10_sigma": np.mean(margin > 10),
        "n_sensitivities": len(d), "worst_dfx_error": np.nanmax(d[:, 0]),
        "worst_other_error": np.nanmax(d[:, 1:]),
        "stops": [line for line in run_log.lines if "converged" in line or "local optima" in line],
        # the opt-in additions: how often each brought the incumbent (0 when off)
        "won_by": {key: sum(u.get(f"{key}_became_incumbent", False) for u in optimizer.updates)
                   for key in ("reevaluated", "gradient")},
        "recheck": [u["recheck"] for u in optimizer.updates if u.get("recheck")],
        # failures above level 1 in the loop (Runner.fail_region) and the records of hf_by_section
        "hf_failures": runner.failures,
        "hf_batches": optimizer.hf_batches, "incumbent_hf_ok": optimizer.has_hf_run(optimizer.incumbent),
        "log": run_log.lines,
        "elapsed_s": time.perf_counter() - start,
        # code runs of the loop and their seconds (CODE_TIMES when times is None: not seen by the loop)
        "points": runner.points, "seconds": runner.seconds, "start_x": start_x,
    }


def basin_counts(points) -> dict:
    """Code runs of the loop (points [(x, level)]) whose section is in each basin (within WIDTH of its centre)."""
    z = np.array([p[:K] for p, _ in points]) if points else np.zeros((0, K))
    return {"runs_in_global_basin": int(np.sum(np.linalg.norm(z - Z_GLOBAL, axis=1) < WIDTH)),
            "runs_in_local_basin": int(np.sum(np.linalg.norm(z - Z_LOCAL, axis=1) < WIDTH))}


def run_v2(c_shift, seed, budget_s, times=None, max_iterations=None, **options) -> dict:
    """The loop v2 (src/loop_v2.LoopV2) on the two-basin problem, same start design and settings as run where they
    exist (refit schedule, radius rule, min_gain, kappa), with the code-time clock: budget_s code seconds
    (times: CODE_TIMES by default). options: extra keyword arguments of LoopV2."""
    from src.loop_v2 import LoopV2  # noqa: PLC0415
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_log = Run()
        problem = RealFoilProblem(Pca(), Family())
        runner = Runner(run_log, c_shift, options.pop("fail_region", None), times or CODE_TIMES)
        surrogate = start_design(problem, runner, [60, 15], seed, costs=(1.0, 6.0), n_threads=7)
        start_x = [x.copy() for x in surrogate.x_lists]
        loop = LoopV2(problem, surrogate, runner, ExactVpp(), CONDITIONS, run_log, time_limit_s=budget_s,
                      max_iterations=max_iterations, seed=seed, start_scores=np.zeros(K), refit_every=10,
                      refit_growth=1.25, kappa=1.0, radius=1.0, min_gain=0.002, sobol_seed=seed, **options)
        loop.run_loop()
        axis = np.linspace(-BOX, BOX, 241)
        grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
        v_best = np.nanmax(true_speed(grid, c_shift))
        v_found = true_speed(loop.incumbent, c_shift)[0]
    return {"c_shift": c_shift, "seed": seed, "loss": v_best - v_found, "incumbent": loop.incumbent.copy(),
            "v_best": v_best, "v_found": v_found, "n_iterations": loop.n_updates, "design": surrogate.sizes,
            "n_code_runs": len(runner.points), **basin_counts(runner.points), "code_s": run_log.t,
            "points": runner.points, "seconds": runner.seconds, "start_x": start_x, "updates": loop.updates,
            "scale_history": loop.scale_history, "hf_failed": loop.hf_failed, "log": run_log.lines,
            "elapsed_s": time.perf_counter() - start}


def main():
    c_shift, seed = float(sys.argv[1]), int(sys.argv[2])
    n_batches = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    mode = sys.argv[4] if len(sys.argv) > 4 else "pool"
    r = run(c_shift, seed, n_batches, mode)
    print(f"RESULT C={c_shift} seed={seed} mode={mode}: batches {r['n_batches']}, updates {r['n_updates']}, "
          f"regions {r['regions']}, design {r['design']}, {r['elapsed_s']:.0f} s")
    print(f"  true optimum {np.round(r['true_optimum'], 2)} V={r['v_best']:.4f} "
          f"| local basin V={r['v_local']:.4f} | start V={r['v_start']:.4f}")
    print(f"  COSA incumbent {np.round(r['incumbent'], 2)} true V={r['v_found']:.4f} -> LOSS vs true optimum "
          f"{r['loss']:+.4f} kt ; distance to true optimum {r['distance']:.2f}")
    print(f"  code runs of the loop: {r['n_code_runs']}, in the global basin {r['runs_in_global_basin']}, "
          f"in the local basin {r['runs_in_local_basin']}; distinct sections {r['distinct_sections']}")
    print(f"  cells (of 36) with a code run: after half the loop {r['cells_half']}, "
          f"at the end {r['cells_end']}")
    print(f"  screening of the TRUE optimum from the final incumbent, final surrogate: mu {r['mu']:+.4f} kt, "
          f"sigma {r['sigma']:.4f} kt, score {r['mu'] + r['sigma']:+.4f} ; "
          f"gain by the VPP on the same surrogate {r['model_gain']:+.4f} kt ; "
          f"exact gain {r['exact_gain']:+.4f} kt")
    print(f"  => formula error / sigma = {abs(r['mu'] - r['model_gain']) / max(r['sigma'], 1e-12):.1f}")
    print(f"  final screening: radius {r['radius']:.2f}; 3rd best score of 128 local candidates "
          f"{r['third_local_score']:+.5f} kt; {100 * r['share_below_third_local']:.1f} % "
          f"of the domain scores below it, {100 * r['share_below_by_10_sigma']:.1f} % by more than 10 sigma")
    print(f"  sensitivities ({mode}): {r['n_sensitivities']} evaluations; worst relative error on dV/dFx "
          f"{r['worst_dfx_error'] * 100:.1f} % ; worst absolute error on the others "
          f"{r['worst_other_error']:.2f} kt/unit "
          f"(exact values: {G:.0f}, {2 * G * KI * 0.1:.1f}-{2 * G * KI * 0.2:.1f}, 0, 0, 0, 0)")
    for line in r["stops"]:
        print("  log:", line[:230])


if __name__ == "__main__":
    main()
