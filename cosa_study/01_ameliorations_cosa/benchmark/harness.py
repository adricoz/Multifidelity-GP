"""
Benchmark harness: the arms of the COSA benchmark on the problem family of problems.py, one raw record per
(arm, case, seed) in results/<arm>/<case>/seed<s>.pkl (written once, never recomputed: resumable).

Arms (all start from z = 0; v1 and v2 also share the same start design, 60 level-1 + 15 level-2 runs, seed = seed):
  v1        VPPSectionOptimizer as two_basins.run sets it (settings of the real runs), clock = modelled code time,
            stops by itself (convergence + 3 restarts) or at the budget;
  v1r       the same with max_restarts = 10**6 (an existing option: restarts until the budget);
  v2        src.loop_v2.LoopV2 as two_basins.run_v2 sets it (default options), clock = modelled code time;
  ascent    trust-region gradient ascent with restarts, mirroring exact_ascent.py (see run_ascent).
A variant of v2: --arm <name> --loop <module>:<Class> --options '<json>' (any class with LoopV2's constructor).
The three clocks of every record: code_s (modelled code time, CODE_TIMES, start design excluded), outside_s (measured
wall time of the arm outside the analytic codes, start design excluded) and their sum; the start design's own code and
wall times are recorded apart.

usage: python harness.py <arm> <case> <seed> [--budget 4000] [--loop mod:Class] [--options json] [--n-threads 1]
"""
import argparse
import importlib
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")                 # shared machine: 2 BLAS threads per process

import numpy as np                                 # noqa: E402
from scipy.optimize import brentq, minimize        # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import problems as pb                              # noqa: E402  (puts mfego, cosa, cosa/tests on sys.path)
import two_basins as tb                            # noqa: E402
from src.vpp_optimize import RealFoilProblem, VPPSectionOptimizer, start_design  # noqa: E402

RESULTS = HERE / "results"
BUDGET_S = 4000.0                                  # code seconds of every loop (start design excluded)
START_SIZES, START_COSTS = [60, 15], (1.0, 6.0)    # two_basins / the real runs
CODE_TIMES = tb.CODE_TIMES
# ascent: one chain call = the low level at the 125 attitudes of the surface (exact_ascent.py) -> 125 x 0.4 s = 50 s
ASCENT_RUNS_PER_CALL = 125
ASCENT = dict(T0=0.2, T_MIN=0.002, T_MAX=1.6, ETA=0.05, MIN_PREDICTED=1e-6, MAX_ITER=120)


# --- the stand-ins, generalised (same logic as two_basins' classes) ---------------------------------------------------
class Pca:
    def __init__(self, k):
        self.n_modes = k
    encode = staticmethod(np.atleast_2d)
    decode = staticmethod(np.atleast_2d)


class Family:
    te_thickness = 0.0

    def __init__(self, problem):
        self.problem = problem
        self.score_bounds = [(-pb.BOX, pb.BOX)] * problem.k

    def sample(self, n, seed):
        return self.problem.sample(n, seed)

    def contains(self, w):
        return self.problem.contains(w)


class Runner(tb.Runner):
    """two_basins.Runner on a Problem (truth, K, failure region), code-time clock (CODE_TIMES); also measures the wall
    time spent inside the analytic codes (inside_s) and the code seconds of the start design (start_s)."""

    def __init__(self, run, problem, times=CODE_TIMES):
        super().__init__(run, problem.c_shift, problem.fail_region, times)
        self.problem, self.inside_s, self.start_s = problem, 0.0, 0.0

    def run_tasks(self, points, levels, tag=""):
        t0 = time.perf_counter()
        p, k = self.problem, self.problem.k
        points = np.atleast_2d(points)
        levels = np.broadcast_to(np.asarray(levels, dtype=int), (len(points),))
        y = np.vstack([p.truth(q[None], int(level)) for q, level in zip(points, levels)])
        infos = [{"error": "", "time_s": 0.0} for _ in points]
        if self.fail_region is not None:
            centre, radius = self.fail_region
            bad = (levels > 1) & (np.linalg.norm(points[:, :k] - np.asarray(centre), axis=1) < radius)
            y[bad] = np.nan
            for i in np.flatnonzero(bad):
                infos[i] = {"error": "PolarError (stand-in failure region)", "time_s": 0.0}
                if tag.startswith("batch"):
                    self.failures.append((points[i].copy(), int(levels[i])))
        seconds = []
        for i, (q, level) in enumerate(zip(points, levels)):
            seconds.append(self.times["run"].get(int(level), np.nan))
            if int(level) in self.times["polar"]:
                done = self.polared.setdefault(int(level), [])
                if not any(np.allclose(d, q[:k]) for d in done):
                    seconds[-1] += self.times["polar"][int(level)]
                    done.append(q[:k].copy())
            infos[i]["time_s"] = seconds[-1]
            if tag == "start":
                self.start_s += seconds[-1]
            else:
                self.run.t += seconds[-1]
        if tag.startswith("batch"):
            self.points.extend((q.copy(), int(level)) for q, level in zip(points, levels))
            self.seconds.extend(seconds)
        self.inside_s += time.perf_counter() - t0
        return y, infos

    evaluate = run_tasks


class Vpp(tb.Vpp):
    """two_basins.Vpp with the problem's targets."""

    def __init__(self, mode, problem):
        super().__init__(mode)
        self.problem = problem

    def _c(self, yaw):
        return self.predict(np.concatenate([self.scores, [tb.CANT, tb.RAKE, yaw]])[None])[0]

    def solve(self, twa, tws, guess=None, extra_guesses=()):
        target = self.problem.target[(twa, tws)]
        residual = lambda yaw: self._c(yaw)[1] - target       # noqa: E731
        state = {"twa": twa, "tws": tws, "Cant_Eff": tb.CANT, "Rake_Eff": tb.RAKE}
        if residual(-6.0) * residual(6.0) > 0:
            return {**state, "success": False, "speed": np.nan, "Yaw_Eff": 0.0, "unknowns": np.zeros(1)}
        yaw = brentq(residual, -6.0, 6.0, xtol=1e-10)
        return {**state, "success": True, "speed": tb.V0 + tb.G * self._c(yaw)[0], "Yaw_Eff": yaw,
                "unknowns": np.array([yaw])}

    def speed_sensitivities(self, predict, scores, twa, tws, base_state, stiffness_ratio=1.0, outputs=None):
        if self.mode == "pool":
            self.set_foil(predict, scores)
            base_state = self.solve(twa, tws)
        out = np.full(6, np.nan)
        for j in range(6):
            shift = np.zeros(7)
            shift[j] = tb.STEPS[j]
            self.set_foil(lambda x, s=shift: predict(x) + s, scores)
            state = self.solve(twa, tws)
            out[j] = (state["speed"] - base_state["speed"]) / tb.STEPS[j] if state["success"] else np.nan
        self.set_foil(predict, scores)
        return out


class ExactVpp(tb.ExactVpp):
    """two_basins.ExactVpp with the problem's targets."""

    def __init__(self, problem):
        self.problem = problem

    def solve_section(self, predict, scores, ratio, conditions, with_gradient=False, guesses=None,
                      extra_guesses=None):
        vpp = Vpp("nopool", self.problem)
        vpp.set_foil(predict, scores)
        states = []
        for twa, tws in conditions:
            state = vpp.solve(twa, tws)
            if with_gradient:
                state["gradient"] = np.full(6, np.nan)
                if state["success"]:
                    h = 1e-5
                    slope = (vpp._c(state["Yaw_Eff"] + h) - vpp._c(state["Yaw_Eff"] - h)) / (2 * h)
                    state["gradient"] = np.array([tb.G, -tb.G * slope[0] / slope[1], 0.0, 0.0, 0.0, 0.0])
            states.append(state)
        return states


# --- tracing: the recommendation of a loop after each of its steps ----------------------------------------------------
def traced(cls, on_step):
    """Subclass of a loop class calling on_step(loop) after each iteration (LoopV2.iterate) or batch (step)."""
    name = "iterate" if hasattr(cls, "iterate") else "step"

    def wrapper(self, *a, **kw):
        out = getattr(cls, name)(self, *a, **kw)
        on_step(self)
        return out
    return type(f"Traced{cls.__name__}", (cls,), {name: wrapper})


def v1_recommendation(opt):
    """What v1 would return if stopped now (its own information only): the best by model speed among the local optima
    it keeps and its current incumbent (speeds recorded by the loop at the time; compare_optima does it at the end)."""
    cands = [(o["speed"], o["scores"]) for o in opt.optima]
    if opt.updates:
        cands.append((opt.updates[-1].get("incumbent_speed", -np.inf), opt.incumbent))
    if not cands:
        return opt.incumbent
    return max(cands, key=lambda c: c[0] if np.isfinite(c[0]) else -np.inf)[1]


# --- the arms -----------------------------------------------------------------------------------------------------
def _setup(problem, seed, n_threads):
    run_log = tb.Run()
    rfp = RealFoilProblem(Pca(problem.k), Family(problem))
    runner = Runner(run_log, problem)
    t0 = time.perf_counter()
    surrogate = start_design(rfp, runner, START_SIZES, seed, costs=START_COSTS, n_threads=n_threads)
    start = {"code_s": runner.start_s, "wall_s": time.perf_counter() - t0, "sizes": list(surrogate.sizes),
             "z": np.unique(np.vstack([np.asarray(x)[:, :problem.k] for x in surrogate.x_lists]), axis=0)}
    return run_log, rfp, runner, surrogate, start


def _clock(run_log, runner, t_loop, inside0):
    return run_log.t, time.perf_counter() - t_loop - (runner.inside_s - inside0)


def run_loop_arm(arm, problem, seed, budget_s, loop_class=None, options=None, n_threads=1):
    """v1, v1r, or v2 / a v2 variant (loop_class: LoopV2 by default; options: extra keyword arguments)."""
    options = dict(options or {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_log, rfp, runner, surrogate, start = _setup(problem, seed, n_threads)
        trace, t_loop, inside0 = [], None, runner.inside_s

        def on_step(loop):
            code_s, outside_s = _clock(run_log, runner, t_loop, inside0)
            rec = v1_recommendation(loop) if arm in ("v1", "v1r") else loop.incumbent
            trace.append({"code_s": code_s, "outside_s": outside_s, "z": np.array(rec, dtype=float).copy()})

        if arm in ("v1", "v1r"):
            cls = traced(VPPSectionOptimizer, on_step)
            settings = dict(start_scores=np.zeros(problem.k), batch_size=16, screen_seed=1000 + seed,
                            n_per_state=16, n_local=512, refit_every=10, update_every=1, refit_growth=1.25,
                            sensitivities_every=3, n_screen=256, n_top=3, kappa=1.0, local_fraction=0.5,
                            radius=1.0, min_gain=0.002, convergence=(10, 0.01),
                            max_restarts=3 if arm == "v1" else 10 ** 6, restart_distance=2.0,
                            sensitivity_memory=3, **options)
            loop = cls(rfp, surrogate, runner, Vpp("pool", problem), problem.conditions, run_log,
                       time_limit_s=budget_s, seed=seed, **settings)
        else:
            if loop_class is None:
                from src.loop_v2 import LoopV2 as loop_class  # noqa: PLC0415,N813
            cls = traced(loop_class, on_step)
            settings = dict(start_scores=np.zeros(problem.k), refit_every=10, refit_growth=1.25, kappa=1.0,
                            radius=1.0, min_gain=0.002, sobol_seed=seed, **options)
            loop = cls(rfp, surrogate, runner, ExactVpp(problem), problem.conditions, run_log,
                       time_limit_s=budget_s, seed=seed, **settings)
        t_loop = time.perf_counter()
        loop.run_loop()
        code_s, outside_s = _clock(run_log, runner, t_loop, inside0)
        final = {"code_s": code_s, "outside_s": outside_s, "z": np.array(loop.incumbent, dtype=float).copy()}
        extra = {"n_updates": loop.n_updates, "design": list(surrogate.sizes), "n_code_runs": len(runner.points),
                 "hf_failures": len(runner.failures), "log_tail": run_log.lines[-5:],
                 "times": {key: sum(u.get("times", {}).get(key, 0.0) for u in loop.updates)          # v2: summed over iterations
                           for key in set().union(*[u.get("times", {}) for u in loop.updates])},
                 "stopped_by_itself": bool(code_s < budget_s),
                 "settings": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in settings.items()},
                 "points_z": np.array([q[:problem.k] for q, _ in runner.points]),
                 "points_level": np.array([lv for _, lv in runner.points]),
                 "points_s": np.array(runner.seconds),
                 "fill_points": np.array(getattr(loop, "fill_points", None) or np.zeros((0, problem.k))),
                 "holes": [u.get("holes") for u in loop.updates if "holes" in u]}
    return {"start": start, "trace": trace, "final": final, **extra}


def run_ascent(problem, seed, budget_s, level=1, settings=ASCENT):
    """
    Gradient ascent with restarts, mirroring exact_ascent.py on the bench:
      - level: the LOW level (NPLLT x NeuralFoil in the real problem; the real ascent never runs the high level), its
        VPP speed V_1(z) and exact gradient (closed form = implicit function theorem through the VPP; exact_ascent
        gets them by automatic differentiation + KKT multipliers in the same pass);
      - one chain call (speed + gradient) costs ASCENT_RUNS_PER_CALL low-level runs (the 125 attitudes of its surface);
      - trust region: m(d) = g.d - 1/2 d^T B d, B damped BFGS (initial |g| / (4 T0) I), step = argmax m in the ball
        |d| <= t inside the admissible set (SLSQP, no code call), pulled back x 0.7 if outside; accept when
        rho = actual / predicted > ETA and the speed rises; t x 2 if rho > 0.75 on the edge, / 2 if rho < 0.25,
        / 4 on a refusal; stop when predicted < MIN_PREDICTED, t < T_MIN or MAX_ITER iterations (exact_ascent's rules,
        radii scaled: T0 = 0.2 score units, ratios T_MIN/T0 = 0.01 and T_MAX/T0 = 8 as in the script);
      - restarts (not in exact_ascent, which has one start per run): the first start is z = 0 (as the loops), the next
        ones uniform in the admissible set (problem.sample, rng seed 50000 + seed), until the budget is used;
      - returned section: the best by ITS OWN speed V_1 over all accepted points (it never sees the high level).
    budget_s: code seconds (the start design does not exist for this arm).
    """
    s = settings
    call_s = ASCENT_RUNS_PER_CALL * CODE_TIMES["run"][level]
    starts = problem.sample(4096, 50_000 + seed)
    code_s, t_start, trace, best, n_calls, n_restarts = 0.0, time.perf_counter(), [], None, 0, 0
    visited = []

    def chain(z):
        nonlocal code_s, n_calls
        code_s += call_s
        n_calls += 1
        visited.append(np.array(z, dtype=float))
        return float(problem.level_speed(z, level)[0]), problem.level_gradient(z, level)

    def note(z, v):
        nonlocal best
        if best is None or v > best[0]:
            best = (v, z.copy())
        trace.append({"code_s": code_s, "outside_s": time.perf_counter() - t_start, "z": best[1].copy(),
                      "restart": n_restarts})

    while code_s + call_s <= budget_s:
        z = np.zeros(problem.k) if n_restarts == 0 else starts[n_restarts - 1]
        v, g = chain(z)
        note(z, v)
        b_mat = np.eye(problem.k) * np.linalg.norm(g) / (4 * s["T0"])
        t = s["T0"]
        for _ in range(s["MAX_ITER"]):
            if t < s["T_MIN"] or code_s + call_s > budget_s:
                break
            cons = [{"type": "ineq", "fun": lambda d: t ** 2 - d @ d, "jac": lambda d: -2 * d}]
            if problem.domain:
                cons.append({"type": "ineq", "fun": lambda d, zk=z: problem.domain_value(zk + d)[0],
                             "jac": lambda d, zk=z: problem._domain_grad(zk + d)})
            bounds = [(-pb.BOX - zi, pb.BOX - zi) for zi in z]
            gn = g / max(np.linalg.norm(g), 1e-15)
            found = minimize(lambda d: -(g @ d - 0.5 * d @ b_mat @ d), np.clip(0.1 * t * gn, *np.array(bounds).T),
                             jac=lambda d: -(g - b_mat @ d), method="SLSQP", bounds=bounds, constraints=cons,
                             options=dict(maxiter=500, ftol=1e-14))
            d = found.x * min(1.0, t / max(np.linalg.norm(found.x), 1e-15))
            for _ in range(40):
                if problem.contains(z + d)[0]:
                    break
                d *= 0.7
            predicted = float(g @ d - 0.5 * d @ b_mat @ d)
            if predicted < s["MIN_PREDICTED"]:
                break
            v_new, g_new = chain(z + d)
            rho = (v_new - v) / predicted if np.isfinite(v_new) else np.nan
            accepted = bool(np.isfinite(rho) and rho > s["ETA"] and v_new > v)
            if np.isfinite(v_new):                      # damped BFGS from both gradients (ascent: y = -(g_new - g))
                y, bs = -(g_new - g), b_mat @ d
                sbs, sy = d @ bs, d @ y
                if sbs > 0:
                    theta = 1.0 if sy >= 0.2 * sbs else 0.8 * sbs / (sbs - sy)
                    y = theta * y + (1 - theta) * bs
                    b_mat = b_mat - np.outer(bs, bs) / sbs + np.outer(y, y) / (d @ y)
            if accepted:
                on_edge = np.linalg.norm(d) > 0.95 * t
                z, v, g = z + d, v_new, g_new
                note(z, v)
                t = min(s["T_MAX"], 2 * t) if rho > 0.75 and on_edge else (t / 2 if rho < 0.25 else t)
            else:
                trace.append({**trace[-1], "code_s": code_s, "outside_s": time.perf_counter() - t_start})
                t /= 4
        n_restarts += 1
    final = {"code_s": code_s, "outside_s": time.perf_counter() - t_start, "z": best[1].copy()}
    return {"start": {"code_s": 0.0, "wall_s": 0.0, "sizes": [0, 0], "z": np.zeros((0, problem.k))},
            "trace": trace, "final": final, "n_calls": n_calls, "n_restarts": n_restarts, "call_s": call_s,
            "settings": dict(s), "level": level, "stopped_by_itself": False,
            "points_z": np.array(visited), "points_s": np.full(len(visited), call_s),
            "points_level": np.full(len(visited), level)}


# --- EGO directly on the speed with the project's mfego package ------------------------------------------------------
EGO_START = [60, 12]          # speed evaluations per level of the start design: about the code cost of the loops' one
FP_TOL, FP_MAX = 1e-3, 10     # fixed point of one condition: secant on the yaw, tolerance [deg], max runs


class _Budget(Exception):
    pass


def run_ego(problem, seed, budget_s, n_threads=1):
    """
    EGO on the SPEED with mfego (src.optimizer.EGOOptimizer.run, src.acquisition.AcquisitionFunction: augmented EI x
    cost ratio x information ratio per level, DE search; src.surrogate_models.MultifidelityModel: AR1 co-kriging,
    squared-exponential kernel, MAP hyperparameters, as mfego/main.py). Nothing of the acquisition is rewritten.
    The simulator: speed of section z at level l = mean over the conditions of the equilibrium speed ON THE CODE of
    level l, by a fixed point on the yaw (secant from yaw 0 and 2 deg, |step| < FP_TOL, at most FP_MAX runs); every
    run goes through the same Runner (CODE_TIMES, polar once per section at level 2). Known constraint: the
    admissible set (feasibility). Start design: LHS of EGO_START points per level (mfego, seed), the first point of
    each level replaced by the start z = 0. Returned section: the best level-2 observation (mfego's best_observation).
    The loop stops at the first evaluation asked once the code clock has reached budget_s.
    """
    import tempfile                                                    # noqa: PLC0415
    from src.acquisition import AcquisitionFunction                  # noqa: PLC0415
    from src.data_management import ExperimentData                   # noqa: PLC0415
    from src.kernels import SquaredExponentialKernel                 # noqa: PLC0415
    from src.optimizer import EGOOptimizer                           # noqa: PLC0415
    from src.simulator import BaseSimulator                          # noqa: PLC0415
    from src.surrogate_models import MultifidelityModel              # noqa: PLC0415
    run_log = tb.Run()
    runner = Runner(run_log, problem)
    k, L = problem.k, problem.n_levels
    state = {"tag": "start", "t_loop": None, "inside0": 0.0}
    trace = []

    def speed(z, level):
        vs = []
        for t in problem.targets:
            def fy(yaw):
                y, _ = runner.run_tasks(np.r_[z, tb.CANT, tb.RAKE, yaw][None], level, tag=state["tag"])
                return y[0]
            y0, y1 = 0.0, 2.0
            r0, r1 = fy(y0), fy(y1)
            converged = False
            for _ in range(FP_MAX - 2):
                if not (np.isfinite(r0[1]) and np.isfinite(r1[1])) or r1[1] == r0[1]:
                    break
                y2 = y1 - (r1[1] - t) * (y1 - y0) / (r1[1] - r0[1])
                if abs(y2 - y1) < FP_TOL:
                    converged = True
                    break
                y0, r0, y1, r1 = y1, r1, y2, fy(y2)
            ok = converged and np.isfinite(r1[0]) and abs(y1) <= 6.0
            vs.append(tb.V0 + tb.G * r1[0] if ok else np.nan)
        return float(np.mean(vs))

    class Sim(BaseSimulator):
        def evaluate(self, design_point, level):
            if state["t_loop"] is not None:
                data_x, data_y = ego.data.get_training_data(L)
                best = data_x[int(np.argmin(data_y))] if len(data_y) else np.zeros(k)
                code_s, outside_s = _clock(run_log, runner, state["t_loop"], state["inside0"])
                trace.append({"code_s": code_s, "outside_s": outside_s, "z": np.array(best, dtype=float)})
                if code_s >= budget_s:
                    raise _Budget
            v = speed(np.asarray(design_point, dtype=float), int(level))
            return -v, {"speed": v}                                    # mfego minimises

    lv = [(-pb.BOX, pb.BOX)] * k
    point_costs = [len(problem.targets) * 3 * CODE_TIMES["run"][1],
                   len(problem.targets) * 3 * CODE_TIMES["run"][2] + CODE_TIMES["polar"][2]]
    data = ExperimentData(bounds=lv, costs=point_costs)
    model = MultifidelityModel(l=L, kernel_class=SquaredExponentialKernel, seed=seed, use_map=True)
    feas = (lambda x: problem.contains(x)) if problem.domain else None
    acq = AcquisitionFunction(model=model, data=data, feasibility=feas)
    sim = Sim(num_levels=L)
    tmp = tempfile.mkdtemp(prefix="ego_")
    ego = EGOOptimizer(data=data, model=model, simulator=sim, acquisition=acq,
                       save_state_path=str(Path(tmp) / "ego_backup.json"), seed=seed)
    t0 = time.perf_counter()
    data.generate_initial_design(EGO_START, seed=seed, feasibility=feas, oversampling=300)   # 1.6 % domain
    for level in range(1, L + 1):
        data.x_dict[level][0] = 0.0
        data.y_dict[level] = np.array([sim.evaluate(x, level)[0] for x in data.x_dict[level]])
        data.metrics_dict[level] = [{} for _ in data.x_dict[level]]
    start = {"code_s": runner.start_s, "wall_s": time.perf_counter() - t0, "sizes": list(EGO_START),
             "z": np.unique(np.vstack([data.x_dict[lv_] for lv_ in data.x_dict]), axis=0)}
    state.update(tag="batch_ego", t_loop=time.perf_counter(), inside0=runner.inside_s)
    try:
        ego.run(10 ** 6)
    except _Budget:
        pass
    x2, y2 = data.get_training_data(L)
    final_z = x2[int(np.argmin(y2))]
    code_s, outside_s = _clock(run_log, runner, state["t_loop"], state["inside0"])
    return {"start": start, "trace": trace, "final": {"code_s": code_s, "outside_s": outside_s, "z": final_z.copy()},
            "n_updates": len(trace), "evaluations": {lv_: len(data.y_dict[lv_]) for lv_ in data.y_dict},
            "point_costs": point_costs, "timings": dict(ego.timings), "stopped_by_itself": False,
            "points_z": np.array([q[:k] for q, _ in runner.points]),
            "points_level": np.array([l_ for _, l_ in runner.points]), "points_s": np.array(runner.seconds)}


# --- one job ------------------------------------------------------------------------------------------------------
def record_path(arm, case, seed):
    return RESULTS / arm / case / f"seed{seed}.pkl"


def run_job(arm, case, seed, budget_s=BUDGET_S, loop=None, options=None, n_threads=1, ascent_budget_s=None):
    """Runs one (arm, case, seed) and writes its raw record (skipped when it exists)."""
    path = record_path(arm, case, seed)
    if path.exists():
        return pickle.loads(path.read_bytes())
    problem = pb.make_problem(case, seed)
    t0 = time.perf_counter()
    if arm == "ego":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = run_ego(problem, seed, budget_s, n_threads)
    elif arm == "ascent":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # SLSQP's "outside bounds" clipping notes
            out = run_ascent(problem, seed, ascent_budget_s or 3 * budget_s)
    else:
        loop_class = None
        if loop:
            module, name = loop.split(":")
            loop_class = getattr(importlib.import_module(module), name)
        out = run_loop_arm(arm if arm in ("v1", "v1r") else "v2", problem, seed, budget_s, loop_class, options,
                           n_threads)
    rec = {"arm": arm, "case": case, "seed": seed, "budget_s": budget_s, "fingerprint": problem.fingerprint(),
           "loop": loop, "options": options or {}, "n_threads": n_threads, "wall_total_s": time.perf_counter() - t0,
           "omp": os.environ.get("OMP_NUM_THREADS"), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), **out}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rec))
    tmp.replace(path)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("case")
    ap.add_argument("seed", type=int)
    ap.add_argument("--budget", type=float, default=BUDGET_S)
    ap.add_argument("--loop", default=None, help="module:Class of a v2 variant (constructor of LoopV2)")
    ap.add_argument("--options", default="{}", help="json of extra keyword arguments of the loop")
    ap.add_argument("--n-threads", type=int, default=1)
    a = ap.parse_args()
    rec = run_job(a.arm, a.case, a.seed, a.budget, a.loop, json.loads(a.options), a.n_threads)
    problem = pb.make_problem(a.case, a.seed)   # shortcut: built twice (once in run_job), a few seconds
    print(f"{a.arm} {a.case} seed {a.seed}: loss {problem.loss(rec['final']['z']):.4f} kt, code "
          f"{rec['final']['code_s']:.0f} s, outside {rec['final']['outside_s']:.0f} s, wall {rec['wall_total_s']:.0f} s")


if __name__ == "__main__":
    main()
