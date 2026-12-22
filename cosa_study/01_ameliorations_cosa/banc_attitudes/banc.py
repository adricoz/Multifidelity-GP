"""
Arms of the attitude bench on problem_att.AttProblem, one raw record per job in results/<arm>/<case id>/seed<s>.pkl
(written once: resumable). Clocks as ../benchmark/harness.py: modelled code time (the problem's cost table), measured
wall time outside the analytic codes, start design apart.

Existing arms, through ../benchmark/harness.py unchanged (its stand-ins swapped for the n_att ones while a job runs):
  v1, v1r, v2   harness.run_loop_arm; start design (loops) 60 level-1 + 15 level-2 runs (+ n3 = 2 C (n_att + 2)
                level-3 runs with 3 levels, relative costs (1, 6, 6 T / 8); those beyond the 15 level-2 sections
                are added by _start_design_extended, nested); with 3 levels v2 gets polar_levels [2];
  ascent        harness.run_ascent (level 1, 125 runs per call, 3 x the budget, as the benchmark).
EGO arms: mfego's EGOOptimizer.run and AcquisitionFunction unchanged, on the speed (as harness.run_ego); a speed of
section z at an EGO level comes from:
  ego       EGO 3, levels 1..L: per condition, fixed point on the code of that level (code_equilibrium);
  ego3_l1   EGO 3 at level 1 only (single fidelity);
  ego1      (single fidelity, level 1) the code at the (degree+1)^n_att Chebyshev nodes of the attitude box, a
            tensor Chebyshev interpolant of the efforts, the VPP solved on it (one surface serves every condition);
  ego1_mf   the same surface at every level 1..L;
  ego_corr  levels 1..L; levels < L as ego; level L: the equilibrium a* on the code of level L-1 (fixed point), the
            exact VPP sensitivities dV/dC there (forward differences of that code, n_att runs per condition), ONE
            top-level run per condition at a*: V = V_{L-1} + G dFx + dV/dB . dB, dF = F_L(a*) - F_{L-1}(a*),
            written V0 + G Fx_L(a*) + dV/dB . (B_L(a*) - T) (equal at an exact base equilibrium; removes the base
            fixed point's residual). Error ~ (level bias)^2 (test_banc.py).
EGO start design: 60 level-1 speeds; at level l >= 2, max(2, round(B_l / c_l)) speeds, c_l the arm's estimated cost of
one speed at that level, B_l the loops' start cost at that level (B_2 = 15 (220 + 8) s, B_3 = n3 T). Every EGO arm
stops at the first evaluation asked once the code clock reached the budget or EGO_MAX_EVALS evaluations were done.

usage: python banc.py <arm> <case> <seed> [--n-att 1] [--n-cond N] [--levels 2] [--cfd-s T] [--nl 0.5]
                      [--budget 4000] [--results DIR] [--max-evals 300] [--max-iterations N]
                      [--max-refit-size N] [--max-wall-s S]
                      [--base-arm v2 --options '{"name": value}'] [--loop module:Class]
"""
import argparse
import contextlib
import json
import os
import pickle
import sys
import tempfile
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")                 # shared machine: 2 BLAS threads per process

import numpy as np                                 # noqa: E402
from numpy.polynomial import chebyshev as cheb    # noqa: E402
from scipy.optimize import least_squares          # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import problem_att as pa                           # noqa: E402  (puts ../benchmark, mfego, cosa on sys.path)
import harness as h                                # noqa: E402
import two_basins as tb                            # noqa: E402

RESULTS = HERE / "results"
FP_STEP = np.array([2.0, 2.0, 1.0])     # simplex steps of the code fixed point (yaw, cant, rake) [deg]; yaw = harness
FP_MAX = h.FP_MAX                       # harness: 10 runs per condition with one unknown (+1 per extra unknown)
FD_STEP = 1e-6                          # ego_corr: forward-difference step of the base code in the attitudes [deg]
JAC_STEP = 1e-5                         # VPP stand-in: centred step on the model (= two_basins.ExactVpp)
SURFACE_DEGREE = 4                      # ego1: 5 nodes per unknown (5^3 = the 125 attitudes of the real surface)
EGO_MAX_EVALS = 300
CURVE_Z = np.linspace(-pa.pb.BOX, pa.pb.BOX, 61)    # K = 1: grid of the arms' own speed models (model_curve)
ARMS = ("v1", "v1r", "v2", "ascent", "ego", "ego3_l1", "ego1", "ego1_mf", "ego_corr")


# --- stand-ins of the codes and of the VPP for n_att unknowns ---------------------------------------------------------
class AttRunner(h.Runner):
    """harness.Runner with the problem's cost table."""

    def __init__(self, run, problem, times=None):
        super().__init__(run, problem, times or problem.code_times)


def _rows(predict, problem, z, a):
    """predict at the section z and the attitudes a (m, n_att) of the unknowns."""
    x = np.repeat(problem.x_default(z)[None], len(a), axis=0)
    x[:, problem.unknown_cols] = a
    return predict(x)


def _slopes(predict, problem, z, a):
    """(m, n_att, 7): d outputs / d unknown i at the attitudes a (m, n_att), centred differences, one predict call."""
    m, n = a.shape
    e = JAC_STEP * np.eye(n)
    y = _rows(predict, problem, z, np.concatenate([a[:, None] + e, a[:, None] - e], axis=1).reshape(-1, n))
    y = y.reshape(m, 2, n, -1)
    return (y[:, 0] - y[:, 1]) / (2 * JAC_STEP)


def solve_balance(predict, problem, z, conditions=None, tol=1e-9, max_iter=50):
    """Equilibria of the conditions (indices; all by default) on `predict` (the model, a surface or a code): the
    balanced efforts equal their targets, unknowns in their box. Damped Newton (centred-difference Jacobian, step
    clipped to the box, halved until the residual decreases) on all the conditions at once, least squares in the box
    for those it leaves unsolved. Returns success (m,), attitudes (m, n_att), outputs at the equilibria (m, 7)."""
    js = list(range(len(problem.targets))) if conditions is None else list(conditions)
    bal, box = problem.balanced, problem.box
    target = problem.balance_targets()[js]
    a = np.repeat(np.clip(pa.ATT_DEFAULT[pa.UNKNOWN_COL[:problem.n_att]], box[:, 0], box[:, 1])[None], len(js), 0)
    y = _rows(predict, problem, z, a)
    for _ in range(max_iter):
        r = y[:, bal] - target
        size = np.abs(r).max(axis=1)
        todo = size >= tol
        if not todo.any():
            break
        jac = np.swapaxes(_slopes(predict, problem, z, a[todo])[:, :, bal], 1, 2)     # J[c, m, i] = dB_m/da_i
        try:
            step = -np.linalg.solve(jac, r[todo][..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        idx = np.flatnonzero(todo)
        for _ in range(12):
            trial = np.clip(a[idx] + step, box[:, 0], box[:, 1])
            y_t = _rows(predict, problem, z, trial)
            better = np.abs(y_t[:, bal] - target[idx]).max(axis=1) < size[idx]
            a[idx[better]], y[idx[better]] = trial[better], y_t[better]
            idx, step = idx[~better], 0.5 * step[~better]
            if not len(idx):
                break
        if len(idx) == todo.sum():            # no condition moved: stalled
            break
    ok = np.abs(y[:, bal] - target).max(axis=1) < tol
    for c in np.flatnonzero(~ok):           # robust fallback, condition by condition
        res = least_squares(lambda u: _rows(predict, problem, z, u[None])[0, bal] - target[c], a[c],
                            jac=lambda u: np.swapaxes(_slopes(predict, problem, z, u[None])[0][:, bal], 0, 1),
                            bounds=(box[:, 0], box[:, 1]), xtol=1e-14, ftol=1e-15, gtol=1e-15, max_nfev=200)
        a[c], y[c] = res.x, _rows(predict, problem, z, res.x[None])[0]
        ok[c] = np.abs(y[c, bal] - target[c]).max() < tol
    return ok, a, y


def _state(problem, z, twa, tws, ok, a, y):
    att = problem.x_default(z)[problem.k:]
    att[[pa.UNKNOWN_COL[i] for i in range(problem.n_att)]] = a
    return {"twa": twa, "tws": tws, "Cant_Eff": att[0], "Rake_Eff": att[1], "Yaw_Eff": att[2], "success": bool(ok),
            "speed": tb.V0 + tb.G * y[0] if ok else np.nan, "unknowns": a.copy()}


class AttVpp(h.Vpp):
    """harness.Vpp (brentq on the yaw) with one unknown; solve_balance with several."""

    def solve(self, twa, tws, guess=None, extra_guesses=()):
        if self.problem.n_att == 1:
            return super().solve(twa, tws, guess, extra_guesses)
        ok, a, y = solve_balance(self.predict, self.problem, self.scores, [self.problem.conditions.index((twa, tws))])
        return _state(self.problem, self.scores, twa, tws, ok[0], a[0], y[0])


def speed_gradient(predict, problem, z, a):
    """Exact VPP sensitivities dV/dC (m, 6) at the equilibria a (m, n_att) (implicit function theorem; slopes of
    `predict` by centred differences, as two_basins.ExactVpp): dV/dFx = G, dV/dB = -G (dFx/da) J^-1 on the balanced
    efforts (J[m, i] = d B_m / d a_i)."""
    slope = _slopes(predict, problem, np.asarray(z), np.atleast_2d(a))         # (m, n_att, 7)
    grad = np.zeros((len(slope), 6))
    grad[:, 0] = tb.G
    jac_t = slope[:, :, problem.balanced]                                     # J^T
    grad[:, problem.balanced] = -tb.G * np.linalg.solve(jac_t, slope[:, :, 0][..., None])[..., 0]
    return grad


class AttExactVpp(h.ExactVpp):
    """harness.ExactVpp with one unknown; the same implicit-function sensitivities with several."""

    def solve_section(self, predict, scores, ratio, conditions, with_gradient=False, guesses=None,
                      extra_guesses=None):
        if self.problem.n_att == 1:
            return super().solve_section(predict, scores, ratio, conditions, with_gradient, guesses, extra_guesses)
        p = self.problem
        js = [p.conditions.index(tuple(c)) for c in conditions]
        ok, a, y = solve_balance(predict, p, scores, js)
        states = [_state(p, scores, *c, ok[i], a[i], y[i]) for i, c in enumerate(conditions)]
        if with_gradient:
            grad = speed_gradient(predict, p, scores, a)
            for i, s in enumerate(states):
                s["gradient"] = grad[i] if s["success"] else np.full(6, np.nan)
        return states


_TRACED, CAPTURED = h.traced, {}
WALL = {"t0": 0.0, "max_s": None, "hit": False}     # wall-time cap of a job (start design included), every arm


def wall_exceeded():
    if WALL["max_s"] and time.perf_counter() - WALL["t0"] >= WALL["max_s"]:
        WALL["hit"] = True
    return WALL["hit"]


def _capturing_traced(cls, on_step):
    def step(loop):
        CAPTURED["loop"] = loop
        on_step(loop)
        if wall_exceeded():                 # the loop's own test (run.elapsed() < time_limit_s) then stops it
            loop.time_limit_s = min(loop.time_limit_s, loop.run.elapsed())
    return _TRACED(cls, step)


def loop_start(problem):
    """Start design of the loops: sizes and relative costs per level."""
    if problem.n_levels == 2:
        return [60, 15], (1.0, 6.0)
    t = problem.costs[2]["per_attitude_s"]
    return [60, 15, 2 * len(problem.targets) * (problem.n_att + 2)], (1.0, 6.0, 6.0 * t / 8.0)


_START_DESIGN = h.start_design


def _start_design_extended(rfp, runner, sizes, seed, costs=(1.0, 6.0), n_threads=1):
    """vpp_optimize.start_design; its nested design cannot put more runs at a level than the level below has points:
    the top-level runs beyond that are added on the sections of the level below (cyclic) at Latin-hypercube
    attitudes in the model's box, run at every level (the design stays nested; start tag: counted in the start
    design's code time)."""
    from scipy.stats import qmc                                        # noqa: PLC0415
    capped = [min(n, sizes[i - 1]) if i else n for i, n in enumerate(sizes)]
    surrogate = _START_DESIGN(rfp, runner, capped, seed, costs=costs, n_threads=n_threads)
    extra = sizes[-1] - capped[-1]
    if extra > 0:
        below = np.asarray(surrogate.x_lists[-2])[:, :rfp.n_scores]
        att = rfp.lo + qmc.LatinHypercube(d=len(rfp.lo), seed=seed + 1).random(extra) * (rfp.hi - rfp.lo)
        x = np.column_stack([below[np.arange(extra) % len(below)], att])
        ys = [runner.evaluate(x, level, tag="start")[0] for level in range(1, len(sizes) + 1)]
        ok = np.all([np.all(np.isfinite(y), axis=1) for y in ys], axis=0)
        for level, y in enumerate(ys, start=1):
            surrogate.add(level, x[ok], y[ok])
    return surrogate


@contextlib.contextmanager
def on_problem(problem):
    """harness's stand-ins, code times and start design swapped for this problem's while a job runs."""
    names = ("Runner", "Vpp", "ExactVpp", "CODE_TIMES", "START_SIZES", "START_COSTS", "traced", "start_design")
    saved = {n: getattr(h, n) for n in names}
    sizes, costs = loop_start(problem)
    new = (AttRunner, AttVpp, AttExactVpp, problem.code_times, sizes, costs, _capturing_traced,
           _start_design_extended)
    for n, v in zip(names, new):
        setattr(h, n, v)
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(h, n, v)


# --- speeds computed by the codes (EGO arms) --------------------------------------------------------------------------
def code_equilibrium(run, problem, z, level, j):
    """Fixed point on the code of `level` for condition j, the generalisation of harness.run_ego's secant: runs at the
    simplex a0, a0 + FP_STEP_i e_i (a0 = yaw 0, cant 4, rake 0), then Broyden steps from the last simplex point (with
    one unknown: exactly harness's secant from yaw 0 and 2), until a step is below harness.FP_TOL in every unknown
    (converged) or FP_MAX + n_att - 1 runs. run(x, level) -> outputs row. Returns (speed or NaN, a, y, runs)."""
    n, bal = problem.n_att, problem.balanced
    cols, target, box = problem.unknown_cols, problem.balance_targets()[j], problem.box
    x0 = problem.x_default(z)

    def code(a):
        x = x0.copy()
        x[cols] = a
        return run(x, level)

    a0 = pa.ATT_DEFAULT[pa.UNKNOWN_COL[:n]]
    points = [a0] + [a0 + FP_STEP[i] * np.eye(n)[i] for i in range(n)]
    ys = [code(a) for a in points]
    jac = np.column_stack([(ys[i + 1][bal] - ys[0][bal]) / FP_STEP[i] for i in range(n)])
    a, y = points[-1], ys[-1]
    runs, converged = n + 1, False
    while runs < FP_MAX + n - 1:
        r = y[bal] - target
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(jac)):
            break
        try:
            step = -np.linalg.solve(jac, r)
        except np.linalg.LinAlgError:
            break
        if np.all(np.abs(step) < h.FP_TOL):
            converged = True
            break
        y_new = code(a + step)
        runs += 1
        jac = jac + np.outer(y_new[bal] - y[bal] - jac @ step, step) / (step @ step)     # Broyden (good) update
        a, y = a + step, y_new
    ok = converged and np.isfinite(y[0]) and np.all((a >= box[:, 0]) & (a <= box[:, 1]))
    return (tb.V0 + tb.G * y[0] if ok else np.nan), a, y, runs


def chebyshev_nodes(box, degree):
    """((degree+1)^n, n) first-kind Chebyshev nodes of the box (n, 2)."""
    u = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
    grids = np.meshgrid(*[0.5 * (lo + hi) + 0.5 * (hi - lo) * u for lo, hi in box], indexing="ij")
    return np.column_stack([g.ravel() for g in grids])


def chebyshev_basis(a, box, degree):
    """(m, (degree+1)^n) tensor Chebyshev basis at attitudes a (m, n), in the order of chebyshev_nodes."""
    u = 2.0 * (np.atleast_2d(a) - box[:, 0]) / (box[:, 1] - box[:, 0]) - 1.0
    basis = np.ones((len(u), 1))
    for i in range(u.shape[1]):
        basis = np.einsum("mi,mj->mij", basis, cheb.chebvander(u[:, i], degree)).reshape(len(u), -1)
    return basis


def surface_speed(run_batch, problem, z, level, degree=SURFACE_DEGREE):
    """ego1: the code of `level` at the Chebyshev nodes of the attitude box of the section, the interpolant of its
    outputs, the VPP solved on it for every condition. run_batch(x (m, d), level) -> (m, 7). Returns (speed, runs)."""
    box, cols = problem.box, problem.unknown_cols
    nodes = chebyshev_nodes(box, degree)
    x = np.repeat(problem.x_default(z)[None], len(nodes), axis=0)
    x[:, cols] = nodes
    y = run_batch(x, level)
    if not np.all(np.isfinite(y)):
        return np.nan, len(nodes)
    coef = np.linalg.solve(chebyshev_basis(nodes, box, degree), y)
    vpp = AttVpp("nopool", problem)
    vpp.set_foil(lambda xx: chebyshev_basis(np.atleast_2d(xx)[:, cols], box, degree) @ coef, z)
    return float(np.mean([vpp.solve(*c)["speed"] for c in problem.conditions])), len(nodes)


def corrected_speed(run, problem, z, top, base):
    """ego_corr, condition by condition: equilibrium a* on the code of `base` (code_equilibrium), its exact VPP
    sensitivities (implicit function theorem, slopes of the base code by forward differences: n_att runs), one run
    of the `top` code at a*. V = V_base + G (Fx_top - Fx_base) + dV/dB . (B_top - B_base). Returns (speed, runs)."""
    n, bal, cols = problem.n_att, problem.balanced, problem.unknown_cols
    speeds, runs = [], {base: 0, top: 0}
    for j in range(len(problem.targets)):
        v, a, y, r = code_equilibrium(run, problem, z, base, j)
        runs[base] += r
        if not np.isfinite(v):
            speeds.append(np.nan)
            continue
        x = problem.x_default(z)
        x[cols] = a
        slopes = []
        for i in range(n):
            xi = x.copy()
            xi[cols[i]] += FD_STEP
            slopes.append((run(xi, base) - y) / FD_STEP)
        slopes = np.array(slopes)                                     # (n_att, 7)
        d_b = -tb.G * slopes[:, 0] @ np.linalg.inv(slopes[:, bal].T)  # dV/dB
        y_top = run(x, top)
        runs[base] += n
        runs[top] += 1
        # = v + G dFx + dV/dB . dB, with the base fixed point's residual B_base(a*) - T taken out (first order)
        speeds.append(tb.V0 + tb.G * y_top[0] + d_b @ (y_top[bal] - problem.balance_targets()[j]))
    return float(np.mean(speeds)), runs


# --- the EGO arms -------------------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def ego_levels(arm, problem):
    """The code levels of the EGO levels of an arm, and the estimated cost [s] of one speed at each EGO level."""
    c, n, L, costs = len(problem.targets), problem.n_att, problem.n_levels, problem.costs

    def per(level, runs):
        return runs * costs[level - 1]["per_attitude_s"] + costs[level - 1]["per_section_s"]

    nodes = (SURFACE_DEGREE + 1) ** n
    if arm == "ego3_l1":
        return [1], [per(1, c * (n + 2))]
    if arm == "ego1":
        return [1], [per(1, nodes)]
    if arm == "ego1_mf":
        return list(range(1, L + 1)), [per(l, nodes) for l in range(1, L + 1)]
    est = [per(l, c * (n + 2)) for l in range(1, L + 1)]
    if arm == "ego_corr":
        est[-1] = per(L - 1, c * (2 * n + 2)) + per(L, c)
    return list(range(1, L + 1)), est


def ego_start_sizes(problem, est):
    sizes, loop_sizes = [60], loop_start(problem)[0]
    for level in range(2, len(est) + 1):
        c = problem.costs[level - 1]       # the loops' start runs at level >= 2 are on distinct sections
        budget = loop_sizes[level - 1] * (c["per_attitude_s"] + c["per_section_s"])
        sizes.append(max(2, int(round(budget / est[level - 1]))))
    return sizes


def run_ego_arm(arm, problem, seed, budget_s, n_threads=1, max_evals=EGO_MAX_EVALS):
    """One EGO arm (module docstring) with mfego unchanged (as harness.run_ego: MultifidelityModel AR1 co-kriging,
    squared-exponential kernel, MAP; AcquisitionFunction; EGOOptimizer.run). Returned section: the best observation
    at the arm's top EGO level (level 1 for the single-fidelity arms: their own information only)."""
    from src.acquisition import AcquisitionFunction                  # noqa: PLC0415
    from src.data_management import ExperimentData                   # noqa: PLC0415
    from src.kernels import SquaredExponentialKernel                 # noqa: PLC0415
    from src.optimizer import EGOOptimizer                           # noqa: PLC0415
    from src.simulator import BaseSimulator                          # noqa: PLC0415
    from src.surrogate_models import MultifidelityModel              # noqa: PLC0415
    run_log = tb.Run()
    runner = AttRunner(run_log, problem)
    k = problem.k
    code_levels, est = ego_levels(arm, problem)
    n_ego = len(code_levels)
    state = {"tag": "start", "t_loop": None, "inside0": 0.0, "n_evals": 0}
    trace, fp_runs = [], []          # fp_runs: (code level, runs of one condition's fixed point)

    def run(x, level):
        return runner.run_tasks(np.atleast_2d(x), level, tag=state["tag"])[0][0]

    def run_batch(x, level):
        return runner.run_tasks(x, level, tag=state["tag"])[0]

    def speed(z, ego_level):
        level = code_levels[ego_level - 1]
        if arm in ("ego1", "ego1_mf"):
            return surface_speed(run_batch, problem, z, level)[0]
        if arm == "ego_corr" and ego_level == n_ego and n_ego > 1:
            v, runs = corrected_speed(run, problem, z, level, code_levels[-2])
            fp_runs.append(("corr", runs))
            return v
        vs = []
        for j in range(len(problem.targets)):
            v, _, _, r = code_equilibrium(run, problem, z, level, j)
            fp_runs.append((level, r))
            vs.append(v)
        return float(np.mean(vs))

    class Sim(BaseSimulator):
        def evaluate(self, design_point, level):
            if state["t_loop"] is not None:
                data_x, data_y = ego.data.get_training_data(n_ego)
                best = data_x[int(np.argmin(data_y))] if len(data_y) else np.zeros(k)
                code_s, outside_s = h._clock(run_log, runner, state["t_loop"], state["inside0"])
                trace.append({"code_s": code_s, "outside_s": outside_s, "z": np.array(best, dtype=float)})
                if code_s >= budget_s or state["n_evals"] >= max_evals or wall_exceeded():
                    raise _Stop
            state["n_evals"] += 1
            v = speed(np.asarray(design_point, dtype=float), int(level))
            return -v, {"speed": v}                                    # mfego minimises

    bounds = [(-pa.pb.BOX, pa.pb.BOX)] * k
    data = ExperimentData(bounds=bounds, costs=list(est))
    model = MultifidelityModel(l=n_ego, kernel_class=SquaredExponentialKernel, seed=seed, use_map=True)
    feas = (lambda x: problem.contains(x)) if problem.domain else None
    acq = AcquisitionFunction(model=model, data=data, feasibility=feas)
    sim = Sim(num_levels=n_ego)
    ego = EGOOptimizer(data=data, model=model, simulator=sim, acquisition=acq,
                       save_state_path=str(Path(tempfile.mkdtemp(prefix="egoatt_")) / "ego_backup.json"), seed=seed)
    sizes = ego_start_sizes(problem, est)
    t0 = time.perf_counter()
    data.generate_initial_design(sizes, seed=seed, feasibility=feas, oversampling=300)
    for level in range(1, n_ego + 1):
        data.x_dict[level][0] = 0.0
        data.y_dict[level] = np.array([sim.evaluate(x, level)[0] for x in data.x_dict[level]])
        data.metrics_dict[level] = [{} for _ in data.x_dict[level]]
    start = {"code_s": runner.start_s, "wall_s": time.perf_counter() - t0, "sizes": sizes,
             "z": np.unique(np.vstack([data.x_dict[lv] for lv in data.x_dict]), axis=0)}
    state.update(tag="batch_ego", t_loop=time.perf_counter(), inside0=runner.inside_s)
    try:
        ego.run(10 ** 6)
    except _Stop:
        pass
    x_top, y_top = data.get_training_data(n_ego)
    final_z = x_top[int(np.nanargmin(y_top))]
    code_s, outside_s = h._clock(run_log, runner, state["t_loop"], state["inside0"])
    curve = None
    if k == 1:                       # its GP at the top EGO level refitted on all its data, after the clocks
        model.fit(data)
        mean, var, _ = model.predict_batch(CURVE_Z[:, None])
        curve = {"z": CURVE_Z, "speed": -mean, "sigma": np.sqrt(np.maximum(var, 0.0))}
    return {"start": start, "trace": trace, "final": {"code_s": code_s, "outside_s": outside_s, "z": final_z.copy()},
            "n_updates": len(trace), "evaluations": {lv: len(data.y_dict[lv]) for lv in data.y_dict},
            "code_levels": code_levels, "point_costs": est, "fp_runs": fp_runs, "timings": dict(ego.timings),
            "stopped_by_itself": False, "points_z": np.array([q[:k] for q, _ in runner.points]),
            "points_level": np.array([l_ for _, l_ in runner.points]), "points_s": np.array(runner.seconds),
            "model_curve": curve}


def v2_model_curve(loop):
    """K = 1, after the clocks: the speed read on the force model on CURVE_Z (VPP on the model, weighted over the
    conditions) and the loop's announced sigma of the gain over its incumbent (LoopV2.gain_sigmas; 0 at the
    incumbent). No code call."""
    z0 = np.asarray(loop.incumbent, dtype=float)
    _, speed0, att0, grad0 = (a[0] for a in loop.arrays([loop.solve_states([z0])[0]]))
    grid = CURVE_Z[:, None]
    _, speed, att, grad = loop.arrays(loop.solve_states(list(grid)))
    gain, both = loop.gains(speed, speed0)
    sigma = loop.gain_sigmas(grid, np.nan_to_num(att), np.nan_to_num(grad), both, (z0, np.nan_to_num(att0), grad0))
    w = loop.condition_weights * np.isfinite(speed0)
    return {"z": CURVE_Z, "speed": np.nansum(w * speed0) / w.sum() + gain, "sigma": sigma}


# --- one job ------------------------------------------------------------------------------------------------------
def fixed_point_rounds(loop):
    """Rounds of the loop's fixed points (LoopV2 records), per evaluated section."""
    return [s["fixed_point"]["rounds"] for u in getattr(loop, "updates", []) for s in u.get("selected", [])
            if "fixed_point" in s]


def run_job(arm, case, seed, n_att=1, n_cond=None, n_levels=2, cfd_s=None, nl=0.0, budget_s=h.BUDGET_S,
            n_threads=1, results=RESULTS, max_evals=EGO_MAX_EVALS, max_iterations=None,
            max_refit_size=None, max_wall_s=None, base_arm=None, options=None, loop=None):
    """One job (resumable). max_evals: EGO arms' cap on evaluations; max_iterations: v2's cap; max_refit_size:
    the loops' existing option (hyperparameters frozen above that design size); max_wall_s: wall-time cap of the job
    (start design included), the same for every arm: a loop stops after the iteration that crosses it, an EGO arm at
    its next evaluation (ascent has no hook: its jobs last seconds); recorded as stopped_by_wall.
    base_arm, options: a named variant `arm` of a loop arm (v1, v1r, v2) with extra keyword arguments of the loop."""
    base = base_arm or arm
    if options and base not in ("v1", "v1r", "v2"):
        raise ValueError("options exist for the loop arms only")
    cid = pa.case_id(case, n_att, n_cond, n_levels, cfd_s, nl)
    path = Path(results) / arm / cid / f"seed{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    problem = pa.make_att_problem(case, seed, n_att, n_cond, n_levels, cfd_s, nl)
    t0 = time.perf_counter()
    WALL.update(t0=t0, max_s=max_wall_s, hit=False)
    with warnings.catch_warnings(), on_problem(problem):
        warnings.simplefilter("ignore")
        CAPTURED.clear()
        if base == "ascent":
            out = h.run_ascent(problem, seed, 3 * budget_s)
        elif base in ("v1", "v1r", "v2"):
            options = dict(options or {})
            if base == "v2" and n_levels > 2:
                options["polar_levels"] = [l + 1 for l, c in enumerate(problem.costs) if c["per_section_s"] > 0]
            if base == "v2" and max_iterations:
                options["max_iterations"] = max_iterations
            if max_refit_size:              # existing option: hyperparameters frozen above this design size
                options["max_refit_size"] = max_refit_size
            loop_class = None
            if loop:                        # a loop class "module:Class" (a subclass of the arm's loop)
                import importlib                                       # noqa: PLC0415
                module, name = loop.split(":")
                loop_class = getattr(importlib.import_module(module), name)
            out = h.run_loop_arm(base, problem, seed, budget_s, loop_class, options, n_threads)
            out["fp_rounds"] = fixed_point_rounds(CAPTURED.get("loop"))
            if base == "v2" and problem.k == 1 and CAPTURED.get("loop") is not None:
                out["model_curve"] = v2_model_curve(CAPTURED["loop"])
        else:
            out = run_ego_arm(base, problem, seed, budget_s, n_threads, max_evals)
    rec = {"arm": arm, "base_arm": base, "options": options or {}, "loop": loop, "case": case, "case_id": cid, "seed": seed, "n_att": n_att, "n_cond": len(problem.targets),
           "max_evals": max_evals, "max_iterations": max_iterations, "max_refit_size": max_refit_size,
           "max_wall_s": max_wall_s, "stopped_by_wall": WALL["hit"],
           "n_levels": n_levels, "cfd_s": cfd_s, "nl": nl, "budget_s": budget_s, "fingerprint": problem.fingerprint(),
           "costs": problem.costs, "wall_total_s": time.perf_counter() - t0, "omp": os.environ.get("OMP_NUM_THREADS"),
           "loss": problem.loss(out["final"]["z"]), "in_global": bool(problem.in_global_basin(out["final"]["z"])),
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), **out}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rec))
    tmp.replace(path)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", help=f"one of {ARMS}, or any name with --base-arm")
    ap.add_argument("case")
    ap.add_argument("seed", type=int)
    ap.add_argument("--n-att", type=int, default=None, help="default 1 (standard cases: 3)")
    ap.add_argument("--n-cond", type=int, default=None, help="default: the case's (standard cases: 1)")
    ap.add_argument("--levels", type=int, default=2)
    ap.add_argument("--cfd-s", type=float, default=None)
    ap.add_argument("--nl", type=float, default=None, help="default 0 (standard cases: 0.5)")
    ap.add_argument("--budget", type=float, default=h.BUDGET_S)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--max-evals", type=int, default=EGO_MAX_EVALS)
    ap.add_argument("--max-iterations", type=int, default=None)
    ap.add_argument("--max-refit-size", type=int, default=None)
    ap.add_argument("--max-wall-s", type=float, default=None)
    ap.add_argument("--base-arm", choices=ARMS, default=None)
    ap.add_argument("--loop", default=None, help="module:Class of the loop (loop arms; e.g. seq_att:SeqAttLoop)")
    ap.add_argument("--options", default="{}", help="json of extra keyword arguments of a loop arm")
    ap.add_argument("--option", action="append", default=[], help="name=value (json value), repeatable: same as "
                    "--options without quoting")
    a = ap.parse_args()
    std = pa.STD_DEFAULTS if a.case in pa.STD_CASES else {"n_att": 1, "nl": 0.0, "n_cond": None}
    a.n_att = std["n_att"] if a.n_att is None else a.n_att
    a.nl = std["nl"] if a.nl is None else a.nl
    a.n_cond = std["n_cond"] if a.n_cond is None else a.n_cond
    if a.arm not in ARMS and not a.base_arm:
        ap.error(f"unknown arm {a.arm}: give --base-arm")
    options = json.loads(a.options)
    for item in a.option:
        name, value = item.split("=", 1)
        try:
            options[name] = json.loads(value)
        except json.JSONDecodeError:
            options[name] = value
    rec = run_job(a.arm, a.case, a.seed, a.n_att, a.n_cond, a.levels, a.cfd_s, a.nl, a.budget, results=a.results,
                  max_evals=a.max_evals, max_iterations=a.max_iterations, max_refit_size=a.max_refit_size,
                  max_wall_s=a.max_wall_s, base_arm=a.base_arm, options=options, loop=a.loop)
    print(f"{a.arm} {rec['case_id']} seed {a.seed}: loss {rec['loss']:.4f} kt, code {rec['final']['code_s']:.0f} s, "
          f"start {rec['start']['code_s']:.0f} s, outside {rec['final']['outside_s']:.0f} s, "
          f"wall {rec['wall_total_s']:.0f} s")


if __name__ == "__main__":
    main()
