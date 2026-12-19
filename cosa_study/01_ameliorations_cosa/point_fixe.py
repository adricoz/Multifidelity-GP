"""
Fixed point VPP <-> codes for one section, and the reference "by the codes" (lot A of plan_boucle_v2.md, notebook
verifications_boucle_cosa.ipynb). Nothing of COSA is changed: this module only calls it.

Terms
- Response surface of a section z: its 6 efforts (Fx, Fy, Fz, Mx, My, Mz) as a function of the attitude
  a = (cant, rake, yaw). "By the codes": a code run at each of the (n + 1)^3 first-kind Chebyshev nodes of the
  attitude box of the VPP, interpolated by the polynomial of degree n in each angle (src/vpp_exact.fit). The VPP
  solved on it gives the REFERENCE of the section at that level (no model involved).
- Fixed point: (0) solve the VPP on the model -> attitudes a_0 (one per wind condition); (k) run the code at
  (z, a_k), inject the runs into the model, solve again -> a_{k+1}; stop when no attitude moves by more than
  tol_attitude and no speed by more than tol_speed between two solves, or after max_iter rounds of codes.
- Active set of a VPP solution: the unknowns on a bound and the active inequalities (heel cap).
  dof = free unknowns - (6 equations + active inequalities): 0 = the equations alone fix the state; > 0 = the
  speed is a true optimum over dof free directions (it depends on the model's slopes, not only on its values).

Generic part (no cosa import, tested on an analytic case in test_point_fixe.py): FixedPoint, run_fixed_points,
condition_rounds, classify (lot G).
cosa part (cosa imports inside the functions): attitude_grid, code_surface, surface_values, solve_surface (with a
warm start for lot G), VPPSolver.
"""
import time

import numpy as np
from numpy.polynomial import chebyshev as cheb

N_EFFORTS = 6                                    # Fx, Fy, Fz, Mx, My, Mz: what the VPP equations read


# 1/3 ---------------------------------------------------------------------------------------------------------------
# The fixed point (generic)
# -------------------------------------------------------------------------------------------------------------------
class FixedPoint:
    """
    The fixed point of one section on one model (the model is changed in place: give it a copy).

    model: predict(x, level) -> (m, >= n_efforts), add(level, x, y), fit(refit=bool), sizes.
    predict_level: the level whose prediction the VPP reads (None = the top level of the model).
    inject_levels: the code levels run at each equilibrium attitude and injected (nested: level l enters only
    where every lower injected level entered).
    refit: False = conditioning on the new points with the current hyperparameters; True = new hyperparameters.
    """

    def __init__(self, name, model, scores, predict_level, inject_levels, refit=False, max_iter=10,
                 tol_attitude=1e-3, tol_speed=1e-4, n_efforts=N_EFFORTS):
        self.name, self.model = name, model
        self.scores = np.asarray(scores, dtype=float)
        self.predict_level, self.inject_levels = predict_level, tuple(sorted(inject_levels))
        self.refit, self.max_iter = bool(refit), int(max_iter)
        self.tol_attitude, self.tol_speed, self.n_efforts = float(tol_attitude), float(tol_speed), int(n_efforts)
        self.history = []            # one entry per solve; the code round that follows it is stored in it
        self.status = "running"      # running, converged, not converged, cycle, vpp failed
        self.sizes_start = tuple(model.sizes)

    def predict(self, x):
        return self.model.predict(x, level=self.predict_level)

    @property
    def running(self) -> bool:
        return self.status == "running"

    @property
    def n_rounds(self) -> int:
        """Rounds of codes run so far (= solves - 1)."""
        return max(len(self.history) - 1, 0)

    def accept(self, states, solve_s=0.0) -> None:
        """A solve on the current model: one state per condition (success, speed, attitude). Sets the status."""
        success = np.array([bool(s["success"]) for s in states])
        speed = np.array([s["speed"] if s["success"] else np.nan for s in states], dtype=float)
        attitude = np.array([np.asarray(s["attitude"], dtype=float) if s["success"]
                             else np.full(len(np.atleast_1d(states[0]["attitude"])), np.nan) for s in states])
        entry = {"iteration": len(self.history), "states": states, "success": success, "speed": speed,
                 "attitude": attitude, "solve_s": float(solve_s)}
        if self.history:
            previous = self.history[-1]
            entry["move_speed"] = np.abs(speed - previous["speed"])
            entry["move_attitude"] = np.max(np.abs(attitude - previous["attitude"]), axis=1)
            # converged: the same conditions solved as before (a condition without equilibrium is reported by
            # its state, it does not keep the others running) and none of them moves any more
            same = np.array_equal(success, previous["success"])
            if same and success.any() and np.all(entry["move_attitude"][success] < self.tol_attitude) \
                    and np.all(entry["move_speed"][success] < self.tol_speed):
                self.status = "converged"
            elif self.n_rounds + 1 >= self.max_iter:
                self.status = "not converged"
                if len(self.history) >= 2:           # period 2: back where it was two solves ago
                    back = np.nanmax(np.abs(attitude - self.history[-2]["attitude"]))
                    if back < 0.1 * np.nanmax(entry["move_attitude"]):
                        self.status = "cycle"
        if not success.any():
            self.status = "vpp failed"
        self.history.append(entry)

    def points(self) -> np.ndarray:
        """Inputs (m, d) of the next code round: the section at the attitudes of the solved conditions."""
        entry = self.history[-1]
        attitude = entry["attitude"][entry["success"]]
        return np.column_stack([np.repeat(self.scores[None], len(attitude), axis=0), attitude])

    def inject(self, x, outputs, code_s) -> None:
        """outputs {level: (m, n_out)} and code_s {level: (m,) seconds} of the runs at x. Records the
        model-minus-code gap BEFORE injection, injects (nested), then fits (conditioning or refit)."""
        entry, n = self.history[-1], self.n_efforts
        entry.update(x=x, y={l: np.asarray(y, dtype=float) for l, y in outputs.items()},
                     code_s={l: np.asarray(s, dtype=float) for l, s in code_s.items()}, gap={}, injected={})
        for level in self.inject_levels:
            entry["gap"][level] = self.model.predict(x, level=level)[:, :n] - outputs[level][:, :n]
        entered = np.ones(len(x), dtype=bool)
        for level in self.inject_levels:
            entered &= np.all(np.isfinite(outputs[level]), axis=1)     # a failed run: NaN row
            if entered.any():
                self.model.add(level, x[entered], outputs[level][entered])
            entry["injected"][level] = int(entered.sum())
        start = time.perf_counter()
        self.model.fit(refit=self.refit)
        entry["fit_s"] = time.perf_counter() - start

    def record(self) -> dict:
        """Everything but the model (what the notebook keeps)."""
        return {"name": self.name, "scores": self.scores, "predict_level": self.predict_level,
                "inject_levels": self.inject_levels, "refit": self.refit, "status": self.status,
                "n_rounds": self.n_rounds, "history": self.history, "sizes_start": self.sizes_start,
                "sizes_end": tuple(self.model.sizes), "tol_attitude": self.tol_attitude,
                "tol_speed": self.tol_speed, "max_iter": self.max_iter}


def condition_rounds(record) -> dict:
    """Per condition of a fixed-point record (lot G): "rounds" = the code rounds after which the condition no longer
    changes (from that solve on: same success as the solve before and, when solved, moves below the tolerances),
    None if it still changes at the last solve; "set_changes" = solves whose success or active set (bounds +
    inequalities) differs from the solve before; "success_flips" = solves whose success differs."""
    history = record["history"]
    n = len(history[0]["states"])
    still = np.ones((len(history), n), dtype=bool)          # still[j, c]: solve j did not change condition c
    changes, flips = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for j in range(1, len(history)):
        before, after = history[j - 1], history[j]
        flip = before["success"] != after["success"]
        moved = after["success"] & ~flip & ((np.nan_to_num(after["move_attitude"], nan=np.inf) >= record["tol_attitude"])
                                             | (np.nan_to_num(after["move_speed"], nan=np.inf) >= record["tol_speed"]))
        still[j] = ~flip & ~moved
        flips += flip
        for c in range(n):
            sets = [tuple(h["states"][c].get("active_bounds", [])) + tuple(h["states"][c].get("active_inequalities", []))
                    for h in (before, after)]
            changes[c] += bool(flip[c] or sets[0] != sets[1])
    rounds = []
    for c in range(n):
        if len(history) < 2 or not still[-1, c]:
            rounds.append(None)
            continue
        k = len(history) - 1
        while k > 1 and still[k - 1, c]:
            k -= 1
        rounds.append(k)
    return {"rounds": rounds, "set_changes": changes, "success_flips": flips}


def run_fixed_points(fixed_points, solve_many, run_codes, log=print) -> list:
    """
    Runs fixed points side by side: at each round, one solve per running fixed point, then the code runs of all
    of them in one batch per level, then the injections.
    solve_many([(predict, scores)]) -> [states]; run_codes(x (m, d), level) -> (y (m, n_out), seconds (m,)).
    Returns the records (FixedPoint.record).
    """
    def solve(group):
        start = time.perf_counter()
        results = solve_many([(fp.predict, fp.scores) for fp in group])
        share = (time.perf_counter() - start) / max(len(group), 1)
        for fp, states in zip(group, results):
            fp.accept(states, share)

    solve([fp for fp in fixed_points if not fp.history])
    while True:
        active = [fp for fp in fixed_points if fp.running]
        if not active:
            break
        points = [fp.points() for fp in active]
        outputs, seconds = [{} for _ in active], [{} for _ in active]
        for level in sorted({l for fp in active for l in fp.inject_levels}):
            members = [i for i, fp in enumerate(active) if level in fp.inject_levels]
            y, s = run_codes(np.vstack([points[i] for i in members]), level)
            cuts = np.cumsum([len(points[i]) for i in members])[:-1]
            for i, y_i, s_i in zip(members, np.split(y, cuts), np.split(np.asarray(s), cuts)):
                outputs[i][level], seconds[i][level] = y_i, s_i
        for fp, x, y, s in zip(active, points, outputs, seconds):
            fp.inject(x, y, s)
        solve(active)
        done = sum(not fp.running for fp in fixed_points)
        log(f"round done: {len(active)} fixed points were running, {done}/{len(fixed_points)} finished")
    return [fp.record() for fp in fixed_points]


# 2/3 ---------------------------------------------------------------------------------------------------------------
# The reference by the codes (cosa)
# -------------------------------------------------------------------------------------------------------------------
def attitude_grid(box, degree) -> np.ndarray:
    """((degree + 1)^3, 3) first-kind Chebyshev nodes of the attitude box (the rows of box (>= 3, 2) for cant,
    rake, yaw), in the order of src/vpp_exact.grid_points (rigid: one speed node, unused)."""
    from src.vpp_exact import grid_points  # noqa: PLC0415
    box = np.asarray(box, dtype=float)
    return grid_points(np.vstack([box[:3], [[0.0, 1.0]]]), int(degree), 0)[:, :3]


def code_surface(run_codes, scores, level, box, degree) -> dict:
    """The code of `level` at every node of the attitude grid of a section, and the interpolating polynomial:
    coefficients (n+1, n+1, n+1, 1, 6) in the layout of src/vpp_exact (None when a run failed)."""
    from src.vpp_exact import fit  # noqa: PLC0415
    n = int(degree)
    attitudes = attitude_grid(box, n)
    x = np.column_stack([np.repeat(np.atleast_2d(scores), len(attitudes), axis=0), attitudes])
    y, seconds = run_codes(x, level)
    ok = np.all(np.isfinite(y[:, :N_EFFORTS]), axis=1)
    coefficients = fit(y[:, :N_EFFORTS].reshape(n + 1, n + 1, n + 1, 1, N_EFFORTS)) if ok.all() else None
    return {"level": level, "degree": n, "x": x, "y": y, "seconds": np.asarray(seconds, dtype=float),
            "n_failed": int((~ok).sum()), "coefficients": coefficients}


def surface_values(coefficients, box, attitudes) -> np.ndarray:
    """Values (m, n_out) of a rigid surface tensor (n+1, n+1, n+1, 1, n_out) at attitudes (m, 3)."""
    box = np.asarray(box, dtype=float)[:3]
    u = 2.0 * (np.atleast_2d(attitudes) - box[:, 0]) / (box[:, 1] - box[:, 0]) - 1.0
    return np.column_stack([cheb.chebval3d(u[:, 0], u[:, 1], u[:, 2], coefficients[:, :, :, 0, k])
                            for k in range(coefficients.shape[-1])])


# 3/3 ---------------------------------------------------------------------------------------------------------------
# The VPP on a surface (cosa / MDS)
# -------------------------------------------------------------------------------------------------------------------
def active_set(row, x, lb, ub, names) -> dict:
    """Bounds reached (MDS's rule of SymSolver.multipliers: within 1e-6 of the span), active inequalities (the
    mu_ineq of the row) and dof = free unknowns - 6 equations - active inequalities (None if not solved)."""
    x = np.asarray(x, dtype=float)
    if row is None or not row.get("converged", False) or not np.all(np.isfinite(x)):
        return {"active_bounds": [], "active_inequalities": [], "dof": None}
    span = np.maximum(1.0, np.abs(ub - lb))
    low, high = np.abs(x - lb) < 1e-6 * span, np.abs(x - ub) < 1e-6 * span
    bounds = [f"{n.split(' [')[0]} {'low' if lo else 'high'}" for n, lo, hi in zip(names, low, high) if lo or hi]
    inequalities = sorted(row.get("mu_ineq", {}))
    dof = int((~(low | high)).sum()) - N_EFFORTS - len(inequalities)
    return {"active_bounds": bounds, "active_inequalities": inequalities, "dof": dof}


# what fixes a VPP state (lot G), first match wins: "no equilibrium" (not solved), "free unknown" (dof > 0),
# "attitude bound" (cant, rake or yaw on the box: heel, trim, leeway of the solver, vpp_v3.SectionVPP.attitude),
# "speed bound", "other bound" (any bound but Flat high: rudder, displacement, flat low), "heel cap" (active
# inequality), "fast" (speed above `fast` kt, nothing bounded but the flat), "normal" (Flat high only)
CLASSES = ("no equilibrium", "free unknown", "attitude bound", "speed bound", "other bound", "heel cap", "fast",
           "normal")
ATTITUDE_UNKNOWNS = ("Heel", "Trim", "Leeway")


def classify(state, fast=20.0) -> str:
    """The class (CLASSES) of a state of solve_surface."""
    if not state["success"]:
        return "no equilibrium"
    if (state["dof"] or 0) > 0:
        return "free unknown"
    bounds = state["active_bounds"]
    names = [b.rsplit(" ", 1)[0] for b in bounds]
    if any(n in ATTITUDE_UNKNOWNS for n in names):
        return "attitude bound"
    if "Speed" in names:
        return "speed bound"
    if any(b != "Flat high" for b in bounds):
        return "other bound"
    if state["active_inequalities"]:
        return "heel cap"
    return "fast" if state["speed"] > fast else "normal"


def solve_surface(vpp, coefficients, conditions, with_gradient=False, warm=None) -> list:
    """The states of ExactVPP.solve_section (same build, same solve, same state dict) for a coefficient tensor,
    plus "attitude" (cant, rake, yaw) and the active set of each solution; with_gradient: "gradient" dV/dC (6,)
    [kt per unit coefficient], as ExactVPP.solve_section(with_gradient=True).
    warm: None, or one start per condition (the 7 unknowns of a state, or None = the cold start): a solve from
    that start only, without MDS's second chance from the construction state (lot G: is a given state an
    equilibrium of this surface?)."""
    from src.vpp_exact import SOLVE_VARS, ExactVPP  # noqa: PLC0415
    section = vpp.build(coefficients)
    lb, ub = np.asarray(section.sv.lb, dtype=float), np.asarray(section.sv.ub, dtype=float)
    upper = float(ub[0])
    tolerance = 1e-6 * max(1.0, upper - float(lb[0]))                  # as ExactVPP.solve_section
    states = []
    for i, (twa, tws) in enumerate(conditions):
        start = time.perf_counter()
        try:
            if warm is not None and warm[i] is not None:
                section.sv.reset_state()
                row, error = section.sv.solve(float(twa), float(tws), np.asarray(warm[i], dtype=float), retry=False), None
            else:
                row, error = section.solve(twa, tws), None
        except Exception as exc:  # pylint: disable=broad-except
            row, error = None, repr(exc)
        state = ExactVPP._state(section, row, twa, tws, upper, tolerance)  # pylint: disable=protected-access
        state["time_s"] = time.perf_counter() - start
        if error:
            state["error"] = error
        state["attitude"] = np.array([state["Cant_Eff"], state["Rake_Eff"], state["Yaw_Eff"]])
        state.update(active_set(row, state["unknowns"], lb, ub, SOLVE_VARS))
        if with_gradient:
            state["gradient"] = (np.asarray(section.gradient(row, twa, tws)[0], dtype=float) if state["success"]
                                 else np.full(N_EFFORTS, np.nan))
        states.append(state)
    return states


_WORKER = {}


def _init_worker(work_dir, degree):
    from src.vpp_exact import ExactVPP  # noqa: PLC0415
    _WORKER["vpp"] = ExactVPP(None, work_dir, degree=degree)


def _solve_task(task):
    return solve_surface(_WORKER["vpp"], *task)


class VPPSolver:
    """The rigid ExactVPP (fsi None) of COSA: the model surfaces are built in this process (the model stays
    here), the solves run in n_workers processes (one MDS each; 0 or 1 = in this process)."""

    def __init__(self, work_dir, conditions, n_workers=0, degree=10):
        from src.vpp_exact import ExactVPP  # noqa: PLC0415
        from src.vpp_optimize import _process_pool  # noqa: PLC0415  (one BLAS thread per worker)
        self.vpp = ExactVPP(None, work_dir, degree=degree)
        self.box, self.conditions = self.vpp.box, list(conditions)
        self.pool = _process_pool(n_workers, _init_worker, (str(work_dir), degree)) if n_workers > 1 else None

    def surface(self, predict, scores) -> np.ndarray:
        return self.vpp.surface(predict, scores, 1.0)                   # rigid: no stiffness ratio

    def solve_coefficients(self, tensors, with_gradient=False) -> list:
        tasks = [(c, self.conditions, with_gradient) for c in tensors]
        if self.pool is None:
            return [_solve_task_local(self.vpp, task) for task in tasks]
        return list(self.pool.map(_solve_task, tasks))

    def solve_many(self, pairs) -> list:
        return self.solve_coefficients([self.surface(predict, scores) for predict, scores in pairs])

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


def _solve_task_local(vpp, task):
    return solve_surface(vpp, *task)
