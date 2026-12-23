"""
Reference methods of the section search on the REAL codes, in the conditions of the loops (scripts/run_real_ego.py):
the speed of a section at a code level as a black box, and mfego's EGO on it. Nothing of COSA, mfego or the VPP is
changed: this module only calls them.

Speed of section z at level l (SpeedOracle.speeds, several sections side by side):
  - "fixed": the fixed point VPP <-> codes of point_fixe.py on the run's effort model (one co-kriging per effort, the
    loops' TorsorCoKriging, fed by every code run of the run): VPP solved on the model's level-l mean, codes of levels
    1..l at the equilibrium attitudes, injection (conditioning), again until no attitude / speed moves (loop v2's
    tolerances and max rounds). Speed = condition-weighted mean of the last solve (NaN if a condition is unsolved).
  - "corrected" (top level L only): the level L-1 fixed point, then ONE level-L run per condition at its equilibrium
    a*, and the first-order correction of correction_niveau.py: V = V_{L-1} + g . (F_L(a*) - M_{L-1}(a*)), g = exact
    dV/dC of the VPP at a* (the gradient of the solve), M_{L-1} = the model surface the VPP was solved on.
    These level-L runs do not enter the model.
Failures: at a polar level the first run of a section is its probe (LoopV2.run_codes); a failed probe closes that
level and the levels above for the section. A fixed point that has not converged within its rounds (status "not
converged", "cycle", "vpp failed") is a failure at its level too (no speed kept, never a silent value). The speed at
the failed level is NaN, and the oracle returns as "fallback" the speed at the highest level below (already computed
for "corrected", one more fixed point for "fixed"), when that one converged.

EGO (run_ego): mfego's EGOOptimizer.run with its own AcquisitionFunction and MultifidelityModel, unchanged (as
cosa_study/01_ameliorations_cosa/banc_attitudes/banc.run_ego_arm): inputs = the k scores in the score box, known
constraint = the admissible domain (LoopV2.admissible), output = - speed (mfego minimises). A NaN output is stored by
mfego as a failed point (excluded from its GPs, never asked again); a level-l failure adds the fallback speed as an
observation of its level through ExperimentData.add_observation (public API), when the point is new at that level.
Returned section: the best observation at the top EGO level.

ego1 (GridSpeedOracle): the speed of section z at level l = the codes of level l at EVERY node of the attitude grid of
z, their interpolating surface and the exact VPP on it at every condition, as the judge does (carte_verite.TruthMap
with point_fixe.attitude_grid / code_surface / VPPSolver.solve_coefficients): no effort model at all. Same failure
rules (failed probe closes the level and above; failed runs or a condition without equilibrium = failure at the level,
fallback = the level below), same EGO (run_ego).
"""
import functools
import time

import numpy as np

from src.loop_v2 import _DeferredFit, FixedPoint, run_fixed_points
from src.vpp_optimize import _worker_model
import point_fixe as pf  # noqa: E402  (study folder, put on sys.path by src.loop_v2)

N_EFFORTS = 6


def _exact_task_level(task):
    """VPP worker (vpp_optimize.VPPPool): the states of a section solved on the published model's level `level`."""
    path, version, scores, ratio, conditions, with_gradient, level = task
    vpp, predict = _worker_model(path, version)
    return vpp.solve_section(functools.partial(predict, level=level), scores, ratio, conditions,
                             with_gradient=with_gradient)


class _ClosableFixedPoint(FixedPoint):
    """A fixed point that stops as soon as its section's level is closed by a failed probe."""
    closed = staticmethod(lambda: False)

    @property
    def running(self) -> bool:
        return self.status == "running" and not self.closed()


class SpeedOracle:
    """Speeds of sections at code levels (module docstring) on a LoopV2 (its model, codes with the probe rule,
    VPP pool, records). top_mode: "fixed" or "corrected" for the top level."""

    def __init__(self, loop, top_mode="fixed", log=print):
        if top_mode not in ("fixed", "corrected"):
            raise ValueError(f"top_mode {top_mode!r}")
        self.loop, self.top_mode, self.log = loop, top_mode, log
        self.n_levels = loop.surrogate.n_levels
        self.weights = np.asarray(loop.condition_weights, dtype=float)
        self.weights = self.weights / self.weights.sum()             # a weighted MEAN whatever the profile's scale
        self.n_batches = 0

    # --- pieces -------------------------------------------------------------------------------------------------------
    def solve(self, sections, level) -> list:
        """States [section][condition] on the model's level-`level` mean, with "gradient" and "attitude"."""
        loop = self.loop
        if loop.pending_fit:
            loop.fit_now()
        start = time.perf_counter()
        sections = [np.asarray(z, dtype=float) for z in sections]
        ratios = loop.problem.stiffness_ratios(np.array(sections))
        if loop.vpp_pool is not None:
            tasks = [(loop.vpp_pool.path, loop.vpp_pool.version, z, float(r), list(loop.conditions), True, int(level))
                     for z, r in zip(sections, ratios)]
            out = list(loop.vpp_pool.pool.map(_exact_task_level, tasks))
        else:
            predict = functools.partial(loop.surrogate.predict, level=int(level))
            out = [loop.vpp.solve_section(predict, z, float(r), loop.conditions, with_gradient=True)
                   for z, r in zip(sections, ratios)]
        for states in out:
            for s in states:
                s["attitude"] = np.array([s["Cant_Eff"], s["Rake_Eff"], s["Yaw_Eff"]], dtype=float)
        loop._clock("vpp", start)                                   # pylint: disable=protected-access
        return out

    def weighted(self, speeds) -> float:
        """Condition-weighted mean; NaN if any condition has no speed."""
        speeds = np.asarray(speeds, dtype=float)
        return float(self.weights @ speeds) if np.all(np.isfinite(speeds)) else np.nan

    def closed(self, z, level) -> bool:
        return self.loop.failed_from(z) <= level

    def fixed_points(self, sections, level) -> list:
        """Fixed points of the sections at `level` side by side; one result dict per section."""
        loop = self.loop
        self.n_batches += 1
        loop.tag = f"b{self.n_batches}_fp{level}"
        fps = []
        for i, z in enumerate(sections):
            fp = _ClosableFixedPoint(f"fp{level}_{i}", _DeferredFit(loop), z, level, range(1, level + 1),
                                     refit=False, **loop.fp_options)
            fp.closed = functools.partial(self.closed, np.asarray(z, dtype=float), level)
            fps.append(fp)
        records = run_fixed_points(fps, lambda pairs: self.solve([s for _, s in pairs], level), loop.run_codes,
                                   log=lambda m: loop.run.log(f"{loop.tag}: {m}"))
        if loop.pending_fit:
            loop.fit_now()
        out = []
        for z, r in zip(sections, records):
            last = r["history"][-1]
            closed = self.closed(z, level)
            # a fixed point that did not converge is a failure at its level, as a failed code (no speed kept)
            # nor is a converged one with a condition left without equilibrium (FixedPoint.accept lets it converge):
            # same rule as GridSpeedOracle, so that the level below is asked as a fallback
            no_equilibrium = not closed and r["status"] == "converged" and not np.all(np.isfinite(last["speed"]))
            failed = closed or r["status"] != "converged" or no_equilibrium
            out.append({"level": level, "speed": np.nan if failed else self.weighted(last["speed"]),
                        "status": "level failed" if closed else "no equilibrium" if no_equilibrium else r["status"],
                        "rounds": r["n_rounds"],
                        "states": last["states"],
                        "failed_level": loop.failed_from(z) if closed else (level if failed else None),
                        "fallback": None})
        return out

    def corrections(self, sections, base) -> list:
        """The top-level corrected speeds (module docstring) from the base-level results of the sections."""
        loop, top = self.loop, self.n_levels
        rows, owner = [], []
        for i, (z, b) in enumerate(zip(sections, base)):
            if np.isfinite(b["speed"]):
                for s in b["states"]:
                    rows.append(np.concatenate([z, s["attitude"]]))
                    owner.append(i)
        out = [{"level": top, "speed": np.nan, "status": "base failed", "rounds": b["rounds"], "failed_level": None,
                "fallback": None, "base_speed": b["speed"]} for b in base]
        if not rows:
            return out
        x, owner = np.array(rows), np.array(owner)
        loop.tag = f"b{self.n_batches}_corr{top}"
        y, _ = loop.run_codes(x, top)
        m = loop.surrogate.predict(x, level=top - 1)[:, :N_EFFORTS]
        for i in np.unique(owner):
            rows_i = owner == i
            states = base[i]["states"]
            g = np.array([s["gradient"] for s in states], dtype=float)
            d = y[rows_i, :N_EFFORTS] - m[rows_i]
            speeds = np.array([s["speed"] for s in states], dtype=float) + np.einsum("ck,ck->c", g, d)
            failed = self.closed(sections[i], top)
            out[i].update(speed=np.nan if failed else self.weighted(speeds),
                          status="level failed" if failed else base[i]["status"],
                          failed_level=loop.failed_from(sections[i]) if failed else None)
        return out

    # --- the oracle ---------------------------------------------------------------------------------------------------
    def speeds(self, sections, level) -> list:
        """Speeds of the sections at `level` (1..L), with the fallback of a failed level."""
        sections = [np.asarray(z, dtype=float) for z in sections]
        if level == self.n_levels and self.top_mode == "corrected" and level > 1:
            base = self.fixed_points(sections, level - 1)
            out = self.corrections(sections, base)
            for o, b in zip(out, base):
                if o["failed_level"] is not None and np.isfinite(b["speed"]):
                    o["fallback"] = (level - 1, b["speed"])
            return out
        out = self.fixed_points(sections, level)
        lower = {}                                                  # fallback level -> indices
        for i, o in enumerate(out):
            if o["failed_level"] is not None and o["failed_level"] > 1:
                lower.setdefault(o["failed_level"] - 1, []).append(i)
        for fb_level, indices in sorted(lower.items()):
            for i, r in zip(indices, self.fixed_points([sections[i] for i in indices], fb_level)):
                if np.isfinite(r["speed"]):
                    out[i]["fallback"] = (fb_level, r["speed"])
        return out


class GridSpeedOracle:
    """
    ego1 speeds (module docstring), same interface as SpeedOracle.speeds. Levels are independent: a level-l speed
    runs the grid at level l only. At a polar level (default: every level above 1) the first grid node of a section
    is its probe, run alone first (it pays the polar); a failed probe closes that level and the levels above for the
    section and the other nodes are not run (carte_verite's rule). Results are cached per (section, level).
    run_codes(x (m, k + 3), level) -> (y (m, >= 6) NaN rows = failed, seconds (m,)); solve(tensors) -> one list of
    states (one per condition, point_fixe.solve_surface) per tensor; box: the VPP's attitude box (>= 3, 2).
    """

    def __init__(self, run_codes, solve, box, degree, weights, n_levels, polar_levels=None, log=print):
        self.run_codes, self.solve, self.log = run_codes, solve, log
        self.box, self.degree = np.asarray(box, dtype=float), int(degree)
        self.grid = pf.attitude_grid(self.box, self.degree)
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.n_levels = int(n_levels)
        self.polar_levels = set(range(2, self.n_levels + 1) if polar_levels is None else polar_levels)
        self.done, self.closed_from, self.records = {}, {}, []
        self.vpp_s = 0.0

    @staticmethod
    def key(z) -> tuple:
        return tuple(np.round(np.asarray(z, dtype=float), 12))

    def failed_from(self, z) -> int:
        return self.closed_from.get(self.key(z), self.n_levels + 1)

    def _grid_runs(self, sections, level) -> list:
        """(y (n_grid, m), seconds (n_grid,)) of the open sections' grids, None for a closed section or failed probe."""
        def points(z, nodes):
            return np.column_stack([np.repeat(z[None], len(nodes), axis=0), nodes])

        out = [None] * len(sections)
        todo = [i for i, z in enumerate(sections) if self.failed_from(z) > level]
        heads = {}
        if level in self.polar_levels and todo:
            y, s = self.run_codes(np.vstack([points(sections[i], self.grid[:1]) for i in todo]), level)
            for j, i in enumerate(todo):
                heads[i] = (y[j:j + 1], np.asarray(s, dtype=float)[j:j + 1])
                if not np.all(np.isfinite(y[j, :N_EFFORTS])):
                    self.closed_from[self.key(sections[i])] = level
                    self.log(f"ego1: level-{level} probe of a section failed: level {level} and up closed for it")
            todo = [i for i in todo if self.failed_from(sections[i]) > level]
        nodes = self.grid[1:] if level in self.polar_levels else self.grid
        if todo:
            y, s = self.run_codes(np.vstack([points(sections[i], nodes) for i in todo]), level)
            for j, i in enumerate(todo):
                rows = slice(j * len(nodes), (j + 1) * len(nodes))
                y_i, s_i = y[rows], np.asarray(s, dtype=float)[rows]
                if i in heads:
                    y_i, s_i = np.vstack([heads[i][0], y_i]), np.concatenate([heads[i][1], s_i])
                out[i] = (y_i, s_i)
        return out, heads

    def _compute(self, sections, level) -> list:
        runs, heads = self._grid_runs(sections, level)
        out, surfaces = [], {}
        for i, (z, r) in enumerate(zip(sections, runs)):
            res = {"level": level, "speed": np.nan, "status": "ok", "rounds": None, "failed_level": None,
                   "fallback": None, "speeds": [np.nan] * len(self.weights), "code_s": 0.0, "n_runs": 0,
                   "n_failed_runs": 0}
            if r is None:
                closed = self.failed_from(z)
                res.update(status="probe failed" if i in heads else "level failed", failed_level=closed)
                if i in heads:
                    res.update(code_s=float(heads[i][1].sum()), n_runs=1, n_failed_runs=1)
            else:
                y, s = r
                surface = pf.code_surface(lambda _x, _level, y=y, s=s: (y, s), z, level, self.box, self.degree)
                res.update(code_s=float(np.nansum(s)), n_runs=int(len(y)), n_failed_runs=surface["n_failed"])
                if surface["coefficients"] is None:
                    res.update(status="runs failed", failed_level=level)
                else:
                    surfaces[i] = surface["coefficients"]
            out.append(res)
        if surfaces:
            start = time.perf_counter()
            states = self.solve(list(surfaces.values()))
            self.vpp_s += time.perf_counter() - start
            for i, st in zip(surfaces, states):
                ok = np.array([bool(s["success"]) for s in st])
                speeds = np.array([s["speed"] if s["success"] else np.nan for s in st], dtype=float)
                out[i]["speeds"] = speeds.tolist()
                if ok.all() and np.all(np.isfinite(speeds)):
                    out[i]["speed"] = float(self.weights @ speeds)
                else:                              # a condition without equilibrium: no weighted mean
                    out[i].update(status=f"no equilibrium at {int((~ok).sum())} condition(s)", failed_level=level)
        for z, res in zip(sections, out):
            self.records.append({"level": level, **{key: res[key] for key in ("speed", "status", "code_s", "n_runs",
                                                                              "n_failed_runs")},
                                 **{f"v{c}": v for c, v in enumerate(res["speeds"])},
                                 **{f"z{j}": v for j, v in enumerate(z)}})
        return out

    def speeds(self, sections, level) -> list:
        """Speeds of the sections at `level` (1..L), with the fallback of a failed level (SpeedOracle.speeds)."""
        sections = [np.asarray(z, dtype=float) for z in sections]
        todo = [i for i, z in enumerate(sections) if (self.key(z), level) not in self.done]
        for i, res in zip(todo, self._compute([sections[i] for i in todo], level)):
            self.done[(self.key(sections[i]), level)] = res
        out = [self.done[(self.key(z), level)] for z in sections]
        lower = {}                                                  # fallback level -> indices
        for i, o in enumerate(out):
            if o["failed_level"] is not None and min(o["failed_level"], level) > 1 and o["fallback"] is None:
                lower.setdefault(min(o["failed_level"], level) - 1, []).append(i)
        for fb_level, indices in sorted(lower.items()):
            for i, r in zip(indices, self.speeds([sections[i] for i in indices], fb_level)):
                if np.isfinite(r["speed"]):
                    out[i]["fallback"] = (fb_level, r["speed"])
        return out


class ModelSpeedOracle:
    """
    ego2 speeds (scripts/run_real_ego.py --method ego2 / ego2_import): the exact VPP solved on a FIXED force model
    (its top-level mean), at every condition, no code call. One speed level. A condition without equilibrium on the
    model leaves the weighted mean undefined: a failed evaluation (NaN, no fallback: there is no level below).
    vpp: vpp_exact.ExactVPP (rigid); predict(x) -> (m, >= 6); ratios(z (n, k)) -> stiffness ratios (n,).
    """

    def __init__(self, vpp, predict, conditions, weights, ratios):
        self.vpp, self.predict, self.conditions, self.ratios = vpp, predict, list(conditions), ratios
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.vpp_s, self.records = 0.0, []

    def speeds(self, sections, level=1) -> list:
        if level != 1:
            raise ValueError("ego2: one speed level (the fixed model's top level)")
        sections = [np.asarray(z, dtype=float) for z in sections]
        out = []
        for z, r in zip(sections, self.ratios(np.array(sections))):
            start = time.perf_counter()
            states = self.vpp.solve_section(self.predict, z, float(r), self.conditions)
            self.vpp_s += time.perf_counter() - start
            ok = np.array([bool(s["success"]) for s in states])
            speeds = np.array([s["speed"] if s["success"] else np.nan for s in states], dtype=float)
            good = bool(ok.all() and np.all(np.isfinite(speeds)))
            out.append({"level": 1, "speed": float(self.weights @ speeds) if good else np.nan,
                        "status": "ok" if good else f"no equilibrium at {int((~ok).sum())} condition(s)",
                        "rounds": None, "failed_level": None if good else 1, "fallback": None,
                        "speeds": speeds.tolist()})
            self.records.append({"speed": out[-1]["speed"], "status": out[-1]["status"],
                                 **{f"v{c}": v for c, v in enumerate(speeds)}, **{f"z{j}": v for j, v in enumerate(z)}})
        return out


# --- EGO ---------------------------------------------------------------------------------------------------------------
class Stop(Exception):
    """Raised by the simulator when the budget, the wall limit or the evaluation cap is reached."""


class Clock:
    """Code time per level (the runner's recorded run times), wall time, wall time inside the code calls."""

    def __init__(self, runner, run, codes_wall):
        self.runner, self.run, self.codes_wall = runner, run, codes_wall     # codes_wall() -> s inside code calls

    def code(self) -> dict:
        return {int(level): float(s) for level, s in self.runner.time.items()}

    def row(self) -> dict:
        code = self.code()
        wall = self.run.elapsed()
        return {**{f"code_s_l{level}": s for level, s in code.items()}, "code_s": sum(code.values()),
                "wall_s": wall, "outside_s": wall - self.codes_wall()}


def run_ego(oracle, bounds, feasibility, start_scores, sizes, speed_costs, clock, budget_s, wall_limit_s,
            seed=0, max_evals=10 ** 6, state_path=None, refit=None, log=print, on_trace=None, merit_tol=None):
    """
    merit_tol: also stop when the largest merit mfego's acquisition finds (its EGOOptimizer.ask: augmented EI x cost
    and information ratios; for one level about the augmented EI, in the output's unit) is below merit_tol
    (stopped_by "merit"; the point it proposed is not evaluated).
    mfego's EGO on the oracle's speeds (module docstring). sizes: start design per EGO level (mfego's
    generate_initial_design, known constraint, oversampling 300; its first point replaced by start_scores at every
    level); each level of the design is computed side by side. speed_costs: mfego's cost of one speed per level.
    Stops at the first evaluation asked once clock code time >= budget_s, wall >= wall_limit_s or max_evals reached.
    refit(): called before every evaluation (the effort model's refit schedule). on_trace(row): every record.
    Returns {"best": scores, "best_speed", "trace", "ego": EGOOptimizer, "results": per evaluation}.
    """
    from src.acquisition import AcquisitionFunction                  # noqa: PLC0415  (mfego)
    from src.data_management import ExperimentData                   # noqa: PLC0415
    from src.kernels import SquaredExponentialKernel                 # noqa: PLC0415
    from src.optimizer import EGOOptimizer                           # noqa: PLC0415
    from src.simulator import BaseSimulator                          # noqa: PLC0415
    from src.surrogate_models import MultifidelityModel              # noqa: PLC0415
    n_levels = len(sizes)
    start_scores = np.asarray(start_scores, dtype=float)
    trace, results = [], []
    state = {"n": 0, "stop": "end of the search"}

    def best_so_far():
        x, y = data.get_training_data(n_levels) if len(data.y_dict.get(n_levels, [])) else (np.zeros((0, 1)), [])
        if len(y):
            i = int(np.argmin(y))
            return np.array(x[i], dtype=float), -float(y[i])
        return start_scores.copy(), np.nan

    def record(phase, level, result=None, n_sections=1):
        best, best_speed = best_so_far()
        row = {"evaluation": state["n"], "phase": phase, "level": level, "n_sections": n_sections, **clock.row(),
               "ego_fit_s": ego.timings["model_fit"], "ego_acquisition_s": ego.timings["acquisition"],
               "best_speed": best_speed, **{f"best_z{j}": v for j, v in enumerate(best)}}
        if result is not None:
            row.update(speed=result["speed"], status=result["status"], rounds=result["rounds"],
                       failed_level=result["failed_level"],
                       fallback_level=result["fallback"][0] if result["fallback"] else None,
                       fallback_speed=result["fallback"][1] if result["fallback"] else None)
        trace.append(row)
        if on_trace is not None:
            on_trace(row)

    def keep_fallback(z, result):
        if result["fallback"] is not None:
            level, v = result["fallback"]
            if not data.is_already_evaluated(level, z):
                data.add_observation(level, np.asarray(z, dtype=float), -v, {"speed": v, "fallback_of": result["level"]})

    def stop_due() -> bool:
        c = clock.row()
        reasons = [name for name, hit in (("budget", c["code_s"] >= budget_s), ("wall", c["wall_s"] >= wall_limit_s),
                                          ("max_evals", state["n"] >= max_evals)) if hit]
        if reasons:
            state["stop"] = reasons[0]
        return bool(reasons)

    class Sim(BaseSimulator):
        def evaluate(self, design_point, level):
            if stop_due():
                raise Stop
            if refit is not None:
                refit()
            z = np.asarray(design_point, dtype=float)
            result = oracle.speeds([z], int(level))[0]
            state["n"] += 1
            keep_fallback(z, result)
            results.append({"z": z, **{key: result[key] for key in ("level", "speed", "status", "rounds",
                                                                   "failed_level", "fallback")}})
            record("search", int(level), result)
            return -result["speed"], {"speed": result["speed"], "status": result["status"]}

    data = ExperimentData(bounds=[tuple(b) for b in bounds], costs=list(speed_costs))
    model = MultifidelityModel(l=n_levels, kernel_class=SquaredExponentialKernel, seed=seed, use_map=True)
    acq = AcquisitionFunction(model=model, data=data, feasibility=feasibility)
    sim = Sim(num_levels=n_levels)
    ego = EGOOptimizer(data=data, model=model, simulator=sim, acquisition=acq, save_state_path=str(state_path),
                       seed=seed)
    state["merits"] = []
    if merit_tol is not None:
        ask = ego.ask

        def ask_with_stop():                            # mfego unchanged: its ask, then the stop test
            x, level, merit = ask()
            state["merits"].append(float(merit))
            if merit < merit_tol:
                state["stop"] = "merit"
                log(f"EGO: largest merit {merit:.3g} < {merit_tol:g}: stop")
                raise Stop
            return x, level, merit
        ego.ask = ask_with_stop
    data.generate_initial_design(list(sizes), seed=seed, feasibility=feasibility, oversampling=300)
    for level in range(1, n_levels + 1):              # the levels in order: a fallback lands on a finished level
        data.x_dict[level][0] = start_scores
        if refit is not None:
            refit()
        out = oracle.speeds(list(data.x_dict[level]), level)
        state["n"] += len(out)
        data.y_dict[level] = np.array([-o["speed"] for o in out])
        data.metrics_dict[level] = [{"speed": o["speed"], "status": o["status"]} for o in out]
        for z, o in zip(list(data.x_dict[level]), out):
            keep_fallback(z, o)
            results.append({"z": np.asarray(z, dtype=float), **{key: o[key] for key in
                                                               ("level", "speed", "status", "rounds", "failed_level",
                                                                "fallback")}})
        record(f"design_l{level}", level, n_sections=len(out))
        log(f"EGO start design level {level}: {len(out)} sections, {int(np.isfinite(data.y_dict[level]).sum())} "
            f"speeds, {sum(o['failed_level'] is not None for o in out)} level failures")
        if clock.row()["wall_s"] >= wall_limit_s:
            state["stop"] = "wall"
            break
    if all(np.isfinite(data.y_dict.get(level, [np.nan])).any() for level in range(1, n_levels + 1)):
        try:
            ego.run(10 ** 6)
        except Stop:
            pass
    else:
        log("EGO: a level has no valid observation after the start design: no search")
    best, best_speed = best_so_far()
    record("final", None)
    return {"best": best, "best_speed": best_speed, "trace": trace, "ego": ego, "results": results,
            "stopped_by": state["stop"], "merits": state["merits"]}
