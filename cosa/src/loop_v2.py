"""
The search loop "v2" of COSA (opt-in, run_real_vpp.py --loop v2; the loop of vpp_optimize.VPPSectionOptimizer stays
the default): an EGO over the SECTIONS (cosa_study/01_ameliorations_cosa/plan_boucle_v2.md, "Une iteration de la
nouvelle boucle"; reference text note_classement_exploration.md). Exact VPP only (vpp_exact.ExactVPP), rigid foil.

The effort model (one co-kriging per effort, L levels) is the central object; the VPP turns it into a model of the
speed per section: value = the VPP solved on the model's top-level mean, uncertainty = section_speed.gain_covariance
(each section at its own equilibria and sensitivities). The expected improvement (EI) of the gain over the incumbent
picks the sections worth evaluating; a picked section is ALWAYS computed by the codes, at the attitudes where its
speed is decided (the fixed point VPP <-> codes of point_fixe.py, imported from the study folder, not copied), and
the runs enter the model. No random cloud batch, no restart, no convergence test: only the budget stops the loop.

One iteration (LoopV2.iterate):
  1. the incumbent z0 solved by the VPP on the current model (states, exact sensitivities);
  2. NEAR: n_near_pool points of a Sobol sequence (seed + iteration) in the ball of radius `radius` around z0
     (Euclidean, scores; the radius follows the trust-region rule of the old loop: x radius_factors[1] when the
     incumbent changes by at least min_gain, x radius_factors[0] otherwise, within radius_bounds); mu and sigma by
     the incumbent-attitude formula (first_order_scores, valid near z0), then EI;
  3. FAR: the next n_far_pool points of ONE resumable Sobol sequence over the score box that are admissible AND far
     (no section with code data at level far_level within `far_scale` correlation distances, far_sections: the scale
     is halved when no far section is left in the scanned window of far_scan admissible points); mu = V(z) - V(z0),
     both solved on the model, on the conditions solved for both; sigma = gain_covariance; EI;
  4. ARCHIVE (lot B): every reevaluate_every iterations the n_reevaluated best archived sections by the screening
     score are re-solved and compete at step 7; every section evaluated by the codes enters the archive (with
     archive_start_design, the start design's sections too, from the start);
  5. SELECTION: the n_near_eval near and n_far_eval far candidates of largest EI (a family short of candidates
     gives what it has, recorded; never filled from the other family);
  6. EVALUATION: for each selected section, the level l maximising (reduction of the variance of its gain by runs
     of levels 1..l at its current equilibrium attitudes, exact by conditioning) / (their cost: measured mean run
     times, plus the mean polar time at a polar level the section has no successful run of; level_ratios); then the
     fixed points of all of them side by side, runs injected by conditioning (one conditioning per round); lot C at
     polar levels: the first run of a section is its probe, a failed probe keeps the low levels and closes the
     levels from the failed one up for that section;
  7. COMPARISON: the evaluated sections, the incumbent and the re-solved archive sections on the updated model,
     probability-weighted speed over the conditions solved for all; the best becomes the incumbent. Fairness
     (principle 8): when the winner and the incumbent differ in having a successful top-level run, the one lacking
     it gets a fixed point at levels 1..L, then everything is solved and compared again (recorded);
  8. records (updates, history, log).
The hyperparameters are refitted at the start of an iteration on the old loop's schedule (refit_growth or
refit_every, max_refit_size).
"""
import sys
import time
from pathlib import Path

import numpy as np

from src.section_speed import (effort_lengthscales, expected_improvement, far_sections, gain_covariance,
                               nearest_data_distance, section_lengthscales, sobol_sections)
from src.sequential_design import joint_posterior_covariance
from src.vpp_optimize import VPPSectionOptimizer, _exact_task

# the validated fixed point of lot A, imported (appended: its folder must not shadow cosa modules)
STUDY = Path(__file__).resolve().parents[2] / "cosa_study" / "01_ameliorations_cosa"
if str(STUDY) not in sys.path:
    sys.path.append(str(STUDY))
from point_fixe import FixedPoint, run_fixed_points  # noqa: E402  pylint: disable=wrong-import-position

N_EFFORTS = 6


class CodeCosts:
    """
    Cost of code runs for the level rule, per level: a run time, plus a polar time at a polar level (paid by the first
    run of a section at that level). Until every level has a measured run in the loop, the run's cost settings (one
    relative cost per level, no polar) are used for all levels, so that the levels are never compared in two units;
    then running means in seconds: run time = mean of the later runs (the mean of the first runs while there is no
    later run: an over-estimate), polar time = mean of the first runs minus the run time.
    """

    def __init__(self, settings, polar_levels):
        self.settings = np.asarray(settings, dtype=float)
        self.polar_levels = set(int(level) for level in polar_levels)
        self.first = {level: [] for level in range(1, len(self.settings) + 1)}
        self.later = {level: [] for level in range(1, len(self.settings) + 1)}

    def record(self, level, seconds, first) -> None:
        (self.first if first and level in self.polar_levels else self.later)[int(level)].append(float(seconds))

    @property
    def measured(self) -> bool:
        return all(self.first[level] or self.later[level] for level in self.first)

    def run_s(self, level) -> float:
        if not self.measured:
            return float(self.settings[level - 1])
        return float(np.mean(self.later[level] or self.first[level]))

    def polar_s(self, level) -> float:
        if not self.measured or level not in self.polar_levels or not self.first[level]:
            return 0.0
        return max(float(np.mean(self.first[level])) - self.run_s(level), 0.0)

    def cost(self, level, n_points, needs_polar) -> float:
        """Cost of n_points runs at every level 1..level (nested); needs_polar(j): no successful run at j yet."""
        return sum(n_points * self.run_s(j) + (self.polar_s(j) if needs_polar(j) else 0.0)
                   for j in range(1, level + 1))

    def state(self) -> dict:
        return {"unit": "s" if self.measured else "settings",
                **{f"run_l{l}": self.run_s(l) for l in self.first}, **{f"polar_l{l}": self.polar_s(l)
                                                                      for l in sorted(self.polar_levels)}}


def level_choice(reductions, costs) -> tuple:
    """The level (1..L) of largest reduction / cost among the allowed ones (finite cost), and the ratios."""
    reductions, costs = np.asarray(reductions, dtype=float), np.asarray(costs, dtype=float)
    ratios = np.where(np.isfinite(costs) & (costs > 0), reductions / np.where(costs > 0, costs, 1.0), -np.inf)
    if not np.isfinite(ratios).any():
        return None, ratios
    return int(np.argmax(ratios)) + 1, ratios


class _DeferredFit:
    """The surrogate as FixedPoint sees it: its fit() is deferred to the next VPP solve, so that the injections of
    all the fixed points of a round cost one conditioning (FixedPoint fits after each section)."""

    def __init__(self, loop):
        self.loop = loop

    def predict(self, x, level=None):
        return self.loop.surrogate.predict(x, level)

    def add(self, level, x, y):
        self.loop.surrogate.add(level, x, y)

    def fit(self, refit=False):
        if refit:
            raise ValueError("the fixed points of the loop condition only (refits follow the loop's schedule)")
        self.loop.pending_fit = True

    @property
    def sizes(self):
        return self.loop.surrogate.sizes


class LoopV2(VPPSectionOptimizer):
    """The loop of the module docstring. Reuses the problem, surrogate, runner, VPP pool and helpers of
    VPPSectionOptimizer (first_order_scores, archive, publish, refit schedule, records); run_loop is its own."""

    def __init__(self, problem, surrogate, runner, vpp, conditions, run, time_limit_s, n_near_pool=128,
                 n_far_pool=64, n_near_eval=6, n_far_eval=3, reevaluate_every=5, n_reevaluated=3,
                 max_iterations=None, far_source="correction", far_method="min", far_level=None, far_scale=1.0,
                 far_scan=4096, sobol_seed=0, n_hole=1024, fp_max_iter=10, fp_tol_attitude=1e-3,
                 fp_tol_speed=1e-4, polar_levels=None, archive_start_design=True, code_budget_s=None, **options):
        """
        v2 parameters (module docstring); options: those of VPPSectionOptimizer that v2 reads (condition_weights,
        start_scores, seed, vpp_pool, kappa, radius, radius_bounds, radius_factors, min_gain, refit_every,
        refit_growth, max_refit_size); convergence and restarts do not exist in v2 (refused).
        - far_source, far_method: the correlation lengths of "far" (section_speed.effort_lengthscales /
          section_lengthscales); far_level: the level whose data sections count (None = the top level).
        - polar_levels: the levels whose code computes a polar per section (None = every level above 1).
        - n_hole: size of the fixed Sobol set of admissible sections on which the largest hole is measured.
        - archive_start_design: the sections with code data at any level when the loop is built (the start design)
          enter the archive (source "start", speed NaN: not solved yet), then follow the archive's rules (step 4).
        - code_budget_s: cumulated CODE time (runner.time, every level, start design included) at which the loop stops
          (checked before each iteration: the last one may cross it); None = no budget, the wall limit only.
        """
        if options.get("convergence") is not None or options.get("max_restarts", 0):
            raise ValueError("loop v2: no convergence test and no restart (only the budget stops it)")
        options.pop("convergence", None)
        options.pop("max_restarts", None)
        super().__init__(problem, surrogate, runner, vpp, conditions, run, time_limit_s,
                         reevaluate_every=reevaluate_every, n_reevaluated=n_reevaluated, hf_by_section=True,
                         hf_levels=polar_levels, **options)
        if not getattr(vpp, "exact", False) or vpp.fsi is not None:
            raise ValueError("loop v2 needs the exact VPP (vpp_exact.ExactVPP), rigid foil (fsi None)")
        self.n_near_pool, self.n_far_pool = int(n_near_pool), int(n_far_pool)
        self.n_near_eval, self.n_far_eval = int(n_near_eval), int(n_far_eval)
        self.max_iterations = max_iterations
        self.far_source, self.far_method = far_source, far_method
        self.far_level = surrogate.n_levels if far_level is None else int(far_level)
        self.far_scale, self.far_scan, self.far_index = float(far_scale), int(far_scan), 0
        self.sobol_seed, self.n_hole = int(sobol_seed), int(n_hole)
        self.fp_options = {"max_iter": fp_max_iter, "tol_attitude": fp_tol_attitude, "tol_speed": fp_tol_speed}
        self.code_costs = CodeCosts(surrogate.costs, self.hf_levels)
        k = problem.n_scores
        bounds = np.array(problem.bounds(), dtype=float)
        self.lower, self.upper = bounds[:k, 0], bounds[:k, 1]
        self.level_ok = {level: [] for level in range(1, surrogate.n_levels + 1)}
        self.pending_fit, self.hole_set, self.scale_history = False, None, []
        self.times, self.tag = {}, ""
        self.archive_start_design = bool(archive_start_design)
        self.code_budget_s = code_budget_s
        self.stopped_by, self.incumbent_failure = None, None
        if self.archive_start_design:
            for z in np.unique(np.vstack([self.data_sections(level) for level in self.level_ok]), axis=0):
                self.remember(z, np.nan, "start")

    # --- pieces -----------------------------------------------------------------------------------------------------
    def admissible(self, scores) -> np.ndarray:
        return np.asarray(self.problem.family.contains(self.problem.weights(scores)), dtype=bool)

    def _clock(self, key, start) -> None:
        self.times[key] = self.times.get(key, 0.0) + time.perf_counter() - start

    def fit_now(self, refit=False) -> None:
        start = time.perf_counter()
        self.surrogate.fit(refit=refit)
        self.pending_fit = False
        self.publish()
        self._clock("model_fit", start)

    def solve_states(self, sections) -> list:
        """States [section][condition] on the current model, with the exact dV/dF ("gradient") and "attitude"."""
        if self.pending_fit:
            self.fit_now()
        start = time.perf_counter()
        sections = [np.asarray(z, dtype=float) for z in sections]
        ratios = self.problem.stiffness_ratios(np.array(sections)) if sections else []
        if self.vpp_pool is not None:
            tasks = [(self.vpp_pool.path, self.vpp_pool.version, z, float(r), list(self.conditions), True)
                     for z, r in zip(sections, ratios)]
            out = list(self.vpp_pool.pool.map(_exact_task, tasks))
        else:
            out = [self.vpp.solve_section(self.surrogate.predict, z, float(r), self.conditions, with_gradient=True)
                   for z, r in zip(sections, ratios)]
        for states in out:
            for s in states:
                s["attitude"] = np.array([s["Cant_Eff"], s["Rake_Eff"], s["Yaw_Eff"]], dtype=float)
        self._clock("vpp", start)
        return out

    @staticmethod
    def arrays(states_list) -> tuple:
        """success (n, C), speed (n, C) NaN where not solved, attitudes (n, C, 3), sensitivities (n, C, 6)."""
        ok = np.array([[bool(s["success"]) for s in st] for st in states_list], dtype=bool).reshape(len(states_list), -1)
        speed = np.array([[s["speed"] if s["success"] else np.nan for s in st] for st in states_list], dtype=float)
        att = np.array([[s["attitude"] for s in st] for st in states_list], dtype=float)
        grad = np.array([[s["gradient"] if s["success"] else np.full(N_EFFORTS, np.nan) for s in st]
                         for st in states_list], dtype=float)
        return ok, speed.reshape(ok.shape), att.reshape(*ok.shape, 3), grad.reshape(*ok.shape, N_EFFORTS)

    def gains(self, speed, speed0) -> tuple:
        """Weighted gain (n,) of speeds (n, C) over speed0 (C,) on the conditions solved for both (NaN when none),
        and that mask; an unsolved speed never enters a sum (0 * nan = nan)."""
        both = np.isfinite(speed) & np.isfinite(speed0)[None]
        w = self.condition_weights[None] * both
        total = w.sum(axis=1)
        num = np.where(both, w * (np.nan_to_num(speed) - np.nan_to_num(speed0)[None]), 0.0).sum(axis=1)
        return np.where(total > 0, num / np.where(total > 0, total, 1.0), np.nan), both

    def gain_sigmas(self, sections, att, grad, both, inc) -> np.ndarray:
        """gain_covariance per group of sections with the same conditions solved for both (NaN when none). A section
        whose attitudes or sensitivities are not finite on those conditions (an equilibrium without them), or a group
        where the incumbent's are not, gets NaN (no EI: discarded by the selection, counted in the record)."""
        z0, a0, d0 = inc
        sigma = np.full(len(sections), np.nan)
        for mask in np.unique(both, axis=0):
            rows = np.flatnonzero(np.all(both == mask, axis=1))
            if not mask.any() or not (np.all(np.isfinite(a0[mask])) and np.all(np.isfinite(d0[mask]))):
                continue
            a, g = att[rows][:, mask], grad[rows][:, mask]
            rows = rows[np.all(np.isfinite(a), axis=(1, 2)) & np.all(np.isfinite(g), axis=(1, 2))]
            if len(rows):
                sigma[rows] = gain_covariance(self.surrogate.models[:N_EFFORTS], sections[rows], att[rows][:, mask],
                                              grad[rows][:, mask], self.condition_weights[mask], z0, a0[mask],
                                              d0[mask])
        return sigma

    def data_sections(self, level) -> np.ndarray:
        x = self.surrogate.x_lists[level - 1]
        return np.unique(np.asarray(x)[:, :self.problem.n_scores], axis=0) if len(x) else np.zeros((0, self.problem.n_scores))

    def far_lengths(self) -> np.ndarray:
        table = effort_lengthscales(self.surrogate.models[:N_EFFORTS], range(self.problem.n_scores), self.far_source)
        return section_lengthscales(table, self.far_method)

    def holes(self) -> dict:
        """Largest distance (unit cube of the score box) from the fixed Sobol set of admissible sections to the
        nearest section with code data: at the far level, and at any level."""
        if self.hole_set is None:
            self.hole_set = sobol_sections(self.admissible, self.lower, self.upper, self.n_hole,
                                           seed=self.sobol_seed + 99991)[0]
        ones, lo, hi = np.ones(self.problem.n_scores), self.lower, self.upper
        top = self.data_sections(self.far_level)
        every = np.unique(np.vstack([self.data_sections(l) for l in range(1, self.surrogate.n_levels + 1)]), axis=0)
        return {"far_level": float(nearest_data_distance(self.hole_set, top, ones, lo, hi).max()) if len(top) else
                np.inf, "any_level": float(nearest_data_distance(self.hole_set, every, ones, lo, hi).max())}

    def has_run(self, scores, level) -> bool:
        """A successful run of the section (np.allclose) at that level: in the model, or recorded by the loop."""
        scores = np.asarray(scores, dtype=float)
        if any(np.allclose(s, scores) for s in self.level_ok[level]):
            return True
        x = self.surrogate.x_lists[level - 1]
        return bool(len(x) and np.any(np.all(np.isclose(np.asarray(x)[:, :self.problem.n_scores], scores), axis=1)))

    def failed_from(self, scores) -> int:
        """The lowest level whose probe failed for this section (L + 1 if none): levels from it up are closed."""
        levels = [level for s, level in self.hf_failed if np.allclose(s, scores)]
        return min(levels) if levels else self.surrogate.n_levels + 1

    # --- the level rule -----------------------------------------------------------------------------------------------
    def level_ratios(self, scores, states, inc) -> dict:
        """
        For levels l = 1..L: the exact reduction of Var[gain of the section] by runs at its solved equilibrium
        attitudes at levels 1..l (posterior covariances of each co-kriging, noise included: the variance after
        conditioning does not depend on the values), its cost (CodeCosts), the ratio, the chosen level. Levels
        from a failed probe up are not allowed. The gain is taken on the conditions solved for both.
        """
        z0, a0, d0 = inc
        ok, _, att, grad = self.arrays([states])
        ok, att, grad = ok[0], att[0], grad[0]
        both = ok & np.isfinite(d0).all(axis=1)
        n_levels = self.surrogate.n_levels
        out = {"variance": 0.0, "reductions": [0.0] * n_levels, "costs": [np.inf] * n_levels, "level": None}
        if not both.any():
            return out
        w = self.condition_weights * both
        b = (w[:, None] * np.nan_to_num(grad))[both] / w.sum()
        b0 = (w[:, None] * np.nan_to_num(d0))[both] / w.sum()
        k, top = self.problem.n_scores, n_levels
        x_e = np.vstack([np.column_stack([np.repeat(scores[None], both.sum(), 0), att[both]]),
                         np.column_stack([np.repeat(z0[None], both.sum(), 0), a0[both]])])
        lev_e = np.full(len(x_e), top)
        coef = np.vstack([b, -b0])                                    # (2C', 6)
        points = np.column_stack([np.repeat(scores[None], ok.sum(), 0), att[ok]])
        allowed = self.failed_from(scores)
        reductions, costs = np.zeros(n_levels), np.full(n_levels, np.inf)
        variance = 0.0
        for j, model in enumerate(self.surrogate.models[:N_EFFORTS]):
            c = coef[:, j]
            variance += c @ joint_posterior_covariance(model, x_e, lev_e, x_e, lev_e) @ c
            for level in range(1, min(allowed, n_levels + 1)):
                p = np.vstack([points] * level)
                lev_p = np.repeat(np.arange(1, level + 1), len(points))
                v = c @ joint_posterior_covariance(model, x_e, lev_e, p, lev_p)
                noise = np.array([model.gps[l - 1].get_noise_variance() for l in lev_p])
                s = joint_posterior_covariance(model, p, lev_p, p, lev_p) + np.diag(noise)
                reductions[level - 1] += v @ np.linalg.solve(s, v)
        for level in range(1, min(allowed, n_levels + 1)):
            costs[level - 1] = self.code_costs.cost(level, len(points), lambda j: not self.has_run(scores, j))
        chosen, ratios = level_choice(reductions, costs)
        return {"variance": float(variance), "reductions": reductions.tolist(), "costs": costs.tolist(),
                "ratios": ratios.tolist(), "level": chosen, "n_points": int(len(points))}

    # --- the codes (fixed points), with the probe rule at polar levels -------------------------------------------
    def run_codes(self, x, level) -> tuple:
        """runner.run_tasks of the points x at one level; at a polar level, a section without a successful run at it
        is probed first (one run), its other runs go only if the probe succeeded; a failed probe closes the levels
        from this one up for the section (hf_failed); skipped runs are NaN rows of 0 s. Returns (y, seconds)."""
        start = time.perf_counter()
        x, k = np.atleast_2d(x), self.problem.n_scores
        y = np.full((len(x), self.surrogate.n_outputs), np.nan)
        seconds, first = np.zeros(len(x)), np.zeros(len(x), dtype=bool)
        groups = []                                            # [scores, rows] per section
        for row, point in enumerate(x):
            group = next((g for g in groups if np.allclose(g[0], point[:k])), None)
            if group is None:
                groups.append([point[:k], [row]])
            else:
                group[1].append(row)
        polar = level in self.hf_levels
        now, later, probes, n_skipped, n_failed = [], [], [], 0, 0
        for scores, rows in groups:
            if self.failed_from(scores) <= level:
                n_skipped += len(rows)
            elif not polar or self.has_run(scores, level):
                now.extend(rows)
            else:
                now.append(rows[0])
                probes.append((scores, rows[0], rows[1:]))
                first[rows[0]] = True
        self._run_rows(x, level, sorted(now), y, seconds)
        for scores, probe, rest in probes:
            if np.all(np.isfinite(y[probe])):
                later.extend(rest)
            else:
                n_failed += 1
                n_skipped += len(rest)
                self.hf_failed.append((np.array(scores, dtype=float), level))
                self.run.log(f"{self.tag}: the first level-{level} run of a section failed: level {level} and up "
                             "closed for it")
        self._run_rows(x, level, sorted(later), y, seconds)
        for row in range(len(x)):
            if np.all(np.isfinite(y[row])):
                if not self.has_run(x[row, :k], level):
                    self.level_ok[level].append(x[row, :k].copy())
            if seconds[row] > 0:
                self.code_costs.record(level, seconds[row], first[row])
        if polar:
            self.hf_batches.append({"batch": self.tag, "hf_probes": len(probes), "hf_failed_sections": n_failed,
                                    "hf_skipped": n_skipped})
        self._clock("codes", start)
        return y, seconds

    def _run_rows(self, x, level, rows, y, seconds) -> None:
        if not rows:
            return
        values, infos = self.runner.run_tasks(x[rows], level, tag=self.tag)
        for row, v, info in zip(rows, values, infos):
            y[row], seconds[row] = v, info["time_s"]
            self.history.append({"iteration": self.n_updates, "batch": self.n_updates, "kind": self.tag,
                                 "elapsed_min": self.run.elapsed() / 60, "level": int(level),
                                 "ok": bool(np.all(np.isfinite(v))), "x": x[row].tolist(),
                                 "time_s": float(info["time_s"]), **self.size_columns()})

    def fixed_points(self, sections, states, levels, kind) -> list:
        """One fixed point per section (its first solve = the given states), side by side, on the loop's surrogate
        (deferred conditioning); returns the records with the code runs and their seconds."""
        self.tag = f"batch{self.n_updates}_{kind}"
        fps = []
        for i, (z, st, level) in enumerate(zip(sections, states, levels)):
            fp = FixedPoint(f"{kind}{i}", _DeferredFit(self), z, None, range(1, level + 1), refit=False,
                            **self.fp_options)
            fp.accept(st)
            fps.append(fp)
        records = run_fixed_points(fps, lambda pairs: self.solve_states([s for _, s in pairs]), self.run_codes,
                                   log=lambda m: self.run.log(f"{self.tag}: {m}"))
        if self.pending_fit:
            self.fit_now()
        out = []
        for r in records:
            runs = [e for e in r["history"] if "y" in e]
            out.append({"status": r["status"], "rounds": r["n_rounds"], "levels": list(r["inject_levels"]),
                        "code_runs": int(sum(len(y) for e in runs for y in e["y"].values())),
                        "code_s": float(sum(s.sum() for e in runs for s in e["code_s"].values())),
                        "injected": int(sum(n for e in runs for n in e["injected"].values())),
                        "sizes_start": list(r["sizes_start"]), "sizes_end": list(r["sizes_end"])})
        return out

    # --- one iteration --------------------------------------------------------------------------------------------------
    def refit_due(self) -> bool:
        size = sum(self.surrogate.sizes)
        if self.refit_growth:
            refit = self.fitted_size is None or size >= self.refit_growth * self.fitted_size
        else:
            refit = self.n_updates % self.refit_every == 0
        return refit and (self.fitted_size is None or self.refit_allowed(size))

    def compare(self, sections) -> tuple:
        """Solved on the current model: (states, weighted speeds on the conditions solved for all, weights)."""
        states = self.solve_states(sections)
        ok, speed, _, _ = self.arrays(states)
        weights = self.condition_weights * ok.all(axis=0)
        common = weights > 0
        if not common.any():
            return states, np.full(len(sections), np.nan), weights
        return states, (speed[:, common] * weights[common]).sum(axis=1) / weights.sum(), weights

    def iterate(self) -> dict:
        """One iteration of the module docstring; returns its record."""
        started, self.times = time.perf_counter(), {}
        refit = self.refit_due()
        self.fit_now(refit=refit)
        if refit:
            self.fitted_size = sum(self.surrogate.sizes)
            self.run.log(f"iteration {self.n_updates}: hyperparameters refitted on {self.fitted_size} points")
        k, it = self.problem.n_scores, self.n_updates
        z0 = np.asarray(self.incumbent, dtype=float)
        # 1. the incumbent
        states0 = self.solve_states([z0])[0]
        ok0, speed0, att0, grad0 = (a[0] for a in self.arrays([states0]))
        if not ok0.any():
            # nothing can be ranked against it (no near, no far gain) and without code runs the model would not
            # change: the loop ends here, the failure recorded (final record, stopped_by), never hidden
            self.stopped_by = "incumbent without equilibrium"
            self.incumbent_failure = {"iteration": it, "elapsed_min": self.run.elapsed() / 60,
                                      "incumbent": z0.tolist(), "sizes": list(self.surrogate.sizes),
                                      "message": "the incumbent has no equilibrium on the model at any condition"}
            self.run.log(f"iteration {it}: the incumbent has no equilibrium on the model at any condition: "
                         "LOOP STOPPED (recorded in the final record)")
            return None
        self.incumbent_states, self.derivatives = states0, grad0
        inc = (z0, np.nan_to_num(att0), grad0)
        # 2. near
        crit = time.perf_counter()
        near, _, _ = sobol_sections(self.admissible, self.lower, self.upper, self.n_near_pool,
                                    seed=self.sobol_seed + 1 + it, center=z0, radius=self.radius)
        mu_n, sigma_n = (v[1:] for v in self.first_order_scores(np.vstack([z0[None], near])))
        finite_n = np.isfinite(mu_n) & np.isfinite(sigma_n)
        ei_n = np.full(len(near), np.nan)        # non-finite mu or sigma: no EI, never selected (counted)
        ei_n[finite_n] = expected_improvement(mu_n[finite_n], sigma_n[finite_n])
        self._clock("criteria", crit)
        # 3. far
        crit = time.perf_counter()
        window, index, next_index = sobol_sections(self.admissible, self.lower, self.upper, self.far_scan,
                                                   start=self.far_index, seed=self.sobol_seed)
        data = self.data_sections(self.far_level)
        lengths = self.far_lengths()
        box = np.array(self.surrogate.bounds, dtype=float)[:k]          # the model's unit cube
        distance = nearest_data_distance(window, data, lengths, box[:, 0], box[:, 1]) if len(data) \
            else np.full(len(window), np.inf)
        mask, scale = far_sections(distance, self.far_scale)
        if scale != self.far_scale:
            self.scale_history.append({"iteration": it, "from": self.far_scale, "to": scale})
            self.run.log(f"iteration {it}: no far section left at scale {self.far_scale:.4g}: scale {scale:.4g}")
        self.far_scale = scale
        take = np.flatnonzero(mask)[:self.n_far_pool]
        self.far_index = int(index[take[-1]]) + 1 if len(take) == self.n_far_pool else int(next_index)
        far = window[take]
        self._clock("criteria", crit)
        far_states = self.solve_states(list(far)) if len(far) else []
        crit = time.perf_counter()
        if len(far):
            _, speed_f, att_f, grad_f = self.arrays(far_states)
            mu_f, both_f = self.gains(speed_f, speed0)
            sigma_f = self.gain_sigmas(far, att_f, grad_f, both_f, inc)
            finite_f = np.isfinite(mu_f) & np.isfinite(sigma_f)
            ei_f = np.where(finite_f, expected_improvement(np.nan_to_num(mu_f), np.nan_to_num(sigma_f)), np.nan)
            n_masked = int(np.sum(both_f.any(axis=1) & ~both_f.all(axis=1)))
            n_unsolved = int(np.sum(~both_f.any(axis=1)))
            n_nonfinite_f = int(np.sum(np.isfinite(mu_f) & ~np.isfinite(sigma_f)))
        else:
            mu_f = sigma_f = ei_f = np.zeros(0)
            n_masked = n_unsolved = n_nonfinite_f = 0
        self._clock("criteria", crit)
        # 4. archive
        revisits = self.revisits([z0])
        # 5. selection (a candidate without EI is discarded)
        valid_n = np.flatnonzero(np.isfinite(ei_n))
        pick_n = valid_n[np.argsort(-ei_n[valid_n], kind="stable")][:self.n_near_eval]
        valid_f = np.flatnonzero(np.isfinite(ei_f))
        pick_f = valid_f[np.argsort(-ei_f[valid_f], kind="stable")][:self.n_far_eval]
        selected = [("near", near[i], mu_n[i], sigma_n[i], ei_n[i], None) for i in pick_n] \
            + [("far", far[i], mu_f[i], sigma_f[i], ei_f[i], far_states[i]) for i in pick_f]
        rest_n = np.delete(ei_n, pick_n)
        rest_n = rest_n[np.isfinite(rest_n)]
        rest_f = np.delete(ei_f, pick_f)
        rest_f = rest_f[np.isfinite(rest_f)]
        # 6. evaluation: own equilibria of the near ones, the level of each, the fixed points
        pre = self.solve_states([s[1] for s in selected if s[0] == "near"])
        sel_states = [s[5] if s[0] == "far" else pre.pop(0) for s in selected]
        crit = time.perf_counter()
        rules = [self.level_ratios(s[1], st, inc) for s, st in zip(selected, sel_states)]
        self._clock("criteria", crit)
        sel_speed = self.arrays(sel_states)[1] if selected else np.zeros((0, len(self.conditions)))
        go =[i for i, r in enumerate(rules) if r["level"] is not None]
        fp_records = dict(zip(go, self.fixed_points([selected[i][1] for i in go], [sel_states[i] for i in go],
                                                    [rules[i]["level"] for i in go], "fp"))) if go else {}
        # 7. comparison on the updated model, with the fairness rule
        evaluated = [selected[i][1] for i in go]
        sections = [z0] + evaluated + [e["scores"] for e in revisits]
        sources = ["incumbent"] + [selected[i][0] for i in go] + ["archive"] * len(revisits)
        states, speeds, weights = self.compare(sections)
        fairness, top, fair_done = [], self.surrogate.n_levels, []
        while np.isfinite(speeds).any():
            best = int(np.nanargmax(speeds))
            if best == 0:
                break
            have = [self.has_run(sections[best], top), self.has_run(z0, top)]
            if have[0] == have[1]:
                break
            lacking = 0 if have[0] else best          # index in `sections` of the one without a top-level run
            entry = {"lacking": "incumbent" if lacking == 0 else sources[lacking], "winner": sources[best]}
            if any(np.allclose(sections[lacking], f) for f in fair_done) or self.failed_from(sections[lacking]) <= top:
                entry["status"] = "impossible: its top-level probe failed or it was already evaluated"
                fairness.append(entry)
                break
            fair_done.append(sections[lacking])
            entry.update(self.fixed_points([sections[lacking]], [states[lacking]], [top], "fair")[0])
            fairness.append(entry)
            states, speeds, weights = self.compare(sections)
        if np.isfinite(speeds).any():
            best = int(np.nanargmax(speeds))
        else:
            best = 0
            self.run.log(f"iteration {it}: no condition solved for all the compared sections, incumbent kept")
        changed = best != 0 and not np.allclose(sections[best], z0)
        gain = float(speeds[best] - speeds[0]) if changed and np.isfinite(speeds[0]) else 0.0
        low, high = self.radius_bounds
        shrink, grow = self.radius_factors
        self.radius = min(high, self.radius * grow) if changed and gain >= self.min_gain \
            else max(low, self.radius * shrink)
        self.incumbent, self.incumbent_states = np.asarray(sections[best], dtype=float), states[best]
        self.derivatives = self.arrays([states[best]])[3][0]
        # gains seen after the codes (updated model, conditions solved for both with the new incumbent solve)
        ok_a, speed_a, _, _ = self.arrays(states)
        after, _ = self.gains(speed_a, speed_a[0])
        for i, (scores, source) in enumerate(zip(sections, sources)):
            if source in ("near", "far"):
                self.remember(scores, speeds[i], source)
        for e, s in zip(revisits, speeds[1 + len(evaluated):]):
            e["new_speed"] = float(s)
        # 8. records
        selected_records = []
        for j, (family, scores, mu, sigma, ei, _) in enumerate(selected):
            row = {"family": family, "scores": np.asarray(scores).tolist(), "mu": float(mu), "sigma": float(sigma),
                   "ei": float(ei), "speeds_before": sel_speed[j].tolist(), **{f"rule_{key}": value for key, value
                                                                              in rules[j].items()}}
            if j in fp_records:
                i = 1 + go.index(j)
                row.update(fixed_point=fp_records[j], gain_after=float(after[i]), speed_after=float(speeds[i]),
                           predicted_minus_seen=float(mu - after[i]))
            selected_records.append(row)
        sizes = self.size_columns()
        record = {"loop": "v2", "update": it, "iteration": it, "elapsed_min": self.run.elapsed() / 60,
                  "code_s": self.code_time(),           # cumulated code time when this incumbent is decided
                  "cost": self.surrogate.cost, **sizes, "refit": bool(refit),
                  "incumbent_speed": float(speeds[best]), "incumbent_speeds": [s["speed"] if s["success"] else np.nan
                                                                               for s in states[best]],
                  # the incumbent at step 1, before the injections, on the conditions it solved
                  "incumbent_speed_before": float(np.sum(self.condition_weights[ok0] * speed0[ok0])
                                                  / self.condition_weights[ok0].sum()),
                  "probability_compared": float(weights.sum()), "radius": self.radius, "changed": bool(changed),
                  "update_gain": gain, "region": 0, "candidate_speeds": [float(v) for v in speeds],
                  "sources": sources, "winner": sources[best], "incumbent": self.incumbent.tolist(),
                  "near": {"pool": int(len(near)), "selected": int(len(pick_n)),
                           "n_nonfinite": int((~finite_n).sum()),
                           "largest_remaining_ei": float(rest_n.max()) if len(rest_n) else None},
                  "far": {"pool": int(len(far)), "selected": int(len(pick_f)), "scale": self.far_scale,
                          "lengths": np.asarray(lengths).tolist(), "scanned_to": self.far_index,
                          "n_masked": n_masked, "n_unsolved": n_unsolved, "n_nonfinite": n_nonfinite_f,
                          "largest_remaining_ei": float(rest_f.max()) if len(rest_f) else None},
                  "short": {"near": self.n_near_eval - len(pick_n), "far": self.n_far_eval - len(pick_f)},
                  "selected": selected_records, "not_evaluated": [j for j in range(len(selected)) if j not in go],
                  "fairness": fairness, "holes": self.holes(), "code_costs": self.code_costs.state(),
                  "reevaluated": [{"scores": np.asarray(e["scores"]).tolist(), "previous_update": e["update"],
                                   "previous_speed": e["speed"], "new_speed": e.get("new_speed")}
                                  for e in revisits],
                  "reevaluated_became_incumbent": sources[best] == "archive",
                  "times": {**self.times, "total": time.perf_counter() - started}}
        for e in revisits:                     # their speed of this iteration, for the next re-evaluation
            self.remember(e["scores"], e["new_speed"], e.get("source", "archive"))
        self.updates.append(record)
        self.n_updates += 1
        self.iteration = self.n_batches = self.n_updates
        self.run.log(
            f"iteration {it}: incumbent {speeds[best]:.4f} kt ({'new, ' + sources[best] if changed else 'kept'}, "
            f"gain {gain:+.4f} kt), {len(go)} sections evaluated (levels "
            f"{[rules[i]['level'] for i in go]}), {len(fairness)} fairness evaluations, far scale "
            f"{self.far_scale:.4g}, largest remaining EI near {record['near']['largest_remaining_ei']} far "
            f"{record['far']['largest_remaining_ei']}, holes {record['holes']}, design {self.surrogate.sizes}, "
            f"radius {self.radius:.3f}, {record['times']['total']:.0f} s")
        return record

    def run_loop(self) -> None:
        """Iterations until the code budget (code_budget_s), the time limit (run.elapsed) or max_iterations, or an
        incumbent without equilibrium on the model (iterate); nothing else stops the loop. Then the incumbent solved
        again on the final model (final record, with the reason of the stop)."""
        while self.stopped_by is None:
            if self.code_budget_s is not None and self.code_time() >= self.code_budget_s:
                self.stopped_by = "budget"
            elif self.run.elapsed() >= self.time_limit_s:
                self.stopped_by = "wall"
            elif self.max_iterations is not None and self.n_updates >= self.max_iterations:
                self.stopped_by = "max_iterations"
            else:
                self.iterate()
        if self.pending_fit or self.n_updates == 0:   # no iteration (limit already reached): the workers have no model yet
            self.fit_now(refit=self.n_updates == 0)
        states, speeds, weights = self.compare([self.incumbent])
        self.incumbent_states = states[0]
        self.derivatives = self.arrays(states)[3][0]
        self.updates.append({"loop": "v2", "final": True, "update": self.n_updates, "iteration": self.n_updates,
                             "elapsed_min": self.run.elapsed() / 60, "cost": self.surrogate.cost,
                             **self.size_columns(), "incumbent_speed": float(speeds[0]),
                             "incumbent_speeds": [s["speed"] if s["success"] else np.nan for s in states[0]],
                             "probability_compared": float(weights.sum()), "candidate_speeds": [float(speeds[0])],
                             "region": 0, "incumbent": self.incumbent.tolist(), "changed": False,
                             "update_gain": 0.0, "stopped_by": self.stopped_by, "code_s": self.code_time(),
                             "code_budget_s": self.code_budget_s, "incumbent_failure": self.incumbent_failure})
        self.run.log(f"loop v2 done ({self.stopped_by}): {self.n_updates} iterations, design {self.surrogate.sizes}, "
                     f"code {self.code_time()} s, final incumbent {speeds[0]:.4f} kt; " + self.hf_summary())

    def code_time(self):
        """Cumulated code time of the run so far [s] (runner.time: every level, start design included); None for a
        runner without that clock (stand-ins), which cannot take a code budget."""
        if not hasattr(self.runner, "time"):
            if self.code_budget_s is not None:
                raise ValueError("a code budget needs a runner with a code clock (runner.time)")
            return None
        return float(sum(self.runner.time.values()))
