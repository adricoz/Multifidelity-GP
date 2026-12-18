"""
Search of the section that maximizes the boat speed, with the VPP-targeted sequential co-kriging
of the foil torsor (real runs of 2026-10-22: NPLLT x NeuralFoil / AVL x XFOIL or NPLLT x XFOIL,
MDS VPP, rigid or flexible foil).

The problem (RealFoilProblem). A section = 16 Kulfan weights of a KulfanBoxFamily (no crossing
surfaces, NeuralFoil confident, Ixx constraint), reduced to its k first PCA scores. Inputs of the
surrogate: (z_1..z_k, Cant_Eff, Rake_Eff, Yaw_Eff), no Hvol. Outputs: Fx, Fy, Fz, Mx, My, Mz, Cpmin
(7 co-krigings, rho bounded v2).

The objective. The mean, over the navigation conditions, of the boat speed given by the MDS VPP
whose foil is the mean of the co-kriging (vpp_coupling), plus the deformation correction of the
flexible foil when the VPP has one (vpp_coupling.FSICorrection, third run). The conditions can be
the nodes of an operating profile (src/operating_profile.py), each with its probability w_c: the
mean is then weighted, sum_c w_c V_c, over the conditions solved for every compared section.

The loop (VPPSectionOptimizer), every `update_every` batches:
  1. screening: for n_screen sections and the incumbent, the speed change predicted to FIRST
     ORDER at the attitude of the incumbent's states, condition c:
         dV_c(z) = sum_k (dV/dC_k)_c [C_k(z, att_c) - C_k(z_inc, att_c)],
     C_k = mean of the co-kriging (+ FSI correction, which depends on the section through its
     stiffness), its standard deviation sigma(z) = the exact posterior standard deviation of
     mu, covariances between the conditions and between z and the incumbent included
     (gain_variance; before 2026-12-11 a sum of variances, conditions taken as independent:
     git tag cosa-before-cond-covariance), and the score mu + kappa sigma, mu = sum_c w_c dV_c (optimism under uncertainty: a section whose
     speed is uncertain is worth a look). The screened sections: a share local_fraction drawn in
     a trust region around the incumbent (radius shrunk when the incumbent is kept, widened when
     it changes: Conn, Gould & Toint 2000; TuRBO, Eriksson et al. 2019), the others anywhere in
     the family, with a seed of their own per run (screen_seed);
  2. the n_top best scores and the incumbent are solved with the full VPP (every condition);
     the best weighted speed becomes the incumbent;
  3. the integration points of the criterion are Sobol clouds around the solved VPP states of
     these sections (with a local search, half of them also move the section by the trust-region
     radius): the refinement goes where the decision "which section is best" is taken. The next
     code runs are those that most reduce sum_s Var[G_s], G_s the gain of solved section s over
     the incumbent written as a signed sum over the points, w_c (dV/dC_k)_c per point
     (gain_functionals; exact, covariances between points kept; before 2026-12-11 each point
     weighed w_c (dV/dC_k)_c^2, points independent: git tag cosa-before-cond-covariance);
  4. every `sensitivities_every` updates, dV/dC_k at the incumbent by finite differences (with
     sensitivity_memory > 1, the median of the last evaluations: a path-dependent VPP solve
     doubled dV/dFx at one condition 3 times in the fourth run, 2026-10-27). With the new VPP
     (src/vpp_exact.py, opt-in since 2026-12-17) they are exact and the last value is used.
The first solve of a section that becomes the incumbent without a solved state (start of the
search, restart) also starts from GENERIC_GUESSES: from the fixed guess alone, the solve can stop
on a slow "successful" equilibrium (scripts/profile_analysis.robust_solve, 2026-10-26).
The candidates of a batch are new points in clouds around the states (vpp_optimize.candidates).
One batch = `batch_size` pairs (point, level), chosen one after the other by the best
speed-variance reduction per unit of cost (vpp_targeted.choose, the ALC gains of
sequential_design). After each choice the co-krigings are conditioned on the chosen point as if it
had been run, with its predicted mean as value ("kriging believer"): the variance of a GP does
not depend on the observed values, so the next choice sees exactly the variance reduction of the
previous ones, and the batch spreads by itself. Since 2026-10-27 this conditioning extends the
Cholesky factor (TorsorCoKriging.believe) instead of conditioning again on all the data: same
choices, 12 s less per choice at 3400 points. The codes of the batch then run in parallel
(CodeRunner), and the real values enter at the next fit. batch_size = 1 is the sequential loop of
the first two runs.

Convergence and restarts (2026-10-27; the fourth run gained 0.012 kt in its last 6 h 40). The
gain of an update is the weighted speed of the new incumbent minus that of the old one, both
solved in that update (same conditions). A change of less than min_gain counts as "kept" for the
trust-region radius. The region of the search has converged when its last convergence[0] updates
gained less than convergence[1] kt in all, or when its incumbent comes within merge_distance of a
local optimum already found (same basin). Then, up to max_restarts times, the incumbent is kept
as a local optimum and a new region starts from the best screened section of the whole family
at least restart_distance from every optimum (TuRBO restarts, Eriksson et al. 2019), all the data
kept; otherwise the loop stops. At the end, the optima and the last incumbent are solved again
with the final surrogate, and the best becomes the incumbent (compare_optima). The run also stops
at a wall-clock limit.

Opt-in additions to the update (2026-12-18, cosa_study/01_ameliorations_cosa/note_classement_exploration.md;
all off by default, the loop is then the one above; verified in verifications_boucle_cosa.ipynb):
  - archive and re-evaluation (reevaluate_every, n_reevaluated): every section solved in an update is kept in
    an archive (across regions); every reevaluate_every updates the whole archive is ranked by the screening
    score with the current model and the n_reevaluated best (not the incumbent, not a section of the update)
    are solved with the others and compete on the same criteria;
  - one gradient step (n_gradient): the screening also scores n_gradient sections along the gradient of mu
    at the incumbent, inside the trust region (gradient_sections);
  - record only (recheck_last): each update solves again, with its model, the sections the previous
    update solved, and records their gain over the previous incumbent then and now (no decision uses it).

High-level failures by section (hf_by_section, opt-in 2026-12-18, lot C of cosa_study/01_ameliorations_cosa/
plan_boucle_v2.md). The XFOIL polar of the high levels depends on the section only: computed at the first run of a
section (~200 s), cached after (~8 s); when it fails (too few converged alphas within its 3 x 120 s time-outs) the
other runs of that section almost always fail too (not always: the time-outs depend on the load of the machine;
measured in verifications_boucle_cosa.ipynb, part C).
With the option, in a batch, a section without a successful high-level run gets ONE high-level task first (the
probes of the batch run together with every other task); its other high-level tasks run only if it succeeded,
otherwise they are skipped and handled as failed runs; a section whose probe failed is never asked again at the
high level (its low level still is); an incumbent or a returned section without a successful high-level run of its
own is flagged (record only). run_by_section, candidates, has_hf_run.

Parallel pieces (third run, 2026-10-22, 32 logical cores): the codes of a batch in a pool of
worker processes, the VPP solves of an update and the finite differences of the sensitivities in
another pool (VPPPool: one MDS per process), the 7 co-krigings in threads (TorsorCoKriging).

Costs of the criterion. Wall-clock per choice, overhead included. Sequential loop (first two
runs): level 1 ~0.2 s + overhead, level 2 (AVL) ~12 s + overhead, ratio 1 : 6. Batches with
NPLLT x XFOIL: the codes of a batch run at the same time, a choice costs the selection overhead
(~1-2 s, the same at both levels) and an HF run lengthens the batch only when its section is new
(XFOIL polar, 2-13 s; then 0.1 s per attitude): ratio 1 : 2.
"""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import qmc

from src.section_pca import section_ixx
from src.sequential_design import to_unit, whitened_data_covariance
from src.vpp_targeted import TorsorCoKriging, choose, levels_to_run, nested_subset

ATTITUDE_BOUNDS = [(0.0, 8.0), (-1.5, 1.5), (-6.0, 6.0)]       # box of the C-foil RS
SPREAD = np.array([1.0, 0.3, 1.0])                              # cloud half-width [deg]
EXCLUSION_RADIUS = 1e-3            # a candidate this close to a failed run is not a candidate
# centred-difference step of the gradient of mu in the scores (gain_gradient): predict has a relative
# round-off ~1e-10, error ~1e-10 / h + h^2 (curvature on a correlation length ~1 score): h ~ 1e-3 balances them
GRADIENT_STEP = 1e-3
OUTPUT_NAMES = ["Fx", "Fy", "Fz", "Mx", "My", "Mz", "Cpmin"]
# the worker processes compute one run at a time: one BLAS thread each
SINGLE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                        "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
# other starting points of the VPP solve (SOLVE_VARS order: speed, leeway, heel, trim, CC_Dspl,
# rudder, flat), besides its fixed initial guess (12 kt, flat 0.6): powered upwind, downwind
GENERIC_GUESSES = [np.array([18.0, 1.0, 5.0, 1.0, 9500.0, 0.5, 1.0]),
                   np.array([11.0, -2.0, 0.5, 0.0, 11000.0, 0.0, 1.0])]


def _process_pool(n_workers, initializer, initargs) -> ProcessPoolExecutor:
    """A pool whose workers run with one BLAS thread. The variables are read when a process
    imports numpy: the main process keeps the setting it started with, the workers (spawned on
    demand, at any time) read the new one."""
    os.environ.update(SINGLE_THREAD)
    return ProcessPoolExecutor(max_workers=n_workers, initializer=initializer, initargs=initargs)


# 1/5 ---------------------------------------------------------------------------------------------
# The problem
# -------------------------------------------------------------------------------------------------
class RealFoilProblem:
    """Sections of a family through a PCA, plus the 3 attitude angles of the foil RS.
    ixx_reference: Ixx of the current section; stiffness_ratios(scores) = ixx_reference / Ixx
    (1 if None), the scale of the FSI correction."""

    def __init__(self, pca, family, attitude_bounds=ATTITUDE_BOUNDS, spread=SPREAD,
                 ixx_reference=None):
        self.pca, self.family = pca, family
        self.n_scores = int(pca.n_modes)
        self.attitude_bounds = list(attitude_bounds)
        self.spread = np.asarray(spread, dtype=float)
        self.lo = np.array([b[0] for b in self.attitude_bounds])
        self.hi = np.array([b[1] for b in self.attitude_bounds])
        self.ixx_reference = ixx_reference
        self._bounds = None

    def sample_sections(self, n_sections: int, seed: int) -> np.ndarray:
        """Scores (n, k) of sections of the family whose DECODED section (the one the codes
        see: its projection on the k modes) still belongs to the family. With k = 10 and the Ixx
        constraint, the projection takes a little stiffness away: 24 % of the projected sections
        would leave the family (2026-10-22)."""
        kept, attempt = [], 0
        while sum(len(k) for k in kept) < n_sections:
            scores = self.pca.encode(self.family.sample(2 * n_sections, seed + 7919 * attempt))
            kept.append(scores[self.family.contains(self.pca.decode(scores))])
            attempt += 1
        return np.vstack(kept)[:n_sections]

    def weights(self, scores: np.ndarray) -> np.ndarray:
        return self.pca.decode(np.atleast_2d(scores))

    def stiffness_ratios(self, scores: np.ndarray) -> np.ndarray:
        scores = np.atleast_2d(scores)
        if self.ixx_reference is None:
            return np.ones(len(scores))
        return self.ixx_reference / section_ixx(self.weights(scores), self.family.te_thickness)

    def bounds(self) -> list:
        if self._bounds is None and hasattr(self.family, "score_bounds"):
            self._bounds = self.family.score_bounds + self.attitude_bounds   # a box of scores
        if self._bounds is None:
            scores = self.sample_sections(4096, seed=101)
            self._bounds = [(float(a), float(b)) for a, b in zip(scores.min(0), scores.max(0))] \
                + self.attitude_bounds
        return self._bounds

    def local_sections(self, center: np.ndarray, radius: float, n_sections: int, seed: int,
                       max_attempts: int = 200) -> np.ndarray:
        """
        Scores (<= n, k) of sections around `center`, the trust region of the local search
        (VPPSectionOptimizer.screen): center + radius g / sqrt(k), g ~ N(0, I), i.e. a typical
        distance `radius` in the whitened scores (1 = one standard deviation of the family),
        kept when the decoded section belongs to the family.
        """
        rng = np.random.default_rng(seed)
        kept, total = [], 0
        for _ in range(max_attempts):
            scores = center + radius * rng.standard_normal((2 * n_sections, self.n_scores)) \
                / np.sqrt(self.n_scores)
            kept.append(scores[self.family.contains(self.weights(scores))])
            total += len(kept[-1])
            if total >= n_sections:
                break
        return np.vstack(kept)[:n_sections]

    def cloud(self, points: np.ndarray, n_per_state: int, seed: int,
              section_radius: float = 0.0) -> tuple:
        """
        Cloud of n_per_state points around each point (a VPP state): attitude +- spread (Sobol,
        clipped to the box). With section_radius > 0, every second point also moves the section,
        by an offset of typical length section_radius in the whitened scores (as local_sections),
        and the points whose decoded section leaves the family are dropped: half of the cloud
        serves the competition between the sections of the states, half their neighbourhood
        (the local search). Returns the points (m, d) and the index of the state of each (m,).
        """
        points = np.atleast_2d(points)
        sobol = 2.0 * qmc.Sobol(d=len(self.spread), scramble=True, seed=seed).random(n_per_state) - 1.0
        rng = np.random.default_rng(seed)
        out, owner = [], []
        for i, point in enumerate(points):
            attitude = np.clip(point[self.n_scores:] + sobol * self.spread, self.lo, self.hi)
            scores = np.repeat(point[None, :self.n_scores], n_per_state, 0)
            if section_radius > 0.0:
                scores[1::2] += section_radius * rng.standard_normal(scores[1::2].shape) \
                    / np.sqrt(self.n_scores)
            out.append(np.column_stack([scores, attitude]))
            owner.append(np.full(n_per_state, i))
        x, owner = np.vstack(out), np.concatenate(owner)
        if section_radius > 0.0:
            keep = self.family.contains(self.weights(x[:, :self.n_scores]))
            x, owner = x[keep], owner[keep]
        return x, owner


# 2/5 ---------------------------------------------------------------------------------------------
# The codes, in parallel worker processes
# -------------------------------------------------------------------------------------------------
_WORKER = {}


def _init_worker(work_dir, levels):
    from src.foil_codes import FoilCodes  # noqa: PLC0415
    _WORKER["codes"] = FoilCodes(work_dir, levels=levels)


def _run_one(task):
    weights, attitude, level = task
    y, info = _WORKER["codes"].evaluate(weights, attitude, level)
    return y, info


class CodeRunner:
    """
    Runs the codes on points of the problem and records every run in the run folder.
    `levels`: the levels of foil_codes (LEVELS or LEVELS_XFOIL); a run of level l uses
    levels[l - 1]. Several points go to a pool of worker processes, kept for the whole run; a
    single point runs in the main process.
    """

    def __init__(self, problem: RealFoilProblem, run, n_workers: int = 6, levels=None):
        from src.foil_codes import LEVELS, FoilCodes  # noqa: PLC0415
        self.problem, self.run, self.n_workers = problem, run, int(n_workers)
        self.levels = list(levels or LEVELS)
        self.work_dir = run.path("data", "codes")
        self.local = FoilCodes(self.work_dir, levels=self.levels)
        self.costs = self.local.costs
        self.n_runs = {level: 0 for level in range(1, len(self.levels) + 1)}
        self.time = {level: 0.0 for level in range(1, len(self.levels) + 1)}
        self.pool = None

    def run_tasks(self, points: np.ndarray, levels, tag: str = "") -> tuple:
        """One run per point, at its level: outputs (m, 7) (NaN rows = failed runs) and the
        infos, in the order of the points."""
        points = np.atleast_2d(points)
        levels = np.broadcast_to(np.asarray(levels, dtype=int), (len(points),))
        weights = self.problem.weights(points[:, :self.problem.n_scores])
        tasks = [(w, p[self.problem.n_scores:], int(level))
                 for w, p, level in zip(weights, points, levels)]
        if len(tasks) == 1 or self.n_workers <= 1:
            results = [self.local.evaluate(*task) for task in tasks]
        else:
            if self.pool is None:
                self.pool = _process_pool(self.n_workers, _init_worker,
                                          (str(self.work_dir), self.levels))
            results = list(self.pool.map(_run_one, tasks))
        y = np.array([r[0] for r in results])
        for point, level, (values, info) in zip(points, levels, results):
            self.n_runs[int(level)] += 1
            self.time[int(level)] += info["time_s"]
            self.run.add_evaluation({
                "tag": tag, "level": int(level), "ok": not info["error"],
                **{f"x{i}": float(v) for i, v in enumerate(point)},
                **dict(zip(OUTPUT_NAMES, (float(v) for v in values))),
                "time_s": round(info["time_s"], 3), "error": info["error"][:200],
                "xtr": info.get("xtr", [np.nan])[0],
                "elapsed_min": round(self.run.elapsed() / 60, 3)})
        return y, [r[1] for r in results]

    def evaluate(self, points: np.ndarray, level: int, tag: str = "") -> tuple:
        """All the points at one level (start design, validation)."""
        return self.run_tasks(points, level, tag)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


def start_design(problem: RealFoilProblem, runner: CodeRunner, sizes, seed: int,
                 n_models: int = 7, costs=(1.0, 6.0), n_threads: int = 1) -> TorsorCoKriging:
    """Nested design of L = len(sizes) levels (one cost per level): sizes[0] sections of the
    family with an attitude by Latin hypercube at level 1, then for each level l > 1 sizes[l - 1]
    points chosen by maximin among the points of level l - 1 that succeeded; failed runs are left
    out (recorded in the run folder). Level l of the surrogate is level l of the runner."""
    sizes = [int(n) for n in sizes]
    if len(sizes) != len(costs):
        raise ValueError(f"start_design: {len(sizes)} sizes for {len(costs)} levels (costs)")
    scores = problem.sample_sections(sizes[0], seed)
    attitude = problem.lo + qmc.LatinHypercube(d=len(problem.lo), seed=seed).random(sizes[0]) \
        * (problem.hi - problem.lo)
    x = np.column_stack([scores, attitude])
    surrogate = TorsorCoKriging(problem.bounds(), costs=costs, seed=seed, n_models=n_models,
                                n_threads=n_threads)
    counts = []
    for level, n in enumerate(sizes, start=1):
        if level > 1:
            x = nested_subset(x, n, problem.bounds())
        y, _ = runner.evaluate(x, level, tag="start")
        ok = np.all(np.isfinite(y), axis=1)
        x, y = x[ok], y[ok]
        surrogate.add(level, x, y)
        counts.append(f"level {level} {int(ok.sum())} ok / {len(ok)}")
    runner.run.log("start design: " + ", ".join(counts))
    return surrogate


# 3/5 ---------------------------------------------------------------------------------------------
# The VPP solves, in parallel worker processes
# -------------------------------------------------------------------------------------------------
_VPP_WORKER = {}


def _init_vpp_worker(options):
    from src.vpp_coupling import FSICorrection, IntensSYVPP  # noqa: PLC0415
    fsi = FSICorrection() if options["fsi"] else None
    if options.get("vpp") == "exact":            # src/vpp_exact.py, 2026-12-17
        from src.vpp_exact import ExactVPP  # noqa: PLC0415
        _VPP_WORKER["vpp"] = ExactVPP(fsi, options["work_dir"], *options.get("degree", (10, 2)))
    else:
        _VPP_WORKER["vpp"] = IntensSYVPP(foil=options["foil"], with_hvol=options["with_hvol"], fsi=fsi,
                                         solver=options.get("solver", "engine"))
    _VPP_WORKER["version"] = None


def _worker_model(path, version):
    """The VPP of this worker and the predict of the published surrogate (read once per version)."""
    if _VPP_WORKER["version"] != version:
        with open(path, "rb") as file:
            loaded = pickle.load(file)
        if isinstance(loaded, tuple):            # (surrogate, FSI model): src/bdfoil_fsi.py, 26/11
            loaded, _VPP_WORKER["vpp"].fsi = loaded
        _VPP_WORKER["surrogate"] = loaded
        _VPP_WORKER["version"] = version
    return _VPP_WORKER["vpp"], _VPP_WORKER["surrogate"].predict


def _exact_task(task):
    """vpp_exact.ExactVPP: the states of a whole section (one surface, one build), with the exact
    dV/dC in each state when with_gradient."""
    path, version, scores, ratio, conditions, with_gradient = task
    vpp, predict = _worker_model(path, version)
    return vpp.solve_section(predict, scores, ratio, conditions, with_gradient=with_gradient)


def _vpp_task(task):
    """("solve", ...) -> state dict; ("sensitivity", ...) -> dV/dC_k. For a solve, base_state
    carries the extra starting points (IntensSYVPP.solve keeps the fastest converged state)."""
    kind, path, version, scores, ratio, twa, tws, guess, base_state, k = task
    vpp, predict = _worker_model(path, version)
    vpp.set_foil(predict, scores, ratio)
    if kind == "solve":
        return vpp.solve(twa, tws, guess=guess, extra_guesses=base_state or ())
    # the base state is solved again in THIS process: the MDS state carries over from one solve
    # to the next (path dependence), so the finite difference must take two solves of the same
    # process (with the base state of another worker, the smoke test of 2026-10-22 gave dV/dFx
    # of -32 instead of +83)
    base = vpp.solve(twa, tws, guess=base_state["unknowns"])
    if not base["success"]:
        return float("nan")
    return float(vpp.speed_sensitivities(predict, scores, twa, tws, base,
                                         stiffness_ratio=ratio, outputs=[k])[k])


class VPPPool:
    """
    The VPP solves of an update (sections x conditions) and the finite differences of the
    sensitivities (conditions x 6 coefficients), in parallel: one IntensSYVPP (MDS) per worker
    process. The surrogate goes to the workers through a pickle file, written once per new
    version (publish), read once per worker.
    Each worker has its own MDS state: the path dependence of the solve (vpp_coupling, SLSQP)
    differs from one worker to another, as it differed from one call to the next in the
    sequential loop.
    options["vpp"] == "exact" (src/vpp_exact.py): one ExactVPP per worker, one task per section
    (its surface is built once), the guesses ignored (cold start, one equilibrium per wind).
    """

    def __init__(self, run, n_workers: int, options: dict):
        self.run, self.path, self.version = run, None, 0
        self.exact = options.get("vpp") == "exact"
        self.pool = _process_pool(n_workers, _init_vpp_worker, (options,))

    def publish(self, surrogate, fsi=None) -> None:
        """The means of the surrogate for the workers (TorsorCoKriging.mean_only_copy), with the FSI
        model of the VPP when it is learned during the run (src/bdfoil_fsi.BdfoilFSI)."""
        old = self.path
        self.version += 1
        self.path = self.run.path("data", f"surrogate_v{self.version}.pkl")
        payload = surrogate.mean_only_copy() if fsi is None else (surrogate.mean_only_copy(), fsi)
        with open(self.path, "wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        if old is not None and old.exists():
            old.unlink()                  # the workers have read it (the maps are synchronous)

    def solve(self, sections, ratios, conditions, guesses=None, extra_guesses=None) -> list:
        """States [section][condition] (vpp_coupling.IntensSYVPP.solve). guesses: one starting
        point per condition (None = the fixed initial guess of the VPP); extra_guesses: None or
        [section][condition] lists of other starting points, the fastest converged state is kept
        (the solve is path dependent: profile_analysis, 2026-10-26)."""
        if self.exact:
            return list(self.pool.map(_exact_task, [(self.path, self.version, scores, float(ratio),
                                                     list(conditions), False)
                                                    for scores, ratio in zip(sections, ratios)]))
        tasks = [("solve", self.path, self.version, scores, float(ratio), twa, tws,
                  None if guesses is None else guesses[j],
                  None if extra_guesses is None else list(extra_guesses[i][j]), None)
                 for i, (scores, ratio) in enumerate(zip(sections, ratios))
                 for j, (twa, tws) in enumerate(conditions)]
        states = list(self.pool.map(_vpp_task, tasks))
        n = len(conditions)
        return [states[i * n:(i + 1) * n] for i in range(len(sections))]

    def sensitivities(self, scores, ratio, conditions, base_states, n_outputs=6) -> np.ndarray:
        """dV/dC_k (n_conditions, n_outputs) at the section, from its base states (exact: at the
        states solved again with the published model, base_states unused)."""
        if self.exact:
            states = self.pool.submit(_exact_task, (self.path, self.version, scores, float(ratio),
                                                    list(conditions), True)).result()
            return np.array([s["gradient"] for s in states])[:, :n_outputs]
        tasks = [("sensitivity", self.path, self.version, scores, float(ratio), twa, tws, None,
                  state, k)
                 for (twa, tws), state in zip(conditions, base_states) for k in range(n_outputs)]
        return np.array(list(self.pool.map(_vpp_task, tasks))).reshape(len(conditions), n_outputs)

    def close(self) -> None:
        self.pool.shutdown()


# 4/5 ---------------------------------------------------------------------------------------------
# The optimizer
# -------------------------------------------------------------------------------------------------
def gain_variance(models, sections: np.ndarray, attitudes: np.ndarray, b: np.ndarray,
                  chunk: int = 32) -> np.ndarray:
    """
    Posterior variance (m,) of the predicted gain of sections (m, n_scores) over the first row
    z_0 (the incumbent), summed over the independent co-krigings models[k]:
        Var(z) = sum_k Var[S_k(z) - S_k(z_0)],   S_k(z) = sum_c b_ck f_k(z, a_c),
    f_k the level_c level of models[k] given all its data, a_c (C, 3) the attitudes, b (C, n_models).
    With X_z the C points (z, a_c), c(., .) the prior covariance of the model and
    w(X) = L^-1 c(D, X) (sequential_design.whitened_data_covariance, L L^T = covariance of the data D):
        Var[S(z) - S(z_0)] = b^T [c(X_z, X_z) + c(X_0, X_0) - 2 c(X_z, X_0)] b - |w(X_z) b - w(X_0) b|^2,
    the prior variance of the difference minus the part the data explain. Every pair of conditions
    (c, c') and the pair (candidate, incumbent) is kept: nothing is assumed independent. Var(z_0) = 0.
    """
    n_c = len(attitudes)

    def points(z):
        return np.column_stack([np.repeat(z[None], n_c, axis=0), attitudes])

    x0 = points(sections[0])
    variance = np.zeros(len(sections))
    for model, bk in zip(models, b.T):
        level_c = np.full(n_c, model.num_levels)        # the C points of one section, top level
        u0 = to_unit(model, x0)
        # pylint: disable=protected-access
        prior_00 = bk @ model._covariance(u0, level_c, u0, level_c) @ bk
        s0 = whitened_data_covariance(model, x0, level_c) @ bk                          # (n_data,)
        for start in range(0, len(sections), chunk):     # chunks: w(X) is (n_data, chunk * C)
            part = sections[start:start + chunk]
            x = np.vstack([points(z) for z in part])
            levels = np.full(len(x), model.num_levels)
            u = to_unit(model, x)
            s = whitened_data_covariance(model, x, levels).reshape(-1, len(part), n_c) @ bk
            prior_zz = np.array([bk @ model._covariance(ui, level_c, ui, level_c) @ bk
                                 for ui in u.reshape(len(part), n_c, -1)])
            prior_z0 = (model._covariance(u, levels, u0, level_c) @ bk).reshape(len(part), n_c) @ bk
            explained = np.sum((s - s0[:, None]) ** 2, axis=0)
            variance[start:start + chunk] += prior_zz + prior_00 - 2.0 * prior_z0 - explained
    return np.maximum(variance, 0.0)                     # round-off can give -1e-20


class VPPSectionOptimizer:
    """The loop of the module docstring. vpp_pool: None (VPP solves in the main process, on
    `vpp`) or a VPPPool; `vpp` is used for its FSI correction in any case."""

    def __init__(self, problem, surrogate, runner, vpp, conditions, run, time_limit_s,
                 n_per_state=16, n_local=512, refit_every=10, update_every=10,
                 sensitivities_every=2, n_screen=256, n_top=3, kappa=1.0, seed=0,
                 start_scores=None, batch_size=1, vpp_pool=None, refit_growth=None,
                 condition_weights=None, screen_seed=None, local_fraction=0.0, radius=1.0,
                 radius_bounds=(0.1, 3.0), radius_factors=(0.7, 1.5), max_refit_size=None,
                 min_gain=0.0, convergence=None, max_restarts=0, restart_distance=2.0,
                 merge_distance=1.0, sensitivity_memory=1, fsi_runner=None, cavitation_margin=None,
                 reevaluate_every=0, n_reevaluated=3, n_gradient=0, recheck_last=False,
                 hf_by_section=False, hf_levels=None):
        """
        - refit_growth: new hyperparameters when the design has grown by this factor since the
          last fit (e.g. 1.25; a fit costs O(n^3) and the batches add many points), instead of
          every refit_every batches.
        - condition_weights: probability of each condition (the nodes of an operating profile,
          src/operating_profile.py); None = the same weight for every condition.
        - screen_seed: seed of the sections drawn by the screening (None = seed); a new one per
          run, otherwise two runs screen the same sections (runs 2 and 3, 2026-10-22).
        - local_fraction: share of the screened sections drawn around the incumbent, in a trust
          region of typical radius `radius` (whitened scores); 0 = no local search. The radius is
          multiplied by radius_factors[0] when the incumbent is kept, by radius_factors[1] when
          it changes, within radius_bounds (trust-region rule). With a local search, the clouds of
          the criterion also move the section by this radius (RealFoilProblem.cloud).
        - max_refit_size: above this design size the hyperparameters are frozen (conditioning
          only): a fit costs O(n^3), ~2.5 min at 1045 points in the third run, about an hour at
          3000 (None = no limit).
        - min_gain [kt]: a change of incumbent that gains less counts as "kept" for the radius.
        - convergence: (window, tolerance [kt]) of the convergence test, None = no test (runs 1
          to 4: until the time limit); max_restarts, restart_distance, merge_distance (whitened
          scores): the restarts (module docstring).
        - sensitivity_memory: the sensitivities are the median of that many last evaluations
          (1 = the last one).
        - fsi_runner: None, or a src.bdfoil_fsi.BdfoilRunner (plan B, 2026-11-26): the FSI of the
          VPP is then learned from the iterative FSI of bdfoil_v1 at the states of the incumbent
          (BdfoilFSI, refreshed at every new incumbent), instead of the production RS.
        - cavitation_margin: with fsi_runner, a section becomes the incumbent only if the 20th
          percentile over the strips of sigma + Cpmin (XFOIL, FSI, true speed) is >= this margin
          at every state; the candidates are checked in the order of their speed. While the
          incumbent itself fails (e.g. the start section), a feasible candidate replaces it even
          slower; if none is feasible the fastest is kept, as without the check. None = no check.
        - reevaluate_every: every that many updates, the n_reevaluated best sections of the archive by the
          screening score (current model) are solved with the trio (revisits); 0 = off.
        - n_gradient: sections along the gradient of mu added to each screening (gradient_sections); 0 = off.
        - recheck_last: record only, each update solves again the sections of the previous update with its
          own model (recheck); no decision uses it.
        - hf_by_section: high-level failures handled per section (module docstring, run_by_section); hf_levels:
          the levels whose code computes a polar per section (None = every synchronous level above 1).
        """
        self.problem, self.surrogate, self.runner, self.vpp = problem, surrogate, runner, vpp
        self.exact = getattr(vpp, "exact", False)          # src/vpp_exact.ExactVPP (--vpp exact)
        self.conditions, self.run = list(conditions), run
        weights = np.ones(len(self.conditions)) if condition_weights is None \
            else np.asarray(condition_weights, dtype=float)
        self.condition_weights = weights / weights.sum()
        self.time_limit_s = float(time_limit_s)
        self.n_per_state, self.n_local = n_per_state, n_local
        self.refit_every, self.update_every = refit_every, update_every
        self.sensitivities_every = sensitivities_every
        self.n_screen, self.n_top, self.kappa, self.seed = n_screen, n_top, kappa, seed
        self.screen_seed = seed if screen_seed is None else int(screen_seed)
        self.local_fraction, self.radius = float(local_fraction), float(radius)
        self.radius_bounds, self.radius_factors = radius_bounds, radius_factors
        self.batch_size, self.vpp_pool = int(batch_size), vpp_pool
        self.refit_growth, self.max_refit_size = refit_growth, max_refit_size
        self.fitted_size = None                            # design size at the last refit
        self.iteration, self.n_batches, self.n_updates = 0, 0, 0
        # start of the search: the given section (e.g. the current C-foil section), or the mean
        # section of the PCA
        self.incumbent = np.zeros(problem.n_scores) if start_scores is None \
            else np.asarray(start_scores, dtype=float)
        self.incumbent_states = None
        self.derivatives = None                            # (n_conditions, 6)
        # the solved states of the last update (m, d), the condition and the section (index in the
        # update, incumbent_section for the incumbent) of each (m,), the integration points and
        # the state of each
        self.states, self.state_conditions = None, None
        self.state_sections, self.incumbent_section = None, None
        self.x_int, self.int_owner = None, None
        self.history, self.updates = [], []
        # points where a run failed: excluded from the candidates (the first real run chose the
        # same failing HF point 4 times in a row, 40 s each, 2026-10-22)
        self.failed = []
        # convergence and restarts (module docstring): the gains of the updates of the current
        # region, the local optima of the converged regions
        self.min_gain, self.convergence = float(min_gain), convergence
        self.max_restarts, self.restart_distance = int(max_restarts), float(restart_distance)
        self.merge_distance, self.initial_radius = float(merge_distance), float(radius)
        self.region, self.region_gains, self.optima, self.compared = 0, [], [], []
        self.new_region = True                             # sensitivities due at the next update
        # exact sensitivities have no finite-difference noise for a median to filter: the last one
        self.sensitivity_memory = 1 if self.exact else int(sensitivity_memory)
        self.sensitivity_history = []
        # asynchronous levels (2026-11-11, src/cfd_queue.py): callables hook(optimizer) run before
        # every batch, and the highest level a batch may choose (None = every level); the levels
        # above it are filled by the hooks only
        self.hooks, self.max_sync_level = [], None
        # bdfoil_v1 FSI and XFOIL cavitation check of the incumbent (plan B, 26/11)
        self.fsi_runner, self.cavitation_margin = fsi_runner, cavitation_margin
        self.incumbent_feasible, self.rejected, self.checks = None, [], []
        # opt-in additions of 2026-12-18 (module docstring); the archive is kept across regions: its point
        # is to judge old sections again, whichever region solved them
        self.reevaluate_every, self.n_reevaluated = int(reevaluate_every), int(n_reevaluated)
        self.n_gradient = int(n_gradient)
        self.recheck_last = bool(recheck_last)
        self.archive, self.last_solved = [], None
        self.top_gradient = None                           # which screened sections came from the gradient
        # high-level failures by section (opt-in): the sections whose probe failed, with the probe's level; the
        # sections with a successful high-level run that the model does not hold (nested rule); per-batch counts
        self.hf_by_section, self._hf_levels = bool(hf_by_section), hf_levels
        self.hf_failed, self.hf_ok, self.hf_batches = [], [], []

    # --- bdfoil_v1 FSI and cavitation check (plan B, 26/11) ---
    def publish(self) -> None:
        """The surrogate (and the learned FSI model) for the VPP workers."""
        if self.vpp_pool is not None:
            self.vpp_pool.publish(self.surrogate, self.vpp.fsi if self.fsi_runner is not None else None)

    def check_section(self, scores, states) -> dict:
        """bdfoil_v1 rigid + FSI at the VPP states of a section: per-state results and cavitation."""
        from src.bdfoil_fsi import cavitation  # noqa: PLC0415
        start = time.perf_counter()
        weights = self.problem.weights(np.asarray(scores)[None])[0]
        results = self.fsi_runner.evaluate(weights, states)
        margin = -np.inf if self.cavitation_margin is None else self.cavitation_margin
        cav = cavitation(results, margin)
        entry = {"update": self.n_updates, "scores": np.asarray(scores).tolist(), **cav,
                 "time_s": time.perf_counter() - start}
        self.checks.append(entry)
        self.run.log(f"bdfoil_v1 FSI + XFOIL at {cav['n_states']} states: sigma + Cpmin p20 >= "
                     f"{cav['worst_margin_p20']:+.3f} (min over the strips {cav['worst_margin_min']:+.3f}), "
                     f"{'feasible' if cav['feasible'] else 'NOT feasible'}, {cav['n_failed']} failed, "
                     f"{cav['n_fallback']} at xtr 5 %, {entry['time_s']:.0f} s")
        return {"results": results, **cav}

    def anchor_fsi(self, scores, results) -> None:
        """The FSI model of the VPP from bdfoil_v1 at the states of this section (BdfoilFSI)."""
        from src.bdfoil_fsi import BdfoilFSI  # noqa: PLC0415
        ratio = float(self.problem.stiffness_ratios(np.asarray(scores)[None])[0])
        try:
            self.vpp.fsi = BdfoilFSI(results, anchor_ratio=ratio, anchor_scores=scores)
        except ValueError as error:
            self.run.log(f"FSI model not refreshed ({error}): the previous one is kept")
            return
        self.run.log(f"FSI model of the VPP: bdfoil_v1 at {self.vpp.fsi.n_states} states of the incumbent")

    def near_rejected(self, candidates) -> np.ndarray:
        """Sections within merge_distance / 2 of a section the cavitation check rejected."""
        if not self.rejected:
            return np.zeros(len(candidates), dtype=bool)
        d = np.linalg.norm(candidates[:, None, :] - np.array(self.rejected)[None], axis=2)
        return d.min(axis=1) < 0.5 * self.merge_distance

    def select(self, results) -> tuple:
        """The incumbent of an update among results [(mean, scores, states, speeds)], results[0] =
        the incumbent: by speed, through the cavitation check (constructor docstring)."""
        order = sorted([r for r in results[1:] if np.isfinite(r[0])], key=lambda r: -r[0])
        base = results[0][0] if np.isfinite(results[0][0]) else -np.inf
        refused = []
        for r in order:
            if self.incumbent_feasible and r[0] <= base:
                break
            check = self.check_section(r[1], r[2])
            if check["feasible"]:
                self.rejected.extend(np.asarray(q[1]).copy() for q, _ in refused)
                self.anchor_fsi(r[1], check["results"])
                self.incumbent_feasible = True
                return r
            refused.append((r, check))
        if not self.incumbent_feasible and refused and refused[0][0][0] > base:
            # nothing feasible and the incumbent fails too: the fastest one, as without the check
            (r, check), others = refused[0], refused[1:]
            self.rejected.extend(np.asarray(q[1]).copy() for q, _ in others)
            self.anchor_fsi(r[1], check["results"])
            self.incumbent_feasible = False
            self.run.log("no candidate passes the cavitation check: the fastest one is kept (not feasible)")
            return r
        self.rejected.extend(np.asarray(q[1]).copy() for q, _ in refused)
        return results[0]

    # --- VPP pieces ---
    def solve_sections(self, sections, guesses=None, extra_guesses=None) -> list:
        """States [section][condition] of several sections, with the current surrogate
        (guesses, extra_guesses: VPPPool.solve)."""
        ratios = self.problem.stiffness_ratios(np.array(sections))
        if self.vpp_pool is not None:                # the surrogate published by update()
            return self.vpp_pool.solve(sections, ratios, self.conditions, guesses, extra_guesses)
        if self.exact:                               # one surface per section, guesses ignored
            return [self.vpp.solve_section(self.surrogate.predict, scores, ratio, self.conditions)
                    for scores, ratio in zip(sections, ratios)]
        out = []
        for i, (scores, ratio) in enumerate(zip(sections, ratios)):
            self.vpp.set_foil(self.surrogate.predict, scores, ratio)
            out.append([self.vpp.solve(twa, tws, guess=None if guesses is None else guesses[j],
                                       extra_guesses=() if extra_guesses is None
                                       else extra_guesses[i][j])
                        for j, (twa, tws) in enumerate(self.conditions)])
        return out

    def solve_section(self, scores, guesses=None, extra_guesses=None) -> list:
        return self.solve_sections([scores], guesses,
                                   None if extra_guesses is None else [extra_guesses])[0]

    def state_points(self, scores, states) -> np.ndarray:
        return np.array([np.concatenate([scores, [s["Cant_Eff"], s["Rake_Eff"], s["Yaw_Eff"]]])
                         for s in states])

    def sensitivities(self) -> None:
        """dV/dC_k at the solved states of the incumbent (the other conditions keep their
        previous values: a state without equilibrium has no sensitivity)."""
        ratio = float(self.problem.stiffness_ratios(self.incumbent)[0])
        solved = [j for j, s in enumerate(self.incumbent_states) if s["success"]]
        conditions = [self.conditions[j] for j in solved]
        states = [self.incumbent_states[j] for j in solved]
        derivatives = np.full((len(self.conditions), 6), np.nan)
        if solved and self.vpp_pool is not None:
            derivatives[solved] = self.vpp_pool.sensitivities(self.incumbent, ratio, conditions,
                                                              states)
        elif solved and self.exact:
            derivatives[solved] = self.vpp.sensitivities(self.surrogate.predict, self.incumbent,
                                                         ratio, conditions)
        elif solved:
            derivatives[solved] = np.array([
                self.vpp.speed_sensitivities(self.surrogate.predict, self.incumbent, twa, tws,
                                             state, stiffness_ratio=ratio)
                for (twa, tws), state in zip(conditions, states)])
        bad = ~np.isfinite(derivatives)
        if bad.any():
            # a failed solve: keep the previous value of that derivative (0 the first time)
            previous = self.derivatives if self.derivatives is not None \
                else np.zeros_like(derivatives)
            derivatives[bad] = previous[bad]
            self.run.log(f"speed sensitivities: {bad.sum()} failed solves, previous values kept")
        # the median of the last evaluations at this incumbent's region (module docstring)
        self.sensitivity_history.append(derivatives)
        self.derivatives = np.median(self.sensitivity_history[-self.sensitivity_memory:], axis=0)
        outliers = np.abs(derivatives - self.derivatives) > 0.3 * np.abs(self.derivatives)
        if self.sensitivity_memory > 1 and outliers.any():
            self.run.log(f"speed sensitivities: {outliers.sum()} values more than 30 % from the "
                         f"median of the last {self.sensitivity_memory} evaluations, median kept")
        self.run.log("speed sensitivities dV/dC (rows = conditions): "
                     + np.array2string(self.derivatives, precision=2, suppress_small=True))

    def screen(self) -> np.ndarray:
        """
        Scores (n_top, k) of the best sections by mu + kappa sigma, over the solved states c of
        the incumbent, with the probabilities w_c of the conditions:
            mu = sum_c w_c dV_c / sum_c w_c,   sigma^2 = Var[mu], exact (first_order_scores:
        covariances between the conditions and between the section and the incumbent kept).
        The screened sections: local_fraction of them around the incumbent (trust region of
        radius self.radius), the others anywhere in the family.
        """
        seed = self.screen_seed + 31 * self.n_updates
        n_local = int(round(self.local_fraction * self.n_screen))
        parts = [self.incumbent[None]]
        if n_local:
            parts.append(self.problem.local_sections(self.incumbent, self.radius, n_local,
                                                     seed + 1))
        parts.append(self.problem.sample_sections(self.n_screen - n_local, seed))
        if self.n_gradient:                            # after the others: their indices are unchanged
            gradient, n_proposed, norm_g = self.gradient_sections()
            parts.append(gradient)
        candidates = np.vstack(parts)
        n_gradient = len(parts[-1]) if self.n_gradient else 0
        is_gradient = np.arange(len(candidates)) >= len(candidates) - n_gradient
        near = self.near_rejected(candidates)
        near[0] = False
        candidates = candidates[~near]                 # not again near a section that cavitates
        is_gradient = is_gradient[~near]
        gain, sigma = self.first_order_scores(candidates)
        score = gain + self.kappa * sigma
        order = np.argsort(-score[1:])[:self.n_top] + 1
        # incumbent_sigma: 0 up to round-off since the exact variance (kept for older runs' format)
        self.last_screen = {"gain": gain[order].tolist(), "sigma": sigma[order].tolist(),
                            "incumbent_sigma": float(sigma[0]), "n_local": len(parts[1])
                            if n_local else 0, "local_in_top": int(np.sum(order <= len(parts[1])))
                            if n_local else 0}
        self.top_gradient = is_gradient[order]
        if self.n_gradient:
            self.last_screen["gradient"] = {"norm": norm_g, "proposed": n_proposed, "in_family": n_gradient,
                                            "in_top": int(self.top_gradient.sum())}
        return candidates[order]

    def gain_gradient(self) -> np.ndarray:
        """Gradient (k,) in the scores of the first-order predicted gain mu at the incumbent
        (first_order_scores): g = sum_c w_c d_c . dF/dz (z_0, a_c) / sum_c w_c, FSI term included.
        Centred differences of step GRADIENT_STEP (mfego's co-kriging has no input derivative; checked
        against the analytic derivative of its mean in verifications_boucle_cosa.ipynb)."""
        k = self.problem.n_scores
        eye = GRADIENT_STEP * np.eye(k)
        gain, _ = self.first_order_scores(np.vstack([self.incumbent[None], self.incumbent + eye,
                                                     self.incumbent - eye]), with_sigma=False)
        return (gain[1:k + 1] - gain[k + 1:]) / (2.0 * GRADIENT_STEP)

    def gradient_sections(self) -> tuple:
        """
        The n_gradient candidates of one gradient step: z_0 + t radius g / |g|, t = 1/n, 2/n, ..., 1,
        radius = the trust-region radius, measured as local_sections (Euclidean distance of the scores).
        Simple version: a candidate outside the family is dropped, not projected (a projection on the
        domain would be a second algorithm). Returns (sections (m, k), number proposed, |g|); no candidate
        when |g| is 0 or not finite.
        """
        g = self.gain_gradient()
        norm_g = float(np.linalg.norm(g))
        if not np.isfinite(norm_g) or norm_g == 0.0:
            self.run.log(f"gradient step: |g| = {norm_g}, no gradient candidate")
            return np.zeros((0, self.problem.n_scores)), 0, norm_g
        steps = np.arange(1, self.n_gradient + 1) / self.n_gradient
        sections = self.incumbent + np.outer(steps * self.radius, g / norm_g)
        return sections[self.problem.family.contains(self.problem.weights(sections))], len(sections), norm_g

    def first_order_scores(self, candidates: np.ndarray, with_sigma: bool = True) -> tuple:
        """
        mu and sigma of the screening (screen) for sections (m, k) whose first row is the
        incumbent z_0 (its mu and sigma are 0). Over the solved states c of the incumbent, with
        b_ck = w_c d_ck / sum_c w_c and m_k, f_k the mean and the GP of co-kriging k:
            mu(z)      = sum_c sum_k b_ck [m_k(z, a_c) - m_k(z_0, a_c)]  (+ the FSI term),
            sigma^2(z) = Var[mu(z)] = sum_k Var[sum_c b_ck (f_k(z, a_c) - f_k(z_0, a_c))]
        (gain_variance). Two conditions whose equilibrium attitudes are close have correlated
        model errors; the old sum of variances, sum_c b_ck^2 Var f_k(z, a_c), took them as
        independent and gave the incumbent a sigma: about 3 times too small a sigma on the run of
        2026-11-25 (cosa_study/01_ameliorations_cosa). The FSI term is taken as certain.
        with_sigma False: mu only (sigma returned as 0), e.g. for the gradient.
        """
        ratios = self.problem.stiffness_ratios(candidates)
        gain = np.zeros(len(candidates))
        attitudes, b = [], []
        total = 0.0
        for j, state in enumerate(self.incumbent_states):
            if not state["success"]:
                continue
            w = self.condition_weights[j]
            total += w
            attitude = np.array([state["Cant_Eff"], state["Rake_Eff"], state["Yaw_Eff"]])
            x = np.column_stack([candidates, np.repeat(attitude[None], len(candidates), 0)])
            means = self.surrogate.predict(x)[:, :6]
            gain += w * (means - means[0]) @ self.derivatives[j]
            if self.vpp.fsi is not None:
                # the FSI correction of a section = its stiffness ratio x the one of the RS
                delta = self.vpp.fsi(attitude[None], state["speed"])[0, :6]
                gain += w * (ratios - ratios[0]) * (delta @ self.derivatives[j])
            attitudes.append(attitude)
            b.append(w * self.derivatives[j])
        if total == 0.0:                                # no solved state: nothing to rank on
            return gain, np.zeros(len(candidates))
        if not with_sigma:
            return gain / total, np.zeros(len(candidates))
        variance = gain_variance(self.surrogate.models[:6], candidates, np.array(attitudes),
                                 np.array(b))
        return gain / total, np.sqrt(variance) / total

    def update(self) -> None:
        """Screening, full VPP of the best candidates and of the incumbent, new integration
        points, new sensitivities (module docstring)."""
        start = time.perf_counter()
        self.publish()                               # the model of this update, for the workers
        if self.incumbent_states is None:
            # several starting points: from the fixed guess alone the solve can stop on a slow
            # "successful" equilibrium (module docstring)
            self.incumbent_states = self.solve_section(
                self.incumbent, extra_guesses=[GENERIC_GUESSES] * len(self.conditions))
            if self.fsi_runner is not None:
                # a new region (or the start): its FSI from bdfoil_v1, then its states again with it
                check = self.check_section(self.incumbent, self.incumbent_states)
                self.incumbent_feasible = check["feasible"]
                self.anchor_fsi(self.incumbent, check["results"])
                self.publish()
                self.incumbent_states = self.solve_section(
                    self.incumbent, guesses=[s["unknowns"] for s in self.incumbent_states],
                    extra_guesses=[GENERIC_GUESSES] * len(self.conditions))
        if self.derivatives is None or self.new_region \
                or self.n_updates % self.sensitivities_every == 0:
            self.sensitivities()
            self.new_region = False
        top = self.screen()
        sections = [self.incumbent] + list(top)
        sources = ["incumbent"] + ["gradient" if g else "screen" for g in self.top_gradient]
        reevaluation_start = time.perf_counter()
        revisits = self.revisits(sections)
        reevaluation_s = time.perf_counter() - reevaluation_start
        guesses = [s["unknowns"] for s in self.incumbent_states]
        all_states = self.solve_sections(sections, guesses)
        if revisits:
            solve_start = time.perf_counter()
            all_states += self.solve_sections([e["scores"] for e in revisits], guesses)
            reevaluation_s += time.perf_counter() - solve_start
            sections += [e["scores"] for e in revisits]
            sources += ["archive"] * len(revisits)
        # the speed of a section: probability-weighted mean over the conditions solved for ALL
        # the sections of the update, so that they are compared on the same conditions
        solved = np.array([[s["success"] for s in states] for states in all_states])
        weights = self.condition_weights * solved.all(axis=0)
        common = weights > 0.0                       # 0 * nan = nan: an unsolved speed must not enter the sum
        results = []
        for scores, states in zip(sections, all_states):
            speeds = np.array([s["speed"] for s in states])
            mean = float(np.sum(weights[common] * speeds[common]) / weights.sum()) if weights.sum() > 0 \
                else np.nan
            results.append((mean, scores, states,
                            [s["speed"] if s["success"] else np.nan for s in states]))
        n_checks = len(self.checks)
        if self.fsi_runner is not None and self.cavitation_margin is not None:
            best = self.select(results)
        else:
            best = max(results, key=lambda r: r[0] if np.isfinite(r[0]) else -np.inf)
            if self.fsi_runner is not None and best is not results[0]:
                self.anchor_fsi(best[1], self.check_section(best[1], best[2])["results"])
        changed = best[1] is not self.incumbent and not np.allclose(best[1], self.incumbent)
        # gain of the update: new incumbent against the old one (results[0]), same conditions;
        # the speed itself is not comparable from one update to the next (other model, other
        # conditions solved for all)
        gain = best[0] - results[0][0] if changed else 0.0
        gain = float(gain) if np.isfinite(gain) else 0.0
        self.region_gains.append(gain)
        self.incumbent, self.incumbent_states = best[1], best[2]
        if self.local_fraction > 0.0:
            # trust region of the local search: wider when the incumbent changes by at least
            # min_gain, narrower otherwise
            low, high = self.radius_bounds
            shrink, grow = self.radius_factors
            self.radius = min(high, self.radius * grow) if changed and gain >= self.min_gain \
                else max(low, self.radius * shrink)
        # the solved states of the 4 sections, the condition of each, the integration points
        rows = [(self.state_points(r[1], [s])[0], j, i) for i, r in enumerate(results)
                for j, s in enumerate(r[2]) if s["success"]]
        self.states = np.array([row[0] for row in rows])
        self.state_conditions = np.array([row[1] for row in rows])
        self.state_sections = np.array([row[2] for row in rows])
        self.incumbent_section = next(i for i, r in enumerate(results) if r is best)
        self.x_int, self.int_owner = self.problem.cloud(
            self.states, self.n_per_state, self.seed + self.iteration, self.section_radius())
        winner = sources[self.incumbent_section]
        extra = {}                                   # records of the opt-in additions (absent when off)
        if self.reevaluate_every:
            n_main = len(sections) - len(revisits)
            extra["reevaluated"] = [{"scores": np.asarray(e["scores"]).tolist(),
                                     "previous_update": e["update"], "previous_speed": e["speed"],
                                     "previous_sizes": e["sizes"], "new_speed": results[n_main + i][0]}
                                    for i, e in enumerate(revisits)]
            extra["reevaluated_became_incumbent"] = winner == "archive"
            extra["reevaluation_s"] = reevaluation_s
        if self.n_gradient:
            extra["gradient_became_incumbent"] = winner == "gradient"
        if self.reevaluate_every:                    # the archive is feature 1's: kept only when it is on
            for r, source in zip(results, sources):  # after the records: they read the previous entries
                self.remember(r[1], r[0], source)
            extra["archive_size"] = len(self.archive)
        if self.recheck_last:
            extra["recheck"] = self.recheck(results)
        if self.hf_by_section:                       # record only: no decision reads it
            extra["incumbent_hf_ok"] = self.has_hf_run(self.incumbent)
            if not extra["incumbent_hf_ok"]:
                self.run.log(f"update {self.n_updates}: the incumbent has no successful high-level run of its own")
        record = {"update": self.n_updates, "iteration": self.iteration,
                  "elapsed_min": self.run.elapsed() / 60, "cost": self.surrogate.cost,
                  **self.size_columns(),
                  "incumbent_speed": float(best[0]), "incumbent_speeds": best[3],
                  "probability_compared": float(weights.sum()), "radius": self.radius,
                  "changed": bool(changed), "update_gain": gain, "region": self.region,
                  "candidate_speeds": [float(r[0]) for r in results],
                  # "gain" = the screened predicted gains (list), as in the updates.json of older runs
                  "incumbent": self.incumbent.tolist(), **self.last_screen,
                  "incumbent_feasible": self.incumbent_feasible,
                  "checks": [{k: v for k, v in c.items() if k != "scores"} for c in self.checks[n_checks:]],
                  **extra, "time_s": time.perf_counter() - start}
        self.updates.append(record)
        self.run.log(f"update {self.n_updates}: incumbent speed {best[0]:.4f} kt "
                     f"({'new' if changed else 'kept'}, gain {gain:.4f} kt), candidates "
                     f"{np.round(record['candidate_speeds'], 3)}, on "
                     f"{100 * weights.sum():.0f} % of the probability, radius {self.radius:.2f}, "
                     f"region {self.region}, {record['time_s']:.0f} s")
        if revisits:
            self.run.log(f"update {self.n_updates}: re-evaluation of {len(revisits)} of {len(self.archive)} "
                         "archived sections, speeds " + ", ".join(
                             f"{e['previous_speed']:.4f} (update {e['previous_update']}) -> "
                             f"{e['new_speed']:.4f}" for e in extra["reevaluated"])
                         + f" kt, {'one became the incumbent' if winner == 'archive' else 'none won'}, "
                         f"{reevaluation_s:.1f} s")
        if self.n_gradient:
            info = self.last_screen["gradient"]
            self.run.log(f"update {self.n_updates}: gradient step |g| {info['norm']:.3g} kt/score, "
                         f"{info['proposed']} proposed, {info['in_family']} in the family, {info['in_top']} "
                         f"in the top {self.n_top}"
                         f"{', one became the incumbent' if winner == 'gradient' else ''}")
        if extra.get("recheck"):
            pairs = extra["recheck"]["pairs"]
            self.run.log(f"update {self.n_updates}: sections of update {self.n_updates - 1} on this model, "
                         "gain over its incumbent then -> now [kt]: " + ", ".join(
                             f"{p['gain_then']:+.4f} -> {p['gain_now']:+.4f}" for p in pairs))
        self.n_updates += 1

    def recheck(self, results) -> dict:
        """Record only (recheck_last): the sections solved by the previous update (its incumbent first),
        solved again with this update's model; for each, its gain over that incumbent as the previous update
        saw it and as seen now, weighted speeds on the conditions solved by both sections, at both times.
        Then keeps this update's sections for the next one. No decision reads it (with the old, path-dependent
        VPP the extra solves can still shift later solves of a worker; the exact VPP starts cold)."""
        out = None
        if self.last_solved is not None:
            then = self.last_solved
            reference = then["sections"][0]
            states = self.solve_sections([s["scores"] for s in then["sections"]])
            now = [np.array([s["speed"] if s["success"] else np.nan for s in st]) for st in states]
            pairs = [{"scores": s["scores"].tolist(), "gain_then": self._gap(s["speeds"], reference["speeds"]),
                      "gain_now": self._gap(v, now[0])} for s, v in zip(then["sections"][1:], now[1:])]
            out = {"previous_update": then["update"], "reference_scores": reference["scores"].tolist(),
                   "sizes_then": then["sizes"], "sizes_now": list(self.surrogate.sizes), "pairs": pairs}
        self.last_solved = {"update": self.n_updates, "sizes": list(self.surrogate.sizes),
                            "sections": [{"scores": np.array(r[1], dtype=float),
                                          "speeds": np.array(r[3], dtype=float)} for r in results]}
        return out

    def _gap(self, speeds, reference) -> float:
        """Weighted speed of `speeds` minus `reference` on the conditions solved by both (NaN if none)."""
        both = np.isfinite(speeds) & np.isfinite(reference)
        if not both.any():
            return float("nan")
        w = self.condition_weights[both]
        return float(np.sum(w * (speeds - reference)[both]) / w.sum())

    # --- archive and re-evaluation (opt-in, 2026-12-18) ---
    def remember(self, scores, speed, source="") -> None:
        """Archive of the sections solved in an update: scores, update and model sizes of their last solve,
        their weighted speed then (comparable within that update only: other model, other conditions solved
        for all), the source of their first solve. "Same section": np.allclose, as update()'s `changed`."""
        entry = next((e for e in self.archive if np.allclose(e["scores"], scores)), None)
        if entry is None:
            entry = {"scores": np.array(scores, dtype=float), "first_update": self.n_updates, "source": source,
                     "n_solved": 0, "region": self.region}
            self.archive.append(entry)
        entry.update(update=self.n_updates, speed=float(speed), sizes=list(self.surrogate.sizes))
        entry["n_solved"] += 1

    def revisits(self, solved) -> list:
        """Archive entries to solve again in this update (every reevaluate_every updates): the whole archive
        ranked by the screening score mu + kappa sigma with the current model (first_order_scores, no VPP),
        the n_reevaluated best that are neither a section of `solved` (incumbent and trio, np.allclose) nor
        near a section the cavitation check rejected (as screen)."""
        if not self.reevaluate_every or self.n_updates % self.reevaluate_every or not self.archive:
            return []
        entries = [e for e in self.archive if not any(np.allclose(e["scores"], s) for s in solved)]
        if entries:
            near = self.near_rejected(np.array([e["scores"] for e in entries]))
            entries = [e for e, n in zip(entries, near) if not n]
        if not entries:
            return []
        gain, sigma = self.first_order_scores(np.vstack([self.incumbent[None]]
                                                        + [e["scores"][None] for e in entries]))
        order = np.argsort(-(gain + self.kappa * sigma)[1:])[:self.n_reevaluated]
        return [entries[i] for i in order]

    def section_radius(self) -> float:
        """How far the clouds of the criterion move the section: the trust-region radius with
        a local search, 0 (section of the state only) without."""
        return self.radius if self.local_fraction > 0.0 else 0.0

    def gain_functionals(self) -> np.ndarray:
        """
        (F, N, 6) signed weights A of the integration points: row s is the predicted gain of a
        solved section s over the incumbent, as a linear functional of each co-kriging k,
            G_s = sum_k sum_i A[s, i, k] f_k(x_i),
            A[s, i, k] = +a_ik on the points of section s, -a_ik on those of the incumbent, 0 else,
            a_ik = w_c (dV/dC_k)_c / (number of points of the state of i),
        c the condition of the state of point i, on the conditions solved for both sections (a
        state counts for the probability of its condition, whatever the number of its points
        kept). The infill reduces sum_s Var[G_s] (vpp_targeted.choose): the decision of the next
        update, "is s better than the incumbent". With no other solved section (n_top = 0, or
        all their solves failed), the one functional is the incumbent's own speed, A = +a.
        """
        conditions = self.state_conditions[self.int_owner]
        sections = self.state_sections[self.int_owner]
        counts = np.bincount(self.int_owner, minlength=len(self.states))[self.int_owner]
        a = (self.condition_weights[conditions] / counts)[:, None] * self.derivatives[conditions]
        incumbent = sections == self.incumbent_section
        others = [s for s in np.unique(self.state_sections) if s != self.incumbent_section]
        if not others:
            return a[None]
        rows = []
        for s in others:
            common = np.intersect1d(self.state_conditions[self.state_sections == s],
                                    self.state_conditions[self.state_sections
                                                          == self.incumbent_section])
            sign = ((sections == s).astype(float) - incumbent) * np.isin(conditions, common)
            rows.append(sign[:, None] * a)
        return np.array(rows)

    # --- convergence and restarts (module docstring) ---
    def converged(self) -> bool:
        """The region of the search has converged: its last convergence[0] updates gained less
        than convergence[1] kt in all, or its incumbent is in the basin of an optimum already
        found (closer than merge_distance)."""
        if self.convergence is None:
            return False
        window, tolerance = self.convergence
        # positive parts: a loss must not hide a gain (gains < 0 only via select, cavitating incumbent)
        if len(self.region_gains) >= window \
                and sum(max(g, 0.0) for g in self.region_gains[-window:]) < tolerance:
            return True
        return any(np.linalg.norm(self.incumbent - optimum["scores"]) < self.merge_distance
                   for optimum in self.optima)

    def restart(self) -> None:
        """Keeps the incumbent as a local optimum and starts a new region from the best screened
        section of the whole family (mu + kappa sigma, as screen) at least restart_distance from
        every optimum; its states are solved at the next update."""
        last = self.updates[-1]
        self.optima.append({"scores": self.incumbent.copy(), "states": self.incumbent_states,
                            "region": self.region, "speed": last["incumbent_speed"],
                            "update": last["update"], "elapsed_min": last["elapsed_min"]})
        pool = self.problem.sample_sections(4 * self.n_screen,
                                            self.screen_seed + 31 * self.n_updates + 17)
        distances = np.min([np.linalg.norm(pool - optimum["scores"], axis=1)
                            for optimum in self.optima], axis=0)
        far = pool[distances >= self.restart_distance]
        if not len(far):
            far = pool[[np.argmax(distances)]]               # the farthest one, failing better
        gain, sigma = self.first_order_scores(np.vstack([self.incumbent[None], far]))
        best = int(np.argmax(gain[1:] + self.kappa * sigma[1:]))
        distance = min(np.linalg.norm(far[best] - optimum["scores"]) for optimum in self.optima)
        self.region += 1
        self.incumbent, self.incumbent_states = far[best], None
        self.incumbent_feasible = None                       # checked at the next update
        self.radius, self.region_gains = self.initial_radius, []
        self.new_region, self.sensitivity_history = True, []
        self.run.log(f"region {self.region - 1} converged (update {last['update']}, incumbent "
                     f"speed {last['incumbent_speed']:.4f} kt): region {self.region} starts from a "
                     f"section at distance {distance:.2f} of the optima, predicted gain "
                     f"{gain[1 + best]:+.3f} +- {sigma[1 + best]:.3f} kt")

    def compare_optima(self) -> None:
        """The local optima of the regions and the incumbent, solved again with the current
        surrogate from every state known at each condition and GENERIC_GUESSES; the best
        weighted speed over the conditions solved for all becomes the incumbent."""
        self.publish()
        entries = self.optima + [{"scores": self.incumbent, "states": self.incumbent_states,
                                  "region": self.region}]
        known = [[e["states"][j]["unknowns"] for e in entries if e["states"][j]["success"]]
                 + GENERIC_GUESSES for j in range(len(self.conditions))]
        all_states = self.solve_sections([e["scores"] for e in entries],
                                         extra_guesses=[known] * len(entries))
        solved = np.array([[s["success"] for s in states] for states in all_states])
        weights = self.condition_weights * solved.all(axis=0)
        common = weights > 0.0                       # 0 * nan = nan (update)
        speeds = [float(np.sum(weights[common] * np.array([s["speed"] for s in states])[common])
                        / weights.sum()) if weights.sum() > 0 else np.nan for states in all_states]
        if not np.isfinite(speeds).any():
            self.run.log("local optima: no condition solved for all of them, incumbent kept")
            return
        best = int(np.nanargmax(speeds))
        self.compared = [{"region": e["region"], "scores": np.asarray(e["scores"]).tolist(),
                          "speed_when_found": e.get("speed"), "final_speed": s,
                          "final_speeds": [st["speed"] if st["success"] else None for st in states],
                          "best": i == best}
                         for i, (e, s, states) in enumerate(zip(entries, speeds, all_states))]
        self.run.log("local optima with the final surrogate, on "
                     f"{100 * weights.sum():.0f} % of the probability: "
                     + ", ".join(f"region {e['region']} {s:.4f} kt" for e, s in zip(entries, speeds))
                     + f" -> region {entries[best]['region']}")
        if best != len(entries) - 1:
            self.incumbent, self.incumbent_states = entries[best]["scores"], all_states[best]
            self.new_region, self.sensitivity_history = True, []
            self.region = entries[best]["region"]          # the final update is that region's
            if self.fsi_runner is not None:                # its own FSI for the final update
                check = self.check_section(self.incumbent, self.incumbent_states)
                self.incumbent_feasible = check["feasible"]
                self.anchor_fsi(self.incumbent, check["results"])
        else:
            self.incumbent_states = all_states[best]

    # --- one batch and the loop ---
    def candidates(self) -> tuple:
        """Candidates (M, d) and their missing levels (M, L): new points in clouds around the
        states (n_local in all; the section moves too with a local search), minus the neighbours
        of failed runs. The points far from the states and the LF points without HF of earlier
        batches are no longer candidates: in the third run, 100 % of the choices were near the
        states and 2 HF out of 252 were on an earlier LF point (2026-10-23)."""
        x_cand, _ = self.problem.cloud(self.states, max(1, self.n_local // len(self.states)),
                                       self.seed + 7 * self.iteration + 1, self.section_radius())
        missing = np.ones((len(x_cand), self.surrogate.n_levels), dtype=bool)
        if self.failed:
            # distance in the unit cube of the bounds, as sequential_design.EXCLUSION_RADIUS
            span = np.array([b[1] - b[0] for b in self.problem.bounds()])
            gaps = np.abs(x_cand[:, None, :] - np.array(self.failed)[None]) / span
            keep = np.min(np.max(gaps, axis=2), axis=1) > EXCLUSION_RADIUS
            x_cand, missing = x_cand[keep], missing[keep]
        k = self.problem.n_scores
        for scores, level in self.hf_failed if self.hf_by_section else []:
            # exact match on the section (np.allclose), not a neighbourhood: nothing is assumed about nearby
            # sections; the levels from the probe's up are closed (nested design), the lower ones stay open
            missing[np.all(np.isclose(x_cand[:, :k], scores), axis=1), level - 1:] = False
        return x_cand, missing

    # --- high-level failures by section (opt-in, module docstring) ---
    @property
    def hf_levels(self) -> list:
        """The levels whose code computes a polar per section (default: every synchronous level above 1)."""
        if self._hf_levels is not None:
            return [int(level) for level in self._hf_levels]
        return list(range(2, (self.max_sync_level or self.surrogate.n_levels) + 1))

    def has_hf_run(self, scores) -> bool:
        """The section (np.allclose on the scores) has a successful run at a level of hf_levels in this run: a
        point of that level in the model (start design included), or a success the nested rule left out."""
        k = self.problem.n_scores
        scores = np.asarray(scores, dtype=float)
        if any(np.allclose(s, scores) for s in self.hf_ok):
            return True
        for level in self.hf_levels:
            x = self.surrogate.x_lists[level - 1] if level <= len(self.surrogate.x_lists) else np.zeros((0, k))
            if len(x) and np.any(np.all(np.isclose(np.asarray(x)[:, :k], scores), axis=1)):
                return True
        return False

    def _run_some(self, choices, tasks, rows) -> dict:
        """runner.run_tasks on tasks[rows] (one call, the tag of the batch): {(choice, level): (values, info)}."""
        picked = [tasks[r] for r in rows]
        if not picked:
            return {}
        y, infos = self.runner.run_tasks(np.array([choices[i]["x"] for i, _ in picked]),
                                         [level for _, level in picked], tag=f"batch{self.n_batches}")
        return {task: (y[row], infos[row]) for row, task in enumerate(picked)}

    def run_by_section(self, choices, tasks) -> dict:
        """
        The codes of a batch with hf_by_section, in two calls of runner.run_tasks (same tag):
          1. every task at a level outside hf_levels, every high-level task of a section that already has a
             successful high-level run (has_hf_run), and ONE probe per other section (its lowest-level task, the
             first in the batch's order among equals), all in parallel;
          2. the other high-level tasks of the sections whose probe succeeded (polar cached by then).
        A section whose probe failed goes to hf_failed (exact match, candidates); its other tasks are not run:
        NaN values and info["skipped"], so step() handles them exactly as failed runs (no value added, point
        excluded, nested rule). Returns {(choice, level): (values, info)}.
        """
        k, high = self.problem.n_scores, set(self.hf_levels)
        first, groups = [], []                       # groups: [scores, task rows] of the sections to probe
        for row, (i, level) in enumerate(tasks):
            scores = choices[i]["x"][:k]
            if level not in high or self.has_hf_run(scores):
                first.append(row)
                continue
            group = next((g for g in groups if np.allclose(g[0], scores)), None)
            if group is None:
                groups.append([scores, [row]])
            else:
                group[1].append(row)
        probes = [min(rows, key=lambda r: tasks[r][1]) for _, rows in groups]
        results = self._run_some(choices, tasks, sorted(first + probes))
        then, n_skipped, n_failed = [], 0, 0
        for (scores, rows), probe in zip(groups, probes):
            values, info = results[tasks[probe]]
            rest = [r for r in rows if r != probe]
            if np.all(np.isfinite(values)):
                then.extend(rest)
                continue
            n_failed += 1
            self.hf_failed.append((np.array(scores, dtype=float), tasks[probe][1]))
            reason = f"skipped: the first level-{tasks[probe][1]} run of its section failed"
            for r in rest:
                results[tasks[r]] = (np.full_like(values, np.nan, dtype=float),
                                     {"error": reason, "time_s": 0.0, "skipped": True})
            n_skipped += len(rest)
        if then:
            results.update(self._run_some(choices, tasks, sorted(then)))
        for (i, level), (values, info) in results.items():
            scores = choices[i]["x"][:k]
            if level in high and np.all(np.isfinite(values)) and not self.has_hf_run(scores):
                self.hf_ok.append(np.array(scores, dtype=float))
        entry = {"batch": self.n_batches, "hf_probes": len(probes), "hf_failed_sections": n_failed,
                 "hf_skipped": n_skipped}
        self.hf_batches.append(entry)
        self.run.log(f"batch {self.n_batches}: high level by section, {len(probes)} probes, {n_failed} failed "
                     f"sections, {n_skipped} high-level tasks skipped, {len(then)} run after their probe")
        return results

    def hf_summary(self) -> str:
        """Totals of run_by_section and the returned sections (incumbent, other local optima) without a
        successful high-level run of their own (record only)."""
        sections = {"final incumbent": self.incumbent,
                    **{f"region {e['region']}": np.array(e["scores"]) for e in self.compared if not e["best"]}}
        without = [name for name, scores in sections.items() if not self.has_hf_run(scores)]
        skipped = sum(b["hf_skipped"] for b in self.hf_batches)
        flag = ("returned sections WITHOUT a successful high-level run of their own: " + ", ".join(without)
                if without else "every returned section has a successful high-level run of its own")
        return (f"high level by section: {sum(b['hf_probes'] for b in self.hf_batches)} probes, "
                f"{len(self.hf_failed)} failed sections, {skipped} high-level tasks skipped; {flag}")

    levels_to_run = staticmethod(levels_to_run)     # vpp_targeted.levels_to_run

    def size_columns(self) -> dict:
        """Design size of every level for the records: n_l1 ... n_lL, plus n_lf (level 1) and
        n_hf (level L, the reference) kept for the figures and analyses of the earlier runs."""
        sizes = self.surrogate.sizes
        return {"n_lf": sizes[0], "n_hf": sizes[-1],
                **{f"n_l{l}": n for l, n in enumerate(sizes, start=1)}}

    def step(self) -> list:
        """One batch (module docstring): choices, codes in parallel, data. Returns the records."""
        start = time.perf_counter()
        size = sum(self.surrogate.sizes)
        if self.refit_growth:
            refit = self.fitted_size is None or size >= self.refit_growth * self.fitted_size
        else:
            refit = self.n_batches % self.refit_every == 0
        if refit and self.fitted_size is not None and not self.refit_allowed(size):
            refit = False                                  # hyperparameters frozen (docstring)
        self.surrogate.fit(refit=refit)
        if refit:
            self.fitted_size = size
            self.run.log(f"batch {self.n_batches}: hyperparameters refitted on {size} points")
        if self.converged():
            if len(self.optima) >= self.max_restarts:
                self.run.log(f"region {self.region} converged, no restart left: end of the loop")
                return []
            self.restart()
        update_start = time.perf_counter()
        if self.n_batches % self.update_every == 0 or self.states is None \
                or self.incumbent_states is None:
            self.update()
        update_s = time.perf_counter() - update_start
        weights = self.gain_functionals()                 # (F, N, 6): Cpmin weight 0
        x_cand, missing = self.candidates()
        if self.max_sync_level is not None:                # the asynchronous levels are not chosen here
            missing[:, self.max_sync_level:] = False
        choices = []
        for _ in range(self.batch_size):
            choice = choose(self.surrogate, weights, x_cand, missing, self.x_int, np.inf)
            if choice["level"] is None:
                break
            choices.append(choice)
            missing[choice["index"], :choice["level"]] = False
            if len(choices) < self.batch_size:          # kriging believer (module docstring)
                self.surrogate.believe(choice["x"], self.levels_to_run(choice))
        select_s = time.perf_counter() - start

        tasks = [(i, level) for i, choice in enumerate(choices) for level in self.levels_to_run(choice)]
        if self.hf_by_section:
            results = self.run_by_section(choices, tasks)
        else:
            y, infos = self.runner.run_tasks(np.array([choices[i]["x"] for i, _ in tasks]),
                                             [level for _, level in tasks], tag=f"batch{self.n_batches}")
            results = {task: (y[row], infos[row]) for row, task in enumerate(tasks)}
        records = []
        for i, choice in enumerate(choices):
            x, ok = choice["x"], True
            for level in self.levels_to_run(choice):
                values, info = results[(i, level)]
                # nested design: a level is kept only where the level below it is
                below = level == 1 or np.any(np.all(
                    np.isclose(self.surrogate.x_lists[level - 2], x), axis=1))
                if not np.all(np.isfinite(values)) or not below:
                    ok = False
                    self.failed.append(x.copy())
                    self.run.log(f"batch {self.n_batches}: level {level} failed "
                                 f"({info['error'][:80] or f'its level {level - 1} failed'})")
                    break
                self.surrogate.add(level, x, values)
            distances = np.linalg.norm((self.states[:, self.problem.n_scores:]
                                        - x[self.problem.n_scores:]) / self.problem.spread, axis=1)
            same_section = np.all(np.isclose(self.states[:, :self.problem.n_scores],
                                             x[:self.problem.n_scores]), axis=1)
            records.append({"iteration": self.iteration, "batch": self.n_batches,
                            "elapsed_min": self.run.elapsed() / 60, "level": choice["level"],
                            "ratio": choice["ratio"], "ok": ok,
                            "near_state": bool(same_section.any()),
                            "attitude_distance": float(distances[same_section].min())
                            if same_section.any() else float("nan"),
                            "x": x.tolist(), "time_s": (time.perf_counter() - start) / len(choices),
                            "select_s": select_s, "update_s": update_s,
                            **self.size_columns(), "region": self.region,
                            # the batch's counts of run_by_section (absent when off)
                            **({k: v for k, v in self.hf_batches[-1].items() if k != "batch"}
                               if self.hf_by_section else {})})
            self.iteration += 1
        self.history.extend(records)
        self.n_batches += 1
        return records

    def run_loop(self) -> None:
        while self.run.elapsed() < self.time_limit_s:
            for hook in self.hooks:
                hook(self)
            records = self.step()
            if not records:
                break
            if self.batch_size > 1 or self.iteration % 5 == 0:
                last = records[-1]
                levels = range(1, self.surrogate.n_levels + 1)
                chosen = "/".join(str(sum(r["level"] == l for r in records)) for l in levels)
                sizes = "/".join(str(n) for n in self.surrogate.sizes)
                self.run.log(f"batch {last['batch']}: {len(records)} choices (levels "
                             f"{'/'.join(map(str, levels))}: {chosen}), design {sizes}, "
                             f"selection {last['select_s']:.1f} s (update {last['update_s']:.0f} s), "
                             f"{last['time_s'] * len(records):.1f} s")
        self.surrogate.fit(refit=self.refit_allowed(sum(self.surrogate.sizes)))
        if self.optima:
            self.compare_optima()                          # the best region, final model
        self.update()                                      # final incumbent with the final model
        if self.hf_by_section:
            self.run.log(self.hf_summary())

    def refit_allowed(self, size: int) -> bool:
        return self.max_refit_size is None or size <= self.max_refit_size


# 5/5 ---------------------------------------------------------------------------------------------
# Validation of the final surrogate with the codes at the VPP states
# -------------------------------------------------------------------------------------------------
def validate(optimizer: VPPSectionOptimizer, sections: dict, extra_levels=None) -> list:
    """The codes at the VPP states of the given sections (name -> scores): every level of the
    surrogate, "hf" = level L (its reference), "lf" = level 1, "l<l>" = the levels in between,
    plus extra_levels {name: level of the runner} outside the surrogate (e.g. {"avl": 3} with a
    2-level surrogate); surrogate mean and sigma against HF, and the first-order speed error per
    state (against HF, and against every other code)."""
    rows = []
    names = list(sections)
    guesses = [s["unknowns"] for s in optimizer.incumbent_states]
    all_states = optimizer.solve_sections([sections[n] for n in names], guesses)
    # with asynchronous levels (src/cfd_queue.py) the runner has the synchronous ones only: "hf" is
    # then the highest of them (the surrogate mean stays the one of the top level)
    top = optimizer.max_sync_level or optimizer.surrogate.n_levels
    codes = {"hf": top, "lf": 1, **{f"l{l}": l for l in range(2, top)}, **(extra_levels or {})}
    for name, states in zip(names, all_states):
        scores = sections[name]
        points = optimizer.state_points(scores, states)
        values = {key: optimizer.runner.evaluate(points, level, tag=f"validation_{name}")[0]
                  for key, level in codes.items()}
        mean = optimizer.surrogate.predict(points)
        sigma = np.sqrt(optimizer.surrogate.variances(points))
        for j, (state, point) in enumerate(zip(states, points)):
            error = mean[j, :6] - values["hf"][j, :6]
            speed_error = float(error @ optimizer.derivatives[j])
            speed_sigma = float(np.sqrt(sigma[j, :6] ** 2 @ optimizer.derivatives[j] ** 2))
            row = {"section": name, "condition": f"{state['twa']:.0f}/{state['tws']:.0f}",
                   "speed_kt": state["speed"], "success": state["success"],
                   **{f"{n}_sur": float(v) for n, v in zip(OUTPUT_NAMES, mean[j])},
                   **{f"{n}_sigma": float(v) for n, v in zip(OUTPUT_NAMES, sigma[j])},
                   "speed_error_kt": speed_error, "speed_sigma_kt": speed_sigma,
                   **{f"att{i}": float(v) for i, v in enumerate(point[optimizer.problem.n_scores:])}}
            for key, array in values.items():
                row.update({f"{n}_{key}": float(v) for n, v in zip(OUTPUT_NAMES, array[j])})
                if key != "hf":
                    row[f"speed_error_{key}_kt"] = float(
                        (mean[j, :6] - array[j, :6]) @ optimizer.derivatives[j])
            rows.append(row)
    return rows
