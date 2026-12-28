"""
Reuse test of the effort model on a second operating profile: one ego_corrige run of cosa/scripts/run_real_ego.py, in
one of three cases (everything else as the 2026-12-23 campaign job: same reference run, same options):
  F  from scratch, campaign settings, nothing changed;
  L  from scratch, the EGO start design has --n-top-speeds points at every level >= 2 (level 1 unchanged);
  R  resumed from a finished campaign run (--resume-from): no seed design, the effort model is filled with that run's
     model data (its data/evaluations.csv: ok rows tagged start or b<i>_fp<j>, never the _corr rows), its XFOIL polar
     cache is copied before any code runs, and the EGO start design has --n-top-speeds points at levels >= 2 with the
     Intens start section first and the resumed run's returned section second, at every level.
  U  from scratch, the EGO sees ONE speed level, the top one (the corrected top-level speed: level L-1 fixed point +
     one level-L run per condition + first-order correction): its start design has --n-top-speeds points and it only
     chooses the next section. The effort model is fed as in the other cases.
Unknown options are passed to run_real_ego.py (--seed, --name, --search-profile, --budget-s, --time-limit-min,
--workers, --vpp-workers, --n-l1-speeds, --max-evals ...). After the run: <run>/results/reprise.json.
--last-round-only (any case): the effort model keeps one code round per fixed point, the last one: a round that
replaces the previous one removes it from the model's data (the 2026-12-26 measure: same first guess of a new section's
equilibrium with 1307 points as with 2729). Case R then also inherits only the last round of each fixed point.
--no-memory (cases F, L, U): the effort model forgets from one section to the next: the fixed point of a section reads
the seed design and that section's own code rounds, nothing else (the reference that says what keeping the model
brings to the search). The sections of a start design are then evaluated one after the other.
Exit code = the run's (an exception = 1).

Usage (any folder; the run works from cosa/):
  ..\\..\\.venv-mds\\Scripts\\python run_reprise.py --case R --resume-from runs/2026-12-24_1314_c9_ego_corrige_s0
      --search-profile ../cosa_study/04_reutilisation_profil/profile_v5_fort.json --seed 0 --name r9_R_s0
      --workers 3 --vpp-workers 0 --budget-s 6181.614 --time-limit-min 360
"""
import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
if str(COSA / "scripts") not in sys.path:
    sys.path.insert(0, str(COSA / "scripts"))
import run_real_ego as rre  # noqa: E402  (puts cosa and mfego on sys.path)
from src import section_methods  # noqa: E402
from src.run_dir import RUNS  # noqa: E402
from src.vpp_optimize import OUTPUT_NAMES  # noqa: E402  (the runner's output columns, the order add() receives)
from src.vpp_targeted import TorsorCoKriging  # noqa: E402

REFERENCE = "runs/2026-12-23_1853_c9_v2_s0"          # the campaign's reference run
MODEL_TAGS = r"start|b\d+_fp\d+"                       # rows that fed the effort model (the _corr rows never did)
PROBLEM_KEYS = ("search_box", "k", "search_box_name", "ixx_v_rule", "ixx_v_factor", "levels", "xtr", "no_xtr_fallback")


def last_rounds(ev: pd.DataFrame, n_section: int, n_conditions: int) -> pd.Series:
    """Mask of the rows to keep when each fixed point keeps its last code round: of the rows of one batch tag
    b<i>_fp<j>, one level and one section (in file order, failed runs included: n_conditions rows per round), the
    last n_conditions. A group whose size is not a multiple of n_conditions is kept whole. Other tags: kept."""
    x_cols = sorted((c for c in ev.columns if re.fullmatch(r"x\d+", c)), key=lambda c: int(c[1:]))[:n_section]
    keep = pd.Series(True, index=ev.index)
    fp = ev[ev["tag"].astype(str).str.fullmatch(r"b\d+_fp\d+")]
    for _, rows in fp.groupby(["tag", "level"] + x_cols, sort=False):
        if len(rows) % n_conditions == 0:
            keep[rows.index[:-n_conditions]] = False
    return keep


def inherited_points(ev: pd.DataFrame, n_levels: int, last_round=None) -> list:
    """[(x, y)] per level, level 1 first: the ok rows tagged start / b<i>_fp<j> with finite outputs (start_design
    drops non-finite rows too). Raises if a level-l point (l >= 2) is not a level-(l-1) point (nested design).
    last_round = (n_section, n_conditions): only the last code round of each fixed point (last_rounds)."""
    x_cols = sorted((c for c in ev.columns if re.fullmatch(r"x\d+", c)), key=lambda c: int(c[1:]))
    if last_round is not None:
        ev = ev[last_rounds(ev, *last_round)]
    ok = ev["ok"].map(lambda v: v is True or str(v).strip().lower() == "true")
    keep = ok & ev["tag"].astype(str).str.fullmatch(MODEL_TAGS) & np.isfinite(ev[OUTPUT_NAMES]).all(axis=1)
    out = []
    for level in range(1, n_levels + 1):
        rows = ev[keep & (ev["level"] == level)]
        out.append((rows[x_cols].to_numpy(dtype=float), rows[OUTPUT_NAMES].to_numpy(dtype=float)))
    for level in range(2, n_levels + 1):
        high, low = out[level - 1][0], out[level - 2][0]
        if len(high) and not len(low):
            raise ValueError(f"not nested: {len(high)} level-{level} points and no level-{level - 1} point")
        if len(high):
            gap = np.array([np.abs(low - p).max(axis=1).min() for p in high])
            if (gap > 1e-9).any():
                raise ValueError(f"not nested: {int((gap > 1e-9).sum())} level-{level} points are not "
                                 f"level-{level - 1} points (largest gap {gap.max():.3g})")
    return out


def copy_polar_cache(source: Path, target: Path) -> int:
    """Copies the cache entries (not its _work folder); returns their number."""
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    for entry in source.iterdir():
        if entry.name == "_work":
            continue
        if entry.is_dir():
            shutil.copytree(entry, target / entry.name, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, target / entry.name)
        n += 1
    return n


def free_commit_bytes():
    """Memory this process can still commit (Windows: what a numpy MemoryError is about); None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes  # noqa: PLC0415

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                    "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                    "ullAvailExtendedVirtual")]
    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullAvailPageFile)


class MemoryBoundedTorsor(TorsorCoKriging):
    """TorsorCoKriging whose thread count follows the free memory (same results as any thread count). A fit or a
    conditioning builds, in each thread, about 3 arrays (n, n, d) of float64 (mfego kernels: pairwise differences),
    n the number of points of all levels: 8 GiB per thread at n = 5259, d = 13. The run r9_R_s0 of 2026-12-26 died
    there (MemoryError) with 6 threads and two other runs on the machine."""
    share = 0.25   # hand-set: 4 runs at a time on the machine, each asks at most a quarter of what is free
    log = None     # run.log, to record the thread count when it changes
    last_threads = None

    def __getstate__(self):  # mean_only_copy is pickled for VPP workers: the run log stays behind
        return {k: v for k, v in self.__dict__.items() if k != "log"}

    def allowed_threads(self) -> int:
        n, free = sum(self.sizes), free_commit_bytes()
        if free is None or n == 0:
            return self.n_threads
        return max(1, min(self.n_threads, int(self.share * free // (3 * 8 * len(self.bounds) * n * n))))

    def map_models(self, function, items) -> list:
        threads = self.allowed_threads()
        if threads != self.last_threads and self.log is not None:
            self.log(f"effort model: {threads} threads of {self.n_threads} at {sum(self.sizes)} points (free memory)")
        self.last_threads = threads
        if threads <= 1:
            return [function(item) for item in items]
        with ThreadPoolExecutor(max_workers=min(threads, len(items))) as pool:
            return list(pool.map(function, items))


def drop_rows(surrogate, level: int, rows) -> int:
    """Removes from the data of a level the points equal to one of `rows`; the number removed. The fitted models are
    unchanged until the next fit."""
    x = surrogate.x_lists[level - 1]
    gone = np.zeros(len(x), dtype=bool)
    for row in rows:
        gone |= np.all(x == np.asarray(row, dtype=float), axis=1)
    surrogate.x_lists[level - 1], surrogate.y_lists[level - 1] = x[~gone], surrogate.y_lists[level - 1][~gone]
    return int(gone.sum())


def last_round_only(fixed_point_class):
    """A FixedPoint class whose model keeps one code round per section: when a round is injected, the previous
    round's point of every condition that receives a new point leaves the model's data, at all the injected levels
    at once (a nested design stays nested). A condition whose new run failed keeps its previous point."""
    class LastRound(fixed_point_class):
        def inject(self, x, outputs, code_s):
            entered = np.ones(len(x), dtype=bool)
            for level in self.inject_levels:
                entered &= np.all(np.isfinite(outputs[level]), axis=1)
            conditions = np.flatnonzero(self.history[-1]["success"])       # the conditions of the rows of x
            kept = getattr(self, "kept", {})                               # {condition: its point in the model}
            # shortcut: reaches the surrogate behind the loop's _DeferredFit; give FixedPoint a replace option if kept
            surrogate = self.model.loop.surrogate if hasattr(self.model, "loop") else self.model
            for level in self.inject_levels:
                drop_rows(surrogate, level, [kept[c] for c in conditions[entered] if c in kept])
            super().inject(x, outputs, code_s)
            self.kept = {**kept, **{int(c): x[i].copy() for i, c in enumerate(conditions) if entered[i]}}
    return LastRound


def without_memory(oracle_class):
    """A SpeedOracle class whose effort model forgets between sections: before every fixed point the model's data go
    back to what they were at the oracle's first call (the seed design), and the sections of a call are evaluated one
    after the other (side by side they would share their rounds; a top-level correction reads the model of its own
    section). The hyperparameters are then those fitted on the seed design (the size never grows)."""
    class NoMemory(oracle_class):
        def speeds(self, sections, level):
            out = []
            for z in sections:
                out += super().speeds([z], level)
            return out

        def fixed_points(self, sections, level):
            if len(sections) != 1:
                raise ValueError("no memory: one section per fixed-point call")
            loop = self.loop
            if not hasattr(self, "seed_sizes"):
                self.seed_sizes = tuple(loop.surrogate.sizes)
            loop.surrogate.truncate(self.seed_sizes)
            loop.pending_fit = True
            return super().fixed_points(sections, level)
    return NoMemory


def inherited_start_design(ev: pd.DataFrame, polar_cache: Path, info: dict, last_round=None):
    """A replacement of vpp_optimize.start_design (same signature): no code run; a TorsorCoKriging (memory-bounded
    thread count) filled with the inherited points, after the copy of the polar cache into the run's code folder."""
    def start_design(problem, runner, sizes, seed, n_models=7, costs=(1.0, 6.0), n_threads=1):  # noqa: ARG001
        info["polar_cache_entries"] = copy_polar_cache(polar_cache, Path(runner.work_dir) / "polar_cache")
        surrogate = MemoryBoundedTorsor(problem.bounds(), costs=costs, seed=seed, n_models=n_models,
                                        n_threads=n_threads)
        surrogate.log = runner.run.log
        for level, (x, y) in enumerate(inherited_points(ev, len(costs), last_round), start=1):
            if x.shape[1] != len(problem.bounds()):
                raise ValueError(f"inherited points of dimension {x.shape[1]}, problem of {len(problem.bounds())}")
            surrogate.add(level, x, y)
        info["inherited_sizes"] = list(surrogate.sizes)
        runner.run.log(f"resume: effort model filled with {list(surrogate.sizes)} inherited points (no seed code), "
                       f"{info['polar_cache_entries']} polar cache entries copied from {polar_cache}")
        return surrogate
    return start_design


def with_seeds(run_ego, seeds, info: dict):
    """run_ego whose EGO start design holds the extra seeds right after the start section, at every level: mfego's
    ExperimentData.generate_initial_design is wrapped for the call only (run_ego then puts the start section first)."""
    seeds = np.atleast_2d(np.asarray(seeds, dtype=float))

    def run(*args, **kwargs):
        from src.data_management import ExperimentData  # noqa: PLC0415  (mfego)
        original = ExperimentData.generate_initial_design

        def generate(self, points_per_level, *a, **kw):
            original(self, points_per_level, *a, **kw)
            for level in range(1, len(points_per_level) + 1):
                n = len(self.x_dict[level])
                assert n >= 1 + len(seeds), f"level {level}: {n} design points, no room for start + {len(seeds)} seeds"
                self.x_dict[level][1:1 + len(seeds)] = seeds
            info["design_sizes"] = [len(self.x_dict[level]) for level in range(1, len(points_per_level) + 1)]

        # shortcut: replaces a method of mfego's class during the call; make it an option of run_ego if kept
        ExperimentData.generate_initial_design = generate
        try:
            return run_ego(*args, **kwargs)
        finally:
            ExperimentData.generate_initial_design = original
    return run


def one_speed_level(run_ego):
    """run_ego whose EGO sees one speed level, the oracle's top level: the last entries of sizes and speed_costs are
    kept, every speed is asked at the top level. A section that fails at the top level is a failed evaluation: its
    lower-level speed (the oracle's fallback) must not enter the top-level data."""
    def run(oracle, bounds, feasibility, start_scores, sizes, speed_costs, *args, **kwargs):
        top = len(sizes)

        class TopLevel:
            @staticmethod
            def speeds(sections, level):  # noqa: ARG004  (the EGO's only level)
                return [{**o, "fallback": None} for o in oracle.speeds(sections, top)]

        return run_ego(TopLevel(), bounds, feasibility, start_scores, [sizes[-1]], [speed_costs[-1]], *args, **kwargs)
    return run


def cap_refit(max_size: int):
    """Every LoopV2 built from now on freezes the effort model's hyperparameters above max_size points (its own
    max_refit_size rule; the first fit always happens). Returns the original class."""
    import src.loop_v2 as loop_v2  # noqa: PLC0415
    original = loop_v2.LoopV2

    def capped(*args, **kwargs):
        kwargs["max_refit_size"] = int(max_size)
        return original(*args, **kwargs)

    # shortcut: run_real_ego takes max_refit_size from the reference run's config (None); make it an option if kept
    loop_v2.LoopV2 = capped
    return original


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", choices=("F", "L", "R", "U"), required=True)
    parser.add_argument("--resume-from", default=None, help="case R: finished run folder (relative to cosa/)")
    parser.add_argument("--n-top-speeds", type=int, default=2, help="cases L, R: EGO start design at levels >= 2; case U: at the EGO's only level")
    parser.add_argument("--max-refit-size", type=int, default=None,
                        help="every case: no hyperparameter refit of the effort model above this number of points "
                             "(a refit on 3432 points took 55 min and 20 GB in the smoke; the size grows as n^2)")
    parser.add_argument("--last-round-only", action="store_true",
                        help="every case: the effort model keeps the last code round of each fixed point (module docstring)")
    parser.add_argument("--no-memory", action="store_true",
                        help="cases F, L, U: the effort model forgets between sections (module docstring)")
    args, rest = parser.parse_known_args(argv)
    if args.no_memory and (args.case == "R" or args.last_round_only):
        raise SystemExit("--no-memory: not with case R (nothing inherited would be read) nor --last-round-only")
    if "--method" in rest:
        raise SystemExit("--method is always ego_corrige here")
    if args.case != "F" and "--ego-design" in rest:
        raise SystemExit("cases L, R and U set --ego-design themselves")
    if "--reference-run" not in rest:
        rest += ["--reference-run", REFERENCE]
    ego = rre.make_parser().parse_args(["--method", "ego_corrige"] + rest)       # validates the pass-through
    if not ego.name:
        raise SystemExit("--name is required (the job finds the run by it)")
    ref_root = (COSA / ego.reference_run).resolve()
    ref = read_json(ref_root / "config.json")
    n_levels = len(ref["levels"])
    info, seeds, resume = {}, [], None
    if args.case in ("L", "R"):
        rest += ["--ego-design", str(ego.n_l1_speeds)] + [str(args.n_top_speeds)] * (n_levels - 1)
    if args.case == "U":
        rest += ["--ego-design"] + ["0"] * (n_levels - 1) + [str(args.n_top_speeds)]   # recorded: no lower-level speed
        # shortcut: replaces run_ego as with_seeds does; make the number of EGO levels an option of run_real_ego if kept
        section_methods.run_ego = one_speed_level(section_methods.run_ego)
    if args.case == "R":
        if not args.resume_from:
            raise SystemExit("case R needs --resume-from")
        resume = (COSA / args.resume_from).resolve()
        other = read_json(resume / "config.json")
        differ = [key for key in PROBLEM_KEYS if other.get(key) != ref.get(key)]
        if differ:
            raise SystemExit(f"--resume-from: another problem than the reference ({differ})")
        best = read_json(resume / "results" / "best_section.json")
        start = np.asarray(best["start_scores"], dtype=float)
        if np.allclose(best["scores"], start, rtol=0.0, atol=1e-9):
            print("the resumed run returned the start section: no extra seed", flush=True)
        else:
            seeds = [list(map(float, best["scores"]))]
        ev = pd.read_csv(resume / "data" / "evaluations.csv")
        rest += ["--seed-design"] + ["0"] * n_levels                          # recorded as such: no seed code
        # shortcut: replaces internal names of run_real_ego / section_methods (model_oracle calls the module global
        # start_design; main imports run_ego from section_methods at call time); make them options if the resume is kept
        last_round = (int(other["k"]), len(other["conditions"])) if args.last_round_only else None
        rre.start_design = inherited_start_design(ev, resume / "data" / "codes" / "polar_cache", info, last_round)
        if seeds:
            section_methods.run_ego = with_seeds(section_methods.run_ego, seeds, info)

    if args.max_refit_size:
        cap_refit(args.max_refit_size)
    if args.no_memory:
        # shortcut: replaces the oracle class run_real_ego imports at call time; make it an option of SpeedOracle if kept
        section_methods.SpeedOracle = without_memory(section_methods.SpeedOracle)
    if args.last_round_only:
        # shortcut: replaces the fixed-point class SpeedOracle builds; make it an option of SpeedOracle if kept
        section_methods._ClosableFixedPoint = last_round_only(section_methods._ClosableFixedPoint)
    os.chdir(COSA)
    before = set(RUNS.glob(f"*_{ego.name}"))
    rre.main(["--method", "ego_corrige"] + rest)
    new = sorted(set(RUNS.glob(f"*_{ego.name}")) - before)
    if len(new) != 1:
        raise SystemExit(f"could not identify the new run folder of {ego.name}: {new}")
    run = new[0]
    config, design = read_json(run / "config.json"), read_json(run / "results" / "design.json")
    sizes = info.get("design_sizes", design["ego_sizes"])
    assert list(sizes) == list(design["ego_sizes"]), (sizes, design["ego_sizes"])
    (run / "results" / "reprise.json").write_text(json.dumps({
        "case": args.case, "resume_from": str(resume) if resume else None, "design_sizes": list(sizes),
        "n_top_speeds": args.n_top_speeds if args.case != "F" else None, "seeds": seeds,
        "inherited_model_sizes": info.get("inherited_sizes"),
        "polar_cache_entries_copied": info.get("polar_cache_entries"),
        "max_refit_size": args.max_refit_size, "last_round_only": args.last_round_only, "no_memory": args.no_memory,
        "budget_code_s": config["budget_code_s"], "wall_limit_s": config["wall_limit_s"],
        "search_profile": config["search_profile"], "argv": ["--method", "ego_corrige"] + rest}, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
