"""
Reuse test of the effort model on a second operating profile: one ego_corrige run of cosa/scripts/run_real_ego.py, in
one of three cases (everything else as the 2026-12-23 campaign job: same reference run, same options):
  F  from scratch, campaign settings, nothing changed;
  L  from scratch, the EGO start design has --n-top-speeds points at every level >= 2 (level 1 unchanged);
  R  resumed from a finished campaign run (--resume-from): no seed design, the effort model is filled with that run's
     model data (its data/evaluations.csv: ok rows tagged start or b<i>_fp<j>, never the _corr rows), its XFOIL polar
     cache is copied before any code runs, and the EGO start design has --n-top-speeds points at levels >= 2 with the
     Intens start section first and the resumed run's returned section second, at every level.
Unknown options are passed to run_real_ego.py (--seed, --name, --search-profile, --budget-s, --time-limit-min,
--workers, --vpp-workers, --n-l1-speeds, --max-evals ...). After the run: <run>/results/reprise.json.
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


def inherited_points(ev: pd.DataFrame, n_levels: int) -> list:
    """[(x, y)] per level, level 1 first: the ok rows tagged start / b<i>_fp<j> with finite outputs (start_design
    drops non-finite rows too). Raises if a level-l point (l >= 2) is not a level-(l-1) point (nested design)."""
    x_cols = sorted((c for c in ev.columns if re.fullmatch(r"x\d+", c)), key=lambda c: int(c[1:]))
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


def inherited_start_design(ev: pd.DataFrame, polar_cache: Path, info: dict):
    """A replacement of vpp_optimize.start_design (same signature): no code run; the same TorsorCoKriging filled with
    the inherited points, after the copy of the polar cache into the run's code folder."""
    def start_design(problem, runner, sizes, seed, n_models=7, costs=(1.0, 6.0), n_threads=1):  # noqa: ARG001
        info["polar_cache_entries"] = copy_polar_cache(polar_cache, Path(runner.work_dir) / "polar_cache")
        surrogate = TorsorCoKriging(problem.bounds(), costs=costs, seed=seed, n_models=n_models, n_threads=n_threads)
        for level, (x, y) in enumerate(inherited_points(ev, len(costs)), start=1):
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
    parser.add_argument("--case", choices=("F", "L", "R"), required=True)
    parser.add_argument("--resume-from", default=None, help="case R: finished run folder (relative to cosa/)")
    parser.add_argument("--n-top-speeds", type=int, default=2, help="cases L, R: EGO start design at levels >= 2")
    parser.add_argument("--max-refit-size", type=int, default=None,
                        help="every case: no hyperparameter refit of the effort model above this number of points "
                             "(a refit on 3432 points took 55 min and 20 GB in the smoke; the size grows as n^2)")
    args, rest = parser.parse_known_args(argv)
    if "--method" in rest:
        raise SystemExit("--method is always ego_corrige here")
    if args.case != "F" and "--ego-design" in rest:
        raise SystemExit("cases L and R set --ego-design themselves")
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
        rre.start_design = inherited_start_design(ev, resume / "data" / "codes" / "polar_cache", info)
        if seeds:
            section_methods.run_ego = with_seeds(section_methods.run_ego, seeds, info)

    if args.max_refit_size:
        cap_refit(args.max_refit_size)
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
        "max_refit_size": args.max_refit_size,
        "budget_code_s": config["budget_code_s"], "wall_limit_s": config["wall_limit_s"],
        "search_profile": config["search_profile"], "argv": ["--method", "ego_corrige"] + rest}, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
