"""
Shared helpers of the offline measurements mesure_points.py and mesure_ecart.py: read a finished run of run_reprise.py
(cosa/scripts/run_real_ego.py --method ego_corrige), group its code runs by section, rebuild its effort model
(TorsorCoKriging, same class and settings as the run) on any subset of its rows, and solve the exact rigid VPP on a
level of that model at the run's conditions. No code (NPLLT, AVL, XFOIL) is ever run: everything is read from the run.

Layout of a run (checked by --check where it can be):
  data/evaluations.csv       every code run in order: tag (start | b<k>_fp<l> | b<k>_corr<L>), level, ok, x0..x12, outputs;
  results/evaluations_ego.csv one row per speed asked by the EGO, in order: level, speed, status, rounds, z0..z<k-1>;
  results/design.json        ego_sizes = the EGO start design per level.
Batches: SpeedOracle.fixed_points numbers one batch per call. The EGO start design asks each level once (one batch per
level, all its sections side by side), then every search evaluation is one call: ego row i is batch
level_index + 1 in the design, n_design_levels + 1 + (i - n_design_rows) in the search. A top-level corrected speed
writes its level L-1 fixed point (b<k>_fp<L-1>) and its level-L runs (b<k>_corr<L>) under the same batch.
A fixed-point round runs the codes at the conditions solved by the previous solve, in condition order; it converges
when the next solve has the same solved conditions and nothing moved: a converged section with a finite weighted
speed therefore has, as its LAST n_conditions fixed-point rows of its batch, its final round at every condition, in
condition order (at the attitudes of the previous solve: within tol_attitude of the converged ones).

Threads: BLAS 1 thread; the model fits its 6 co-krigings in THREADS threads, fewer if memory is short
(run_reprise.MemoryBoundedTorsor: ~3 float64 arrays (n, n, 13) per thread).

Self-check: ..\\..\\.venv-mds\\Scripts\\python mesure_commun.py --check  (from this folder)
"""
import os
import sys

THREADS = 6        # hand-set: model threads (one per effort co-kriging), BLAS at 1 thread: <= 8 with the main thread
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import functools  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_reprise  # noqa: E402  (imports run_real_ego, which puts cosa and mfego on sys.path)
from run_reprise import MemoryBoundedTorsor, inherited_points  # noqa: E402
from src.loop_v2 import LoopV2  # noqa: E402
from src.section_domain import load_search_space  # noqa: E402
from src.vpp_exact import ExactVPP  # noqa: E402
from src.vpp_optimize import OUTPUT_NAMES, RealFoilProblem  # noqa: E402

N_EFFORTS = 6                       # Fx, Fy, Fz, Mx, My, Mz: what the VPP reads
EFFORTS = list(OUTPUT_NAMES[:N_EFFORTS])
ATTITUDES = ("cant", "rake", "yaw")
MESURES = HERE / "mesures"
SAME = 1e-9                         # hand-set: two score vectors read from the CSVs are the same section below this


def peak_memory_gb() -> float:
    """Peak committed memory of this process (Windows peak pagefile usage; peak RSS elsewhere)."""
    import psutil  # noqa: PLC0415
    info = psutil.Process().memory_info()
    return float(getattr(info, "peak_pagefile", getattr(info, "rss", 0))) / 2 ** 30


def logger(path: Path):
    """log(message): timestamped line on stdout and appended to path."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as file:
            file.write(line + "\n")
    return log


def read_evaluations(path: Path) -> pd.DataFrame:
    """data/evaluations.csv (quoted multi-line error texts are read by the CSV parser) with ok as bool, row (position),
    batch (0 for start), kind (start, fp, corr)."""
    ev = pd.read_csv(path)
    ev["ok"] = ev["ok"].map(lambda v: v is True or str(v).strip().lower() == "true")
    ev["row"] = np.arange(len(ev))
    parts = ev["tag"].astype(str).str.extract(r"^b(\d+)_(fp|corr)(\d+)$")
    unknown = parts[0].isna() & (ev["tag"].astype(str) != "start")
    if unknown.any():
        raise ValueError(f"{path}: unknown tags {sorted(set(ev['tag'][unknown].astype(str)))[:5]}")
    ev["batch"] = parts[0].fillna(0).astype(int)
    ev["kind"] = parts[1].fillna("start")
    return ev


class Run:
    """A finished ego_corrige run: its records, its sections (one entry per EGO speed) and its problem."""

    def __init__(self, name):
        root = Path(name)
        if not root.is_absolute():
            root = next((p for p in (COSA / "runs" / name, COSA / name, HERE / name) if p.exists()), COSA / "runs" / name)
        self.root = root.resolve()
        self.name = self.root.name
        self.config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.design = json.loads((self.root / "results" / "design.json").read_text(encoding="utf-8"))
        if self.config["method"] != "ego_corrige" or self.config.get("fsi"):
            raise ValueError(f"{self.name}: an ego_corrige run on the rigid VPP is expected")
        self.k, self.n_levels = int(self.config["k"]), len(self.config["levels"])
        self.conditions = [tuple(map(float, c)) for c in self.config["conditions"]]
        weights = np.asarray(self.config["condition_weights"], dtype=float)
        self.weights = weights / weights.sum()             # a weighted MEAN, as SpeedOracle.weighted
        self.ev = read_evaluations(self.root / "data" / "evaluations.csv")
        self.ego = pd.read_csv(self.root / "results" / "evaluations_ego.csv")
        self.x_cols = [f"x{j}" for j in range(self.k + 3)]
        self.z_cols = [f"z{j}" for j in range(self.k)]
        self.sections = self._sections()
        self._problem, self._vpp = None, None

    # --- sections -------------------------------------------------------------------------------------------------
    def rows_of(self, z, rows: pd.DataFrame = None) -> pd.DataFrame:
        """The rows (of `rows`, default all) whose section scores equal z."""
        rows = self.ev if rows is None else rows
        same = np.all(np.abs(rows[self.x_cols[:self.k]].to_numpy(dtype=float) - np.asarray(z)) < SAME, axis=1)
        return rows[same]

    def _sections(self) -> list:
        """One dict per EGO speed (ego row order): index, level, speed, status, rounds, z, batch, phase, fp (all its
        fixed-point rows of its batch, failed ones included, in order), final (its last n_conditions fixed-point rows
        if its speed is finite, else None), corr (its level-L rows of its batch, top level only)."""
        sizes = list(self.design["ego_sizes"])
        starts = np.cumsum([0] + sizes)
        out, c = [], len(self.conditions)
        for i, r in self.ego.reset_index(drop=True).iterrows():
            if i < starts[-1]:
                batch, phase = int(np.searchsorted(starts, i, side="right")), "design"
            else:
                batch, phase = len(sizes) + 1 + int(i - starts[-1]), "search"
            z = r[self.z_cols].to_numpy(dtype=float)
            at = self.rows_of(z, self.ev[self.ev.batch == batch])
            fp, corr = at[at.kind == "fp"], at[at.kind == "corr"]
            speed = float(r["speed"])
            final = fp.iloc[-c:] if np.isfinite(speed) else None
            if final is not None and len(final) < c:
                raise ValueError(f"{self.name}: ego row {i} (batch {batch}) has a finite speed and {len(fp)} "
                                 f"fixed-point rows (< {c})")
            if int(r["level"]) == self.n_levels and np.isfinite(speed) and (len(corr) != c or not corr.ok.all()):
                raise ValueError(f"{self.name}: ego row {i} (batch {batch}): finite top-level speed with {len(corr)} "
                                 f"level-{self.n_levels} rows ({int(corr.ok.sum())} ok), {c} expected")
            out.append({"index": int(i), "level": int(r["level"]), "speed": speed, "status": r["status"],
                        "rounds": r["rounds"], "z": z, "batch": batch, "phase": phase, "fp": fp, "final": final,
                        "corr": corr})
        return out

    def model_rows(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The rows of `rows` that feed an effort model: ok, tag start or fixed point, finite outputs (the run's rule,
        run_reprise.inherited_points, applied again when the model is built)."""
        finite = np.isfinite(rows[OUTPUT_NAMES].to_numpy(dtype=float)).all(axis=1)
        return rows[rows.ok & rows.kind.isin(("start", "fp")) & finite]

    # --- problem, VPP, model --------------------------------------------------------------------------------------
    @property
    def problem(self) -> RealFoilProblem:
        if self._problem is None:
            c = self.config
            family, pca, _ = load_search_space(COSA / c["search_box"], self.k, c["search_box_name"], c["ixx_v_rule"],
                                               c["ixx_v_factor"])
            self._problem = RealFoilProblem(pca, family)
        return self._problem

    @property
    def vpp(self) -> ExactVPP:
        if self._vpp is None:
            self._vpp = ExactVPP(None, str(MESURES / "vpp_work" / f"{self.name}_{os.getpid()}"),
                                 *self.config["vpp_degree"])
        return self._vpp

    def fp_tolerances(self) -> dict:
        """The fixed point's settings of the run: max rounds from its config, tolerances = LoopV2's defaults
        (run_real_ego builds LoopV2 without them)."""
        defaults = inspect.signature(LoopV2.__init__).parameters
        return {"max_iter": int(self.config["fp_max_iter"]),
                "tol_attitude_deg": float(defaults["fp_tol_attitude"].default),
                "tol_speed_kt": float(defaults["fp_tol_speed"].default)}

    def new_model(self) -> MemoryBoundedTorsor:
        """An empty effort model with the run's settings (vpp_optimize.start_design: bounds, costs, seed). 6 models,
        not 7: the 7th (Cpmin) is fitted independently and the VPP never reads it (models 1-6 unchanged)."""
        return MemoryBoundedTorsor(self.problem.bounds(), costs=self.config["costs"], seed=int(self.config["seed"]),
                                   n_models=N_EFFORTS, n_threads=THREADS)

    def build_model(self, rows: pd.DataFrame, log=None) -> MemoryBoundedTorsor:
        """An effort model filled (not fitted) with the model rows of `rows` (nested check of inherited_points)."""
        model = self.new_model()
        model.log = log
        for level, (x, y) in enumerate(inherited_points(self.model_rows(rows), self.n_levels), start=1):
            model.add(level, x, y)
        return model

    def solve(self, model, z, level) -> dict:
        """Exact VPP on the model's level-`level` mean at the run's conditions: weighted speed (NaN if a condition has
        no equilibrium), per condition speed, attitude (C, 3), success, seconds."""
        start = time.perf_counter()
        z = np.asarray(z, dtype=float)
        ratio = float(self.problem.stiffness_ratios(z[None])[0])
        states = self.vpp.solve_section(functools.partial(model.predict, level=int(level)), z, ratio,
                                        self.conditions)
        ok = np.array([bool(s["success"]) for s in states])
        speeds = np.array([s["speed"] if s["success"] else np.nan for s in states], dtype=float)
        att = np.array([[s["Cant_Eff"], s["Rake_Eff"], s["Yaw_Eff"]] if s["success"] else [np.nan] * 3
                        for s in states], dtype=float)
        good = bool(ok.all() and np.all(np.isfinite(speeds)))
        return {"speed": float(self.weights @ speeds) if good else np.nan, "speeds": speeds, "attitude": att,
                "success": ok, "seconds": time.perf_counter() - start}


def fit(model, log=None) -> float:
    """Hyperparameters fitted (MAP) on the model's data; returns the seconds."""
    start = time.perf_counter()
    model.fit(refit=True)
    seconds = time.perf_counter() - start
    if log is not None:
        log(f"model fitted on {list(model.sizes)} points in {seconds:.1f} s (threads {model.last_threads}, "
            f"peak memory {peak_memory_gb():.1f} GB)")
    return seconds


def level_std(model, x, level) -> np.ndarray:
    """Latent std (m, 6) of a level of the model at x."""
    return np.column_stack([np.sqrt(m.predict_batch(np.atleast_2d(x), level=level, include_noise=False)[1])
                            for m in model.models])


def append_rows(path: Path, rows: list) -> None:
    """Appends rows (dicts) to a CSV, header written once (incremental output)."""
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def read_done(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


# --- self-check ---------------------------------------------------------------------------------------------------------
def check(run_name: str, n_test: int) -> None:
    log = logger(MESURES / "check.log")
    run = Run(run_name)
    c = len(run.conditions)
    log(f"check on {run.name}: {len(run.ev)} code rows, {len(run.sections)} EGO speeds, fixed point {run.fp_tolerances()}")
    search1 = [s for s in run.sections if s["phase"] == "search" and s["level"] == 1 and np.isfinite(s["speed"])]
    tests = search1[-n_test:]
    for s in tests:
        f = s["final"]
        assert len(f) == c and f.ok.all() and f.level.eq(1).all(), (s["index"], len(f))
        assert np.allclose(f[run.x_cols[:run.k]].to_numpy(dtype=float), s["z"], atol=SAME)
    exact = sum(len(s["fp"]) == c * int(s["rounds"]) for s in tests)
    log(f"  {len(tests)} last level-1 search sections: {c} final-round ok rows each; fixed-point rows = "
        f"{c} x rounds for {exact}/{len(tests)}")
    top = [s for s in run.sections if s["level"] == run.n_levels and np.isfinite(s["speed"])]
    assert top and all(len(s["corr"]) == c and s["corr"].ok.all() for s in top)
    log(f"  {len(top)} finite top-level sections: {c} ok level-{run.n_levels} rows each")
    # the first level-1 search section, on a model of what the run knew when it converged (its own rows included):
    # its level-1 speed is reproduced to the precision of the model's hyperparameters (refitted here, not the run's)
    s = search1[0]
    rows = run.ev[run.ev.row <= int(s["fp"].row.max())]
    model = run.build_model(rows, log)
    fit(model, log)
    out = run.solve(model, s["z"], 1)
    att = s["final"][run.x_cols[run.k:]].to_numpy(dtype=float)
    error = out["speed"] - s["speed"]
    log(f"  section {s['index']} rebuilt on {list(model.sizes)} points: speed {out['speed']:.5f} vs observed "
        f"{s['speed']:.5f} kt (error {error:+.2e} kt, fixed-point tolerance {run.fp_tolerances()['tol_speed_kt']:g}); "
        f"attitude gap to the final round {np.nanmax(np.abs(out['attitude'] - att)):.2e} deg; VPP {out['seconds']:.1f} s")
    assert np.isfinite(error), "no equilibrium on the rebuilt model"
    print("check done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", default="2026-12-26_0547_r9_L_s2")
    parser.add_argument("--n-test", type=int, default=15)
    args = parser.parse_args()
    if args.check:
        check(args.run, args.n_test)
