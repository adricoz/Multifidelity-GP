"""
Failure rate of the codes against the half-width h of the Kulfan box (no EGO): for each h, the run's own effort-model
seed design (vpp_optimize.start_design on the run's RealFoilProblem / CodeRunner, codes set up as run_real_ego.main
from the reference's config): 256 level-1 points (sections from the sampler of the three conditions, Latin-hypercube
attitudes) and a nested level-2 subset of LEVEL2 points. Reference row "pca": the same seed design on today's PCA
domain (section_domain.load_search_space with the reference's settings, unmodified). Same SEED everywhere.

Writes mesures/run_<label>/ (the code folder: data/evaluations.csv, polar cache) and mesures/largeur.csv (one row per
code run: label, half_width, seed, section, level, ok, error, seconds, max_thickness, z_absmax (Kulfan z or PCA
scores: not comparable between the two), cant, rake, yaw, acceptable_share of the box, wall_s of the label), then
prints the summary tables. A label whose run folder holds done.json is not run again.
--level1-only: level 1 alone, the same 256 points as start_design's level 1 (its three lines, repeated here: start_design
needs >= 2 levels); used for h = 1.0, 0.05, 0.15 on 2026-12-29 (the level-2 polars took 704 s of wall at h = 0.1).
Usage (from this folder): ..\\..\\.venv-mds\\Scripts\\python mesure_largeur.py [--labels pca 0.1 ...] [--workers 6]
       ... --summary-only
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
import espace_kulfan as ek  # noqa: E402  (puts cosa on sys.path)
sys.path.insert(1, str(ek.COSA.parent / "mfego"))            # the co-kriging of start_design

REFERENCE = ek.COSA / "runs" / "2026-12-23_1853_c9_v2_s0"     # run_reprise's reference (codes, levels, costs)
LABELS = ("pca", "0.1", "0.2", "0.3", "0.5", "1.0", "0.05", "0.15")   # run order: the most needed first
SEED = 0
LEVEL1, LEVEL2 = 256, 16
OUT = HERE / "mesures"


def setup_codes(ref: dict) -> None:
    """The codes of the reference, as run_real_ego.main (lines 188-193), before any worker starts."""
    from src import foil_codes  # noqa: PLC0415
    if ref.get("no_xtr_fallback"):
        foil_codes.XTR_FALLBACK = None
        os.environ[foil_codes.XTR_FALLBACK_ENV] = "off"
    if ref.get("xtr") is not None:
        foil_codes.FLOW["xtr"] = list(ref["xtr"])
        os.environ[foil_codes.XTR_ENV] = ",".join(str(v) for v in ref["xtr"])


def space(label: str, ref: dict) -> tuple:
    """(family, pca, acceptable share of the box or NaN)."""
    if label == "pca":
        from src.section_domain import load_search_space  # noqa: PLC0415
        family, pca, _ = load_search_space(ek.COSA / ref["search_box"], int(ref["k"]), ref["search_box_name"],
                                           ref["ixx_v_rule"], ref["ixx_v_factor"])
        return family, pca, np.nan
    h = float(label)
    z = np.random.default_rng(SEED + 1).uniform(-h, h, (20000, 2 * ek.N_LOW))
    return ek.KulfanFamily(h), ek.KulfanSpace(), float(ek.acceptable(z).mean())


def measure(label: str, ref: dict, workers: int, level1_only: bool = False) -> None:
    from src.foil_codes import CODE_LEVELS  # noqa: PLC0415
    from src.run_dir import RunDir  # noqa: PLC0415
    from src.vpp_optimize import CodeRunner, RealFoilProblem, start_design  # noqa: PLC0415
    folder = OUT / f"run_{label}"
    if (folder / "done.json").exists():
        return
    if (folder / "data" / "evaluations.csv").exists():
        raise SystemExit(f"{folder}: unfinished measure, remove it first")
    family, pca, share = space(label, ref)
    assert abs(family.te_thickness - ek.TE) < 1e-15            # max_thickness below uses ek's matrices
    run = RunDir(folder)
    problem = RealFoilProblem(pca, family)
    runner = CodeRunner(problem, run, n_workers=workers, levels=[CODE_LEVELS[n][0] for n in ref["levels"]])
    start = time.perf_counter()
    if level1_only:                                           # = start_design's level 1
        from scipy.stats import qmc  # noqa: PLC0415
        scores = problem.sample_sections(LEVEL1, SEED)
        attitude = problem.lo + qmc.LatinHypercube(d=len(problem.lo), seed=SEED).random(LEVEL1) * (problem.hi - problem.lo)
        runner.evaluate(np.column_stack([scores, attitude]), 1, tag="start")
    else:
        start_design(problem, runner, [LEVEL1, LEVEL2], SEED, costs=ref["costs"])
    runner.close()
    wall = time.perf_counter() - start
    ev = pd.read_csv(folder / "data" / "evaluations.csv")
    k = problem.n_scores
    z = ev[[f"x{j}" for j in range(k)]].to_numpy(dtype=float)
    w = problem.weights(z)
    table = pd.DataFrame({
        "label": label, "half_width": np.nan if label == "pca" else float(label), "seed": SEED,
        "section": pd.factorize(pd.Series([tuple(r) for r in z.round(12)]))[0], "level": ev["level"],
        "ok": ev["ok"].astype(str).str.lower() == "true", "error": ev["error"].fillna(""), "seconds": ev["time_s"],
        "max_thickness": (w @ ek.A_T.T + ek.B_T).max(axis=1), "z_absmax": np.abs(z).max(axis=1),
        "cant": ev[f"x{k}"], "rake": ev[f"x{k + 1}"], "yaw": ev[f"x{k + 2}"], "acceptable_share": share,
        "wall_s": wall})
    table.to_csv(folder / "runs.csv", index=False)
    (folder / "done.json").write_text(json.dumps({"wall_s": wall, "seed": SEED, "sizes": [LEVEL1] if level1_only else [LEVEL1, LEVEL2]}),
                                      encoding="utf-8")
    print(f"{label}: {len(table)} runs, {wall:.0f} s wall", flush=True)


def message(error: str) -> str:
    """A failure message without its numbers and section keys (to count them)."""
    return re.sub(r"k[0-9a-f]{12}|\d+(\.\d+)?(e[+-]?\d+)?", "#", error.split("\n")[0])[:90]


def summary(table: pd.DataFrame) -> None:
    rows = []
    for label, t in table.groupby("label", sort=False):
        l1, l2 = t[t.level == 1], t[t.level == 2]
        f2 = l2[~l2.ok]
        xfoil = f2.error.str.contains("xfoil", case=False) & f2.error.str.contains("polar", case=False)
        rows.append({"label": label, "accept_share": t.acceptable_share.iloc[0], "L1_runs": len(l1),
                     "L1_failed_%": 100 * (~l1.ok).mean(), "L2_runs": len(l2), "L2_failed_%": 100 * (~l2.ok).mean(),
                     "L2_xfoil": int(xfoil.sum()), "L2_other": int((~xfoil).sum()), "wall_s": t.wall_s.iloc[0]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for label, t in table.groupby("label", sort=False):
        for level in (1, 2):
            counts = t[(t.level == level) & ~t.ok].error.map(message).value_counts()
            if len(counts):
                print(f"\n{label} level {level} failures:\n" + counts.head(6).to_string())
    for label in ("1.0", "0.3"):
        l1 = table[(table.label == label) & (table.level == 1)]
        if l1.empty:
            continue
        print(f"\nlevel-1 failure rate, h = {label}, against:")
        for name, bins in (("max_thickness", pd.qcut(l1.max_thickness, 5)),
                           ("cant", pd.cut(l1.cant, [0, 2, 4, 6, 8], include_lowest=True)),
                           ("rake", pd.cut(l1.rake, [-1.5, -0.5, 0.5, 1.5], include_lowest=True)),
                           ("yaw", pd.cut(l1.yaw, [-6, -2, 2, 6], include_lowest=True))):
            g = (~l1.ok).groupby(bins, observed=True).agg(["size", "mean"])
            print(f"  {name}: " + "; ".join(f"{i} {100 * m:.0f} % of {n}" for i, (n, m) in g.iterrows()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", nargs="+", default=list(LABELS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--level1-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.summary_only:
        ref = json.loads((REFERENCE / "config.json").read_text(encoding="utf-8"))
        setup_codes(ref)
        for label in args.labels:
            measure(label, ref, args.workers, args.level1_only)
    parts = [pd.read_csv(f, dtype={"label": str}) for label in LABELS if (f := OUT / f"run_{label}" / "runs.csv").exists()]
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(OUT / "largeur.csv", index=False)
    summary(table)


if __name__ == "__main__":
    main()
