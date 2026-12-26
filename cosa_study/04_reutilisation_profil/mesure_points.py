"""
How many effort-model points does the equilibrium guess need? Offline measurement on a finished case-L run (no code
run): the effort model only serves to guess a new section's equilibrium before the codes run there; is that guess as
good with far fewer points?

Test sections: the last --n-test level-1 SEARCH sections of the run with a finite speed. For each: its observed
converged level-1 speed, and its converged equilibrium = its final fixed-point round (one level-1 code run per
condition, at attitudes within the fixed point's tol_attitude of the converged ones) with the code efforts there.
Training pool: every row recorded before the first test section's first row (the seed's 256 level-1 + 8 level-2 rows,
and the level-1 fixed-point rows of every section asked before), i.e. what the run knew.
Subsets of the pool (the seed always in):
  all                    the whole pool;
  last_round             only the final round of each section (its last n_conditions fixed-point rows);
  random_sections_<f>    every row of a random fraction f of the pool's sections (fixed rng seed);
  nearest_<k>            every row of the k pool sections nearest to the test section (Euclidean on the k scores):
                         one model per test section;
  seed_only              the seed alone.
For each subset: the run's effort model (same class and settings), hyperparameters fitted on the subset, then the exact
VPP on its level-1 mean at the run's conditions for each test section (its own rows are never in the pool).

Outputs (mesures/): points_<run>.csv (one row per subset x test section x condition), points_<run>_summary.csv (per
subset), points_<run>_meta.json (fixed-point tolerances, pool, subsets), points_<run>.log. Rows are written after each
test section: a relaunch skips what is done. --smoke: 2 test sections, subsets seed_only, nearest_5,
random_sections_0.1, files *_smoke.*.

Usage (from this folder):
  ..\\..\\.venv-mds\\Scripts\\python -W ignore mesure_points.py --smoke
  ..\\..\\.venv-mds\\Scripts\\python -W ignore mesure_points.py --run 2026-12-26_0547_r9_L_s2
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import mesure_commun as mc  # noqa: E402  (sets the thread counts before numpy's first use)

N_TEST = 15                                  # hand-set: test sections (the last level-1 search sections)
FRACTIONS = (0.1, 0.25, 0.5)                 # hand-set: random_sections_<f>
NEAREST = (5, 15, 40)                        # hand-set: nearest_<k>
RNG_SEED = 0                                 # hand-set: random_sections draws
SUBSETS = (["seed_only"] + [f"nearest_{k}" for k in NEAREST] + [f"random_sections_{f:g}" for f in FRACTIONS]
           + ["last_round", "all"])         # cheapest first
SMOKE_SUBSETS = ["seed_only", "nearest_5", "random_sections_0.1"]


def subset_rows(name, pool, seed, entries, test_z, run) -> pd.DataFrame:
    """The rows of subset `name` (module docstring). entries: the EGO entries whose fixed-point rows are in the pool."""
    c = len(run.conditions)
    if name == "all":
        return pool
    if name == "seed_only":
        return seed
    if name == "last_round":
        return pd.concat([seed] + [e["fp"].iloc[-c:] for e in entries])
    keys = np.unique(np.array([e["z"] for e in entries]), axis=0)          # distinct pool sections
    if name.startswith("random_sections_"):
        fraction = float(name.rsplit("_", 1)[1])
        rng = np.random.default_rng(RNG_SEED)
        chosen = keys[rng.choice(len(keys), size=max(1, int(round(fraction * len(keys)))), replace=False)]
    elif name.startswith("nearest_"):
        k = int(name.rsplit("_", 1)[1])
        chosen = keys[np.argsort(np.linalg.norm(keys - test_z, axis=1))[:k]]
    else:
        raise ValueError(name)
    fp = pool[pool.kind == "fp"]
    return pd.concat([seed] + [run.rows_of(z, fp) for z in chosen])


def measure(run, model, fit_s, name, n_sections, test, log) -> list:
    """Rows (one per condition) of one test section on one fitted model."""
    out = run.solve(model, test["z"], 1)
    final = test["final"]
    x = final[run.x_cols].to_numpy(dtype=float)
    att = x[:, run.k:]
    code = final[mc.EFFORTS].to_numpy(dtype=float)
    pred = model.predict(x, level=1)[:, :mc.N_EFFORTS]
    std = mc.level_std(model, x, 1)
    rows = []
    for c, (twa, tws) in enumerate(run.conditions):
        rows.append({"subset": name, "test_index": test["index"], "test_batch": test["batch"], "condition": c,
                     "twa": twa, "tws": tws, "n_l1": model.sizes[0], "n_l2": model.sizes[1],
                     "n_sections": n_sections, "fit_s": fit_s, "vpp_s": out["seconds"],
                     "speed_obs": test["speed"], "speed_guess": out["speed"], "dspeed": out["speed"] - test["speed"],
                     "success": bool(out["success"][c]), "speed_guess_c": out["speeds"][c],
                     **{f"att_conv_{a}": att[c, j] for j, a in enumerate(mc.ATTITUDES)},
                     **{f"att_guess_{a}": out["attitude"][c, j] for j, a in enumerate(mc.ATTITUDES)},
                     **{f"d{a}": out["attitude"][c, j] - att[c, j] for j, a in enumerate(mc.ATTITUDES)},
                     **{f"code_{e}": code[c, j] for j, e in enumerate(mc.EFFORTS)},
                     **{f"d{e}": pred[c, j] - code[c, j] for j, e in enumerate(mc.EFFORTS)},
                     **{f"std_{e}": std[c, j] for j, e in enumerate(mc.EFFORTS)}})
    log(f"  {name}: section {test['index']}: guess {out['speed']:.4f} vs {test['speed']:.4f} kt "
        f"({out['speed'] - test['speed']:+.4f}), attitude error max {np.nanmax(np.abs(out['attitude'] - att)):.3f} deg, "
        f"{int((~out['success']).sum())} condition(s) without equilibrium, VPP {out['seconds']:.1f} s")
    return rows


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per subset: speed errors (one per test section), attitude and effort errors (per condition)."""
    out = []
    for name, g in frame.groupby("subset", sort=False):
        per = g.groupby("test_index").first()
        d = per["dspeed"]
        row = {"subset": name, "n_tests": len(per), "n_l1_mean": per["n_l1"].mean(), "n_l2": per["n_l2"].iloc[0],
               "n_sections_mean": per["n_sections"].mean(), "fit_s_mean": per["fit_s"].mean(),
               "speed_bias_kt": d.mean(), "speed_mae_kt": d.abs().mean(), "speed_rms_kt": np.sqrt((d ** 2).mean()),
               "speed_max_kt": d.abs().max(), "n_tests_no_speed": int(d.isna().sum()),
               "n_conditions_no_equilibrium": int((~g["success"].astype(bool)).sum())}
        for a in mc.ATTITUDES:
            row[f"{a}_rms_deg"] = np.sqrt(np.nanmean(g[f"d{a}"] ** 2))
            row[f"{a}_max_deg"] = np.nanmax(np.abs(g[f"d{a}"]))
        for e in mc.EFFORTS:
            row[f"{e}_rms"] = np.sqrt(np.mean(g[f"d{e}"] ** 2))
            row[f"{e}_rms_over_std"] = np.sqrt(np.mean((g[f"d{e}"] / g[f"std_{e}"]) ** 2))
        out.append(row)
    return pd.DataFrame(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="2026-12-26_0547_r9_L_s2", help="finished case-L run (cosa/runs/...)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    run = mc.Run(args.run)
    stem = f"points_{run.name}" + ("_smoke" if args.smoke else "")
    mc.MESURES.mkdir(exist_ok=True)
    path, log = mc.MESURES / f"{stem}.csv", mc.logger(mc.MESURES / f"{stem}.log")
    n_test, names = (2, SMOKE_SUBSETS) if args.smoke else (N_TEST, SUBSETS)

    search = [s for s in run.sections if s["phase"] == "search" and s["level"] == 1 and np.isfinite(s["speed"])]
    tests = search[-n_test:]
    first = min(int(t["fp"].row.min()) for t in tests)
    pool = run.ev[run.ev.row < first]
    seed = pool[pool.kind == "start"]
    for t in tests:
        if len(run.rows_of(t["z"], pool)):
            raise SystemExit(f"test section {t['index']} has rows in the training pool")
    entries = [e for e in run.sections if len(e["fp"]) and int(e["fp"].row.max()) < first]
    c = len(run.conditions)
    not_exact = sum(len(e["fp"]) != c * int(e["rounds"]) for e in entries if np.isfinite(e["rounds"]))
    meta = {"run": str(run.root), "fixed_point": run.fp_tolerances(), "n_test": len(tests),
            "test_indices": [t["index"] for t in tests], "pool_rows": len(pool), "pool_first_excluded_row": first,
            "pool_sections": len(np.unique(np.array([e["z"] for e in entries]), axis=0)),
            "pool_entries_fp_rows_not_conditions_x_rounds": not_exact, "subsets": names, "rng_seed": RNG_SEED,
            "model": "TorsorCoKriging (run_reprise.MemoryBoundedTorsor), run's bounds/costs/seed, 6 effort models, "
                     "hyperparameters fitted (MAP) on each subset"}
    (mc.MESURES / f"{stem}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"{run.name}: {len(tests)} test sections {meta['test_indices']}, pool {len(pool)} rows before row {first} "
        f"({meta['pool_sections']} sections), fixed point {meta['fixed_point']}; subsets {names}")

    done = mc.read_done(path)
    done_pairs = set(zip(done["subset"], done["test_index"])) if len(done) else set()
    for name in names:
        todo = [t for t in tests if (name, t["index"]) not in done_pairs]
        if not todo:
            log(f"{name}: done already")
            continue
        per_test = name.startswith("nearest_")
        model, fit_s = None, None
        for t in todo:
            if model is None or per_test:
                rows = subset_rows(name, pool, seed, entries, t["z"], run)
                n_sections = len(np.unique(rows[rows.kind == "fp"][run.x_cols[:run.k]].to_numpy(dtype=float), axis=0))
                model = run.build_model(rows, log)
                fit_s = mc.fit(model, log)
            mc.append_rows(path, measure(run, model, fit_s, name, n_sections, t, log))
    frame = pd.read_csv(path)
    summary(frame).to_csv(mc.MESURES / f"{stem}_summary.csv", index=False)
    log(f"done: {path}, peak memory {mc.peak_memory_gb():.1f} GB")
    return 0


if __name__ == "__main__":
    t0 = time.perf_counter()
    code = main()
    print(f"wall {time.perf_counter() - t0:.0f} s", flush=True)
    sys.exit(code)
