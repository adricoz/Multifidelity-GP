"""
Judge of a run's final section, as for the reference runs: its full degree-4 force surfaces at levels 1 and 2 (code
runs at the 125 Chebyshev attitudes, no model) and the VPP on them, by
cosa_study/01_ameliorations_cosa/carte_verite.py --named-json, in the map folder carte_juge (created on first use
with copies of the records of the current section and of the reference's best from carte_lot_F, the folder of the
reference runs' judging, left untouched: the sections already in the folder are not computed again).

Writes <run>/results/judge_named.json and <run>/results/judge.txt (speeds at every condition of the map, the run's
conditions marked).
--at-code-s T (2026-12-23): judges instead the section the run HELD AS ITS BEST when its cumulated code time was T,
read from the run's own records (held_section): EGO methods and the ascent: results/trace.csv (one row per evaluation
with the code time after it and the best section then, best_z*); loop v2: results/updates.json (the incumbent decided
at each iteration, with the code time then, "code_s", recorded since 2026-12-23). Before the first record: the start
section. Files results/judge_at_code_<T>s.txt and judge_at_code_<T>s_named.json (the final judge files are never
touched). A run whose records lack the code time stops with an error (no approximation).
Usage (from cosa/): ..\\.venv-mds\\Scripts\\python scripts\\judge_run.py runs\\<run folder> [--workers 6] [--at-code-s T]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VPP_DIR = Path(__file__).resolve().parents[1]
STUDY = VPP_DIR.parent / "cosa_study" / "01_ameliorations_cosa"


def held_section(run: Path, at_code_s: float) -> tuple:
    """(scores, description) of the section the run held as its best at cumulated code time at_code_s (docstring)."""
    best = json.loads((run / "results" / "best_section.json").read_text(encoding="utf-8"))
    start = np.asarray(best["start_scores"], dtype=float)
    trace_path, updates_path = run / "results" / "trace.csv", run / "results" / "updates.json"
    if trace_path.exists():
        trace = pd.read_csv(trace_path)
        if "code_s" not in trace.columns:
            raise SystemExit(f"{trace_path}: no code_s column, the held section cannot be read")
        k = len(start)
        rows = trace[(trace["code_s"] <= at_code_s) & trace[f"best_z0"].notna()]
        if rows.empty:
            return start, f"start section (first record of trace.csv at {trace['code_s'].min():.0f} s of code)"
        row = rows.iloc[-1]                       # code_s grows with the rows (the clock only adds)
        return (row[[f"best_z{j}" for j in range(k)]].to_numpy(dtype=float),
                f"trace.csv row {row.name} (code {row['code_s']:.0f} s, best speed {row.get('best_speed', np.nan)})")
    if updates_path.exists():
        updates = [u for u in json.loads(updates_path.read_text(encoding="utf-8")) if not u.get("final")]
        if any("code_s" not in u or u["code_s"] is None for u in updates):
            raise SystemExit(f"{updates_path}: iterations without code_s (run before 2026-12-23): the incumbent held "
                             "at a code time is not recorded")
        held = [u for u in updates if u["code_s"] <= at_code_s]
        if not held:
            return start, "start section (no iteration finished by then)"
        u = held[-1]
        return np.asarray(u["incumbent"], dtype=float), (f"updates.json iteration {u['iteration']} (code "
                                                         f"{u['code_s']:.0f} s, incumbent {u['incumbent_speed']:.4f})")
    raise SystemExit(f"{run}: neither results/trace.csv nor results/updates.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--map", type=Path, default=STUDY / "carte_juge",
                        help="map folder; created on first use with copies of the standard named sections' records "
                             "of --seed-from (carte_verite rewrites setup.json there: never the reference folder)")
    parser.add_argument("--seed-from", type=Path, default=STUDY / "carte_lot_F")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--at-code-s", type=float, default=None,
                        help="judge the section held as best at this cumulated code time [s] (module docstring)")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    best = json.loads((run / "results" / "best_section.json").read_text(encoding="utf-8"))
    if best.get("subspace_residual", 0.0) > 1e-9:
        print(f"WARNING: the section is {best['subspace_residual']:.2e} away from the 10-mode subspace: the judge "
              "computes its projection (the scores), not the section itself", flush=True)
    if args.at_code_s is None:
        name, scores, origin, stem = f"{run.name}_best", best["scores"], "final best section", "judge"
    else:
        z, origin = held_section(run, args.at_code_s)
        name, scores, stem = f"{run.name}_at{args.at_code_s:.0f}s", z.tolist(), f"judge_at_code_{args.at_code_s:.0f}s"
        # the held section is the start section or the final one: already judged in this map by the final judge
        # (ids "current" and <run>_best), its row is read and no code runs again
        for known, same in (("current", best["start_scores"]), (f"{run.name}_best", best["scores"])):
            if np.allclose(z, np.asarray(same, dtype=float), rtol=0.0, atol=1e-9):
                name, origin = known, f"{origin} = map section '{known}' (not computed again)"
                break
    if name in ("current", f"{run.name}_best") and args.at_code_s is not None:
        if not (args.map / "carte.csv").exists():
            raise SystemExit(f"{args.map / 'carte.csv'} missing: run the final judge of {run.name} first")
    else:
        named = run / "results" / f"{stem}_named.json"
        named.write_text(json.dumps({name: scores}, indent=1), encoding="utf-8")
        sys.path.insert(0, str(STUDY))
        import carte_verite as cv  # noqa: PLC0415  (puts cosa and mfego on sys.path)
        optima = cv.REF_RUN / "results" / "optima.json"
        n_standard = 2 + (len(json.loads(optima.read_text(encoding="utf-8"))) if optima.exists() else 0)
        if not (args.map / "sections").exists():           # the standard named sections are not computed again
            (args.map / "sections").mkdir(parents=True)
            standard = ["current", "best_ref_1cond"] + [f"optimum_ref_1cond_{i}" for i in range(n_standard - 2)]
            for sid in standard:
                if (args.seed_from / "sections" / f"{sid}.pkl").exists():
                    shutil.copy2(args.seed_from / "sections" / f"{sid}.pkl", args.map / "sections" / f"{sid}.pkl")
        cv.main([str(args.map), "--named-json", str(named), "--max-sections", str(n_standard + 1),
                 "--workers", str(args.workers), "--hours", str(args.hours)])
    table = pd.read_csv(args.map / "carte.csv")
    row = table[table["id"] == name]
    if row.empty:
        raise SystemExit(f"{name} not in {args.map / 'carte.csv'}")
    row = row.iloc[0]
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    own = {f"{a:.0f}_{s:.2f}" for a, s in config["conditions"]} if "conditions" in config else \
        {f"{config['condition'][0]:.0f}_{config['condition'][1]:.2f}"}
    lines = [f"judge of {run.name} (carte_verite.py, degree-4 surfaces, map {args.map.name}): "
             f"L1 {row['L1_status']}, L2 {row['L2_status']}; weighted over the map's conditions: L1 "
             f"{row['L1_V_weighted']:.4f} kt, L2 {row['L2_V_weighted']:.4f} kt",
             f"section judged: {origin}" + ("" if args.at_code_s is None else
                                             f", held at {args.at_code_s:.0f} s of code")]
    for col in [c for c in table.columns if c.startswith("L2_") and c.endswith("_V") and c != "L2_V_weighted"]:
        key = col[3:-2]
        lines.append(f"  {key}{' (run condition)' if key in own else ''}: L1 {row.get('L1_' + key + '_V', np.nan):.4f}"
                     f" kt, L2 {row[col]:.4f} kt")
    (run / "results" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
