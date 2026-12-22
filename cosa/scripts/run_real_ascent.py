"""
Multi-start wrapper of the exact gradient ascent (cosa_study/02_domaine_convergence/results/lhs_run/exact_ascent.py,
run unchanged as a subprocess) on the wind condition of a reference run of run_real_vpp.py.

Options passed to every start (the closest to the reference problem that exact_ascent offers): --vpp v3 (MDS's VPP
with one point per wind, the solver of src/vpp_exact.py), --condition TWA TWS (the reference's only condition),
--v <the reference's Ixx/v rule> (exact_ascent's factor is 1.0 x the current section = MC2), --metric weights; the
reference's forced transition and no-fallback rule through the environment (VPP_FOIL_XTR, VPP_FOIL_XTR_FALLBACK).
Starts: the current section first (exact_ascent's default start, MC2 = the current section), then the admissible
points (reference domain, family.contains of the decoded scores) of ONE scrambled Sobol sequence over the reference
score box (seed --seed), in sequence order, decoded to Kulfan weights; a start that exact_ascent refuses (its own
rules) is skipped. Restarts until the budget is spent.
Budget: the wall time of the start subprocesses is counted as code time (exact_ascent records no code clock; its
chain, XFOIL cavitation polars, VPP solves and steps run in that one process): conservative for the ascent.
Wall limit from the wrapper's start. Each start gets --hours = what is left of both.

NOT the reference problem (see the report): 16 free Kulfan weights (not the 10 modes, not the score box), XFOIL
cavitation rule added, level 1 only, degree-4 surface of 125 attitudes, one condition only.

Records (results/): trace.csv (one row per section computed by the chain: cumulated time, speed, best so far),
starts.csv, best_section.json, sections/best_section.dat and optimum_start_<i>.dat (best of each start).

Usage (from cosa/): ..\\.venv-mds\\Scripts\\python scripts\\run_real_ascent.py --seed 0 [--smoke]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

VPP_DIR = Path(__file__).resolve().parents[1]
for path in (VPP_DIR, VPP_DIR.parent / "mfego", VPP_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
# pylint: disable=wrong-import-position
from src.run_dir import RunDir  # noqa: E402
from src.section_domain import load_search_space  # noqa: E402

STUDY = VPP_DIR.parent / "cosa_study" / "02_domaine_convergence"
ASCENT = STUDY / "results" / "lhs_run" / "exact_ascent.py"
PYTHON = VPP_DIR.parent / ".venv-mds" / "Scripts" / "python.exe"
REFERENCE = "runs/2026-12-20_0721_v2_1cond_free_nf100"
TIME_RE = re.compile(r"\((\d+) s\)\s*$")
SPEED_RE = re.compile(r"MC2: gain 0, speed (\d+\.\d+) kt")


def sobol_starts(family, pca, seed, n_scan=4096):
    """Admissible scores of one scrambled Sobol sequence over the score box, in sequence order (generator)."""
    from scipy.stats import qmc  # noqa: PLC0415
    sobol = qmc.Sobol(len(family.lower), scramble=True, seed=seed)
    lo, hi = np.asarray(family.lower), np.asarray(family.upper)
    while True:
        z = lo + sobol.random(n_scan) * (hi - lo)
        for zi in z[family.contains(pca.decode(z))]:
            yield zi


def read_start(folder: Path):
    """Sections computed by one start (its evaluations.csv: start and candidate rows with a gain) with the time
    since the start of the ascent from ascent.log, and MC2's speed."""
    log = (folder / "ascent.log").read_text(encoding="utf-8") if (folder / "ascent.log").exists() else ""
    v0 = SPEED_RE.search(log)
    times = [int(m.group(1)) for line in log.splitlines() if (m := TIME_RE.search(line))
             and ("iteration" in line or line.split(" ", 2)[-1].startswith(("MC2:", "start ")))]
    if not (folder / "evaluations.csv").exists():
        return pd.DataFrame(), (float(v0.group(1)) if v0 else np.nan)
    ev = pd.read_csv(folder / "evaluations.csv")
    ev = ev[ev["kind"].isin(["start", "reference", "candidate"])].reset_index(drop=True)
    ev["t_s"] = pd.Series(times[:len(ev)], dtype=float)
    return ev, (float(v0.group(1)) if v0 else np.nan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference-run", default=REFERENCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--budget-s", type=float, default=None, help="default: the reference's loop code time")
    parser.add_argument("--time-limit-min", type=float, default=None)
    parser.add_argument("--max-starts", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true", help="one start, 6 min")
    args = parser.parse_args(argv)
    ref_root = (VPP_DIR / args.reference_run).resolve()
    ref = json.loads((ref_root / "config.json").read_text(encoding="utf-8"))
    if len(ref["conditions"]) != 1:
        raise SystemExit("exact_ascent takes one wind condition (--condition): the reference has "
                         f"{len(ref['conditions'])}")
    from run_real_ego import reference_costs  # noqa: PLC0415
    budget = args.budget_s or reference_costs(ref_root, len(ref["levels"]))["loop_code_s"]
    wall_limit = 60.0 * (args.time_limit_min or ref["time_limit_min"])
    if args.smoke:
        budget, wall_limit, args.max_starts = 360.0, 360.0, 1
    twa, tws = ref["conditions"][0]
    family, pca, z_current = load_search_space(VPP_DIR / ref["search_box"], int(ref["k"]), ref["search_box_name"],
                                               ref["ixx_v_rule"], ref["ixx_v_factor"])
    config = {"method": "montee", "seed": args.seed, "reference_run": str(ref_root), "budget_code_s": budget,
              "wall_limit_s": wall_limit, "condition": [twa, tws], "ixx_v_rule": ref["ixx_v_rule"],
              "xtr": ref["xtr"], "no_xtr_fallback": ref["no_xtr_fallback"], "ascent": str(ASCENT),
              "ascent_options": ["--vpp", "v3", "--condition", str(twa), str(tws), "--v", ref["ixx_v_rule"],
                                 "--metric", "weights"],
              "budget_rule": "wall time of the start subprocesses counted as code time", "smoke": args.smoke}
    run = RunDir.create(args.name or f"{'smoke_' if args.smoke else ''}montee_s{args.seed}", config)
    env = {**os.environ, "VPP_FOIL_XTR": ",".join(str(v) for v in ref["xtr"]), "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    if ref["no_xtr_fallback"]:
        env["VPP_FOIL_XTR_FALLBACK"] = "off"
    starts = sobol_starts(family, pca, args.seed)
    t0, spent, rows, trace = time.perf_counter(), 0.0, [], []
    for i in range(args.max_starts):
        left = min(budget - spent, wall_limit - (time.perf_counter() - t0))
        if left <= 30.0:
            break
        folder = run.path("results", "starts", f"start_{i}")
        folder.mkdir(parents=True, exist_ok=True)
        command = [str(PYTHON), str(ASCENT), str(folder), "--hours", f"{left / 3600:.5f}", *config["ascent_options"]]
        if i > 0:
            w = pca.decode(next(starts)[None])[0]
            (folder / "start.json").write_text(json.dumps({"weights": w.tolist()}), encoding="utf-8")
            command += ["--start", str(folder / "start.json")]
        start = time.perf_counter()
        with open(folder / "console.log", "w", encoding="utf-8") as out:
            code = subprocess.call(command, cwd=STUDY, env=env, stdout=out, stderr=subprocess.STDOUT)
        seconds = time.perf_counter() - start
        ev, v0 = read_start(folder)
        for _, e in ev.iterrows():
            speed = v0 + e["gain"] if np.isfinite(e["gain"]) else np.nan
            trace.append({"start": i, "kind": e["kind"], "accepted": e.get("accepted"), "speed": speed,
                          "code_s": spent + (e["t_s"] if np.isfinite(e["t_s"]) else seconds),
                          "wall_s": time.perf_counter() - t0,
                          **{f"w{j}": e[f"w{j}"] for j in range(16) if f"w{j}" in e}})
        spent += seconds
        ok = ev[(ev["kind"].isin(["start", "reference"]) | (ev["accepted"] == True)) & np.isfinite(ev["gain"])] \
            if len(ev) else ev                                                       # noqa: E712
        if i > 0 and len(ok):
            ok = ok[ok["kind"] != "reference"]                                       # MC2 again: not this start's
        best = ok.loc[ok["gain"].idxmax()] if len(ok) else None
        rows.append({"start": i, "exit": code, "seconds": seconds, "sections": len(ev), "v_mc2": v0,
                     "best_speed": v0 + best["gain"] if best is not None else np.nan,
                     **({f"w{j}": best[f"w{j}"] for j in range(16)} if best is not None else {})})
        run.log(f"start {i}: exit {code}, {seconds:.0f} s, {len(ev)} sections, best "
                f"{rows[-1]['best_speed']:.4f} kt; spent {spent:.0f} / {budget:.0f} s")
        pd.DataFrame(trace).to_csv(run.path("results", "trace.csv"), index=False)
        pd.DataFrame(rows).to_csv(run.path("results", "starts.csv"), index=False)
    # best so far along the trace, and the results
    tr = pd.DataFrame(trace)
    if len(tr):
        tr["best_speed"] = tr["speed"].where(tr["kind"].isin(["start", "reference"]) | (tr["accepted"] == True)).cummax()
        tr.to_csv(run.path("results", "trace.csv"), index=False)
    st = pd.DataFrame(rows).dropna(subset=["best_speed"])
    from real_run_figures import write_selig  # noqa: PLC0415
    folder = run.path("results", "sections")
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"run {run.root.name}: montee (exact_ascent multi-start), seed {args.seed}, {len(rows)} starts, "
             f"{spent:.0f} s counted as code time (budget {budget:.0f} s) -- VPP: RIGID foil, level 1 only"]
    if len(st):
        b = st.loc[st["best_speed"].idxmax()]
        w = np.array([b[f"w{j}"] for j in range(16)], dtype=float)
        z = pca.encode(w[None])[0]
        residual = float(np.abs(pca.decode(z[None])[0] - w).max())
        admissible = bool(family.contains(w[None])[0])
        run.write_json("results/best_section.json", {
            "scores": z.tolist(), "weights": w.tolist(), "kulfan_upper": w[:8].tolist(), "kulfan_lower": w[8:].tolist(),
            "te_thickness": family.te_thickness, "mean_speed": float(b["best_speed"]), "speed_level": 1,
            "method": "montee", "start": int(b["start"]), "subspace_residual": residual,
            "admissible_reference_domain": admissible})
        write_selig(folder / "best_section.dat", w, family.te_thickness, f"{run.root.name} best section")
        for _, r in st.iterrows():
            write_selig(folder / f"optimum_start_{int(r['start'])}.dat",
                        np.array([r[f"w{j}"] for j in range(16)], dtype=float), family.te_thickness,
                        f"{run.root.name} best of start {int(r['start'])}")
        lines += [f"returned section: {b['best_speed']:.4f} kt (level 1, degree-4 surface), start {int(b['start'])}; "
                  f"distance to the 10-mode subspace {residual:.2e} (max weight), admissible in the reference "
                  f"domain: {admissible}",
                  f"per start: {st[['start', 'best_speed', 'sections', 'seconds']].round(4).to_dict('records')}"]
        if len(tr):
            per = tr.groupby("start")["code_s"].apply(lambda s: s.diff().median())
            lines.append(f"seconds per chain section (median per start): {per.round(1).to_dict()}")
    (run.path("results", "summary.txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    run.log("done")


if __name__ == "__main__":
    main()
