"""
Writes jobs.csv, the job list of launch_campaign.ps1, in launch order: block A (K = 2), then B (K = 5), then C (v2 at
K = 5, the "before repair" baseline, cut first); inside a block cheapest expected first, then seed.
Grid: n_att 3, nl 0.5, C in {1, 4}, levels L2 (budget 4000 s) and L3 with T in {600, 3600, 10800} (budget
4000 + 40 T), 10 seeds. Settings common to every job: wall cap MAX_WALL_S (start design included, same for every arm),
EGO evaluation cap MAX_EVALS (never binds before the budget or the wall cap), loops' max_refit_size MAX_REFIT.
  A (two_basins, K = 2): v2, ego, ego_corr, ascent on every case; ego3_l1, ego1 once per C (level 1 and the truth do
     not depend on the number of levels: the L2 record serves every L; their budget is the L2 one); ego1_mf, v1 at L2.
  B (k5, K = 5): the same without v2 and v1.
  C (k5): v2 and the named variants of EXTRA_ARMS, C = 1, L2 and L3 T = 3600.
EXTRA_ARMS: {name: (base arm, {option: value})}; an entry whose options are None is left out (printed) until filled.
Expected minutes (EXPECTED_MIN): smoke records, v2 diagnostics with max_refit_size 800, benchmark/durations.csv;
they only order the jobs and decide whether a job can end before the stop time.
usage: python make_jobs.py   (then launch_campaign.ps1 reads jobs.csv)
"""
import csv
import json
from pathlib import Path

import problem_att as pa

HERE = Path(__file__).resolve().parent
SEEDS = range(10)
MAX_WALL_S, MAX_EVALS, MAX_REFIT = 3600, 1_000_000, 800
EXTRA_ARMS = {"v2_r2": ("v2", {"archive_start_design": True})}   # R2: start-design sections enter the archive
CASES = [(c, 2, None) for c in (1, 4)] + [(c, 3, t) for c in (1, 4) for t in (600, 3600, 10800)]


def expected_min(arm, k, n_cond, levels, cfd_s):
    """Rough wall minutes of one job (1 BLAS thread); the wall cap bounds every job at MAX_WALL_S."""
    if arm == "ascent":
        m = 0.5
    elif arm in ("ego1", "ego1_mf"):
        m = 2.0
    elif arm == "ego3_l1":
        m = 60.0 if n_cond == 1 else 6.0          # C = 1: ~1400 evaluations possible, outside time ~ n^3.5: wall cap
    elif arm == "v1":
        m = 5.0
    elif arm in ("ego", "ego_corr"):
        m = 3.0 if levels == 2 else 8.0
    else:                                         # v2 and its variants
        m = (6.0 if n_cond == 1 else 12.0) if levels == 2 else (40.0 if n_cond == 1 else 60.0)
    if k == 5 and arm not in ("ascent", "ego3_l1") and not arm.startswith("v"):
        m *= 1.5
    return min(m, MAX_WALL_S / 60)


def row(block, arm, base, case, seed, n_cond, levels, cfd_s, options=None):
    budget = 4000.0 + (40.0 * cfd_s if levels == 3 else 0.0)
    cid = pa.case_id(case, 3, n_cond, levels, cfd_s, 0.5)
    args = [arm, case, str(seed), "--n-att", "3", "--n-cond", str(n_cond), "--levels", str(levels), "--nl", "0.5",
            "--budget", f"{budget:g}", "--max-wall-s", str(MAX_WALL_S), "--max-evals", str(MAX_EVALS)]
    if levels == 3:
        args += ["--cfd-s", f"{cfd_s:g}"]
    if base in ("v1", "v2"):
        args += ["--max-refit-size", str(MAX_REFIT)]
    if base != arm:
        args += ["--base-arm", base] + [x for k, v in (options or {}).items() for x in ("--option", f"{k}={json.dumps(v)}")]
    k = 5 if case == "k5" else 2
    return {"block": block, "arm": arm, "case_id": cid, "seed": seed,
            "expected_min": expected_min(base, k, n_cond, levels, cfd_s),
            "record": f"{arm}\\{cid}\\seed{seed}.pkl", "args": " ".join(args)}


def block(name, case, arms_all, arms_once, arms_l2, cases=CASES):
    rows = []
    for n_cond, levels, cfd_s in cases:
        arms = list(arms_all) + (list(arms_once) + list(arms_l2) if levels == 2 else [])
        for arm in arms:
            rows += [row(name, arm, arm, case, s, n_cond, levels, cfd_s) for s in SEEDS]
    return sorted(rows, key=lambda r: (r["expected_min"], r["seed"]))


def main():
    rows = block("A", "two_basins", ["v2", "ego", "ego_corr", "ascent"], ["ego3_l1", "ego1"], ["ego1_mf", "v1"])
    rows += block("B", "k5", ["ego", "ego_corr", "ascent"], ["ego3_l1", "ego1"], ["ego1_mf"])
    c_cases = [(1, 2, None), (1, 3, 3600)]
    c_rows = block("C", "k5", ["v2"], [], [], c_cases)
    for name, (base, options) in EXTRA_ARMS.items():
        if options is None:
            print(f"{name}: options not given yet, left out (fill EXTRA_ARMS and run again)")
            continue
        c_rows += [row("C", name, base, "k5", s, n, lv, t, options) for n, lv, t in c_cases for s in SEEDS]
    rows += sorted(c_rows, key=lambda r: (r["expected_min"], r["seed"]))
    with open(HERE / "jobs.csv", "w", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for b in "ABC":
        sel = [r for r in rows if r["block"] == b]
        print(f"block {b}: {len(sel)} jobs, {sum(r['expected_min'] for r in sel) / 60:.0f} process-hours expected")


if __name__ == "__main__":
    main()
