"""
Small runner of the standard-function campaign (problem_att.StdProblem): arms v2, ego, ego_corr, ascent x 10 seeds;
forrester at budget 4000 s, hartmann6 at 8000 s (its 4000 s reading comes from the same runs' traces); wall cap 3600 s,
max refit size 800 (v2), as the campaign. Records in results/std/<arm>/<case id>/seed<s>.pkl; a job whose record
exists is skipped. Each job: its own process, 1 BLAS thread, priority BelowNormal (inherited from this runner).
usage: python run_std.py [n_workers, default 6]      log: results/std/logs/
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "std"
ARMS = ["v2", "ego_corr", "ego", "ascent"]           # longest first
BUDGET = {"hartmann6": 8000, "forrester": 4000}
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"


def jobs():
    for case, budget in BUDGET.items():
        for arm in ARMS:
            for seed in range(10):
                rec = OUT / arm / f"{case}_a3_c1_L2_nl0.5" / f"seed{seed}.pkl"
                if not rec.exists():
                    yield arm, case, seed, budget


def run(job):
    arm, case, seed, budget = job
    args = [sys.executable, str(HERE / "banc.py"), arm, case, str(seed), "--results", str(OUT), "--budget",
            str(budget), "--max-wall-s", "3600", "--max-evals", "1000000"] + (["--max-refit-size", "800"]
                                                                              if arm == "v2" else [])
    t0 = time.time()
    with open(OUT / "logs" / f"{arm}_{case}_{seed}.log", "w") as log:
        code = subprocess.call(args, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    with open(OUT / "logs" / "runner.log", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {arm} {case} {seed} exit {code} {time.time() - t0:.0f} s\n")


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        list(pool.map(run, list(jobs())))
    with open(OUT / "logs" / "runner.log", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} done\n")
