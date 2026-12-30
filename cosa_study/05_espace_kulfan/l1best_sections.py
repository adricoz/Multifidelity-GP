"""
Level-1 best section of an EGO run, made judgeable by judge_kulfan.py unchanged.

An EGO run returns its best observation at the TOP level. A run that never asks for a level-2 speed during its search
(EGO 1 in the equal-cost test: a level-2 speed costs about 20 % of its budget) can only return a section of its start
plan, whatever it found at level 1. This script takes the section with the best speed OBSERVED AT LEVEL 1
(results/evaluations_ego.csv) and writes a folder l1best/<run>_l1best with the two files the judge reads (config.json,
results/best_section.json). The judged level-2 speed of that section is a MEASURE of what the search found; it is not
the run's result (the return rule is unchanged).
usage: ..\\..\\.venv-mds\\Scripts\\python l1best_sections.py <run folder> [<run folder> ...]
then:  ..\\..\\.venv-mds\\Scripts\\python judge_kulfan.py l1best\\<run>_l1best --map l1best\\<run>_l1best\\results\\judge_map
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import espace_kulfan as ek

HERE = Path(__file__).resolve().parent


def main(runs):
    for run in map(Path, runs):
        run = run.resolve()
        ev = pd.read_csv(run / "results" / "evaluations_ego.csv")
        l1 = ev[(ev.level == ev.level.min()) & ev.speed.notna()]
        row = l1.loc[l1.speed.idxmax()]
        z = row[[f"z{i}" for i in range(2 * ek.N_LOW)]].to_numpy(dtype=float)
        best = json.loads((run / "results" / "best_section.json").read_text(encoding="utf-8"))
        w = np.asarray(ek.decode(z)[0], dtype=float)
        assert np.allclose(ek.decode(best["scores"])[0], best["kulfan_upper"] + best["kulfan_lower"], atol=1e-12), run.name
        out = HERE / "l1best" / f"{run.name}_l1best"
        (out / "results").mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / "config.json", out / "config.json")
        best.update(scores=z.tolist(), kulfan_upper=w[:len(best["kulfan_upper"])].tolist(),
                    kulfan_lower=w[len(best["kulfan_upper"]):].tolist(), mean_speed=float(row.speed), speed_level=1,
                    origin=f"best level-1 observation of {run.name} (row {int(row.name)} of evaluations_ego.csv)")
        (out / "results" / "best_section.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
        print(f"{out.name}: level-1 speed {row.speed:.4f} kt (first level-1 row {l1.speed.iloc[0]:.4f}), status {row.status}")


if __name__ == "__main__":
    main(sys.argv[1:])
