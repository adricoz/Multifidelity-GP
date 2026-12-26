"""Why does a resumed run (case R) never ask for a level-2 speed? The EGO's speed model of each run is rebuilt from
its saved state (data/ego_state.json: mfego's two-level model, same class and settings as section_methods.run_ego)
and the merits of both levels are read on the data points and on random candidates.
  case R: the final state; case L: the state just before its first level-2 search evaluation.
Limits: the hyperparameters are refitted here, not the stored ones; the random candidates ignore the feasibility
constraint (the run's EGO never proposes an infeasible section), so the count to trust is the one on the sections
already evaluated at level 1, which are feasible.
usage: python diag_niveau.py   ->  mesures/diag_niveau.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mfego"))
from src.acquisition import AcquisitionFunction  # noqa: E402
from src.data_management import ExperimentData  # noqa: E402
from src.kernels import SquaredExponentialKernel  # noqa: E402
from src.surrogate_models import MultifidelityModel  # noqa: E402

RUNS = HERE.parents[1] / "cosa" / "runs"
N_CANDIDATES = 4000          # hand-set: random candidates in the box, beside the data points


def last_finished(case, seed):
    return sorted(p for p in RUNS.glob(f"*_r9_{case}_s{seed}") if (p / "results" / "summary.txt").exists())[-1]


def look(case, seed):
    run = last_finished(case, seed)
    state = json.loads((run / "data" / "ego_state.json").read_text(encoding="utf-8"))
    levels = sorted(int(k) for k in state["X_dict"])
    x = {lv: np.array(state["X_dict"][str(lv)]) for lv in levels}
    y = {lv: np.array(state["Y_dict"][str(lv)], dtype=float) for lv in levels}
    top = levels[-1]
    if case == "L":                                   # cut the data just before the first top-level search evaluation
        trace = pd.read_csv(run / "results" / "trace.csv")
        design = {int(r.level): int(r.n_sections) for r in trace.itertuples() if r.phase.startswith("design")}
        search = trace[trace.phase == "search"]
        before = search.level.to_numpy()[:int(np.argmax(search.level.to_numpy() == top))]
        assert (search.level == top).any() and len(before) and (before < top).all(), run.name
        for lv in levels:
            n = design[lv] + int((before == lv).sum())
            x[lv], y[lv] = x[lv][:n], y[lv][:n]
    data = ExperimentData(bounds=[tuple(b) for b in state["bounds"]], costs=state["costs"])
    data.x_dict, data.y_dict = x, y
    data.metrics_dict = {lv: [{}] * len(y[lv]) for lv in levels}
    model = MultifidelityModel(l=len(levels), kernel_class=SquaredExponentialKernel, seed=seed, use_map=True)
    model.fit(data)
    acquisition = AcquisitionFunction(model=model, data=data)
    acquisition.update()
    low, high = np.array(state["bounds"]).T
    candidates = np.vstack([x[1], low + (high - low) * np.random.default_rng(0).random((N_CANDIDATES, len(low)))])
    _, _, variances = model.predict_batch(candidates)
    merits = acquisition.evaluate_merits_batch(candidates)
    std = np.sqrt(np.maximum(variances, 0.0))
    return {"case": case, "seed": seed, "run": run.name, "sizes": [len(y[lv]) for lv in levels],
            "cost_ratio": state["costs"][-1] / state["costs"][0], "rho": float(model.rhos[-1]),
            "std_level1_median_kt": float(np.median(std[:, 0])), "std_gap_median_kt": float(np.median(std[:, -1])),
            "n_level1_sections": len(x[1]),
            "n_level1_sections_top_preferred": int((merits[:len(x[1]), -1] > merits[:len(x[1]), 0]).sum()),
            "n_random": N_CANDIDATES,
            "n_random_top_preferred": int((merits[len(x[1]):, -1] > merits[len(x[1]):, 0]).sum())}


if __name__ == "__main__":
    out = [look(case, seed) for case in ("R", "L") for seed in (0, 2, 4)]
    for row in out:
        print(row)
    (HERE / "mesures").mkdir(exist_ok=True)
    (HERE / "mesures" / "diag_niveau.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
