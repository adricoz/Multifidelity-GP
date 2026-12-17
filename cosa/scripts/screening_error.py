"""
Screening error along a run (audit 2026-12-17): for the candidates of the trio (n_top) of every update,
the gain predicted by the first-order screening against the gain the VPP finds on the same model.
For candidate k of an update record u of <run>/results/updates.json:
    predicted = u["gain"][k],  true = u["candidate_speeds"][k + 1] - u["candidate_speeds"][0],
    error = predicted - true [kt]      (candidate_speeds[0] = the incumbent)
A record is skipped when "gain" is not a list or the lengths do not match, a candidate when one of its
two speeds is not finite. Predicted to win: predicted > 0; really loses: true < 0.
Printed for the whole run, then for the candidates split in thirds (run order).
Run: ..\\.venv-mds\\Scripts\\python scripts\\screening_error.py runs\\<run> [runs\\<run> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def candidates(updates) -> np.ndarray:
    """(n, 3): predicted gain, true gain, sigma of every usable candidate, in run order."""
    rows = []
    for u in updates:
        gain, sigma, speeds = u.get("gain"), u.get("sigma") or [], u.get("candidate_speeds") or []
        if not isinstance(gain, list) or len(sigma) != len(gain) or len(speeds) != len(gain) + 1:
            continue
        speeds = np.asarray(speeds, dtype=float)              # None -> NaN
        rows += [(gain[k], speeds[k + 1] - speeds[0], sigma[k]) for k in range(len(gain))
                 if np.isfinite(speeds[0]) and np.isfinite(speeds[k + 1])]
    return np.array(rows, dtype=float).reshape(-1, 3)


def summary(rows: np.ndarray) -> dict:
    """Counts and error statistics of candidates (n, 3) as returned by candidates()."""
    if len(rows) == 0:
        return {"n": 0, "n_win": 0, "lose_share": np.nan, "median_error_over_sigma": np.nan,
                "error_percentiles": np.full(3, np.nan)}
    predicted, true, sigma = rows.T
    error, win = predicted - true, predicted > 0
    return {"n": len(rows), "n_win": int(win.sum()),
            "lose_share": float(np.mean(true[win] < 0)) if win.any() else np.nan,
            "median_error_over_sigma": float(np.median(np.abs(error) / sigma)),
            "error_percentiles": np.percentile(error, [10, 50, 90])}


def screening_error(updates) -> dict:
    """Summary of the whole run ("all") and of its thirds ("thirds", candidates in run order)."""
    rows = candidates(updates)
    return {"all": summary(rows), "thirds": [summary(part) for part in np.array_split(rows, 3)]}


def main(runs) -> None:
    for run in runs:
        updates = json.loads((Path(run) / "results" / "updates.json").read_text(encoding="utf-8"))
        result = screening_error(updates)
        print(Path(run).name)
        parts = [("whole run", result["all"])] + [(f"third {i + 1}", s) for i, s in enumerate(result["thirds"])]
        for name, s in parts:
            p10, p50, p90 = s["error_percentiles"]
            print(f"  {name:9s}: {s['n']} candidates, {s['n_win']} predicted to win, "
                  f"{100 * s['lose_share']:.0f} % of them lose; median |error| / sigma "
                  f"{s['median_error_over_sigma']:.1f}; error percentiles 10/50/90 "
                  f"{p10:+.4f} / {p50:+.4f} / {p90:+.4f} kt")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
