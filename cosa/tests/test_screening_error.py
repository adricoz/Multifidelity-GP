"""scripts/screening_error.py: predicted against VPP gains of the screened candidates (audit 2026-12-17)."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.screening_error import screening_error

RUN_2511 = Path(__file__).resolve().parents[1] / "runs" / "2026-11-25_1957_ixxv095_rigidcodes_fsi_k10"


def test_hand_computed_case():
    updates = [
        # predicted 0.02 / -0.01, true 0.01 / -0.02: errors 0.01, 0.01, |error| / sigma 1, 1
        {"gain": [0.02, -0.01], "sigma": [0.01, 0.01], "candidate_speeds": [10.0, 10.01, 9.98]},
        {"gain": None, "sigma": None, "candidate_speeds": [10.0]},                       # skipped: not a list
        {"gain": [0.03], "sigma": [0.01], "candidate_speeds": [10.0, 10.01, 10.02]},     # skipped: lengths
        # first candidate skipped (NaN speed); second: predicted 0.04, true -0.01, error 0.05, |error| / sigma 5
        {"gain": [0.01, 0.04], "sigma": [0.02, 0.01], "candidate_speeds": [10.0, float("nan"), 9.99]},
    ]
    result = screening_error(updates)
    whole = result["all"]
    assert (whole["n"], whole["n_win"]) == (3, 2)
    assert whole["lose_share"] == 0.5
    assert whole["median_error_over_sigma"] == pytest.approx(1.0)
    assert whole["error_percentiles"] == pytest.approx([0.01, 0.01, 0.042])   # linear interpolation
    assert [s["n"] for s in result["thirds"]] == [1, 1, 1]
    assert result["thirds"][0]["lose_share"] == 0.0
    assert np.isnan(result["thirds"][1]["lose_share"])                           # no predicted winner
    assert result["thirds"][2]["lose_share"] == 1.0


def test_run_2026_11_25():
    if not RUN_2511.exists():
        pytest.skip(f"run folder absent: {RUN_2511}")
    updates = json.loads((RUN_2511 / "results" / "updates.json").read_text(encoding="utf-8"))
    result = screening_error(updates)
    whole = result["all"]
    assert (whole["n"], whole["n_win"]) == (210, 155)
    assert round(100 * whole["lose_share"]) == 53
    assert round(whole["median_error_over_sigma"], 1) == 5.8
    assert round(100 * result["thirds"][0]["lose_share"]) == 69
    assert round(100 * result["thirds"][2]["lose_share"]) == 45
