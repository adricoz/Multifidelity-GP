"""
Tests of the fixes of the audit of 2026-12-17 on the instruments of a run: the summary speed of a
section with failed HF values (run_real_vpp.weighted_speed), the gain of an update in its record
and the convergence window (VPPSectionOptimizer). numpy / pandas only, stand-ins for the VPP.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.vpp_optimize import VPPSectionOptimizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_real_vpp import weighted_speed  # noqa: E402  pylint: disable=wrong-import-position


def test_weighted_speed_skips_the_failed_hf_values():
    mean, share = weighted_speed(np.array([13.0, 14.0]), np.array([0.25, 0.75]))
    assert np.isclose(mean, 13.75) and share == 1.0
    # pandas Series, as summarize passes them: pandas' sum skipped the NaN in the numerator only
    mean, share = weighted_speed(pd.Series([13.0, np.nan, 14.0]), pd.Series([0.2, 0.5, 0.3]))
    assert np.isclose(mean, (13.0 * 0.2 + 14.0 * 0.3) / 0.5) and np.isclose(share, 0.5)
    mean, share = weighted_speed(pd.Series([np.nan, np.nan]), pd.Series([0.4, 0.6]))
    assert np.isnan(mean) and share == 0.0


def fake_update_optimizer():
    """A VPPSectionOptimizer for update(): incumbent + 2 screened sections, 2 conditions of
    probability 1/2, VPP speeds given per section (candidate 1 is the best, gain 0.075 kt)."""
    speeds = [[13.0, 14.0], [13.05, 14.1], [12.9, 13.9]]

    def state(speed):
        return {"success": True, "speed": speed, "unknowns": [0.0],
                "Cant_Eff": 5.0, "Rake_Eff": 1.0, "Yaw_Eff": 0.0}

    def screen():
        fake.last_screen = {"gain": [0.08, -0.02], "sigma": [0.01, 0.01], "incumbent_sigma": 0.0,
                            "n_local": 0, "local_in_top": 0}
        return np.array([[0.1, 0.0], [0.0, 0.1]])

    fake = SimpleNamespace(
        publish=lambda: None, incumbent=np.zeros(2),
        incumbent_states=[state(v) for v in speeds[0]], derivatives=np.ones((2, 6)),
        new_region=False, n_updates=1, sensitivities_every=3, screen=screen,
        solve_sections=lambda sections, guesses: [[state(v) for v in speeds[i]]
                                                  for i in range(len(sections))],
        condition_weights=np.array([0.5, 0.5]), checks=[], fsi_runner=None,
        cavitation_margin=None, region_gains=[], local_fraction=0.0,
        state_points=lambda scores, states: VPPSectionOptimizer.state_points(None, scores, states),
        problem=SimpleNamespace(cloud=lambda states, n, seed, radius: (states, np.arange(len(states)))),
        n_per_state=1, seed=0, iteration=10, section_radius=lambda: 0.0,
        run=SimpleNamespace(elapsed=lambda: 60.0, log=lambda message: None),
        surrogate=SimpleNamespace(cost=1.0), size_columns=dict, radius=1.0, region=0,
        incumbent_feasible=None, updates=[],
        # the opt-in additions of 2026-12-18, off (tests/test_loop_archive_gradient.py)
        top_gradient=np.zeros(2, dtype=bool), revisits=lambda sections: [], reevaluate_every=0, n_gradient=0,
        recheck_last=False, hf_by_section=False)
    return fake


def test_update_record_keeps_the_screened_gains_and_the_update_gain():
    fake = fake_update_optimizer()
    VPPSectionOptimizer.update(fake)
    record = fake.updates[-1]
    assert record["gain"] == [0.08, -0.02]                # the screened gains, as in older runs
    assert isinstance(record["update_gain"], float)
    assert record["update_gain"] == fake.region_gains[-1]
    assert np.isclose(record["update_gain"], 0.075)


def test_convergence_counts_only_the_gains():
    def region(gains):
        return SimpleNamespace(convergence=(2, 0.01), region_gains=gains, incumbent=np.zeros(2),
                               merge_distance=1.0, optima=[])
    # sum 0.008 < 0.01, but the search has just gained 0.108 kt
    assert not VPPSectionOptimizer.converged(region([-0.10, 0.108]))
    assert VPPSectionOptimizer.converged(region([0.004, 0.005]))
