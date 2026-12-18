"""
Tests of carte_verite.py without the codes: the section list, resuming without duplicates (stand-in codes and VPP,
a crash in the middle), the row of a section whose level-2 probe failed.

Run: ..\\..\\.venv-mds\\Scripts\\python -m pytest test_carte_verite.py -q -p no:cacheprovider
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
for path in (HERE, COSA):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from carte_verite import TruthMap, section_list  # noqa: E402

LOWER, UPPER = -np.ones(3), np.ones(3)
BOX = np.array([[0.0, 8.0], [-1.5, 1.5], [-6.0, 6.0]])
CONDITIONS, WEIGHTS = [(45.0, 10.0), (80.0, 10.5)], np.array([0.25, 0.75])


def ball(z):
    return np.linalg.norm(z, axis=1) < 0.5          # acceptance ~ 6.5 % of the cube


def take(n, chunk=4096, named=()):
    import carte_verite  # noqa: PLC0415
    gen = carte_verite.sobol_admissible(ball, LOWER, UPPER, seed=0, chunk=chunk)
    if named:
        return list(itertools.islice(section_list(named, ball, LOWER, UPPER), n))
    return list(itertools.islice(gen, n))


def test_section_list_is_deterministic_and_extends():
    short, long = take(20), take(60)
    other_chunks = take(60, chunk=512)
    assert [i for i, _ in long[:20]] == [i for i, _ in short]
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(long, other_chunks))
    indices = [i for i, _ in long]
    assert indices == sorted(indices) and len(set(indices)) == 60
    assert ball(np.array([z for _, z in long])).all()
    listed = take(5, named=[("current", np.zeros(3))])
    assert listed[0]["id"] == "current" and listed[1]["sobol_index"] == long[0][0]


def fake_codes(fail_probe, calls, crash_on_call=None):
    """Efforts linear in the attitude; NaN at level 2 for the sections whose first score is in fail_probe."""
    def run_codes(x, levels):
        calls.append(len(x))
        if crash_on_call is not None and len(calls) == crash_on_call:
            raise RuntimeError("machine stopped")
        y = np.column_stack([x[:, -3:] @ np.ones(3) + k + x[:, 0] for k in range(7)])
        bad = (levels == 2) & np.isin(np.round(x[:, 0], 12), np.round(fail_probe, 12))
        y[bad] = np.nan
        return y, np.ones(len(x)), ["PolarError: XFOIL" if b else "" for b in bad]
    return run_codes


def fake_solve(coefficients):
    return [{"success": True, "speed": 12.0 + c + coefficients[0, 0, 0, 0, 0], "attitude": np.array([1.0, 0.0, 2.0]),
             "speed_on_bound": False, "active_bounds": ["Flat high"], "active_inequalities": [], "dof": 0}
            for c in range(len(CONDITIONS))]


def make_map(out, run_codes, per_round=2):
    return TruthMap(out, run_codes, fake_solve, BOX, 2, CONDITIONS, WEIGHTS, np.zeros(3), lambda z: z * 2,
                    per_round=per_round, log=lambda *_: None)


def sections():
    return section_list([("current", np.zeros(3))], ball, LOWER, UPPER)


def test_resume_without_duplicates(tmp_path):
    first = list(itertools.islice(sections(), 5))
    fail = [first[2]["scores"][0]]
    calls = []
    with pytest.raises(RuntimeError):            # stopped during round 3: rounds 1-2 finished 2 sections at most
        make_map(tmp_path, fake_codes(fail, calls, crash_on_call=3)).run(sections(), max_sections=5)
    done_before = len(list((tmp_path / "sections").glob("*.pkl")))
    assert 0 < done_before < 5
    make_map(tmp_path, fake_codes(fail, [])).run(sections(), max_sections=5)
    table = pd.read_csv(tmp_path / "carte.csv")
    assert len(table) == 5 and table["id"].is_unique
    assert table["id"].tolist() == [s["id"] for s in first] and table["rank"].tolist() == list(range(5))
    assert (table["L2_status"] == "probe failed").sum() == 1
    ok = table[table["L2_status"] == "ok"]
    assert (ok["L1_runs"] == 27).all() and (ok["L2_runs"] == 27).all() and (ok["L2_failed"] == 0).all()
    assert np.allclose(ok["L2_V_weighted"], ok["L2_V_solved"])
    # a third start finds nothing to do and keeps the table
    make_map(tmp_path, fake_codes(fail, calls2 := [])).run(sections(), max_sections=5)
    assert calls2 == [] and len(pd.read_csv(tmp_path / "carte.csv")) == 5


def test_row_of_a_level2_failed_section(tmp_path):
    s = list(itertools.islice(sections(), 1))
    make_map(tmp_path, fake_codes([s[0]["scores"][0]], [])).run(iter(s))
    import pickle  # noqa: PLC0415
    rec = pickle.loads((tmp_path / "sections" / "current.pkl").read_bytes())
    row = rec["row"]
    assert row["L2_status"] == "probe failed" and row["L2_error"].startswith("PolarError")
    assert row["L2_runs"] == 1 and row["L2_failed"] == 1 and row["L2_polar_s"] == 1.0
    assert row["L2_n_solved"] == 0 and np.isnan(row["L2_V_weighted"]) and not row["L2_45_10.00_ok"]
    assert row["L1_status"] == "ok" and row["L1_n_solved"] == 2 and row["L1_45_10.00_active"] == "Flat high"
    assert np.isclose(row["L1_V_weighted"], WEIGHTS @ (12.0 + np.arange(2) + rec["levels"][1]["surface"]
                                                       ["coefficients"][0, 0, 0, 0, 0]))
    assert rec["levels"][1]["surface"]["coefficients"].shape == (3, 3, 3, 1, 6)
    assert np.allclose(row["w0"], 0.0) and row["distance_current"] == 0.0
