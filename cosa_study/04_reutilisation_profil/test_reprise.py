"""
Fast tests of run_reprise.py (no code run): the second profile's nodes, the extra seeds of the EGO start design, the
inherited effort-model points, and a resume on the analytic stub of cosa/tests/test_section_methods.py.
Run: ..\\..\\.venv-mds\\Scripts\\python -m pytest test_reprise.py -q -p no:cacheprovider
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
for _i, _path in enumerate((COSA.parent / "mfego", COSA, COSA / "tests", HERE)):   # as cosa/tests/conftest.py
    if str(_path) not in sys.path:
        sys.path.insert(_i, str(_path))
# pylint: disable=wrong-import-position
import run_reprise as rr  # noqa: E402
import test_section_methods as tsm  # noqa: E402
from src.operating_profile import OperatingProfile  # noqa: E402
from src.section_methods import Clock, SpeedOracle, run_ego  # noqa: E402


def test_profile_nodes():
    nodes = OperatingProfile.from_json(str(HERE / "profile_v5_fort.json")).nodes()
    by_twa = {}
    for n in nodes:
        by_twa.setdefault(float(n["twa"]), []).append(float(n["tws"]))
    expected = {45.0: [13.49, 14.42, 15.26], 80.0: [10.92, 11.80, 12.53], 130.0: [13.49, 14.42, 15.26]}
    assert sorted(by_twa) == sorted(expected)
    for twa, tws in expected.items():
        assert sorted(by_twa[twa]) == pytest.approx(tws, abs=0.01)
    assert sum(n["weight"] for n in nodes) == pytest.approx(1.0)
    assert len({round(n["weight"], 12) for n in nodes}) == 1


def stub_ego(tmp_path, sizes, seeds=None, budget=400.0):
    loop = tsm.StubLoop()
    clock = Clock(loop.runner, loop.run, lambda: loop.run.t)
    info = {}
    ego = rr.with_seeds(run_ego, seeds, info) if seeds is not None else run_ego
    res = ego(SpeedOracle(loop, "corrected"), [(-1.0, 1.0)], lambda x: np.ones(len(np.atleast_2d(x)), dtype=bool),
              np.array([0.0]), sizes, [2.0, 25.0], clock, budget, 1e9, seed=1, state_path=tmp_path / "ego.json",
              log=lambda _: None)
    return res, info


def test_seeds_follow_the_start_section(tmp_path):
    seed = np.array([0.5])
    res, info = stub_ego(tmp_path, [6, 2], seeds=[seed])
    assert info["design_sizes"] == [6, 2]
    design = {r["phase"]: r["n_sections"] for r in res["trace"] if r["phase"].startswith("design")}
    assert design == {"design_l1": 6, "design_l2": 2}             # the top-level design: exactly n_top_speeds = 2
    first = {1: res["results"][:6], 2: res["results"][6:8]}
    for level, rows in first.items():
        assert all(r["level"] == level for r in rows)
        assert rows[0]["z"] == pytest.approx([0.0]) and rows[1]["z"] == pytest.approx(seed)
    with pytest.raises(AssertionError, match="no room"):
        stub_ego(tmp_path, [6, 2], seeds=[[0.5], [0.6]])          # 1 + 2 seeds > 2 points at level 2


def evaluations(rows):
    cols = ["tag", "level", "ok", "x0", "x1"] + rr.OUTPUT_NAMES
    return pd.DataFrame([(t, lv, ok, *p, *([float(sum(p) + lv)] * 7)) for t, lv, ok, p in rows], columns=cols)


def test_inherited_points():
    p = [(0.1, 0.2), (0.3, 0.4), (0.5, 0.6), (0.7, 0.8), (0.9, 1.0)]
    ev = evaluations([("start", 1, True, p[0]), ("start", 1, True, p[1]), ("start", 1, True, p[2]),
                      ("start", 2, True, p[0]), ("b1_fp1", 1, True, p[3]), ("b1_corr2", 2, True, p[3]),
                      ("b2_fp1", 1, False, p[4])])
    out = rr.inherited_points(ev, 2)
    assert [len(x) for x, _ in out] == [4, 1]
    assert out[0][0].tolist() == [list(q) for q in p[:4]] and out[1][0].tolist() == [list(p[0])]
    assert out[1][1].shape == (1, 7) and out[1][1][0, 0] == pytest.approx(sum(p[0]) + 2)
    bad = evaluations([("start", 1, True, p[0]), ("start", 2, True, p[1])])
    with pytest.raises(ValueError, match="not nested"):
        rr.inherited_points(bad, 2)


def test_resume_keeps_the_first_runs_best(tmp_path):
    first, _ = stub_ego(tmp_path, [6, 3])
    again, info = stub_ego(tmp_path, [6, 2], seeds=[first["best"]])
    assert info["design_sizes"] == [6, 2]
    assert again["best_speed"] >= first["best_speed"] - 1e-12


def test_cap_refit_forces_the_size(monkeypatch):
    import src.loop_v2 as loop_v2
    import run_reprise
    seen = {}
    monkeypatch.setattr(loop_v2, "LoopV2", lambda *a, **k: seen.update(k) or "loop")
    run_reprise.cap_refit(3500)
    assert loop_v2.LoopV2(1, max_refit_size=None, seed=3) == "loop"
    assert seen == {"max_refit_size": 3500, "seed": 3}


def test_threads_follow_the_free_memory(monkeypatch):
    model = rr.MemoryBoundedTorsor([(0.0, 1.0)] * 13, costs=(1.0, 6.0), n_threads=7)
    assert model.allowed_threads() == 7                       # no point yet
    model.add(1, np.zeros((5251, 13)), np.zeros((5251, 7)))
    model.add(2, np.zeros((8, 13)), np.zeros((8, 7)))
    per_thread = 3 * 8 * 13 * 5259 ** 2                       # 8 GiB
    for free, expected in ((1000 * 2 ** 30, 7), (4 * 3.5 * per_thread, 3), (2 ** 30, 1)):
        monkeypatch.setattr(rr, "free_commit_bytes", lambda free=free: free)
        assert model.allowed_threads() == expected
        assert model.map_models(lambda k: k * k, range(6)) == [0, 1, 4, 9, 16, 25]
    monkeypatch.undo()
    assert rr.free_commit_bytes() > 2 ** 30                   # the real reading, on this machine


def test_one_speed_level(tmp_path):
    loop = tsm.StubLoop()
    clock = Clock(loop.runner, loop.run, lambda: loop.run.t)
    oracle = SpeedOracle(loop, "corrected")
    res = rr.one_speed_level(run_ego)(oracle, [(-1.0, 1.0)], lambda x: np.ones(len(np.atleast_2d(x)), dtype=bool),
                                      np.array([0.0]), [0, 3], [2.0, 25.0], clock, 400.0, 1e9, seed=1,
                                      state_path=tmp_path / "ego.json", log=lambda _: None)
    design = {r["phase"]: r["n_sections"] for r in res["trace"] if r["phase"].startswith("design")}
    assert design == {"design_l1": 3}                              # one EGO level, 3 start speeds
    assert len(res["results"]) > 3                                 # it searched
    assert all(r["level"] == oracle.n_levels for r in res["results"])   # every speed is a top-level code speed
    assert all(r["fallback"] is None for r in res["results"])
    assert sorted(res["ego"].data.y_dict) == [1]
    assert res["best_speed"] == pytest.approx(max(r["speed"] for r in res["results"] if np.isfinite(r["speed"])))


def test_last_rounds_of_inherited_points():
    a, b = (0.1, 0.2), (0.3, 0.4)                       # 1 section coordinate + 1 attitude, 2 conditions per round
    rows = [("start", 1, True, a), ("start", 2, True, a)]
    rows += [("b1_fp1", 1, True, (0.5, r + c / 10)) for r in (1, 2, 3) for c in (0, 1)]     # 3 rounds of a section
    rows += [("b1_fp1", 1, True, (0.7, 5.0)), ("b1_fp1", 1, True, (0.7, 5.1)), ("b1_fp1", 1, True, (0.7, 5.2))]  # not 2 x rounds
    rows += [("b2_fp1", 1, True, (0.5, 9.0)), ("b2_fp1", 1, False, (0.5, 9.1))]             # same section, another batch
    ev = evaluations(rows)
    assert len(rr.inherited_points(ev, 2)[0][0]) == 11
    x = rr.inherited_points(ev, 2, last_round=(1, 2))[0][0]
    assert x.tolist() == [list(a), [0.5, 3.0], [0.5, 3.1], [0.7, 5.0], [0.7, 5.1], [0.7, 5.2], [0.5, 9.0]]
    assert b not in x.tolist()


def test_last_round_only_keeps_one_round_per_condition():
    from point_fixe import FixedPoint  # noqa: PLC0415  (on sys.path through src.loop_v2)

    class Model:                                         # two nested levels, no fit
        def __init__(self):
            self.x_lists, self.y_lists = [np.zeros((0, 3)), np.zeros((0, 3))], [np.zeros((0, 7)), np.zeros((0, 7))]
        sizes = property(lambda self: tuple(len(x) for x in self.x_lists))
        def predict(self, x, level=None):
            return np.zeros((len(x), 7))
        def add(self, level, x, y):
            self.x_lists[level - 1] = np.vstack([self.x_lists[level - 1], x])
            self.y_lists[level - 1] = np.vstack([self.y_lists[level - 1], y])
        def fit(self, refit=False):
            pass

    def states(attitudes, success=(True, True, True)):
        return [{"success": s, "speed": 10.0 + a, "attitude": np.array([a, 2 * a])} for a, s in zip(attitudes, success)]

    model = Model()
    model.add(1, np.array([[9.0, 9.0, 9.0]]), np.ones((1, 7)))               # a point of another section stays
    fp = rr.last_round_only(FixedPoint)("fp", model, [0.5], 1, (1, 2), tol_attitude=1e-9, tol_speed=1e-9)
    for k, (attitudes, success, failed) in enumerate([((1.0, 2.0, 3.0), (True, True, True), None),
                                                      ((1.1, 2.1, 3.1), (True, True, True), 1),      # condition 1: run fails
                                                      ((1.2, 2.2, 3.2), (True, False, True), None)]):  # condition 1: no equilibrium
        fp.accept(states(attitudes, success))
        x = fp.points()
        y = np.full((len(x), 7), float(k))
        if failed is not None:
            y[failed] = np.nan
        fp.inject(x, {1: y, 2: y}, {1: np.zeros(len(x)), 2: np.zeros(len(x))})
    # condition 0 and 2: the third round only; condition 1: its first round (second failed, third not solved)
    expected = [[0.5, 1.2, 2.4], [0.5, 2.0, 4.0], [0.5, 3.2, 6.4]]
    assert sorted(model.x_lists[1].tolist()) == expected
    assert sorted(model.x_lists[0].tolist()) == expected + [[9.0, 9.0, 9.0]]
    assert sorted(model.y_lists[1][:, 0].tolist()) == [0.0, 2.0, 2.0]


def test_without_memory_reads_the_seed_and_its_own_section(tmp_path):
    loop = tsm.StubLoop()
    clock = Clock(loop.runner, loop.run, lambda: loop.run.t)
    model = loop.surrogate                                # the stub has no truncate (TorsorCoKriging does)
    model.truncate = lambda sizes: setattr(model, "x_lists", [x[:n] for x, n in zip(model.x_lists, sizes)])
    oracle = rr.without_memory(SpeedOracle)(loop, "corrected")
    seed = tuple(loop.surrogate.sizes)
    sizes, calls = [], []
    inner = loop.run_codes
    def run_codes(x, level):                              # the model's size and the section at every code call
        sizes.append(tuple(loop.surrogate.sizes))
        calls.append(np.unique(np.asarray(x)[:, 0]).tolist())
        return inner(x, level)
    loop.run_codes = run_codes
    res = run_ego(oracle, [(-1.0, 1.0)], lambda x: np.ones(len(np.atleast_2d(x)), dtype=bool), np.array([0.0]), [4, 2],
                  [2.0, 25.0], clock, 400.0, 1e9, seed=1, state_path=tmp_path / "ego.json", log=lambda _: None)
    assert all(len(c) == 1 for c in calls)                # one section per code call
    assert oracle.seed_sizes == seed
    first = [s for s, c, before in zip(sizes, calls, [None] + calls[:-1]) if before is None or c != before]
    assert first and all(s == seed for s in first)        # a new section starts from the seed design alone
    assert max(sum(s) for s in sizes) < sum(seed) + 200   # nothing piles up over the run
    assert len(res["results"]) > 6 and np.isfinite(res["best_speed"])
