"""
src/section_methods.py on an analytic stub of LoopV2 (no code, no MDS): the speeds of the oracle (fixed point at each
level, corrected top level), the level-failure fallback, and mfego's EGO driven by them under a code-time budget.

Stub (one condition, k = 1): the code of level l gives effort 0 = f_l(z) + 0.1 cant, the other efforts 0; the "VPP"
on a model puts cant* = model effort 0 at cant 0 and V = 10 + model effort 0 at cant*, dV/dC = (1, 0, ...). The model
is exact at a section once it holds a run of that section at that level, and biased by +0.05 before. Hence
V_l = 10 + 1.1 f_l(z), and the corrected top speed = V_1 + (F_2 - M_1)(cant*) = 10 + 0.1 f_1(z) + f_2(z).
Level 2 fails (NaN) for z < -0.5.
"""
import numpy as np
import pytest

from src.section_methods import Clock, SpeedOracle, run_ego

F = {1: lambda z: np.sin(3 * z), 2: lambda z: np.sin(3 * z) + 0.2 * z ** 2 - 0.1}
FAIL_BELOW = -0.5


def code(x, level):
    z, cant = x[0], x[1]
    if level == 2 and z < FAIL_BELOW:
        return np.full(7, np.nan)
    y = np.zeros(7)
    y[0] = F[level](z) + 0.1 * cant
    return y


class StubModel:
    n_levels = 2

    def __init__(self):
        self.x_lists = [np.zeros((0, 4)), np.zeros((0, 4))]

    def add(self, level, x, y):
        self.x_lists[level - 1] = np.vstack([self.x_lists[level - 1], x])

    def predict(self, x, level=None):
        level = level or self.n_levels
        out = np.array([code(p, level) for p in np.atleast_2d(x)])
        seen = self.x_lists[level - 1]
        known = np.array([len(seen) > 0 and np.any(np.isclose(seen[:, 0], p[0])) for p in np.atleast_2d(x)])
        out[~known, 0] += 0.05
        return np.nan_to_num(out)

    @property
    def sizes(self):
        return tuple(len(x) for x in self.x_lists)


class StubVPP:
    def solve_section(self, predict, z, ratio, conditions, with_gradient=True):
        cant = predict(np.array([[z[0], 0.0, 0.0, 0.0]]))[0, 0]
        speed = 10.0 + predict(np.array([[z[0], cant, 0.0, 0.0]]))[0, 0]
        return [{"success": True, "speed": speed, "Cant_Eff": cant, "Rake_Eff": 0.0, "Yaw_Eff": 0.0,
                 "gradient": np.eye(6)[0]} for _ in conditions]


class StubRun:
    def __init__(self):
        self.t = 0.0

    def log(self, _):
        pass

    def elapsed(self):
        return self.t


class StubProblem:
    n_scores = 1

    @staticmethod
    def stiffness_ratios(z):
        return np.ones(len(z))


class StubRunner:
    def __init__(self):
        self.time = {1: 0.0, 2: 0.0}
        self.n_runs = {1: 0, 2: 0}


class StubLoop:
    """The LoopV2 attributes the oracle reads; level-2 runs cost 10 s, level-1 runs 1 s (code clock)."""

    def __init__(self):
        self.surrogate, self.vpp, self.vpp_pool = StubModel(), StubVPP(), None
        self.problem, self.run, self.runner = StubProblem(), StubRun(), StubRunner()
        self.conditions, self.condition_weights = [(80.0, 10.5)], np.array([1.0])
        self.fp_options = {"max_iter": 10, "tol_attitude": 1e-9, "tol_speed": 1e-9}
        self.pending_fit, self.hf_failed, self.times, self.tag = False, [], {}, ""

    def fit_now(self, refit=False):
        self.pending_fit = False

    def _clock(self, key, start):
        pass

    def failed_from(self, z):
        levels = [l for s, l in self.hf_failed if np.allclose(s, z)]
        return min(levels) if levels else 3

    def run_codes(self, x, level):
        y = np.array([code(p, level) if self.failed_from(p[:1]) > level else np.full(7, np.nan) for p in x])
        for p, row in zip(x, y):
            if not np.all(np.isfinite(row)) and self.failed_from(p[:1]) > level:
                self.hf_failed.append((p[:1].copy(), level))
        cost = {1: 1.0, 2: 10.0}[level]
        self.runner.time[level] += cost * len(x)
        self.run.t += cost * len(x)
        return y, np.full(len(x), cost)


def test_reference_costs_and_speed_costs(tmp_path):
    """scripts/run_real_ego.py: polar = mean first run - median later run, budget = the loop's code time."""
    import json  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_real_ego import reference_costs, speed_costs  # noqa: PLC0415
    (tmp_path / "data").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"k": 1}))
    rows = [("start", 1, 0.0, 0.3), ("start", 1, 1.0, 0.3), ("start", 2, 0.0, 70.0), ("b1", 2, 0.0, 6.0),
            ("b1", 1, 0.0, 0.3), ("validation_best", 2, 5.0, 99.0)]
    pd.DataFrame(rows, columns=["tag", "level", "x0", "time_s"]).to_csv(tmp_path / "data" / "evaluations.csv")
    c = reference_costs(tmp_path, 2)
    assert c["loop_code_s"] == pytest.approx(76.9) and c["design_s"] == {1: pytest.approx(0.6), 2: 70.0}
    assert c["run_s"][2] == 6.0 and c["polar_s"][2] == 64.0
    assert speed_costs("ego_classique", c, 2, 1) == pytest.approx([0.9, 64.0 + 3 * 6.3])
    assert speed_costs("ego_corrige", c, 2, 1) == pytest.approx([0.9, 0.9 + 64.0 + 6.0])
    assert speed_costs("ego_classique", c, 2, 9) == pytest.approx([8.1, 64.0 + 27 * 6.3])
    assert speed_costs("ego1", c, 2, 9, 125) == pytest.approx([37.5, 64.0 + 750.0])     # grid: C does not enter


def test_search_profile_replaces_the_reference_conditions():
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_real_ego import search_conditions  # noqa: PLC0415
    ref = {"conditions": [[80.0, 10.5]], "condition_weights": [1.0]}
    assert search_conditions(ref, None) == ([(80.0, 10.5)], [1.0])
    conditions, weights = search_conditions(ref, "profiles/profile_v5.json")
    assert len(conditions) == len(weights) == 9 and sum(weights) == pytest.approx(1.0)
    assert sorted({twa for twa, _ in conditions}) == [45.0, 80.0, 130.0]


@pytest.mark.parametrize("level", [1, 2])
def test_fixed_point_speed_is_the_code_equilibrium(level):
    loop = StubLoop()
    z = np.array([0.3])
    out = SpeedOracle(loop, "fixed").speeds([z], level)[0]
    assert out["status"] == "converged" and out["rounds"] >= 1
    assert out["speed"] == pytest.approx(10 + 1.1 * F[level](0.3), abs=1e-12)


def test_corrected_top_speed():
    loop = StubLoop()
    out = SpeedOracle(loop, "corrected").speeds([np.array([0.3]), np.array([0.7])], 2)
    for o, z in zip(out, (0.3, 0.7)):
        assert o["speed"] == pytest.approx(10 + 0.1 * F[1](z) + F[2](z), abs=1e-12)
    assert loop.surrogate.sizes[1] == 0                 # the correction's level-2 runs do not enter the model


@pytest.mark.parametrize("mode", ["fixed", "corrected"])
def test_level_failure_keeps_the_level1_speed(mode):
    loop = StubLoop()
    out = SpeedOracle(loop, mode).speeds([np.array([-0.8])], 2)[0]
    assert np.isnan(out["speed"]) and out["failed_level"] == 2
    assert out["fallback"][0] == 1 and out["fallback"][1] == pytest.approx(10 + 1.1 * F[1](-0.8), abs=1e-12)


@pytest.mark.parametrize("mode", ["fixed", "corrected"])
def test_ego_on_the_stub_stops_on_the_code_budget(tmp_path, mode):
    loop = StubLoop()
    oracle = SpeedOracle(loop, mode)
    clock = Clock(loop.runner, loop.run, lambda: loop.run.t)
    budget = 400.0
    res = run_ego(oracle, [(-1.0, 1.0)], lambda x: np.ones(len(np.atleast_2d(x)), dtype=bool), np.array([0.0]),
                  [6, 3], [2.0, 25.0], clock, budget, 1e9, seed=1, state_path=tmp_path / "ego.json",
                  log=lambda _: None)
    trace = res["trace"]
    codes = [r["code_s"] for r in trace]
    assert codes == sorted(codes)
    search = [r for r in trace if r["phase"] == "search"]
    assert search and all(r["code_s"] < budget for r in search[:-1])
    assert codes[-1] < budget + 100.0                     # the last evaluation may cross it, by one speed at most
    assert np.isfinite(res["best_speed"]) and -1.0 <= res["best"][0] <= 1.0
    data = res["ego"].data
    # level-2 failures are NaN in mfego's data, and their level-1 speed is an observation
    for r in res["results"]:
        if r["failed_level"] == 2:
            assert data.is_already_evaluated(1, r["z"])
    assert all(np.isfinite(data.y_dict[2]) | (data.x_dict[2][:, 0] < FAIL_BELOW))


class WobblyModel(StubModel):
    """Level 2 never settles: its bias flips sign at every injection (a model that does not learn the section)."""

    def __init__(self):
        super().__init__()
        self.n_added = 0

    def add(self, level, x, y):
        super().add(level, x, y)
        self.n_added += level == 2

    def predict(self, x, level=None):
        out = super().predict(x, level)
        if (level or self.n_levels) == 2:
            out[:, 0] += 0.05 * (-1) ** self.n_added
        return out


@pytest.mark.parametrize("mode", ["fixed", "corrected"])
def test_unconverged_fixed_point_is_a_failure(mode):
    """A fixed point that has not converged gives no speed at its level; the level below is the fallback."""
    loop = StubLoop()
    loop.surrogate = WobblyModel()
    oracle = SpeedOracle(loop, mode)
    out = oracle.speeds([np.array([0.3])], 2)[0]
    if mode == "fixed":
        assert out["status"] in ("not converged", "cycle") and out["rounds"] == loop.fp_options["max_iter"]
        assert np.isnan(out["speed"]) and out["failed_level"] == 2
        assert out["fallback"][0] == 1 and out["fallback"][1] == pytest.approx(10 + 1.1 * F[1](0.3), abs=1e-12)
    else:                                   # the corrected speed rests on the level-1 fixed point only: it converges
        assert out["speed"] == pytest.approx(10 + 0.1 * F[1](0.3) + F[2](0.3), abs=1e-12)
    loop1 = StubLoop()
    loop1.fp_options["max_iter"] = 1        # one round is never enough to see two equal solves
    out1 = SpeedOracle(loop1, "fixed").speeds([np.array([0.3])], 1)[0]
    assert np.isnan(out1["speed"]) and out1["failed_level"] == 1 and out1["fallback"] is None


class GridStub:
    """ego1 stub: codes as `code` above (2 conditions of weights 1 and 3), runs of 1 s (level 1) and 10 s (level 2);
    the 'VPP' reads the surface at attitude 0: V_c = 10 + c + effort 0, no equilibrium at condition 1 when
    effort 0 > 0.9 (the surface of degree 1 is exact: the efforts are linear in the attitude)."""
    box = np.array([[-1.0, 1.0]] * 3)

    def __init__(self):
        self.calls = []

    def run_codes(self, x, level):
        self.calls.append((level, len(x)))
        return np.array([code(p, level) for p in x]), np.full(len(x), {1: 1.0, 2: 10.0}[level])

    def solve(self, tensors):
        import point_fixe as pf  # noqa: PLC0415
        out = []
        for c in tensors:
            e0 = pf.surface_values(c, self.box, np.zeros((1, 3)))[0, 0]
            out.append([{"success": not (i == 1 and e0 > 0.9), "speed": 10.0 + i + e0} for i in range(2)])
        return out


def test_grid_oracle_ego1():
    """ego1: weighted mean on the grid surface, the probe rule, no equilibrium = failure, fallback, cache."""
    from src.section_methods import GridSpeedOracle  # noqa: PLC0415
    stub = GridStub()
    oracle = GridSpeedOracle(stub.run_codes, stub.solve, stub.box, 1, [1.0, 3.0], 2, log=lambda _: None)
    assert len(oracle.grid) == 8
    out = oracle.speeds([np.array([0.3]), np.array([-0.8])], 2)
    # level 2: the 2 probes in one call, the 7 other nodes of the section whose probe passed, then the fallback of
    # the other one: its level-1 grid, all nodes at once
    assert stub.calls == [(2, 2), (2, 7), (1, 8)]
    assert out[0]["speed"] == pytest.approx(10.0 + 0.75 + F[2](0.3), abs=1e-12) and out[0]["code_s"] == 80.0
    assert out[1]["status"] == "probe failed" and out[1]["failed_level"] == 2 and np.isnan(out[1]["speed"])
    assert out[1]["fallback"][0] == 1 and out[1]["fallback"][1] == pytest.approx(10.75 + F[1](-0.8), abs=1e-12)
    n = len(stub.calls)
    again = oracle.speeds([np.array([-0.8])], 2)[0]        # closed and cached: no code run
    assert len(stub.calls) == n and again["fallback"][0] == 1
    z = np.array([0.5])                                    # f_1(0.5) = 0.997 > 0.9: condition 1 unsolved
    r = oracle.speeds([z], 1)[0]
    assert np.isnan(r["speed"]) and r["failed_level"] == 1 and r["status"].startswith("no equilibrium")
    assert r["fallback"] is None and np.isnan(r["speeds"][1]) and np.isfinite(r["speeds"][0])
    assert len(oracle.records) == 4


def test_fixed_model_oracle_and_the_merit_stop(tmp_path):
    """ego2: speeds of the VPP on a fixed model (no code), a condition without equilibrium = failure; mfego's EGO
    stops when its largest merit falls below merit_tol."""
    from src.section_methods import ModelSpeedOracle  # noqa: PLC0415

    class Vpp:
        def solve_section(self, predict, z, ratio, conditions):
            v = 10.0 - (z[0] - 0.3) ** 2 + predict(np.zeros((1, 4)))[0, 0]
            return [{"success": not (i == 1 and z[0] < -0.9), "speed": v + i} for i, _ in enumerate(conditions)]

    oracle = ModelSpeedOracle(Vpp(), lambda x: np.zeros((len(x), 7)), [(45, 12), (80, 10.5)], [1.0, 1.0],
                              lambda z: np.ones(len(z)))
    out = oracle.speeds([np.array([0.3]), np.array([-0.95])])
    assert out[0]["speed"] == pytest.approx(10.5) and np.isnan(out[1]["speed"]) and out[1]["failed_level"] == 1
    run = StubRun()
    clock = Clock(StubRunner(), run, lambda: 0.0)
    res = run_ego(oracle, [(-1.0, 1.0)], lambda x: np.ones(len(np.atleast_2d(x)), dtype=bool), np.array([0.0]),
                  [5], [1.0], clock, np.inf, 1e9, seed=0, max_evals=80, state_path=tmp_path / "ego.json",
                  log=lambda _: None, merit_tol=1e-4)
    assert res["stopped_by"] == "merit" and res["merits"][-1] < 1e-4 and all(m >= 1e-4 for m in res["merits"][:-1])
    assert res["best_speed"] == pytest.approx(10.5, abs=1e-3)


def test_ascent_pieces():
    """scripts/run_real_ascent.py: the affine decode basis, and the trust-region step inside its constraints."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_real_ascent import affine_basis, trust_step  # noqa: PLC0415

    class Pca:
        mean, comp = np.arange(16.0) / 10, np.random.default_rng(0).standard_normal((3, 16))

        def decode(self, z):
            return self.mean + np.atleast_2d(z) @ self.comp

    w0, basis = affine_basis(Pca(), 3)
    assert np.allclose(w0, Pca.mean) and np.allclose(basis, Pca.comp.T)
    z = np.zeros(2)
    cons = [(lambda d: 0.5 - (z + d)[:1], lambda d: -np.eye(2)[:1])]          # z0 + d0 <= 0.5
    d = trust_step(np.array([1.0, 0.2]), 0.01 * np.eye(2), 1.0, z, cons)
    assert np.linalg.norm(d) <= 1.0 + 1e-9 and d[0] <= 0.5 + 1e-9 and d[0] > 0.45 and d[1] > 0
