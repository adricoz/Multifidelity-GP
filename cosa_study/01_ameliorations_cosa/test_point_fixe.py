"""
Tests of point_fixe.py on an analytic case with a known equilibrium.

The "code": an effort F(z, a) = (2 + z) a + 0.25 a^2 (one effort, one attitude angle a, section z). The "VPP": the
equilibrium is the attitude where the effort equals a target T (one wind condition), the speed g(a) = 10 - (a - 0.5)^2.
True equilibrium: a* = 1.2, T = F(z, a*). The "model": the last observation plus a FIXED slope b (conditioning
without refit, the hyperparameter b never changes): the VPP on it gives a_{k+1} = a_k + (T - F(a_k)) / b, the chord
method, whose contraction factor near a* is 1 - F'(a*) / b. It converges for 0.5 F'(a*) < b (factor in (-1, 1)),
stays on a 2-cycle at b = 0.5 F' for a linear F, and diverges below.

Run: ..\\..\\.venv-mds\\Scripts\\python -m pytest test_point_fixe.py -q -p no:cacheprovider
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
for path in (HERE, COSA):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from point_fixe import (FixedPoint, attitude_grid, classify, code_surface, condition_rounds,  # noqa: E402
                        run_fixed_points, solve_surface, surface_values)

A_STAR = 1.2


def effort(z, a, quadratic=0.25):
    return (2.0 + z) * a + quadratic * a ** 2


def slope_at_equilibrium(z, quadratic=0.25):
    return 2.0 + z + 2.0 * quadratic * A_STAR


def speed(a):
    return 10.0 - (a - 0.5) ** 2


class ChordModel:
    """Last observation + fixed slope b; before any observation, the line y0 + b a (a wrong start value)."""

    def __init__(self, slope, y0):
        self.slope, self.a_ref, self.y_ref, self.n = float(slope), 0.0, float(y0), 0

    def predict(self, x, level=None):
        return (self.y_ref + self.slope * (np.atleast_2d(x)[:, -1] - self.a_ref))[:, None]

    def add(self, level, x, y):
        self.a_ref, self.y_ref = float(np.atleast_2d(x)[-1, -1]), float(np.atleast_2d(y)[-1, 0])
        self.n += len(np.atleast_2d(x))

    def fit(self, refit=False):
        pass

    @property
    def sizes(self):
        return (self.n,)


def make_case(quadratic=0.25):
    """solve_many and run_codes of the analytic case (targets per section z: T = F(z, a*))."""
    def solve_many(pairs):
        out = []
        for predict, scores in pairs:
            target = effort(scores[0], A_STAR, quadratic)
            # the model is a line in a: its root, in closed form (the "VPP" never fails)
            y0, y1 = predict(np.array([[scores[0], 0.0]]))[0, 0], predict(np.array([[scores[0], 1.0]]))[0, 0]
            a = (target - y0) / (y1 - y0)
            out.append([{"success": True, "speed": speed(a), "attitude": np.array([a])}])
        return out

    def run_codes(x, level):
        return effort(x[:, 0], x[:, 1], quadratic)[:, None], np.zeros(len(x))
    return solve_many, run_codes


def run_one(ratio, z=0.0, quadratic=0.25, max_iter=10):
    model = ChordModel(ratio * slope_at_equilibrium(z, quadratic), y0=0.7)
    fp = FixedPoint("case", model, [z], None, (1,), max_iter=max_iter, n_efforts=1)
    solve_many, run_codes = make_case(quadratic)
    return run_fixed_points([fp], solve_many, run_codes, log=lambda *_: None)[0]


@pytest.mark.parametrize("ratio", [0.6, 1.0, 1.5, 3.0])
def test_converges_to_the_true_equilibrium(ratio):
    """Whatever the model's slope in the contraction range, the limit is the true equilibrium and its speed."""
    rec = run_one(ratio, max_iter=60)            # factors up to |1 - 1/0.6| = 0.67: slow but contracting
    last = rec["history"][-1]
    assert rec["status"] == "converged", rec["status"]
    # the stop test bounds the LAST MOVE; with a contraction factor f the distance to the limit is then at most
    # move |f| / (1 - |f|): 2 x the tolerance at f = 2/3 (ratio 3), 0.4 x at f = -2/3 (ratio 0.6)
    assert abs(last["attitude"][0, 0] - A_STAR) < 1e-3
    assert abs(last["speed"][0] - speed(A_STAR)) < 3e-4
    # the gap model - code before injection goes to 0: at the limit the model equals the code at a*
    assert abs(rec["history"][-2]["gap"][1][0, 0]) < 1e-3 * slope_at_equilibrium(0.0)


def test_few_rounds_when_the_slope_is_right():
    assert run_one(1.0)["n_rounds"] <= 4
    assert run_one(3.0, max_iter=60)["n_rounds"] > run_one(1.0)["n_rounds"]   # a bad slope costs rounds


def test_divergence_is_reported_not_hidden():
    """Slope below half the true one (linear effort): factor -1.5, the moves grow, status 'not converged'."""
    rec = run_one(0.4, quadratic=0.0)
    moves = [h["move_attitude"][0] for h in rec["history"][1:]]
    assert rec["status"] == "not converged"
    assert rec["n_rounds"] == 10
    assert moves[-1] > 10 * moves[0]


def test_two_cycle_is_reported():
    """Slope = half the true one (linear effort): factor -1, the attitude jumps between two values."""
    rec = run_one(0.5, quadratic=0.0)
    assert rec["status"] == "cycle"
    assert rec["n_rounds"] == 10


def test_side_by_side_runs_keep_their_own_runs():
    """Two sections in one batch (different equilibria, one converging, one diverging): each gets its own runs."""
    solve_many, run_codes = make_case(quadratic=0.0)
    good = FixedPoint("good", ChordModel(1.2 * slope_at_equilibrium(0.5, 0.0), 0.7), [0.5], None, (1,),
                      n_efforts=1)
    bad = FixedPoint("bad", ChordModel(0.4 * slope_at_equilibrium(1.0, 0.0), 0.7), [1.0], None, (1,),
                     n_efforts=1)
    records = run_fixed_points([good, bad], solve_many, run_codes, log=lambda *_: None)
    assert [r["status"] for r in records] == ["converged", "not converged"]
    assert abs(records[0]["history"][-1]["attitude"][0, 0] - A_STAR) < 1e-3
    for record, z in zip(records, (0.5, 1.0)):
        for entry in record["history"][:-1]:
            assert np.allclose(entry["x"][:, 0], z)                   # the runs of this section only


def test_code_surface_reproduces_a_degree_4_polynomial_exactly():
    """The reference surface: a degree-4 'code' is interpolated exactly at degree 4, and its degree-10
    interpolation is the same polynomial (zero coefficients above 4): the two ways of handing a code surface
    to the VPP are one function."""
    rng = np.random.default_rng(0)
    box = np.array([[0.0, 8.0], [-1.5, 1.5], [-6.0, 6.0], [6.0, 24.0]])
    c4 = np.zeros((5, 5, 5, 1, 6))
    c4[..., 0, :] = rng.standard_normal((5, 5, 5, 6))

    def run_codes(x, level):
        return surface_values(c4, box, x[:, -3:]), np.zeros(len(x))
    ref4 = code_surface(run_codes, np.zeros(2), 1, box, 4)
    assert ref4["coefficients"].shape == (5, 5, 5, 1, 6) and ref4["n_failed"] == 0
    assert np.allclose(ref4["coefficients"], c4, atol=1e-10)
    ref10 = code_surface(run_codes, np.zeros(2), 1, box, 10)
    padded = np.zeros((11, 11, 11, 1, 6))
    padded[:5, :5, :5] = c4
    assert np.allclose(ref10["coefficients"], padded, atol=1e-9)
    attitudes = attitude_grid(box, 3)
    assert attitudes.min(0).tolist() > box[:3, 0].tolist() and attitudes.max(0).tolist() < box[:3, 1].tolist()


def test_condition_rounds_match_the_fixed_point():
    """One condition: its convergence round is the fixed point's; nothing changes set, nothing flips."""
    rec = run_one(1.0)
    per = condition_rounds(rec)
    assert per["rounds"] == [rec["n_rounds"]]
    assert per["set_changes"].tolist() == [0] and per["success_flips"].tolist() == [0]
    assert condition_rounds(run_one(0.4, quadratic=0.0))["rounds"] == [None]       # diverging: never still


def test_condition_rounds_per_condition():
    """A hand-made history of 3 conditions: c0 still from solve 1, c1 still from solve 2 (bound changes at 1),
    c2 flips success at the last solve."""
    def state(ok, bounds=()):
        return {"success": ok, "active_bounds": list(bounds), "active_inequalities": []}
    history = [
        {"states": [state(True), state(True), state(True)], "success": np.array([True, True, True])},
        {"states": [state(True), state(True, ["Speed high"]), state(True)], "success": np.array([True, True, True]),
         "move_attitude": np.array([1e-4, 0.5, 0.2]), "move_speed": np.array([1e-5, 0.1, 0.1])},
        {"states": [state(True), state(True, ["Speed high"]), state(True)], "success": np.array([True, True, True]),
         "move_attitude": np.array([1e-4, 1e-4, 1e-4]), "move_speed": np.array([1e-5, 1e-5, 1e-5])},
        {"states": [state(True), state(True, ["Speed high"]), state(False)], "success": np.array([True, True, False]),
         "move_attitude": np.array([1e-4, 1e-4, np.nan]), "move_speed": np.array([1e-5, 1e-5, np.nan])},
    ]
    per = condition_rounds({"history": history, "tol_attitude": 1e-3, "tol_speed": 1e-4})
    assert per["rounds"] == [1, 2, None]
    assert per["set_changes"].tolist() == [0, 1, 1] and per["success_flips"].tolist() == [0, 0, 1]


@pytest.mark.parametrize("state, expected", [
    ({"success": False}, "no equilibrium"),
    ({"success": True, "dof": 1, "active_bounds": [], "active_inequalities": [], "speed": 12.0}, "free unknown"),
    ({"success": True, "dof": 0, "active_bounds": ["Leeway high"], "active_inequalities": [], "speed": 12.0},
     "attitude bound"),
    ({"success": True, "dof": 0, "active_bounds": ["Speed high"], "active_inequalities": [], "speed": 24.0},
     "speed bound"),
    ({"success": True, "dof": 0, "active_bounds": ["Rudder_Angle low"], "active_inequalities": [], "speed": 9.0},
     "other bound"),
    ({"success": True, "dof": 0, "active_bounds": [], "active_inequalities": ["heel_cap"], "speed": 18.0}, "heel cap"),
    ({"success": True, "dof": 0, "active_bounds": ["Flat high"], "active_inequalities": [], "speed": 21.0}, "fast"),
    ({"success": True, "dof": 0, "active_bounds": ["Flat high"], "active_inequalities": [], "speed": 12.0}, "normal"),
])
def test_classify(state, expected):
    assert classify(state) == expected


def test_warm_start_from_a_solution_gives_it_back():
    """solve_surface(warm=...): from the unknowns of a cold-start solution the solver returns the same state (a lot A
    degree-4 code surface; skipped when MDS or the cache is missing)."""
    pytest.importorskip("mds")
    import pickle  # noqa: PLC0415
    cache = HERE / "work_point_fixe" / "results" / "ref_incumbent_L1_d4.pkl"
    if not cache.exists():
        pytest.skip("lot A cache missing")
    from src.vpp_exact import ExactVPP  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    coefficients = pickle.loads(cache.read_bytes())["coefficients"]
    with tempfile.TemporaryDirectory() as work:
        vpp = ExactVPP(None, work, degree=10)
        conditions = [(80.0, 10.5), (45.0, 14.0)]
        cold = solve_surface(vpp, coefficients, conditions)
        warm = solve_surface(vpp, coefficients, conditions, warm=[s["unknowns"] for s in cold])
    for a, b in zip(cold, warm):
        assert a["success"] and b["success"]
        assert abs(a["speed"] - b["speed"]) < 1e-6 and np.abs(a["attitude"] - b["attitude"]).max() < 1e-5


def test_warm_start_calls_the_solver_from_the_start_without_second_chance():
    """The warm path: reset, then sv.solve(twa, tws, start, retry=False); None in the list = the cold start."""
    calls = []

    class FakeSolver:
        lb, ub = np.array([6.0, -6, 0, -1.5, 0, -10, 0]), np.array([24.0, 6, 8, 1.5, 1e4, 10, 1])

        def reset_state(self):
            calls.append("reset")

        def solve(self, twa, tws, warm, retry):
            calls.append(("warm", np.asarray(warm).tolist(), retry))
            return {"converged": True, "state": np.asarray(warm, dtype=float), "scaled_rms": 0.0, "hvol_m": 0.0}

    class FakeSection:
        sv = FakeSolver()

        def solve(self, twa, tws):
            calls.append("cold")
            return {"converged": True, "state": np.array([10.0, 1, 2, 0.5, 500, 0, 1]), "scaled_rms": 0.0, "hvol_m": 0.0}

        @staticmethod
        def attitude(x):
            return np.array([x[2], x[3], x[1]])

    class FakeVPP:
        @staticmethod
        def build(coefficients):
            return FakeSection()

    start = [12.0, 1.0, 3.0, 0.2, 500.0, 0.0, 1.0]
    states = solve_surface(FakeVPP(), None, [(80.0, 10.0), (45.0, 12.0)], warm=[start, None])
    assert calls == ["reset", ("warm", start, False), "cold"]
    assert states[0]["speed"] == 12.0 and states[1]["speed"] == 10.0


def test_a_failed_run_gives_no_surface():
    box = np.array([[0.0, 8.0], [-1.5, 1.5], [-6.0, 6.0]])

    def run_codes(x, level):
        y = np.ones((len(x), 7))
        y[3] = np.nan
        return y, np.zeros(len(x))
    ref = code_surface(run_codes, np.zeros(2), 2, box, 2)
    assert ref["coefficients"] is None and ref["n_failed"] == 1
