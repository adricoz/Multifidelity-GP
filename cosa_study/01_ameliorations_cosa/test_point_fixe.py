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
from point_fixe import (FixedPoint, attitude_grid, code_surface, run_fixed_points,  # noqa: E402
                        surface_values)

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


def test_a_failed_run_gives_no_surface():
    box = np.array([[0.0, 8.0], [-1.5, 1.5], [-6.0, 6.0]])

    def run_codes(x, level):
        y = np.ones((len(x), 7))
        y[3] = np.nan
        return y, np.zeros(len(x))
    ref = code_surface(run_codes, np.zeros(2), 2, box, 2)
    assert ref["coefficients"] is None and ref["n_failed"] == 1
