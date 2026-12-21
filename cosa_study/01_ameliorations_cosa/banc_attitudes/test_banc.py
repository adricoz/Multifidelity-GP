"""Fast checks of the attitude bench (formulas, exact equilibria, stand-in VPP, code fixed point, correction).
pytest test_banc.py"""
import warnings

import numpy as np
import pytest

import banc as bc
import problem_att as pa
import problems as pb
import two_basins as tb

warnings.simplefilter("ignore")


def counting(problem):
    """run(x, level) on the truth, counting runs."""
    calls = []

    def run(x, level):
        calls.append(level)
        return problem.truth(np.atleast_2d(x), level)[0]
    return run, calls


def test_one_linear_unknown_is_the_benchmark_problem():
    for case in ("two_basins", "k5"):
        p0, p = pb.make_problem(case, 1), pa.make_att_problem(case, 1)
        x = np.random.default_rng(0).uniform(-3, 3, (300, p.k + 3))
        x[:, p.k] += 4
        for level in (1, 2):
            assert np.array_equal(p.truth(x, level), p0.truth(x, level))
            assert np.allclose(p.level_speed(x[:, :p.k], level), p0.level_speed(x[:, :p.k], level), atol=1e-15,
                               equal_nan=True)
        assert np.allclose(p.true_optimum()[0], p0.true_optimum()[0], atol=1e-9)
    assert p.code_times == tb.CODE_TIMES


@pytest.mark.parametrize("n_att", [1, 2, 3])
def test_equilibrium_and_speed_exact(n_att):
    p = pa.make_att_problem("k5", 0, n_att=n_att, n_cond=4, n_levels=3, cfd_s=300, nl=0.5)
    z = p.sample(400, 3)
    for level in (1, 2, 3):
        att = p.equilibrium(z, level)
        v = []
        for j in range(4):
            y = p.truth(np.column_stack([z, att[:, j]]), level)
            assert np.abs(y[:, p.balanced] - p.balance_targets()[j]).max() < 1e-13
            v.append(tb.V0 + tb.G * y[:, 0])
        assert np.allclose(np.mean(v, axis=0), p.level_speed(z, level), atol=1e-12)
        assert np.isfinite(p.level_speed(z, level)).all()          # every equilibrium inside the attitude box
        e = 1e-6                                                    # closed-form gradient still exact
        zi = z[0]
        fd = [(p.level_speed(zi + e * u, level)[0] - p.level_speed(zi - e * u, level)[0]) / (2 * e) for u in np.eye(p.k)]
        assert np.allclose(fd, p.level_gradient(zi, level), atol=1e-5)


@pytest.mark.parametrize("n_att", [2, 3])
def test_vpp_stand_in_on_the_truth(n_att):
    """AttVpp solved on the code itself = the exact speed; its sensitivities = re-solves with shifted efforts."""
    p = pa.make_att_problem("two_basins", 0, n_att=n_att, n_levels=2, nl=0.5)
    z, level = np.array([0.7, -1.2]), 1
    predict = lambda x: p.truth(x, level)                          # noqa: E731
    states = bc.AttExactVpp(p).solve_section(predict, z, 1.0, p.conditions, with_gradient=True)
    assert abs(np.mean([s["speed"] for s in states]) - p.level_speed(z, level)[0]) < 1e-8
    for j, s in enumerate(states):
        for m in range(6):
            e = np.zeros(7)
            e[m] = 1e-6
            shifted = [bc.AttVpp("nopool", p) for _ in range(2)]
            v = []
            for sign, vpp in zip((1, -1), shifted):
                vpp.set_foil(lambda x, d=sign * e: predict(x) + d, z)
                v.append(vpp.solve(*p.conditions[j])["speed"])
            assert abs((v[0] - v[1]) / 2e-6 - s["gradient"][m]) < 1e-3 * max(1.0, abs(s["gradient"][m]))


def test_code_fixed_point():
    p = pa.make_att_problem("two_basins", 0)                       # one linear unknown: harness's secant, 3 runs
    run, calls = counting(p)
    for j in range(2):
        v, _, _, runs = bc.code_equilibrium(run, p, np.array([0.5, 0.3]), 2, j)
        assert runs == 3
    assert len(calls) == 6
    for n_att in (2, 3):
        p = pa.make_att_problem("k5", 0, n_att=n_att, n_cond=4, nl=0.5)
        run, calls = counting(p)
        z = p.sample(5, 1)
        for zi in z:
            v = np.mean([bc.code_equilibrium(run, p, zi, 1, j)[0] for j in range(4)])
            assert abs(v - p.level_speed(zi, 1)[0]) < 1e-4      # harness.FP_TOL = 1e-3 deg on the attitudes
        assert len(calls) / (5 * 4) <= bc.FP_MAX + n_att - 1


def test_correction_is_second_order():
    """ego_corr: error of V_{L-1} + first-order correction against the exact top speed ~ (level bias)^2."""
    errors = []
    for mu in (0.5, 0.25):
        p = pa.make_att_problem("k5", 0, n_att=3, n_cond=4, nl=0.5, bias_scale=mu)
        run, _ = counting(p)
        z = p.sample(4, 2)
        err = [abs(bc.corrected_speed(run, p, zi, 2, 1)[0] - p.level_speed(zi, 2)[0]) for zi in z]
        raw = [abs(p.level_speed(zi, 1)[0] - p.level_speed(zi, 2)[0]) for zi in z]
        assert max(err) < 0.2 * min(raw)
        errors.append(np.mean(err))
    assert 3.0 < errors[0] / errors[1] < 5.0


def test_v2_through_the_bench_is_the_benchmark_v2():
    """One linear unknown: v2 via on_problem = v2 of the benchmark (start + 2 iterations, same runs, same result)."""
    import harness as h
    r0 = h.run_loop_arm("v2", pb.make_problem("two_basins", 0), 0, 4000.0, None, {"max_iterations": 2}, 1)
    p = pa.make_att_problem("two_basins", 0)
    with bc.on_problem(p):
        r1 = h.run_loop_arm("v2", p, 0, 4000.0, None, {"max_iterations": 2}, 1)
    assert np.array_equal(r0["points_z"], r1["points_z"]) and np.array_equal(r0["final"]["z"], r1["final"]["z"])
    assert r0["final"]["code_s"] == r1["final"]["code_s"]


def test_loop_start_design_three_levels():
    """3 levels, C = 4, n_att = 3: 40 top-level start runs (2 C (n_att + 2)), nested, all charged to the start."""
    import harness as h
    p = pa.make_att_problem("k5", 0, n_att=3, n_cond=4, n_levels=3, cfd_s=600, nl=0.5)
    with bc.on_problem(p):
        _, _, runner, surrogate, start = h._setup(p, 0, 1)
    assert [len(x) for x in surrogate.x_lists] == [85, 40, 40]
    for low, high in zip(surrogate.x_lists, surrogate.x_lists[1:]):
        assert all(np.any(np.all(np.isclose(low, q), axis=1)) for q in high)
    assert abs(start["code_s"] - (85 * 0.4 + 15 * 220 + 40 * 8 + 40 * 600)) < 1e-6
    assert h.Runner is not bc.AttRunner                             # harness restored


def test_wall_cap_stops_an_ego_arm(tmp_path):
    rec = bc.run_job("ego", "two_basins", 0, n_att=2, nl=0.5, budget_s=4000.0, results=tmp_path, max_wall_s=1e-3)
    assert rec["stopped_by_wall"] and rec["final"]["code_s"] < 4000.0 and rec["start"]["code_s"] > 0
    assert bc.WALL["hit"] and rec["max_wall_s"] == 1e-3


def test_surface_speed():
    p = pa.make_att_problem("two_basins", 0)                       # linear: Fx quadratic in yaw, degree 4 is exact
    run_batch = lambda x, level: p.truth(x, level)                 # noqa: E731
    z = np.array([1.0, -0.5])
    v, runs = bc.surface_speed(run_batch, p, z, 2)
    assert runs == 5 and abs(v - p.level_speed(z, 2)[0]) < 1e-9
    p = pa.make_att_problem("two_basins", 0, n_att=3, nl=0.5)
    v, runs = bc.surface_speed(run_batch, p, z, 2)
    assert runs == 125 and abs(v - p.level_speed(z, 2)[0]) < 0.05
