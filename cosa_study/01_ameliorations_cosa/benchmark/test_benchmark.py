"""Fast checks of the benchmark family and harness (formulas, known optima, determinism). pytest test_benchmark.py"""
import warnings

import numpy as np
import pytest

import harness as h
import problems as pb
import two_basins as tb

warnings.simplefilter("ignore")


def test_two_basins_layout_is_the_original_bench():
    p = pb.make_problem("two_basins", 3)
    x = np.random.default_rng(0).uniform(-3, 3, (200, 5))
    for level in (1, 2):
        assert np.allclose(p.truth(x, level), tb.truth(x, level, 1.0), atol=1e-15)
    assert np.allclose(p.true_speed(x[:, :2]), tb.true_speed(x[:, :2], 1.0))
    z, v = p.true_optimum()
    # the local bump moves the optimum by ~1e-3 from (2, 1) (two_basins' grid of step 0.025 cannot see it)
    assert np.allclose(z, tb.Z_GLOBAL, atol=2e-3) and v >= p.true_speed(tb.Z_GLOBAL)[0]


@pytest.mark.parametrize("case", [c for c in pb.CASES if pb.CASES[c]["k"] == 2])
def test_optimum_beats_a_grid(case):
    p = pb.make_problem(case, 0)
    axis = np.linspace(-3, 3, 241)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    assert p.true_optimum()[1] >= np.nanmax(p.true_speed(grid)) - 1e-9


@pytest.mark.parametrize("case", ["two_basins", "four_conditions", "k5", "deceptive"])
def test_closed_form_speed_is_the_vpp_on_the_codes(case):
    """level_speed (closed form) = the stand-in VPP (yaw balance, brentq) solved on the analytic code; gradient = FD."""
    p = pb.make_problem(case, 1)
    rng = np.random.default_rng(2)
    for z in p.sample(5, 9):
        for level in (1, 2):
            vpp = h.Vpp("nopool", p)
            vpp.set_foil(lambda x, lv=level: p.truth(x, lv), z)
            v = np.mean([vpp.solve(*c)["speed"] for c in p.conditions])
            assert abs(v - p.level_speed(z, level)[0]) < 1e-8
            e = 1e-6
            fd = [(p.level_speed(z + e * u, level)[0] - p.level_speed(z - e * u, level)[0]) / (2 * e)
                  for u in np.eye(p.k)]
            assert np.allclose(fd, p.level_gradient(z, level), atol=1e-5)
    assert rng is not None


def test_instances_deterministic_and_non_deceptive():
    for case in ("five_basins", "k5"):
        a, b = pb.make_problem(case, 4), pb.make_problem(case, 4)
        assert a.fingerprint() == b.fingerprint()
        assert a.in_global_basin(a.true_optimum(1)[0])
    d = pb.make_problem("deceptive", 0)
    assert not d.in_global_basin(d.true_optimum(1)[0])


def test_small_domain_fraction():
    p = pb.make_problem("k5_small_domain", 0)
    assert abs(p.volume_fraction() - 0.016) < 0.002
    assert p.contains(np.zeros(5))[0]
    assert p.contains(p.true_optimum()[0])[0]


def test_ascent_deterministic_and_within_budget():
    p = pb.make_problem("five_basins", 2)
    r1, r2 = h.run_ascent(p, 2, 2000.0), h.run_ascent(p, 2, 2000.0)
    assert np.array_equal(r1["final"]["z"], r2["final"]["z"])
    assert r1["final"]["code_s"] <= 2000.0 and r1["n_calls"] == 40
    assert all(p.contains(t["z"])[0] for t in r1["trace"])
