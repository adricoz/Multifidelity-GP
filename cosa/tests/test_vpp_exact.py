"""
The opt-in backend of the new VPP (src/vpp_exact.py). Fast tests: the section surface on an analytic
model, the state dicts and the routing, with a stand-in for the VPP. Slow tests (marked): the real
VPP of MDS on the final model of the run of 2026-11-25 (skipped when the run folder is absent), with
the FSI correction and rigid (fsi=None).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import chebyshev as cheb

from src import vpp_exact
from src.vpp_exact import ExactVPP, grid_points
from src.vpp_optimize import VPPPool, VPPSectionOptimizer

COSA = Path(__file__).resolve().parents[1]
RUN = COSA / "runs" / "2026-11-25_1957_ixxv095_rigidcodes_fsi_k10"
# every key of vpp_coupling.IntensSYVPP.solve: what VPPSectionOptimizer, validate, bdfoil_fsi and
# profile_analysis read in a state
OLD_KEYS = {"success", "twa", "tws", "residual", "time_s", "unknowns", "Speed", "Leeway", "Heel", "Trim",
            "CC_Dspl", "Rudder_Angle", "Flat", "speed", "Hvol", "Cant_Eff", "Rake_Eff", "Yaw_Eff"}


def predict(x):
    """An analytic model (m, 7) of (2 scores, cant, rake, yaw): smooth, not a polynomial."""
    z, a = x[:, :2], x[:, 2:5]
    base = np.sin(0.3 * a[:, :1] + 0.2 * a[:, 1:2] - 0.1 * a[:, 2:3]) + z.sum(axis=1, keepdims=True)
    return base * np.arange(1, 8)


def fsi(attitude, speed, ratio=1.0):
    """V^2 law of FSICorrection, (m, 9)."""
    slope = 1e-3 * (1.0 + 0.1 * np.asarray(attitude)[:, :1]) * np.arange(1, 10)
    return ratio * slope * np.asarray(speed, dtype=float).reshape(-1, 1) ** 2


def chebyshev_value(c, box, points):
    """The polynomial of coefficients c (n1+1, n2+1, n3+1, m+1, 6) at points (p, 4) of box."""
    u = 2 * (points - box[:, 0]) / (box[:, 1] - box[:, 0]) - 1
    t = [cheb.chebvander(u[:, d], c.shape[d] - 1) for d in range(4)]
    return np.einsum("pi,pj,pk,pl,ijklo->po", *t, c)


def model(z, ratio, points):
    x = np.column_stack([np.repeat(z[None], len(points), axis=0), points[:, :3]])
    return predict(x)[:, :6] + fsi(points[:, :3], points[:, 3], ratio)[:, :6]


def test_surface_interpolates_the_model_and_is_exact_in_speed(tmp_path):
    backend = ExactVPP(fsi, tmp_path, degree=6, speed_degree=2)
    z, ratio = np.array([0.2, -0.1]), 1.3
    c = backend.surface(predict, z, ratio)
    assert c.shape == (7, 7, 7, 3, 6)
    nodes = grid_points(backend.box, 6, 2)
    assert np.abs(chebyshev_value(c, backend.box, nodes) - model(z, ratio, nodes)).max() < 1e-12
    # the FSI term (quadratic in speed) is reproduced exactly between the speed nodes
    attitudes = nodes[::3, :3][:20]
    for speed in (6.0, 13.7, 24.0):
        points = np.column_stack([attitudes, np.full(len(attitudes), speed)])
        assert np.allclose(chebyshev_value(c, backend.box, points), model(z, ratio, points),
                           rtol=0, atol=1e-12)


def test_rigid_surface_has_no_speed_and_interpolates_the_model(tmp_path):
    backend = ExactVPP(None, tmp_path, degree=6, speed_degree=2)    # rigid: speed degree forced to 0
    z = np.array([0.2, -0.1])
    c = backend.surface(predict, z, 1.3)
    assert backend.speed_degree == 0 and c.shape == (7, 7, 7, 1, 6)
    attitudes = grid_points(backend.box, 6, 0)[:, :3]
    x = np.column_stack([np.repeat(z[None], len(attitudes), axis=0), attitudes])
    for speed in (6.0, 13.7, 24.0):
        points = np.column_stack([attitudes, np.full(len(attitudes), speed)])
        assert np.abs(chebyshev_value(c, backend.box, points) - predict(x)[:, :6]).max() < 1e-12


class FakeSectionVPP:
    """Stand-in for vpp_v3.SectionVPP: solve -> MDS row, a condition that raises, one on the bound."""
    sv = SimpleNamespace(lb=np.array([6.0, -6.0, 0.0, -1.5]), ub=np.array([24.0, 6.0, 8.0, 1.5]))

    @staticmethod
    def attitude(x):
        return np.array([x[2], x[3], x[1]])

    @staticmethod
    def solve(twa, tws):
        if twa == 35.0:
            raise RuntimeError("no equilibrium")
        speed = 24.0 if twa == 90.0 else 10.0 + tws / 10
        return {"converged": twa != 40.0, "scaled_rms": 1e-8, "hvol_m": 0.1,
                "state": [speed, 1.0, 4.0, 0.3, 9500.0, 0.5, 0.9]}

    @staticmethod
    def gradient(row, twa, tws):
        return np.arange(6.0) * row["state"][0], {}


def test_states_of_a_section(tmp_path, monkeypatch):
    backend = ExactVPP(fsi, tmp_path, degree=2, speed_degree=2)
    monkeypatch.setattr(backend, "build", lambda coefficients: FakeSectionVPP())
    conditions = [(45.0, 12.0), (35.0, 6.6), (40.0, 5.0), (90.0, 14.0)]
    states = backend.solve_section(predict, np.zeros(2), 1.0, conditions, with_gradient=True,
                                   guesses=[None] * 4, extra_guesses=[[]] * 4)
    for state in states:
        assert OLD_KEYS | {"speed_on_bound", "gradient"} <= set(state)
    assert [s["success"] for s in states] == [True, False, False, True]
    assert [s["speed_on_bound"] for s in states] == [False, False, False, True]
    assert "error" in states[1] and np.isnan(states[1]["speed"]) and np.isnan(states[2]["gradient"]).all()
    assert states[0]["speed"] == pytest.approx(11.2)
    assert np.allclose(states[0]["gradient"], np.arange(6.0) * 11.2)
    assert (states[0]["Cant_Eff"], states[0]["Rake_Eff"], states[0]["Yaw_Eff"]) == (4.0, 0.3, 1.0)
    assert (states[0]["twa"], states[0]["tws"]) == conditions[0]
    d = backend.sensitivities(predict, np.zeros(2), 1.0, conditions)
    assert d.shape == (4, 6) and np.isnan(d[1:3]).all()


def test_routing_and_defaults(tmp_path, monkeypatch):
    backend = ExactVPP(fsi, tmp_path, degree=2, speed_degree=2)
    monkeypatch.setattr(backend, "build", lambda coefficients: FakeSectionVPP())
    problem = SimpleNamespace(n_scores=2, stiffness_ratios=lambda scores: np.ones(len(np.atleast_2d(scores))))
    surrogate = SimpleNamespace(predict=predict)
    conditions = [(45.0, 12.0), (90.0, 14.0)]

    def make(vpp):
        return VPPSectionOptimizer(problem, surrogate, None, vpp, conditions, None, 60.0,
                                   sensitivity_memory=3)
    old = make(SimpleNamespace(fsi=None))                  # the old IntensSYVPP has no `exact`
    assert not old.exact and old.sensitivity_memory == 3
    new = make(backend)
    assert new.exact and new.sensitivity_memory == 1       # exact values: no median
    states = new.solve_sections([np.zeros(2), np.ones(2)], guesses=[None, None])
    assert len(states) == 2 and [s["speed"] for s in states[0]] == pytest.approx([11.2, 24.0])
    pool = VPPPool(SimpleNamespace(), 1, {"foil": "CFoilFSI", "with_hvol": False, "fsi": True})
    try:
        assert not pool.exact                              # the old engine is the pool's default
    finally:
        pool.close()


# --- the real VPP of MDS ------------------------------------------------------------------------
@pytest.fixture(scope="module", params=["fsi", "rigid"])
def real(request, tmp_path_factory):
    if not RUN.exists():
        pytest.skip(f"run folder {RUN.name} absent")
    for path in (COSA / "validation_experiments", COSA / "scripts"):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    from experiments import FinishedRun  # noqa: PLC0415
    from profile_analysis import stiffness_ratios  # noqa: PLC0415
    from src.vpp_coupling import FSICorrection  # noqa: PLC0415
    run = FinishedRun(RUN)
    ratio = float(stiffness_ratios(run.config, run.pca, run.best[None])[0])
    fsi_model = FSICorrection() if request.param == "fsi" else None
    backend = ExactVPP(fsi_model, tmp_path_factory.mktemp("vpp_exact"))
    conditions = [tuple(c) for c in run.config["conditions"]]
    return SimpleNamespace(run=run, ratio=ratio, backend=backend, conditions=conditions,
                           predict=run.surrogate.predict, z=run.best)


@pytest.mark.slow
def test_mds_reads_the_surface_through_the_model_at_the_nodes(real):
    from mds.sym.cheby import cheby_eval  # noqa: PLC0415
    b = real.backend
    c = b.surface(real.predict, real.z, real.ratio)
    loaded = b.build(c).sv.by[vpp_exact.vpp_v3.FOIL].surrogate_model
    nodes = grid_points(b.box, b.degree, b.speed_degree)
    some = nodes[np.random.default_rng(0).choice(len(nodes), 30, replace=False)]
    # at attitude nodes and two speeds: the surface is exact in speed (FSI quadratic, rigid constant)
    some = np.vstack([np.column_stack([some[:, :3], np.full(len(some), v)]) for v in (7.0, 20.0)])
    x = np.column_stack([np.repeat(real.z[None], len(some), axis=0), some[:, :3]])
    truth = real.predict(x)[:, :6]
    if b.fsi is not None:
        truth = truth + b.fsi(some[:, :3], some[:, 3], real.ratio)[:, :6]
    by_mds = np.array([cheby_eval(loaded, list(p))[:6] for p in some])
    assert not loaded.clamp
    assert (np.abs(by_mds - truth).max(axis=0) / np.ptp(truth, axis=0)).max() < 1e-9


@pytest.mark.slow
def test_same_section_twice_same_speeds_and_keys(real):
    conditions = real.conditions[:6] + [(40.0, 5.0)]       # 35/6.6 and 40/5: no equilibrium (notebook)
    first = real.backend.solve_section(real.predict, real.z, real.ratio, conditions)
    second = real.backend.solve_section(real.predict, real.z, real.ratio, conditions)
    assert np.array_equal([s["speed"] for s in first], [s["speed"] for s in second], equal_nan=True)
    unsolved = {"35/6.6", "40/5.0"}
    assert [s["success"] for s in first] == [f"{twa:.0f}/{tws:.1f}" not in unsolved for twa, tws in conditions]
    for state in first:
        assert OLD_KEYS | {"speed_on_bound"} <= set(state)


@pytest.mark.slow
def test_sensitivity_convention_against_centred_differences(real):
    """dV/dC of the backend = centred difference of the new VPP's speed when a constant is added to
    one effort of the surface (= to one output of predict): the convention of
    IntensSYVPP.speed_sensitivities, kt per unit coefficient."""
    from src.vpp_coupling import SENSITIVITY_STEPS  # noqa: PLC0415
    b = real.backend
    conditions = real.conditions[1:49:12]                  # 4 conditions, none on the speed bound
    exact = b.sensitivities(real.predict, real.z, real.ratio, conditions)
    assert np.isfinite(exact).all()
    c = b.surface(real.predict, real.z, real.ratio)
    fd = np.zeros_like(exact)
    for k in range(6):
        h = 0.03 * SENSITIVITY_STEPS[k]
        speeds = []
        for sign in (1.0, -1.0):
            shifted = c.copy()
            shifted[0, 0, 0, 0, k] += sign * h             # T_0 in every direction: a constant
            vpp = b.build(shifted)
            speeds.append([vpp.solve(twa, tws)["speed_kts"] for twa, tws in conditions])
        fd[:, k] = (np.array(speeds[0]) - np.array(speeds[1])) / (2 * h)
    assert (np.abs(fd - exact).max(axis=0) / np.abs(exact).max(axis=0)).max() < 1e-5


@pytest.mark.slow
def test_pool_gives_the_in_process_states(real, tmp_path):
    conditions = real.conditions[:4]
    sections = [real.z, real.z + 0.1]
    ratios = [real.ratio, real.ratio]
    folder = SimpleNamespace(path=lambda *parts: tmp_path.joinpath(*parts))
    (tmp_path / "data").mkdir()
    pool = VPPPool(folder, 2, {"vpp": "exact", "fsi": real.backend.fsi is not None,
                               "work_dir": str(tmp_path / "work"),
                               "degree": (real.backend.degree, real.backend.speed_degree)})
    try:
        pool.publish(real.run.surrogate)
        states = pool.solve(sections, ratios, conditions, guesses=[None] * 4)
        derivatives = pool.sensitivities(real.z, real.ratio, conditions, states[0])
    finally:
        pool.close()
    # the workers' surrogate is a mean-only copy: same values to round-off, so the speeds to ~1e-11
    for scores, ratio, got in zip(sections, ratios, states):
        here = real.backend.solve_section(real.predict, scores, ratio, conditions)
        assert [s["success"] for s in got] == [s["success"] for s in here]
        ok = [s["success"] for s in here]
        assert np.allclose(np.array([s["speed"] for s in got])[ok], np.array([s["speed"] for s in here])[ok],
                           rtol=0, atol=1e-8)
    assert np.allclose(derivatives, real.backend.sensitivities(real.predict, real.z, real.ratio, conditions),
                       rtol=1e-6, atol=1e-9, equal_nan=True)
