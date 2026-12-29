"""Fast checks of espace_kulfan (no code run). Usage (from this folder): ..\\..\\.venv-mds\\Scripts\\python -m pytest -q
test_kulfan.py"""
import numpy as np

import espace_kulfan as ek
from src.section_pca import THICKNESS_STATIONS, section_stiffness, surface_matrix


def test_elevation_is_exact():
    x = np.linspace(0.0, 1.0, 501)
    a5, b5 = surface_matrix(x, ek.N_LOW, ek.TE)
    a8, b8 = surface_matrix(x, ek.N_HIGH, ek.TE)
    assert ek.E.shape == (16, 10)
    assert np.abs(a8 @ ek.E - a5).max() < 1e-12 and np.array_equal(b5, b8)
    c = np.random.default_rng(0).uniform(-1, 1, (20, 10))
    assert np.abs(c @ a5.T - (c @ ek.E.T) @ a8.T).max() < 1e-12


def test_intens_is_reproduced_and_acceptable():
    assert np.abs(ek.decode(np.zeros(10))[0] - ek.W_INTENS).max() < 1e-12
    assert np.abs(ek.encode(ek.W_INTENS)).max() < 1e-12
    assert ek.acceptable(np.zeros((1, 10)))[0]
    family, space, z0 = ek.load_search_space()
    assert np.array_equal(z0, np.zeros(10)) and family.contains(space.decode(z0[None]))[0]
    z = np.random.default_rng(1).uniform(-1, 1, (5, 10))
    assert np.abs(space.encode(space.decode(z)) - z).max() < 1e-12


def test_sampler_respects_every_condition_and_the_box():
    stats = {}
    z = ek.sample(40, seed=3, stats=stats)
    assert z.shape == (40, 10) and np.all(np.abs(z) <= ek.HALF_WIDTH)
    w = ek.decode(z)
    assert np.all(w @ ek.A_T.T + ek.B_T >= 0.0)
    assert np.all(section_stiffness(w, ek.TE, "neutral_fibre")[1] >= ek.IXX_V_INTENS * (1 - 1e-10))
    from src.meta_foil import confident
    assert confident(w, 0.9).all()
    assert 0.02 < stats["passed_all"] / stats["sections"] < 0.12        # about 6 % of the box (measured)
    assert ek.KulfanFamily().contains(w).all()


def test_each_violation_is_rejected():
    from src.meta_foil import confident
    crossing = np.zeros(10)
    crossing[[3, 4]] = -0.25                                 # upper surface pulled down at the rear
    crossing[[8, 9]] = 0.25                                  # lower surface pushed up at the rear
    w = ek.decode(crossing)
    assert (w @ ek.A_T.T + ek.B_T).min() < 0.0 and not ek.acceptable(crossing[None])[0]
    thin = -0.1 * ek.C_INTENS                                # 10 % thinner and flatter: Ixx/v below Intens
    w = ek.decode(thin)
    assert np.all(w @ ek.A_T.T + ek.B_T >= 0.0)
    assert section_stiffness(w, ek.TE, "neutral_fibre")[1][0] < ek.IXX_V_INTENS
    assert not ek.acceptable(thin[None])[0]
    # (1) and (2) pass, NeuralFoil not confident: found in a seeded draw
    z = np.random.default_rng(5).uniform(-1, 1, (2000, 10))
    w = ek.decode(z)
    cheap = np.all(w @ ek.A_T.T + ek.B_T >= 0.0, axis=1) \
        & (section_stiffness(w, ek.TE, "neutral_fibre")[1] >= ek.IXX_V_INTENS)
    unsure = np.flatnonzero(cheap)[~confident(w[cheap], 0.9)]
    assert len(unsure) and not ek.acceptable(z[unsure[:1]])[0]
    outside = np.zeros(10)
    outside[0] = 1.5                                         # outside the box: not in the family
    assert not ek.KulfanFamily().contains(ek.decode(outside))[0]


def test_bounds():
    assert ek.bounds() == [(-1.0, 1.0)] * 10
    family, space, _ = ek.load_search_space()
    assert family.score_bounds == ek.bounds() and space.n_modes == 10
    assert len(THICKNESS_STATIONS) - 1 == ek.A_T.shape[0]
    narrow = ek.KulfanFamily(0.2)
    assert narrow.score_bounds == [(-0.2, 0.2)] * 10 and np.all(np.abs(ek.sample(5, 0, half_width=0.2)) <= 0.2)
    assert not narrow.contains(ek.decode(np.full((1, 10), 0.3)))[0]


def test_weights_in_memory_changes_nothing():
    """The acceptability test with NeuralFoil's weights kept in memory = meta_foil.confident called directly."""
    from src.meta_foil import confident
    w = ek.decode(np.random.default_rng(5).uniform(-0.3, 0.3, (400, 10)))
    assert np.array_equal(ek._confident(w, ek.CONFIDENCE), confident(w, ek.CONFIDENCE))
    import neuralfoil.gen2_5_architecture.main as nf
    assert not isinstance(nf.np, ek._WeightsInMemory)       # the library is left as it was
