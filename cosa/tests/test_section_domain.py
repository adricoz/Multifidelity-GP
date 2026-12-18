"""
Tests of src/section_domain.py: the current section is admissible, the chord of the polytope is
exact, the hit-and-run sections are all admissible, a section with a sharp leading edge is not.
"""
import numpy as np
import pytest

from conftest import REPO_DIR
from src.section_domain import SectionDomain, load_search_space
from src.section_pca import (THICKNESS_STATIONS, CFoilFamily, section_ixx, section_modulus,
                             section_stiffness, surface_matrix)

STUDY_CONFIG = REPO_DIR / "studies" / "cfoil_intens_kulfan_trim_2" / "config_cfoil_trim.json"
TE = 0.00197


@pytest.fixture(scope="module")
def current():
    return np.asarray(CFoilFamily.from_study_config(STUDY_CONFIG).reference_weights(), float)


@pytest.fixture(scope="module")
def domain(current):
    return SectionDomain(current, TE, stations=np.linspace(0.0, 1.0, 301),
                         inflections=(0.467, 0.938))


def test_current_section_is_admissible(domain, current):
    assert domain.contains(current, 1e-9)[0]
    assert domain.ixx_v_min == pytest.approx(section_modulus(current[None], TE)[0])


def test_chord_ends_on_the_boundary(domain, current):
    """At both ends of the chord a linear constraint is active (margin 0), inside it none is broken."""
    directions = np.random.default_rng(0).standard_normal((5, len(current))) * 0.05
    points = np.tile(current, (5, 1))
    s_min, s_max = domain.chord(points, directions)
    for s in (s_min, s_max):
        margins = domain.margins(points + s[:, None] * directions)
        assert np.allclose(margins.min(axis=1), 0.0, atol=1e-12)
    assert np.all(domain.margins(points + 0.5 * (s_min + s_max)[:, None] * directions) >= -1e-12)


def test_hit_and_run_sections_are_admissible(domain):
    sample = domain.sample(200, seed=1, n_chains=20, burn=100, thin=5)
    assert sample.shape == (200, 16)
    assert domain.contains(sample).all()
    assert np.ptp(sample, axis=0).min() > 0          # the chains moved in every weight


def test_sharp_leading_edge_is_rejected(domain, current):
    sharp = current.copy()
    sharp[0] *= 0.2                                   # upper leading-edge radius / 25
    assert domain.violations(sharp)["leading_edge"][0]
    assert not domain.contains(sharp)[0]


# --- Ixx constraint (2026-11-10: Ixx >= 0.95 x current together with Ixx / v >= 0.9 x current) ---
@pytest.fixture(scope="module")
def stiff_domain(current):
    return SectionDomain(current, TE, stations=np.linspace(0.0, 1.0, 301),
                         inflections=(0.467, 0.938), ixx_v_factor=0.9, ixx_factor=0.95)


def test_ixx_factor_zero_is_the_previous_domain(domain, current):
    """Default ixx_factor 0: no Ixx limit, same membership as before on random sections."""
    assert domain.ixx_min == 0.0
    sections = domain.sample(100, seed=3, n_chains=20, burn=50, thin=2)
    shrunk = sections * np.r_[np.full(8, 0.8), np.full(8, 0.8)]     # thinner: Ixx / v breaks
    assert not domain.violations(shrunk)["ixx"].any()


def test_ixx_limit_and_violation(stiff_domain, current):
    assert stiff_domain.contains(current, 1e-9)[0]
    assert stiff_domain.ixx_min == pytest.approx(0.95 * section_ixx(current[None], TE)[0])
    thin = current * 0.97                          # Ixx ~ t^3: -8.7 % < -5 %, Ixx / v ~ t^2: -5.9 %
    broken = stiff_domain.violations(thin)
    assert broken["ixx"][0] and not broken["ixx_v"][0]
    assert not stiff_domain.contains(thin)[0]


def test_hit_and_run_respects_ixx(stiff_domain):
    sample = stiff_domain.sample(200, seed=2, n_chains=20, burn=100, thin=5)
    assert stiff_domain.contains(sample).all()
    assert np.all(section_ixx(sample, TE) >= stiff_domain.ixx_min * (1 - 1e-9))


def test_to_dict_round_trip(stiff_domain):
    d = stiff_domain.to_dict()
    again = SectionDomain(np.array(d["reference"]), d["te_thickness"], d["box_scale"], d["band"],
                          d["le_factor"], inflections=d["inflections"],
                          ixx_v_factor=d["ixx_v_factor"], ixx_factor=d["ixx_factor"])
    assert again.ixx_min == pytest.approx(stiff_domain.ixx_min)
    assert again.ixx_v_min == pytest.approx(stiff_domain.ixx_v_min)
    assert d["ixx_v_rule"] == "half_thickness"


# --- v of Ixx / v: "half_thickness" (default) or "neutral_fibre" (2026-12-18) ---
FREE = REPO_DIR / "cosa" / "runs" / "2026-11-26_1221_section_pca_free_ixxv095"


@pytest.fixture(scope="module")
def free_sections():
    """Reference of the free domain of 26/11, 4 perturbations of it, 3 sections decoded in its box."""
    family, pca, _ = load_search_space(FREE, 10)
    ref = family.domain.reference
    rng = np.random.default_rng(0)
    z = family.lower + (family.upper - family.lower) * rng.random((3, len(family.lower)))
    perturbed = ref + 0.01 * np.random.default_rng(0).standard_normal((4, 16))
    return family.domain, np.vstack([ref, perturbed, pca.decode(z)])


def neutral_fibre_like_exact_ascent(w, te):
    """Ixx / v, neutral fibre, as exact_ascent.stiffness (cosa_study, lines 97-120), written again here:
    that module imports the VPP chain (mds, CasADi), too heavy for a unit test."""
    x = THICKNESS_STATIONS
    a_s, b_s = surface_matrix(x, 8, te)
    ns = len(x)
    q = np.zeros(ns)
    q[:-1] += np.diff(x) / 2
    q[1:] += np.diff(x) / 2
    y = a_s @ w + b_s
    tau, cam = y[:ns] - y[ns:], (y[:ns] + y[ns:]) / 2
    yg = (q @ (tau * cam)) / (q @ tau)
    ixx = q @ (tau ** 3 / 12 + tau * (cam - yg) ** 2)
    return ixx / np.max(np.r_[y[:ns] - yg, yg - y[ns:]])


def test_neutral_fibre_matches_exact_ascent(free_sections):
    domain, sections = free_sections
    got = section_stiffness(sections, domain.te_thickness, "neutral_fibre")[1]
    want = [neutral_fibre_like_exact_ascent(w, domain.te_thickness) for w in sections]
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=0)
    assert np.all(got <= section_stiffness(sections, domain.te_thickness)[1])   # v_nf >= t_max / 2


def test_half_thickness_bit_identical_to_head(free_sections):
    """Values of git HEAD (7f3e407) section_pca.section_stiffness on the reference + 4 perturbations."""
    domain, sections = free_sections
    head_ixx = ['0x1.19bff8c413d06p-14', '0x1.344fbdf7555d9p-14', '0x1.2781905774516p-14',
                '0x1.0e7fc9671f01cp-14', '0x1.29ad15f9e8ce0p-14']
    head_ixx_v = ['0x1.1f7ef6b3c8988p-10', '0x1.3165d777b84f8p-10', '0x1.289ffa065a8abp-10',
                  '0x1.19b872853c68bp-10', '0x1.28a313467c984p-10']
    for args in ((), ("half_thickness",)):
        ixx, ixx_v = section_stiffness(sections[:5], domain.te_thickness, *args)
        assert [float.hex(float(v)) for v in ixx] == head_ixx
        assert [float.hex(float(v)) for v in ixx_v] == head_ixx_v
        assert [float.hex(float(v)) for v in section_modulus(sections[:5], domain.te_thickness,
                                                             *args)] == head_ixx_v
    assert domain.ixx_v_rule == "half_thickness" and domain.ixx_v_factor == 0.95
    assert domain.ixx_v_reference == float.fromhex(head_ixx_v[0])


@pytest.mark.parametrize("factor", [1.0, 0.95])
def test_load_with_neutral_fibre_recomputes_the_limit(free_sections, factor):
    old_domain, sections = free_sections
    family, _, _ = load_search_space(FREE, 10, ixx_v_rule="neutral_fibre", ixx_v_factor=factor)
    d = family.domain
    reference_nf = section_stiffness(d.reference[None], d.te_thickness, "neutral_fibre")[1][0]
    assert (d.ixx_v_rule, d.ixx_v_factor) == ("neutral_fibre", factor)
    assert d.ixx_v_reference == reference_nf != old_domain.ixx_v_reference
    assert d.ixx_v_min == pytest.approx(factor * reference_nf, rel=1e-15)
    assert d.to_dict()["ixx_v_rule"] == "neutral_fibre"
    old_family, _, _ = load_search_space(FREE, 10)
    np.testing.assert_array_equal(family.lower, old_family.lower)                # same score box
    np.testing.assert_array_equal(family.upper, old_family.upper)


def test_a_section_passing_one_rule_only(free_sections):
    """Ixx / v at factor 0.95 with each rule: a symmetric section (camber removed) has v_nf = t_max / 2,
    so it gains with the neutral fibre (the reference is cambered); a section with 1.5 x the camber, a bit
    thinner, loses."""
    old_domain, _ = free_sections
    new_domain = load_search_space(FREE, 10, ixx_v_rule="neutral_fibre", ixx_v_factor=0.95)[0].domain
    u, l = old_domain.reference[:8], old_domain.reference[8:]
    camber, thickness = (u + l) / 2, u - l
    symmetric = np.r_[thickness / 2, -thickness / 2]
    cambered = np.r_[1.5 * camber + 0.94 * thickness / 2, 1.5 * camber - 0.94 * thickness / 2]
    sections = np.vstack([symmetric, cambered])
    assert list(old_domain.nonlinear_ok(sections)) == [False, True]
    assert list(new_domain.nonlinear_ok(sections)) == [True, False]
    assert list(old_domain.violations(sections)["ixx_v"]) == [True, False]
    assert list(new_domain.violations(sections)["ixx_v"]) == [False, True]
    assert list(new_domain.ixx_v_ok(sections)) == [True, False]


def test_unknown_rule_is_refused(current):
    with pytest.raises(ValueError):
        SectionDomain(current, TE, inflections=(0.467, 0.938), ixx_v_rule="neutral_axis")
