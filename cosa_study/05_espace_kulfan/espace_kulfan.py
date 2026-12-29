"""
Search space of 10 Kulfan weights (5 upper + 5 lower, Bernstein degree 4) for the section search.

The codes still receive 16 weights (8 + 8, degree 7): w16 = E c, E = the EXACT Bernstein degree elevation 4 -> 7 on
each surface (section_pca.elevation_matrix, block-diagonal), same curve to round-off. Search coordinates
z = c - c_Intens: the Intens section (the reference of the free domain, domain.json) is z = 0, and it is exactly a
5 + 5 section (c_Intens solved by least squares, residual checked). Box: -HALF_WIDTH <= z_i <= HALF_WIDTH.

A section is ACCEPTABLE if and only if
  (1) the surfaces do not cross: t(x) >= 0 at the stations x > 0 (THICKNESS_STATIONS);
  (2) bending strength: Ixx / v ("neutral_fibre") >= IXX_V_FACTOR x that of the Intens section;
  (3) NeuralFoil xxxlarge is confident: meta_foil.confident(w, CONFIDENCE) (>= 0.9 at 0, 2, 4, 6 deg).
Nothing else (no 16-weight box, no leading-edge or curvature rule). (1) and (2) are cheap and tested first;
NeuralFoil runs once per chunk on their survivors only.

Objects with the interface run_real_ego expects from section_domain.load_search_space (family, pca, z_current):
  KulfanSpace (a SectionPCA: decode, n_modes, te_thickness, save; encode = exact least squares),
  KulfanFamily (contains, sample, score_bounds, te_thickness, domain.ixx_v_rule / ixx_v_factor).
"""
import functools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
if str(COSA) not in sys.path:
    sys.path.insert(0, str(COSA))
from src.section_pca import (THICKNESS_STATIONS, SectionPCA, elevation_matrix, section_stiffness,  # noqa: E402
                             surface_matrix)

DOMAIN_JSON = COSA / "runs" / "2026-11-26_1221_section_pca_free_ixxv095" / "data" / "domain.json"
N_LOW, N_HIGH = 5, 8                # weights per surface: searched (degree 4), given to the codes (degree 7)
HALF_WIDTH = 1.0                    # hand-set by the user (2026-12-28): deliberately very wide box on every z_i
                                    # (default; other half-widths: the half_width arguments, run_kulfan's KULFAN_HALF_WIDTH)
IXX_V_RULE, IXX_V_FACTOR = "neutral_fibre", 1.0
CONFIDENCE = 0.9
TOLERANCE = 1e-10                   # relative round-off allowance on Ixx / v (section_domain's convention)
CHUNK = 1000                        # sections per stiffness evaluation (2001 stations: memory)


def elevation_block() -> np.ndarray:
    """E (16, 10): (upper 5, lower 5) -> (upper 8, lower 8), the same curves."""
    e = elevation_matrix(N_LOW, N_HIGH)
    zero = np.zeros_like(e)
    return np.block([[e, zero], [zero, e]])


def intens() -> tuple:
    """(16 Intens weights of domain.json, its trailing-edge thickness)."""
    d = json.loads(DOMAIN_JSON.read_text(encoding="utf-8"))
    return np.asarray(d["reference"], dtype=float), float(d["te_thickness"])


E = elevation_block()
W_INTENS, TE = intens()
C_INTENS, *_ = np.linalg.lstsq(E, W_INTENS, rcond=None)
RESIDUAL = float(np.abs(E @ C_INTENS - W_INTENS).max())
if RESIDUAL > 1e-12:
    raise ValueError(f"the Intens section is not a 5 + 5 Kulfan section (residual {RESIDUAL:.2e})")
IXX_V_INTENS = float(section_stiffness(W_INTENS[None], TE, IXX_V_RULE)[1][0])
_A, _B = surface_matrix(THICKNESS_STATIONS, N_HIGH, TE)
_P = len(THICKNESS_STATIONS)
A_T, B_T = (_A[:_P] - _A[_P:])[1:], (_B[:_P] - _B[_P:])[1:]      # t = A_T w + B_T at the stations x > 0


def decode(z) -> np.ndarray:
    """16 weights (m, 16) of the sections z (m, 10)."""
    return (C_INTENS + np.atleast_2d(np.asarray(z, dtype=float))) @ E.T


def encode(w) -> np.ndarray:
    """z (m, 10) of 16 weights (m, 16): least squares, exact for the sections E c."""
    return np.linalg.lstsq(E, np.atleast_2d(np.asarray(w, dtype=float)).T, rcond=None)[0].T - C_INTENS


def bounds(half_width: float = HALF_WIDTH) -> list:
    return [(-half_width, half_width)] * (2 * N_LOW)


class _WeightsInMemory:
    """NeuralFoil's numpy with its weight files kept in memory: the library reads and decompresses its .npz at EVERY
    call (50 of the 60 ms of a one-section test, ~35 s per EGO acquisition). Same arrays, identical outputs (checked in
    test_kulfan.py). Used only around the acceptability test, so that the measured cost of the codes is unchanged."""

    def __init__(self, module):
        self._module = module
        self.load = functools.lru_cache(maxsize=None)(lambda path: dict(module.load(path)))

    def __getattr__(self, name):
        return getattr(self._module, name)


def _confident(w, level):
    """meta_foil.confident(w, level) with the weight files read once."""
    import neuralfoil.gen2_5_architecture.main as nf  # noqa: PLC0415
    from src.meta_foil import confident  # noqa: PLC0415  (imports neuralfoil)
    original = nf.np
    if not hasattr(_confident, "numpy"):
        _confident.numpy = _WeightsInMemory(original)
    nf.np = _confident.numpy
    try:
        return confident(w, level)
    finally:
        nf.np = original


def acceptable_weights(w, stats: dict = None) -> np.ndarray:
    """Booleans (m,): conditions (1), (2), (3) of the module docstring on 16 weights (m, 16)."""
    start = time.perf_counter()
    w = np.atleast_2d(np.asarray(w, dtype=float))
    ok = np.zeros(len(w), dtype=bool)
    n_cheap = 0
    for s in range(0, len(w), CHUNK):
        part = w[s:s + CHUNK]
        good = np.all(part @ A_T.T + B_T >= 0.0, axis=1)                                         # (1)
        if good.any():
            good[good] = section_stiffness(part[good], TE, IXX_V_RULE)[1] \
                >= IXX_V_FACTOR * IXX_V_INTENS * (1.0 - TOLERANCE)                                  # (2)
        n_cheap += int(good.sum())
        if good.any():
            good[good] = _confident(part[good], CONFIDENCE)                                          # (3)
        ok[s:s + CHUNK] = good
    if stats is not None:
        for key, value in (("calls", 1), ("sections", len(w)), ("passed_1_2", n_cheap), ("passed_all", int(ok.sum())),
                           ("seconds", time.perf_counter() - start)):
            stats[key] = stats.get(key, 0) + value
    return ok


def acceptable(z, stats: dict = None) -> np.ndarray:
    """Booleans (m,): the section z (m, 10) is acceptable (z assumed in the box)."""
    return acceptable_weights(decode(z), stats)


def sample(n: int, seed: int, stats: dict = None, batch: int = 4096, half_width: float = HALF_WIDTH) -> np.ndarray:
    """z (n, 10) uniform on the acceptable part of the box: plain rejection sampling (~6 % accepted)."""
    rng = np.random.default_rng(seed)
    kept, total = [], 0
    while total < n:
        z = rng.uniform(-half_width, half_width, (batch, 2 * N_LOW))
        kept.append(z[acceptable(z, stats)])
        total += len(kept[-1])
    return np.vstack(kept)[:n]


class KulfanSpace(SectionPCA):
    """The 'pca' of run_real_ego: decode = SectionPCA's affine decode with mean = E c_Intens, sigmas = 1,
    weight modes = E (so data/pca.json loads with SectionPCA.load and decodes right); encode = exact inverse."""

    def __init__(self):
        super().__init__(TE, N_HIGH)
        self.mean_weights = E @ C_INTENS
        self.mean_coordinates = self.coordinates(self.mean_weights)[0]
        self.weight_modes, self.sigmas = E.copy(), np.ones(E.shape[1])
        self.modes = self.matrix @ E                    # not orthonormal: SectionPCA.encode is NOT the inverse
        self.variance_ratio = np.zeros(E.shape[1])
        self.n_modes = E.shape[1]

    def encode(self, weights, n_modes=None):           # noqa: ARG002
        return encode(weights)

    def to_dict(self) -> dict:
        return {**super().to_dict(), "kind": "kulfan_5_5_degree_elevation",
                "note": "decode exact (w = mean_weights + z @ weight_modes.T); SectionPCA.encode is not its inverse, "
                        "use cosa_study/05_espace_kulfan/espace_kulfan.encode", "c_intens": C_INTENS.tolist()}


class KulfanFamily:
    """The 'family' of run_real_ego: sections in the z box whose 16 weights are acceptable."""

    def __init__(self, half_width: float = HALF_WIDTH):
        self.half_width = float(half_width)
        self.te_thickness = TE
        self.domain = SimpleNamespace(ixx_v_rule=IXX_V_RULE, ixx_v_factor=IXX_V_FACTOR)   # run_real_ego's log line
        self.stats = {}

    @property
    def score_bounds(self) -> list:
        return bounds(self.half_width)

    def contains(self, weights) -> np.ndarray:
        weights = np.atleast_2d(np.asarray(weights, dtype=float))
        ok = np.all(np.abs(encode(weights)) <= self.half_width + 1e-9, axis=1)
        if ok.any():
            ok[ok] = acceptable_weights(weights[ok], self.stats)
        return ok

    def sample(self, n_sections: int, seed: int = 0) -> np.ndarray:
        return decode(sample(n_sections, seed, self.stats, half_width=self.half_width))


def load_search_space(*_args, half_width: float = HALF_WIDTH, **_kwargs) -> tuple:
    """Replacement of section_domain.load_search_space (its arguments are ignored): (family, pca, z_current = 0)."""
    return KulfanFamily(half_width), KulfanSpace(), np.zeros(2 * N_LOW)


def description(half_width: float = HALF_WIDTH) -> dict:
    """What the run's kulfan_space.json records about the space."""
    return {"coordinates": "z = c - c_Intens, c = 5 upper + 5 lower Kulfan weights (Bernstein degree 4); codes get "
                           "w16 = E c (exact degree elevation 4 -> 7 per surface)",
            "bounds": bounds(half_width), "half_width": half_width, "E_shape": list(E.shape),
            "c_intens": C_INTENS.tolist(), "intens_residual": RESIDUAL, "intens_source": str(DOMAIN_JSON),
            "te_thickness": TE,
            "conditions": ["(1) no crossing: t(x) >= 0 at the 2000 stations x > 0 of THICKNESS_STATIONS",
                           f"(2) Ixx/v ({IXX_V_RULE}) >= {IXX_V_FACTOR} x Intens ({IXX_V_INTENS:.6e}), relative "
                           f"tolerance {TOLERANCE:g}",
                           f"(3) meta_foil.confident(w, {CONFIDENCE}): NeuralFoil xxxlarge confidence >= {CONFIDENCE} "
                           "at alpha 0, 2, 4, 6 deg"],
            "confidence_threshold": CONFIDENCE, "ixx_v_rule": IXX_V_RULE, "ixx_v_factor": IXX_V_FACTOR,
            "ixx_v_intens": IXX_V_INTENS}
