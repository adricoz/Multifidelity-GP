"""
The opt-in additions of 2026-12-18 to the loop of VPPSectionOptimizer (cosa_study/01_ameliorations_cosa/
note_classement_exploration.md): archive and re-evaluation (reevaluate_every, n_reevaluated), one gradient
step in the screening (n_gradient), and the record-only recheck of the previous update's sections
(recheck_last). Real classes on the analytic two-basin problem (two_basins.py).
"""
import json
from pathlib import Path

import numpy as np
import pytest

import two_basins as tb
from src.vpp_optimize import GRADIENT_STEP, RealFoilProblem, VPPSectionOptimizer, start_design

GOLDEN = Path(__file__).with_name("golden_loop_default.json")   # the loop before the additions


def make_optimizer(c_shift=1.0, seed=0, n_design=(60, 15), fit=True, **options):
    """VPPSectionOptimizer on the two-basin problem with the settings of two_basins.run (fit: the surrogate
    fitted now; run_loop fits it at its first batch)."""
    run_log = tb.Run()
    problem = RealFoilProblem(tb.Pca(), tb.Family())
    runner = tb.Runner(run_log, c_shift)
    vpp = tb.Vpp("pool")
    surrogate = start_design(problem, runner, list(n_design), seed, costs=(1.0, 6.0), n_threads=1)
    if fit:
        surrogate.fit()
    settings = dict(n_per_state=16, n_local=512, refit_every=10, update_every=1, refit_growth=1.25,
                    sensitivities_every=3, n_screen=256, n_top=3, kappa=1.0, local_fraction=0.5, radius=1.0,
                    min_gain=0.002, convergence=(10, 0.01), max_restarts=3, restart_distance=2.0,
                    sensitivity_memory=3)
    settings.update(options)
    return VPPSectionOptimizer(problem, surrogate, runner, vpp, tb.CONDITIONS, run_log, time_limit_s=4,
                               seed=seed, start_scores=np.zeros(tb.K), batch_size=16,
                               screen_seed=1000 + seed, **settings)


def trace(optimizer) -> dict:
    """What the default-path comparison looks at: the records of the updates and the design."""
    return {"updates": [{k: v for k, v in u.items() if k not in ("time_s", "elapsed_min")}
                        for u in optimizer.updates], "sizes": list(optimizer.surrogate.sizes)}


class TrueModel:
    """Stand-in surrogate: the exact level-2 truth (an 'updated model' that knows everything)."""
    n_outputs, cost, sizes = 7, 0.0, (1, 1)

    def __init__(self, c_shift):
        self.c_shift = c_shift

    def predict(self, x, level=None):
        return tb.truth(x, 2, self.c_shift)


def true_model_optimizer(**options):
    """A real optimizer on the true model, whose screening score is the true gain (sigma 0)."""
    optimizer = make_optimizer(n_design=(20, 5), **options)
    optimizer.surrogate = TrueModel(1.0)

    def scores(candidates, with_sigma=True):
        speed = tb.true_speed(candidates, 1.0)
        return speed - speed[0], np.zeros(len(candidates))
    optimizer.first_order_scores = scores
    return optimizer


# --- defaults ------------------------------------------------------------------------------------
def test_defaults_give_the_loop_of_before():
    """Same incumbent path and same records (no new key) as the loop before the additions, recorded in
    golden_loop_default.json with the code of 2026-12-18 morning (scripts: see the file)."""
    optimizer = make_optimizer(fit=False)
    optimizer.run_loop()
    now =json.loads(json.dumps(trace(optimizer), default=float))
    before = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert now["sizes"] == before["sizes"]
    assert len(now["updates"]) == len(before["updates"])
    for a, b in zip(now["updates"], before["updates"]):
        assert set(a) == set(b)
        for key in a:
            assert np.allclose(a[key], b[key], rtol=1e-9, atol=1e-12, equal_nan=True) \
                if isinstance(b[key], (float, list)) and key != "checks" else a[key] == b[key], key


# --- archive and re-evaluation -------------------------------------------------------------------
def test_archived_section_comes_back_and_becomes_the_incumbent():
    # a screening of 19 sections around the incumbent and 1 anywhere: the trio stays in the local basin
    optimizer = true_model_optimizer(reevaluate_every=1, n_reevaluated=1, n_screen=20, local_fraction=0.95,
                                     radius=0.1)
    optimizer.incumbent = tb.Z_LOCAL.copy()                 # the local basin; the trio is drawn around it
    optimizer.remember(tb.Z_GLOBAL, 12.0, "screen")         # judged once, with a stale speed
    optimizer.n_updates = 1
    optimizer.update()
    record = optimizer.updates[-1]
    assert np.allclose(optimizer.incumbent, tb.Z_GLOBAL)
    assert record["reevaluated_became_incumbent"] and record["changed"]
    assert record["reevaluated"][0]["previous_speed"] == 12.0
    assert np.isclose(record["reevaluated"][0]["new_speed"], tb.true_speed(tb.Z_GLOBAL, 1.0)[0])
    entry = next(e for e in optimizer.archive if np.allclose(e["scores"], tb.Z_GLOBAL))
    assert entry["n_solved"] == 2 and entry["update"] == 1


def test_reevaluation_never_duplicates_the_incumbent_or_the_trio():
    optimizer = true_model_optimizer(reevaluate_every=2, n_reevaluated=5)
    incumbent, trio = np.zeros(2), [np.array([0.5, 0.5]), np.array([-0.5, 0.2])]
    others = [np.array([2.0, 1.0]), np.array([1.5, 1.2]), np.array([-2.0, -2.0])]
    for z in [incumbent + 1e-12, trio[0], trio[1] - 1e-12] + others:     # allclose = the same section
        optimizer.remember(z, 13.0)
    optimizer.incumbent = incumbent
    optimizer.n_updates = 3
    assert optimizer.revisits([incumbent] + trio) == []                  # not due (every 2 updates)
    optimizer.n_updates = 4
    picked = np.array([e["scores"] for e in optimizer.revisits([incumbent] + trio)])
    assert len(picked) == 3
    assert not any(np.allclose(p, s) for p in picked for s in [incumbent] + trio)
    # ranked by the score (true gain here): the global basin first
    assert np.allclose(picked[0], [2.0, 1.0])


def test_archive_survives_a_restart():
    optimizer = true_model_optimizer(reevaluate_every=1)
    for z in ([0.0, 0.0], [1.0, 1.0]):
        optimizer.remember(np.array(z), 13.0)
    optimizer.updates = [{"incumbent_speed": 13.0, "update": 5, "elapsed_min": 1.0}]
    optimizer.incumbent_states = ["states"]
    archive = [e["scores"].copy() for e in optimizer.archive]
    optimizer.restart()
    assert optimizer.region == 1 and len(optimizer.archive) == 2
    assert all(np.array_equal(a, e["scores"]) for a, e in zip(archive, optimizer.archive))


def test_unsolved_condition_does_not_poison_the_update():
    """A section without equilibrium at one condition: that condition leaves the comparison (mask), the
    weighted speeds stay finite (0 * nan = nan would have made every speed NaN)."""
    optimizer = true_model_optimizer()
    real = optimizer.solve_sections

    def failing(sections, guesses=None, extra_guesses=None):
        states = real(sections, guesses, extra_guesses)
        states[-1][1] = {**states[-1][1], "success": False, "speed": np.nan}
        return states
    optimizer.solve_sections = failing
    optimizer.update()
    record = optimizer.updates[-1]
    assert np.all(np.isfinite(record["candidate_speeds"]))
    assert np.isclose(record["probability_compared"], 0.5)


# --- gradient step -------------------------------------------------------------------------------
def test_gradient_matches_centred_differences_of_another_step():
    optimizer = make_optimizer()
    optimizer.incumbent = np.array([0.4, -0.3])
    optimizer.incumbent_states = optimizer.solve_section(optimizer.incumbent)
    optimizer.sensitivities()
    g = optimizer.gain_gradient()
    for step in (10 * GRADIENT_STEP, 0.1 * GRADIENT_STEP):
        eye = step * np.eye(2)
        gain, _ = optimizer.first_order_scores(np.vstack([optimizer.incumbent[None], optimizer.incumbent + eye,
                                                          optimizer.incumbent - eye]), with_sigma=False)
        other = (gain[1:3] - gain[3:]) / (2 * step)
        assert np.linalg.norm(g - other) <= 1e-5 * np.linalg.norm(g)
    assert np.linalg.norm(g) > 0


def test_gradient_candidates_outside_the_family_are_dropped():
    optimizer = make_optimizer(n_design=(20, 5), n_gradient=3)
    optimizer.incumbent = np.array([2.9, 0.0])
    optimizer.gain_gradient = lambda: np.array([2.0, 0.0])
    optimizer.radius = 1.0                                   # 3.23, 3.57, 3.9: all out of the box [-3, 3]
    sections, proposed, norm_g = optimizer.gradient_sections()
    assert len(sections) == 0 and proposed == 3 and norm_g == 2.0
    optimizer.radius = 0.2                                   # 2.967 in, 3.033 and 3.1 out
    sections, proposed, _ = optimizer.gradient_sections()
    assert proposed == 3 and np.allclose(sections, [[2.9 + 0.2 / 3, 0.0]])


@pytest.mark.parametrize("gradient", [np.zeros(2), np.array([np.nan, 1.0])])
def test_zero_or_invalid_gradient_gives_no_candidate(gradient):
    optimizer = make_optimizer(n_design=(20, 5), n_gradient=3)
    optimizer.gain_gradient = lambda: gradient
    sections, proposed, _ = optimizer.gradient_sections()
    assert len(sections) == 0 and proposed == 0
    assert "no gradient candidate" in optimizer.run.lines[-1]


def test_gradient_candidates_compete_in_the_screening():
    # 10 random sections around the incumbent and 10 anywhere, as a small screening
    optimizer = true_model_optimizer(n_gradient=3, n_screen=20, local_fraction=0.5, radius=0.5)
    optimizer.incumbent = np.array([1.2, 0.5])               # on the slope of the global basin
    optimizer.gain_gradient = lambda: tb.Z_GLOBAL - optimizer.incumbent
    optimizer.update()
    info = optimizer.updates[-1]["gradient"]
    assert info["proposed"] == 3 and info["in_family"] == 3 and info["in_top"] >= 1




def test_recheck_records_the_previous_sections_and_changes_nothing():
    plain, checked = true_model_optimizer(), true_model_optimizer(recheck_last=True)
    for optimizer in (plain, checked):
        optimizer.update()
        optimizer.update()
    assert [u["incumbent"] for u in plain.updates] == [u["incumbent"] for u in checked.updates]
    assert [u["candidate_speeds"] for u in plain.updates] == [u["candidate_speeds"] for u in checked.updates]
    assert checked.updates[0]["recheck"] is None and "recheck" not in plain.updates[1]
    recheck, first = checked.updates[1]["recheck"], checked.updates[0]
    assert recheck["previous_update"] == 0 and len(recheck["pairs"]) == len(first["candidate_speeds"]) - 1
    for pair, speed in zip(recheck["pairs"], first["candidate_speeds"][1:]):
        assert np.isclose(pair["gain_then"], speed - first["candidate_speeds"][0])
        assert np.isclose(pair["gain_now"], pair["gain_then"])          # the true model did not change
