"""
The loop v2 (src/loop_v2.py, run_real_vpp.py --loop v2): one iteration does the 8 steps of its docstring, the level
rule, the far scale, masks, probes, the budget. Real classes (RealFoilProblem, start_design, TorsorCoKriging, the
fixed point of lot A) on the analytic two-basin problem (two_basins.py: stand-in codes, exact-VPP stand-in).
"""
import copy

import numpy as np
import pytest

import two_basins as tb
from src.loop_v2 import CodeCosts, LoopV2, level_choice
from src.section_speed import gain_covariance
from src.sequential_design import append_observations
from src.vpp_optimize import RealFoilProblem, start_design
from test_hf_by_section import golden_trace
from test_loop_archive_gradient import GOLDEN

SMALL = dict(n_near_pool=16, n_far_pool=8, n_near_eval=2, n_far_eval=1, far_scan=256, n_hole=64)


def make_loop(c_shift=1.0, seed=0, times=None, fail_region=None, budget=1e12, **options):
    run_log = tb.Run()
    problem = RealFoilProblem(tb.Pca(), tb.Family())
    runner = tb.Runner(run_log, c_shift, fail_region, times)
    surrogate = start_design(problem, runner, [60, 15], seed, costs=(1.0, 6.0), n_threads=1)
    settings = {**SMALL, **options}
    return LoopV2(problem, surrogate, runner, tb.ExactVpp(), tb.CONDITIONS, run_log, time_limit_s=budget,
                  seed=seed, start_scores=np.zeros(tb.K), refit_every=10, refit_growth=1.25, sobol_seed=seed,
                  **settings)


def spy(loop) -> list:
    """Every call of the runner: (points, levels)."""
    calls, inner = [], loop.runner.run_tasks

    def run_tasks(points, levels, tag=""):
        calls.append((np.atleast_2d(points).copy(), np.broadcast_to(levels, (len(np.atleast_2d(points)),)).copy()))
        return inner(points, levels, tag)
    loop.runner.run_tasks = run_tasks
    return calls


def test_v1_is_the_default_and_unchanged():
    from scripts import run_real_vpp  # noqa: PLC0415
    args = run_real_vpp.make_parser().parse_args([])
    assert args.loop == "v1"
    for argv in (["--loop", "v2"], ["--loop", "v2", "--vpp", "exact", "--fsi"],
                 ["--loop", "v2", "--vpp", "exact", "--converge", "10", "0.01"]):
        with pytest.MonkeyPatch.context() as patch:              # refused before anything is created
            patch.setattr("sys.argv", ["run_real_vpp.py", *argv])
            with pytest.raises(SystemExit):
                run_real_vpp.main()
    _, now = golden_trace()                           # VPPSectionOptimizer itself is untouched: golden file
    import json  # noqa: PLC0415
    before = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert now["sizes"] == before["sizes"] and len(now["updates"]) == len(before["updates"])


def test_one_iteration_does_the_eight_steps():
    # far family short: 1 candidate for 3 asked; start design kept out of the archive (it has its own test) so that
    # the comparison holds the incumbent and the selected sections only
    loop = make_loop(n_far_pool=1, n_far_eval=3, archive_start_design=False)
    calls = spy(loop)
    size_before = sum(loop.surrogate.sizes)
    record = loop.iterate()
    assert record["near"]["pool"] == 16 and record["far"]["pool"] == 1
    families = [s["family"] for s in record["selected"]]
    assert families == ["near", "near", "far"]        # no fill across families
    assert record["short"] == {"near": 0, "far": 2}
    # selection by EI inside each family
    for family in ("near", "far"):
        chosen = [s["ei"] for s in record["selected"] if s["family"] == family]
        remaining = record[family]["largest_remaining_ei"]
        assert remaining is None or min(chosen) >= remaining
    # the codes ran at the selected sections only (no fairness evaluation needed here: no top level anywhere)
    selected = np.array([s["scores"] for s in record["selected"]])
    assert record["fairness"] == []
    for points, _ in calls:
        assert all(np.isclose(selected, p[:tb.K]).all(axis=1).any() for p in points)
    # injection: the model grew by the injected runs of the fixed points
    injected = sum(s["fixed_point"]["injected"] for s in record["selected"])
    assert injected > 0 and sum(loop.surrogate.sizes) == size_before + injected
    # comparison on the updated model: the recorded speeds are those of the model as it is now
    sections = [np.zeros(tb.K)] + [np.array(s["scores"]) for s in record["selected"]]
    _, speeds, _ = loop.compare(sections)
    assert np.allclose(speeds, record["candidate_speeds"], rtol=0, atol=1e-10)
    assert np.allclose(loop.incumbent, sections[int(np.argmax(speeds))])
    for key in ("holes", "far", "near", "times", "code_costs", "incumbent_speed", "n_l1", "n_l2"):
        assert key in record
    for s in record["selected"]:
        assert {"mu", "sigma", "ei", "rule_level", "rule_ratios", "gain_after", "predicted_minus_seen"} <= set(s)
        assert s["fixed_point"]["status"] in ("converged", "not converged", "cycle")


def test_fairness_evaluates_the_incumbent_at_the_top_level():
    loop = make_loop()
    real = loop.level_ratios

    def top(scores, states, inc):                     # every selected section evaluated at level 2
        out = real(scores, states, inc)
        return {**out, "level": 2}
    loop.level_ratios = top
    z0 = loop.incumbent.copy()
    assert not loop.has_run(z0, 2)
    record = loop.iterate()
    assert record["winner"] != "incumbent"            # an evaluated section beats the start section on the model
    assert record["fairness"] and record["fairness"][0]["lacking"] == "incumbent"
    assert record["fairness"][0]["levels"] == [1, 2] and loop.has_run(z0, 2)


def test_start_design_sections_enter_the_archive_only_with_the_option():
    off, on = make_loop(archive_start_design=False), make_loop()   # on by default since 22/12
    assert off.archive == []
    start = np.unique(np.vstack([np.asarray(x)[:, :tb.K] for x in on.surrogate.x_lists]), axis=0)
    assert len(on.archive) == len(start) and all(e["source"] == "start" for e in on.archive)
    assert np.allclose(np.array([e["scores"] for e in on.archive]), start)
    record = on.iterate()                             # iteration 0: a re-evaluation iteration (0 % 5 == 0)
    assert len(record["reevaluated"]) == on.n_reevaluated
    assert record["sources"].count("archive") == on.n_reevaluated   # they compete at step 7 like any archived section
    assert off.iterate()["reevaluated"] == []


def test_level_rule_hand_case_and_costs():
    assert level_choice([1.0, 3.0], [1.0, 10.0])[0] == 1
    assert level_choice([1.0, 3.0], [1.0, 2.0])[0] == 2
    assert level_choice([1.0, 3.0], [1.0, np.inf])[0] == 1          # a closed level
    costs = CodeCosts([1.0, 6.0], polar_levels=[2])
    assert costs.cost(2, 3, lambda j: True) == 3 * 1.0 + 3 * 6.0    # settings until every level is measured
    costs.record(1, 0.4, first=False)
    assert costs.cost(2, 3, lambda j: True) == 21.0                 # level 2 not measured yet: still settings
    costs.record(2, 228.0, first=True)
    assert costs.run_s(2) == 228.0 and costs.polar_s(2) == 0.0     # no later run: the first run's time, no split
    costs.record(2, 8.0, first=False)
    assert costs.run_s(1) == 0.4 and costs.run_s(2) == 8.0 and costs.polar_s(2) == 220.0
    assert np.isclose(costs.cost(2, 3, lambda j: j == 2), 3 * 0.4 + 3 * 8.0 + 220.0)
    assert np.isclose(costs.cost(2, 3, lambda j: False), 3 * 0.4 + 3 * 8.0)


def test_level_rule_reductions_are_exact():
    """The variance reductions of level_ratios equal the drop of gain_covariance after conditioning a copy of the
    model on the same points (append_observations: values unseen)."""
    loop = make_loop()
    loop.fit_now(refit=True)
    z0 = loop.incumbent
    states0 = loop.solve_states([z0])[0]
    ok0, _, att0, grad0 = (a[0] for a in loop.arrays([states0]))
    inc = (z0, att0, grad0)
    z = np.array([1.2, -0.7])
    states = loop.solve_states([z])[0]
    rule = loop.level_ratios(z, states, inc)
    _, _, att, grad = (a[0] for a in loop.arrays([states]))
    models = loop.surrogate.models[:6]
    before = gain_covariance(models, z[None], att[None], grad[None], loop.condition_weights, z0, att0, grad0)[0]
    assert np.isclose(rule["variance"], before ** 2, rtol=1e-6)
    for level in (1, 2):
        copies = [copy.deepcopy(m) for m in models]
        points = np.column_stack([np.repeat(z[None], len(att), 0), att])
        for m in copies:
            append_observations(m, np.vstack([points] * level), np.repeat(np.arange(1, level + 1), len(points)))
        after = gain_covariance(copies, z[None], att[None], grad[None], loop.condition_weights, z0, att0, grad0)[0]
        assert np.isclose(rule["reductions"][level - 1], before ** 2 - after ** 2, rtol=1e-5, atol=1e-14)


def test_far_scale_halves_when_no_far_section_is_left():
    loop = make_loop()
    loop.far_scale = 1024.0                         # nothing is that far: halved until something is
    record = loop.iterate()
    assert loop.far_scale < 1024.0 and record["far"]["scale"] == loop.far_scale
    assert loop.scale_history[0]["from"] == 1024.0
    assert np.log2(1024.0 / loop.far_scale) == int(np.log2(1024.0 / loop.far_scale))
    assert record["far"]["pool"] > 0


def test_failed_condition_does_not_poison_a_mean():
    loop = make_loop()
    gain, both = loop.gains(np.array([[11.0, np.nan], [np.nan, np.nan]]), np.array([10.0, 10.5]))
    assert gain[0] == 1.0 and np.isnan(gain[1]) and both.tolist() == [[True, False], [False, False]]
    real = loop.solve_states

    def failing(sections):
        states = real(sections)
        if len(states) > 1:
            states[-1][1] = {**states[-1][1], "success": False, "speed": np.nan,
                             "gradient": np.full(6, np.nan)}
        return states
    loop.solve_states = failing
    record = loop.iterate()
    assert np.all(np.isfinite(record["candidate_speeds"]))        # compared on the condition solved for all
    assert record["probability_compared"] == pytest.approx(0.5)


def test_failed_high_level_probe():
    bad = np.array([2.5, -2.5])
    loop = make_loop(fail_region=(bad, 1e-6))
    loop.fit_now(refit=True)
    calls = spy(loop)
    x = np.array([np.r_[bad, 4.0, 0.0, yaw] for yaw in (-1.0, 0.0, 1.0)])
    y, _ = loop.run_codes(x, 1)
    assert np.isfinite(y).all()
    y, _ = loop.run_codes(x, 2)
    assert np.isnan(y).all()
    assert [len(p) for p, _ in calls] == [3, 1]                    # level 1 all, level 2: the probe only
    assert loop.failed_from(bad) == 2 and loop.hf_batches[-1]["hf_skipped"] == 2
    loop.run_codes(x, 2)                                           # never asked again at level 2
    assert len(calls) == 2
    states = loop.solve_states([bad])[0]
    states0 = loop.solve_states([loop.incumbent])[0]
    _, _, att0, grad0 = (a[0] for a in loop.arrays([states0]))
    rule = loop.level_ratios(bad, states, (loop.incumbent, att0, grad0))
    assert rule["costs"][1] == np.inf and rule["level"] in (None, 1)


def test_only_the_budget_stops_the_loop():
    with pytest.raises(ValueError):
        make_loop(convergence=(10, 0.01))
    with pytest.raises(ValueError):
        make_loop(max_restarts=1)
    loop = make_loop(times=tb.CODE_TIMES, budget=1.0)             # 1 s of code time
    loop.run_loop()
    assert loop.n_updates == 1 and loop.run.elapsed() >= 1.0        # one iteration, then the budget is spent
    assert loop.updates[-1].get("final") and len(loop.updates) == 2


def test_the_code_budget_stops_the_loop():
    """code_budget_s: the runner's cumulated code time (start design included), checked before each iteration."""
    loop = make_loop(times=tb.CODE_TIMES)                         # wall limit 1e12
    start = loop.code_time()
    assert start == pytest.approx(sum(loop.runner.time.values())) and start > 0
    loop.code_budget_s = start + 1.0                              # any iteration that runs a code spends it
    loop.run_loop()
    final = loop.updates[-1]
    assert loop.n_updates == 1 and final["stopped_by"] == "budget" and final["code_s"] >= start + 1.0
    loop = make_loop(times=tb.CODE_TIMES, code_budget_s=0.0)      # the start design alone spends it: no iteration
    loop.run_loop()
    assert loop.n_updates == 0 and loop.updates[-1]["stopped_by"] == "budget"


def test_candidates_without_sensitivities_are_discarded_and_counted():
    """A candidate with an equilibrium but non-finite sensitivities (or attitudes) has no sigma and no EI: it is
    discarded, the others keep theirs, the iteration goes on (crash of 22/12 on the analytic benches)."""
    loop = make_loop()
    loop.fit_now(refit=True)
    states0 = loop.solve_states([loop.incumbent])[0]
    _, _, att0, grad0 = (a[0] for a in loop.arrays([states0]))
    inc = (loop.incumbent, np.nan_to_num(att0), grad0)
    z = np.array([[0.5, 0.5], [1.0, -1.0], [-1.0, 1.0]])
    _, _, att, grad = loop.arrays(loop.solve_states(list(z)))
    both = np.ones((3, len(tb.CONDITIONS)), dtype=bool)
    ref = loop.gain_sigmas(z, att, grad, both, inc)
    grad[1, 0, 2], att[2, 1, 0] = np.nan, np.inf
    sigma = loop.gain_sigmas(z, att, grad, both, inc)
    assert np.isfinite(sigma[0]) and sigma[0] == pytest.approx(ref[0]) and np.isnan(sigma[1:]).all()
    bad_inc = (inc[0], inc[1], np.where(np.arange(6) == 0, np.nan, inc[2]))
    assert np.isnan(loop.gain_sigmas(z, att, grad, both, bad_inc)).all()
    real = loop.solve_states

    def nan_sensitivities(sections):                 # the far pool (the only call with many sections)
        states = real(sections)
        if len(states) > 3:
            for st in states[::2]:
                st[0] = {**st[0], "gradient": np.full(6, np.nan)}
        return states
    loop.solve_states = nan_sensitivities
    record = loop.iterate()
    assert record["far"]["n_nonfinite"] > 0 and record["near"]["n_nonfinite"] == 0
    assert all(np.isfinite(s["ei"]) for s in record["selected"])


def test_an_incumbent_without_equilibrium_stops_the_loop_on_record():
    loop = make_loop(max_iterations=5)
    real = loop.solve_states

    def incumbent_fails(sections):
        states = real(sections)
        if len(sections) == 1 and np.allclose(sections[0], loop.incumbent):
            states[0] = [{**s, "success": False, "speed": np.nan, "gradient": np.full(6, np.nan)} for s in states[0]]
        return states
    loop.solve_states = incumbent_fails
    loop.run_loop()
    final = loop.updates[-1]
    assert loop.n_updates == 0 and final["final"] and final["stopped_by"] == "incumbent without equilibrium"
    assert final["incumbent_failure"]["iteration"] == 0 and np.isnan(final["incumbent_speed"])


def test_a_run_with_no_iteration_still_ends_with_its_final_record():
    """A start design longer than the time limit (smoke of 20/12, real codes): no iteration, the final record alone."""
    loop = make_loop(max_iterations=0)
    loop.run_loop()
    assert loop.n_updates == 0 and len(loop.updates) == 1 and loop.updates[-1].get("final")


@pytest.mark.slow
def test_v2_finds_the_global_optimum_where_the_old_loop_does_not():
    """Notebook part E1, one case: c_shift 1.0, seed 0, where the old loop stays in the local basin (xfail of
    test_two_basins.py); v2 with the code time the old loop spends on this case (2392 s, CODE_TIMES, part E1)."""
    result = tb.run_v2(1.0, 0, budget_s=2392.0, max_iterations=40)
    assert result["loss"] <= 1e-3
