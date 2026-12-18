"""
High-level failures handled per section (hf_by_section, lot C of
cosa_study/01_ameliorations_cosa/plan_boucle_v2.md):
one probe per new section first, the other high-level tasks of a section only if it succeeded, a failed section
never asked again at the high level, the incumbent flagged when it has no successful high-level run of its own.
Real classes on the analytic two-basin problem (two_basins.py), whose stand-in runner can fail above level 1.
"""
import json

import numpy as np

import two_basins as tb
from src import vpp_optimize
from src.vpp_optimize import RealFoilProblem, VPPSectionOptimizer, start_design
from test_loop_archive_gradient import GOLDEN, make_optimizer, trace

NEW = np.array([2.5, -2.5])                     # a section of no start design below (checked in each test)
OTHER = np.array([-2.5, 2.5])


def spy(optimizer) -> list:
    """Records the levels of every call of the runner: [[level, ...] per call]."""
    calls, inner = [], optimizer.runner.run_tasks

    def run_tasks(points, levels, tag=""):
        calls.append([int(v) for v in np.broadcast_to(levels, (len(np.atleast_2d(points)),))])
        return inner(points, levels, tag)
    optimizer.runner.run_tasks = run_tasks
    return calls


def choices_at(sections_and_yaws, level, n_levels=2) -> list:
    """Choices as vpp_targeted.choose returns them, at new points (every level missing)."""
    return [{"x": np.concatenate([z, [4.0, 0.0, yaw]]), "level": level, "missing": np.ones(n_levels, dtype=bool)}
            for z, yaw in sections_and_yaws]


def tasks_of(optimizer, choices) -> list:
    return [(i, level) for i, c in enumerate(choices) for level in optimizer.levels_to_run(c)]


def assert_same_trace(now, before, ignore=()):
    assert now["sizes"] == before["sizes"]
    assert len(now["updates"]) == len(before["updates"])
    for a, b in zip(now["updates"], before["updates"]):
        a = {k: v for k, v in a.items() if k not in ignore}
        assert set(a) == set(b)
        for key in a:
            assert np.allclose(a[key], b[key], rtol=1e-9, atol=1e-12, equal_nan=True) \
                if isinstance(b[key], (float, list)) and key != "checks" else a[key] == b[key], key


def golden_trace(**options):
    optimizer = make_optimizer(fit=False, **options)
    optimizer.run_loop()
    return optimizer, json.loads(json.dumps(trace(optimizer), default=float))


# --- default and no failure ----------------------------------------------------------------------
def test_off_is_the_loop_of_before():
    optimizer, now = golden_trace(hf_by_section=False)
    assert_same_trace(now, json.loads(GOLDEN.read_text(encoding="utf-8")))
    assert optimizer.hf_batches == [] and "hf_probes" not in optimizer.history[0]


def test_on_without_failure_learns_the_same():
    """No failure: the two calls per batch add the same values in the same order, the model is the same."""
    optimizer, now = golden_trace(hf_by_section=True)
    assert_same_trace(now, json.loads(GOLDEN.read_text(encoding="utf-8")), ignore=("incumbent_hf_ok",))
    assert sum(b["hf_probes"] for b in optimizer.hf_batches) > 0
    assert optimizer.hf_failed == [] and sum(b["hf_skipped"] for b in optimizer.hf_batches) == 0


# --- probe, skip, run after the probe ------------------------------------------------------------
def test_new_failing_section_runs_one_high_level_task_and_skips_two():
    optimizer = make_optimizer(fit=False, hf_by_section=True)
    assert not optimizer.has_hf_run(NEW)
    optimizer.runner.fail_region = (NEW, 1e-6)
    calls = spy(optimizer)
    choices = choices_at([(NEW, -1.0), (NEW, 0.0), (NEW, 1.0)], level=2)
    tasks = tasks_of(optimizer, choices)
    results = optimizer.run_by_section(choices, tasks)
    assert calls == [[1, 2, 1, 1]]                       # one call: the 3 low-level tasks and one probe
    assert len(optimizer.runner.failures) == 1
    skipped = [task for task, (_, info) in results.items() if info.get("skipped")]
    assert skipped == [(1, 2), (2, 2)]
    assert all(np.all(np.isnan(results[t][0])) for t in skipped)
    assert all(np.all(np.isfinite(results[(i, 1)][0])) for i in range(3))
    assert len(optimizer.hf_failed) == 1 and np.allclose(optimizer.hf_failed[0][0], NEW)
    assert optimizer.hf_failed[0][1] == 2
    assert optimizer.hf_batches[-1] == {"batch": 0, "hf_probes": 1, "hf_failed_sections": 1, "hf_skipped": 2}


def test_succeeding_probe_gets_the_remaining_tasks():
    optimizer = make_optimizer(fit=False, hf_by_section=True)
    calls = spy(optimizer)
    choices = choices_at([(NEW, -1.0), (NEW, 0.0), (NEW, 1.0)], level=2)
    results = optimizer.run_by_section(choices, tasks_of(optimizer, choices))
    assert calls == [[1, 2, 1, 1], [2, 2]]              # the probe first, then the 2 other attitudes
    assert all(np.all(np.isfinite(v)) and not info.get("skipped") for v, info in results.values())
    assert optimizer.hf_failed == [] and optimizer.has_hf_run(NEW)
    # the section is known now: its next high-level tasks all go in the first call
    calls.clear()
    more = choices_at([(NEW, 2.0), (NEW, 3.0)], level=2)
    optimizer.run_by_section(more, tasks_of(optimizer, more))
    assert calls == [[1, 2, 1, 2]] and optimizer.hf_batches[-1]["hf_probes"] == 0


def test_several_new_sections_are_probed_in_one_call():
    optimizer = make_optimizer(fit=False, hf_by_section=True)
    third = np.array([2.5, 2.5])
    assert not any(optimizer.has_hf_run(z) for z in (NEW, OTHER, third))
    optimizer.runner.fail_region = (OTHER, 1e-6)
    calls = spy(optimizer)
    choices = choices_at([(NEW, 0.0), (OTHER, 0.0), (third, 0.0), (NEW, 1.0), (OTHER, 1.0), (third, 1.0)], level=2)
    results = optimizer.run_by_section(choices, tasks_of(optimizer, choices))
    assert calls[0] == [1, 2, 1, 2, 1, 2, 1, 1, 1]       # 3 probes, one per section, with the 6 low-level tasks
    assert calls[1:] == [[2, 2]]                         # the other attitude of the 2 sections that work
    assert [t for t, (_, info) in results.items() if info.get("skipped")] == [(4, 2)]
    assert optimizer.hf_batches[-1] == {"batch": 0, "hf_probes": 3, "hf_failed_sections": 1, "hf_skipped": 1}


def test_step_handles_skipped_tasks_as_failed_runs(monkeypatch):
    """A whole step: 3 high-level choices on a new failing section -> 1 code run at level 2, its 3 low levels in
    the model, no level-2 value, the 3 points excluded as failed points, 3 records not ok."""
    optimizer = make_optimizer(fit=True, hf_by_section=True)
    optimizer.runner.fail_region = (NEW, 1e-6)
    planned = iter(choices_at([(NEW, -1.0), (NEW, 0.0), (NEW, 1.0)], level=2))

    def stub(surrogate, weights, x_cand, missing, x_int, budget):
        try:
            return {**next(planned), "index": 0, "ratio": 1.0}
        except StopIteration:
            return {"level": None}
    monkeypatch.setattr(vpp_optimize, "choose", stub)
    sizes = list(optimizer.surrogate.sizes)
    records = optimizer.step()
    assert len(records) == 3 and not any(r["ok"] for r in records)
    assert list(optimizer.surrogate.sizes) == [sizes[0] + 3, sizes[1]]
    assert len(optimizer.runner.failures) == 1 and len(optimizer.failed) == 3
    assert records[0]["hf_skipped"] == 2 and records[0]["hf_probes"] == 1
    assert sum("skipped: the first level-2 run of its section failed" in line for line in optimizer.run.lines) == 2


# --- never asked again at the high level -----------------------------------------------------------
def test_failed_section_is_closed_at_the_high_level_only():
    optimizer = make_optimizer(fit=False, hf_by_section=True)
    optimizer.hf_failed = [(NEW.copy(), 2)]
    optimizer.states = np.array([np.concatenate([NEW, [4.0, 0.0, 0.0]]), np.concatenate([OTHER, [4.0, 0.0, 0.0]])])
    x_cand, missing = optimizer.candidates()
    same = np.all(np.isclose(x_cand[:, :tb.K], NEW), axis=1)
    other = np.all(np.isclose(x_cand[:, :tb.K], OTHER), axis=1)
    assert same.sum() > 0 and other.sum() > 0
    assert not missing[same, 1].any() and missing[same, 0].all()      # low level still a candidate
    assert missing[~same].all()                                      # exact match: the others untouched
    optimizer.hf_by_section = False                                  # off: the failed list is ignored
    assert optimizer.candidates()[1].all()


# --- the flag ---------------------------------------------------------------------------------------
def test_incumbent_without_high_level_run_is_flagged():
    optimizer = make_optimizer(fit=True, hf_by_section=True, n_top=0)   # n_top 0: the start section stays
    assert not optimizer.has_hf_run(optimizer.incumbent)
    optimizer.update()
    assert optimizer.updates[-1]["incumbent_hf_ok"] is False
    assert any("no successful high-level run of its own" in line for line in optimizer.run.lines)
    assert "final incumbent" in optimizer.hf_summary()
    x = np.concatenate([optimizer.incumbent, [4.0, 0.0, 0.0]])[None]
    for level in (1, 2):                                # nested design: level 1 under level 2
        optimizer.surrogate.add(level, x, tb.truth(x, level, 1.0))
    optimizer.surrogate.fit(refit=False)
    optimizer.update()
    assert optimizer.updates[-1]["incumbent_hf_ok"] is True
    assert "every returned section has a successful high-level run" in optimizer.hf_summary()


# --- L = 3 levels -------------------------------------------------------------------------------------
def three_levels(hf_levels=None):
    run_log = tb.Run()
    problem = RealFoilProblem(tb.Pca(), tb.Family())
    runner = tb.Runner(run_log, 1.0)
    surrogate = start_design(problem, runner, [40, 12, 6], 0, costs=(1.0, 3.0, 6.0), n_threads=1)
    return VPPSectionOptimizer(problem, surrogate, runner, tb.Vpp("pool"), tb.CONDITIONS, run_log,
                               time_limit_s=0, start_scores=np.zeros(tb.K), batch_size=16, local_fraction=0.5,
                               hf_by_section=True, hf_levels=hf_levels)


def test_three_levels_probe_at_the_lowest_high_level():
    optimizer = three_levels()
    assert optimizer.hf_levels == [2, 3] and not optimizer.has_hf_run(NEW)
    optimizer.runner.fail_region = (NEW, 1e-6)
    calls = spy(optimizer)
    choices = choices_at([(NEW, 0.0)], level=3, n_levels=3) + choices_at([(NEW, 1.0)], level=2, n_levels=3)
    results = optimizer.run_by_section(choices, tasks_of(optimizer, choices))
    assert calls == [[1, 2, 1]]                         # probe = the level-2 task of choice 0
    assert [t for t, (_, info) in results.items() if info.get("skipped")] == [(0, 3), (1, 2)]
    assert optimizer.hf_failed[0][1] == 2
    optimizer.states = np.array([np.concatenate([NEW, [4.0, 0.0, 0.0]])])
    x_cand, missing = optimizer.candidates()
    same = np.all(np.isclose(x_cand[:, :tb.K], NEW), axis=1)
    assert same.any() and not missing[same, 1:].any() and missing[same, 0].all()
    # success: levels 2 and 3 of the section after the probe
    optimizer.runner.fail_region, optimizer.hf_failed = None, []
    calls.clear()
    optimizer.run_by_section(choices, tasks_of(optimizer, choices))
    assert calls == [[1, 2, 1], [3, 2]]


def test_three_levels_with_one_polar_level():
    """hf_levels [3]: level 2 is run as before (first call), only level 3 is probed per section."""
    optimizer = three_levels(hf_levels=[3])
    optimizer.runner.fail_region = (NEW, 1e-6)          # the stand-in fails levels 2 and 3 there
    calls = spy(optimizer)
    choices = choices_at([(NEW, 0.0), (NEW, 1.0)], level=3, n_levels=3)
    results = optimizer.run_by_section(choices, tasks_of(optimizer, choices))
    assert calls == [[1, 2, 3, 1, 2]]
    assert [t for t, (_, info) in results.items() if info.get("skipped")] == [(1, 3)]
    assert optimizer.hf_failed[0][1] == 3
    optimizer.states = np.array([np.concatenate([NEW, [4.0, 0.0, 0.0]])])
    x_cand, missing = optimizer.candidates()
    same = np.all(np.isclose(x_cand[:, :tb.K], NEW), axis=1)
    assert not missing[same, 2].any() and missing[same, :2].all()
