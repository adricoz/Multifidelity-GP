"""
Truth map by the codes: for many sections of the admissible domain, the REAL response surface of the foil
efforts (code runs at the (degree + 1)^3 Chebyshev nodes of the attitude box, no surrogate model) and the boat
speed of the VPP solved on it, at the 9 conditions of profile_v5. RIGID foil. The independent judge of the
section search: is there a section faster than those COSA finds?

Problem (the project's current one): free-curvature domain runs/2026-11-26_1221_section_pca_free_ixxv095,
k = 10, box C_envelope, Ixx/v >= 1 x current (v = neutral fibre); codes of runs/2026-12-18_1313_ref_1cond_free_nf100
(level 1 NPLLT x NeuralFoil, level 2 AVL x XFOIL, xtr 0.03, no xtr fallback).

Sections, in this order (deterministic): the current section, the best section of the reference run, then the
admissible points of ONE scrambled Sobol sequence over the score box (seed SOBOL_SEED), in sequence order, with
their index in the sequence: any prefix of the Sobol part is a uniform cover of the domain, the list extends.

Per section: level 1 on the whole grid; level 2 one node first (the probe: it pays the XFOIL polar); a failed
probe = "probe failed", not retried, the other nodes not run. Then the surfaces and the VPP (point_fixe.py).
Work in rounds: the probes and level-1 grids of `per_round` new sections and the remaining level-2 nodes of the
sections probed in the round before go to the worker pool in ONE batch, longest tasks first (several polars at
once keep the workers busy); the VPP of the sections finished in the round before runs meanwhile, in this process.

Output folder: sections/<id>.pkl (everything of a section, written atomically: surfaces with coefficients, raw
code outputs, VPP states), carte.csv (one row per section, rewritten from the records), status.txt,
codes/ (the runner: data/evaluations.csv, the polar cache). Resumable: the records on disk are the sections done.

Run: ..\\..\\.venv-mds\\Scripts\\python carte_verite.py carte_verite --hours 36
"""
import argparse
import itertools
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "2")          # shared machine (the workers: 1, set by vpp_optimize)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
for _path in (COSA.parent / "mfego", COSA, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import point_fixe as pf  # noqa: E402

SEARCH_SPACE = COSA / "runs" / "2026-11-26_1221_section_pca_free_ixxv095"
K, BOX_NAME, IXX_V_RULE, IXX_V_FACTOR = 10, "C_envelope", "neutral_fibre", 1.0
REF_RUN = COSA / "runs" / "2026-12-18_1313_ref_1cond_free_nf100"
PROFILE = COSA / "profiles" / "profile_v5.json"
LEVELS = ("nf_llt", "avl")                          # level 1, level 2
SOBOL_SEED = 0
MAX_ATTEMPTS = 4          # a section entering this many rounds without finishing (crashes) is recorded skipped


# 1/3 ---------------------------------------------------------------------------------------------------------------
# The section list (generic: contains(z) -> booleans)
# -------------------------------------------------------------------------------------------------------------------
def sobol_admissible(contains, lower, upper, seed=SOBOL_SEED, chunk=4096):
    """(index in the Sobol sequence, scores) of the admissible points, in sequence order, without end."""
    from scipy.stats import qmc  # noqa: PLC0415
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    sampler = qmc.Sobol(len(lower), scramble=True, seed=seed)
    for start in itertools.count(0, chunk):
        z = lower + sampler.random(chunk) * (upper - lower)
        for i in np.flatnonzero(contains(z)):
            yield start + int(i), z[i]


def section_list(named, contains, lower, upper, seed=SOBOL_SEED):
    """The named sections [(id, scores)] then the admissible Sobol points: dicts id, kind, sobol_index, scores."""
    for name, z in named:
        yield {"id": name, "kind": "named", "sobol_index": -1, "scores": np.asarray(z, dtype=float)}
    for index, z in sobol_admissible(contains, lower, upper, seed):
        yield {"id": f"sobol_{index:07d}", "kind": "sobol", "sobol_index": index, "scores": z}


# 2/3 ---------------------------------------------------------------------------------------------------------------
# The map (generic: the codes and the VPP are given as functions)
# -------------------------------------------------------------------------------------------------------------------
def condition_label(twa, tws):
    return f"{twa:.0f}_{tws:.2f}"


def section_row(rec, conditions, weights) -> dict:
    """The table row of a section record (the levels absent from the record: status 'not run')."""
    row = {key: rec[key] for key in ("id", "rank", "kind", "sobol_index", "distance_current", "attempts")}
    row.update({f"z{i}": v for i, v in enumerate(rec["scores"])})
    row.update({f"w{i}": v for i, v in enumerate(rec["weights"])})
    weights = np.asarray(weights, dtype=float)
    for level in (1, 2):
        info = rec["levels"].get(level, {"status": "not run"})
        surface, states = info.get("surface"), info.get("states")
        p = f"L{level}_"
        row.update({p + "status": info["status"], p + "error": info.get("error", "")[:200],
                    p + "runs": 0 if surface is None else len(surface["x"]),
                    p + "failed": 0 if surface is None else surface["n_failed"],
                    p + "code_s": 0.0 if surface is None else float(np.nansum(surface["seconds"])),
                    p + "polar_s": info.get("polar_s", np.nan)})
        ok = np.array([bool(s["success"]) for s in states]) if states else np.zeros(len(conditions), bool)
        speed = np.array([s["speed"] if s["success"] else np.nan for s in states]) if states \
            else np.full(len(conditions), np.nan)
        row[p + "n_solved"] = int(ok.sum())
        row[p + "V_weighted"] = float(weights @ speed) if ok.all() else np.nan
        row[p + "V_solved"] = float(weights[ok] @ speed[ok] / weights[ok].sum()) if ok.any() else np.nan
        for c, (twa, tws) in enumerate(conditions):
            q = f"{p}{condition_label(twa, tws)}_"
            s = states[c] if states else None
            attitude = s["attitude"] if s and s["success"] else np.full(3, np.nan)
            row.update({q + "ok": bool(ok[c]), q + "V": speed[c], q + "cant": attitude[0], q + "rake": attitude[1],
                        q + "yaw": attitude[2], q + "on_bound": bool(s and s["speed_on_bound"]),
                        q + "active": ";".join((s or {}).get("active_bounds", [])
                                               + (s or {}).get("active_inequalities", [])),
                        q + "dof": (s or {}).get("dof")})
    return row


def _write_atomic(path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class TruthMap:
    """
    run_codes(x (m, k + 3), levels (m,)) -> (y (m, >= 6) NaN rows = failed, seconds (m,), errors [str]);
    solve(coefficients) -> states (one per condition, point_fixe.solve_surface's dicts).
    box: attitude box (>= 3, 2); z_current: scores of the current section (distances); decode: scores -> weights.
    """

    def __init__(self, out, run_codes, solve, box, degree, conditions, weights, z_current, decode,
                 per_round=16, log=print):
        self.out, self.run_codes, self.solve, self.log = Path(out), run_codes, solve, log
        self.box, self.degree = np.asarray(box, dtype=float), int(degree)
        self.grid = pf.attitude_grid(self.box, self.degree)
        self.conditions, self.weights = list(conditions), np.asarray(weights, dtype=float)
        self.z_current, self.decode, self.per_round = np.asarray(z_current, dtype=float), decode, int(per_round)
        (self.out / "sections").mkdir(parents=True, exist_ok=True)
        self.rows = {}
        for path in sorted((self.out / "sections").glob("*.pkl")):
            self.rows[path.stem] = pickle.loads(path.read_bytes())["row"]
        self.attempts_path = self.out / "attempts.json"
        self.attempts = json.loads(self.attempts_path.read_text()) if self.attempts_path.exists() else {}
        self.started = time.time()
        self.n_done_here = {"L2 ok": 0, "L2 failed": 0, "other": 0}

    # --- records ---
    def status(self, line):
        with open(self.out / "status.txt", "a", encoding="utf-8") as handle:
            handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
        self.log(line)

    def write_table(self):
        import pandas as pd  # noqa: PLC0415
        rows = sorted(self.rows.values(), key=lambda r: r["rank"])
        _write_atomic(self.out / "carte.csv", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))

    def finish(self, rec):
        """VPP on each surface, then the record (atomic) and the row."""
        for level, info in rec["levels"].items():
            if info.get("surface") is not None and info["surface"]["coefficients"] is not None:
                start = time.perf_counter()
                try:
                    info["states"] = self.solve(info["surface"]["coefficients"])
                except Exception as exc:  # pylint: disable=broad-except
                    info.update(status="vpp error", error=repr(exc))
                info["vpp_s"] = time.perf_counter() - start
        rec["row"] = section_row(rec, self.conditions, self.weights)
        rec.update(degree=self.degree, box=self.box, conditions=self.conditions, condition_weights=self.weights)
        _write_atomic(self.out / "sections" / f"{rec['id']}.pkl", pickle.dumps(rec))
        self.rows[rec["id"]] = rec["row"]
        key = {"ok": "L2 ok", "probe failed": "L2 failed"}.get(rec["levels"].get(2, {}).get("status"), "other")
        self.n_done_here[key] += 1
        hours = (time.time() - self.started) / 3600
        r = rec["row"]
        self.status(f"done {rec['id']} (rank {rec['rank']}): L1 {r['L1_status']} V {r['L1_V_weighted']:.4f}, "
                    f"L2 {r['L2_status']} V {r['L2_V_weighted']:.4f} | {len(self.rows)} sections on disk, "
                    f"{sum(self.n_done_here.values())} this start in {hours:.2f} h "
                    f"({sum(self.n_done_here.values()) / max(hours, 1e-9):.1f} /h; {self.n_done_here})")

    def new_record(self, s, rank):
        return {"id": s["id"], "rank": rank, "kind": s["kind"], "sobol_index": s["sobol_index"],
                "scores": s["scores"], "weights": np.asarray(self.decode(s["scores"][None])[0]),
                "distance_current": float(np.linalg.norm(s["scores"] - self.z_current)),
                "attempts": self.attempts.get(s["id"], 0), "levels": {}}

    def surface(self, rec, level, y, seconds):
        """point_fixe.code_surface on runs already made (the grid order of attitude_grid)."""
        return pf.code_surface(lambda x, _level: (y, seconds), rec["scores"], level, self.box, self.degree)

    # --- the loop ---
    def run(self, sections, deadline=np.inf, max_sections=None):
        """sections: the ordered list (an iterable); the first max_sections of it make the map."""
        todo = ((rank, s) for rank, s in enumerate(itertools.islice(sections, max_sections))
                if s["id"] not in self.rows)
        waiting, finished, n_round = [], [], 0
        self.status(f"start: {len(self.rows)} sections on disk, degree {self.degree}, {len(self.grid)} attitudes, "
                    f"{self.per_round} new sections per round")
        with ThreadPoolExecutor(1) as thread:
            while True:
                new = []
                while time.time() < deadline and len(new) < self.per_round:
                    rank, s = next(todo, (None, None))
                    if s is None:
                        break
                    rec = self.new_record(s, rank)
                    if rec["attempts"] >= MAX_ATTEMPTS:
                        rec["levels"] = {1: {"status": "skipped", "error": f"{rec['attempts']} attempts"},
                                         2: {"status": "skipped", "error": f"{rec['attempts']} attempts"}}
                        finished.append(rec)
                        continue
                    self.attempts[s["id"]] = rec["attempts"] = rec["attempts"] + 1
                    new.append(rec)
                if not new and not waiting:
                    break
                _write_atomic(self.attempts_path, json.dumps(self.attempts).encode())
                n_round += 1
                # longest first: the probes (polar), the remaining level-2 nodes, the level-1 grids
                blocks = ([(rec, "probe", 2, self.grid[:1]) for rec in new]
                          + [(rec, "rest", 2, self.grid[1:]) for rec in waiting]
                          + [(rec, "L1", 1, self.grid) for rec in new])
                x = np.vstack([np.column_stack([np.repeat(rec["scores"][None], len(a), 0), a])
                               for rec, _, _, a in blocks])
                levels = np.concatenate([np.full(len(a), lv) for _, _, lv, a in blocks])
                self.log(f"round {n_round}: {len(new)} new sections, {len(waiting)} level-2 grids, {len(x)} runs")
                future = thread.submit(self.run_codes, x, levels)
                for rec in finished:                # the VPP while the codes run
                    self.finish(rec)
                finished = []
                self.write_table()
                y, seconds, errors = future.result()
                cuts = np.cumsum([len(a) for *_, a in blocks])[:-1]
                parts = zip(blocks, np.split(y, cuts), np.split(np.asarray(seconds), cuts),
                            np.split(np.array(errors, dtype=object), cuts))
                probed, rest = {}, {}
                for (rec, what, level, _), y_i, s_i, e_i in parts:
                    if what == "probe":
                        probed[rec["id"]] = (y_i, s_i, e_i)
                    elif what == "rest":
                        rest[rec["id"]] = (y_i, s_i)
                    else:
                        rec["levels"][1] = {"surface": self.surface(rec, 1, y_i, s_i)}
                        rec["levels"][1]["status"] = "ok" if rec["levels"][1]["surface"]["coefficients"] is not None \
                            else "runs failed"
                for rec in waiting:
                    y_p, s_p = rec.pop("_probe")
                    y_r, s_r = rest[rec["id"]]
                    surface = self.surface(rec, 2, np.vstack([y_p, y_r]), np.concatenate([s_p, s_r]))
                    rec["levels"][2].update(surface=surface,
                                            status="ok" if surface["coefficients"] is not None else "runs failed")
                    finished.append(rec)
                waiting = []
                for rec in new:
                    y_p, s_p, e_p = probed[rec["id"]]
                    rec["levels"][2] = {"polar_s": float(s_p[0]), "status": "probing"}
                    if np.all(np.isfinite(y_p[0, :pf.N_EFFORTS])):
                        rec["_probe"] = (y_p, s_p)
                        waiting.append(rec)
                    else:
                        rec["levels"][2].update(status="probe failed", error=str(e_p[0]),
                                                surface={"level": 2, "degree": self.degree,
                                                         "x": np.column_stack([rec["scores"][None], self.grid[:1]]),
                                                         "y": y_p, "seconds": s_p, "n_failed": 1,
                                                         "coefficients": None})
                        finished.append(rec)
            for rec in finished:
                self.finish(rec)
        self.write_table()
        hours = (time.time() - self.started) / 3600
        reason = "time limit" if time.time() >= deadline else "list exhausted"
        self.status(f"end ({reason}): {len(self.rows)} sections on disk, this start {self.n_done_here} in "
                    f"{hours:.2f} h")


# 3/3 ---------------------------------------------------------------------------------------------------------------
# The cosa set-up
# -------------------------------------------------------------------------------------------------------------------
def import_cosa(log):
    """The cosa modules, imported once (another session may be editing them: a few retries, a minute apart)."""
    for attempt in range(6):
        try:
            from src import foil_codes  # noqa: PLC0415
            from src.operating_profile import OperatingProfile  # noqa: PLC0415
            from src.run_dir import RunDir  # noqa: PLC0415
            from src.section_domain import load_search_space  # noqa: PLC0415
            from src.vpp_optimize import CodeRunner, RealFoilProblem  # noqa: PLC0415
            return foil_codes, OperatingProfile, RunDir, load_search_space, CodeRunner, RealFoilProblem
        except Exception as exc:  # pylint: disable=broad-except
            log(f"import of cosa failed (attempt {attempt + 1}): {exc!r}; new try in 60 s")
            time.sleep(60)
    raise RuntimeError("cosa could not be imported")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="output folder")
    parser.add_argument("--hours", type=float, default=36.0, help="no new section after this time")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-sections", type=int, default=None, help="size of the map (the list's prefix)")
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--per-round", type=int, default=16, help="new sections per batch of runs")
    parser.add_argument("--named-json", type=Path, default=None,
                        help="extra named sections {name: scores}, after the standard ones (admissible or not)")
    args = parser.parse_args(argv)
    deadline = time.time() + 3600 * args.hours

    def log(message):
        print(f"{datetime.now():%H:%M:%S} {message}", flush=True)

    config = json.loads((REF_RUN / "config.json").read_text(encoding="utf-8"))
    assert config["levels"] == list(LEVELS) and config["xtr"] == [0.03, 0.03] and config["no_xtr_fallback"]
    assert config["search_box"].endswith(SEARCH_SPACE.name) and config["k"] == K
    assert config["search_box_name"] == BOX_NAME and config["ixx_v_rule"] == IXX_V_RULE
    assert config["ixx_v_factor"] == IXX_V_FACTOR and config["fsi"] is False
    # read by src.foil_codes when imported, here and in the spawned workers
    os.environ["VPP_FOIL_XTR"] = ",".join(str(v) for v in config["xtr"])
    os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"
    foil_codes, OperatingProfile, RunDir, load_search_space, CodeRunner, RealFoilProblem = import_cosa(log)
    assert foil_codes.FLOW["xtr"] == [0.03, 0.03] and foil_codes.XTR_FALLBACK is None

    family, pca, z_current = load_search_space(SEARCH_SPACE, K, BOX_NAME, ixx_v_rule=IXX_V_RULE,
                                               ixx_v_factor=IXX_V_FACTOR)
    best = json.loads((REF_RUN / "results" / "best_section.json").read_text(encoding="utf-8"))
    assert np.allclose(best["start_scores"], z_current, rtol=0, atol=1e-12)     # the run started from it
    named = [("current", z_current), ("best_ref_1cond", np.array(best["scores"]))]
    optima = REF_RUN / "results" / "optima.json"
    if optima.exists():
        named += [(f"optimum_ref_1cond_{i}", np.array(o["scores"]))
                  for i, o in enumerate(json.loads(optima.read_text(encoding="utf-8")))]
    inside = family.contains(pca.decode(np.array([z for _, z in named])))
    assert inside.all(), f"named sections outside the family: {[n for (n, _), i in zip(named, inside) if not i]}"

    if args.named_json:
        for name, z in json.loads(args.named_json.read_text(encoding="utf-8")).items():
            named.append((name, np.array(z, dtype=float)))
            log(f"extra named section {name}: admissible {bool(family.contains(pca.decode(np.array([z])))[0])}")

    nodes = OperatingProfile.from_json(PROFILE).nodes()
    conditions, weights = [(n["twa"], n["tws"]) for n in nodes], np.array([n["weight"] for n in nodes])
    assert len(conditions) == 9 and np.isclose(weights.sum(), 1.0)

    args.out.mkdir(parents=True, exist_ok=True)
    problem = RealFoilProblem(pca, family)
    runner = CodeRunner(problem, RunDir(args.out / "codes"), n_workers=args.workers,
                        levels=[foil_codes.CODE_LEVELS[name][0] for name in LEVELS])
    vpp = pf.VPPSolver(args.out / "vpp", conditions, n_workers=0)
    assert np.allclose(vpp.box[:3], np.array(problem.attitude_bounds))
    (args.out / "setup.json").write_text(json.dumps({
        "search_space": str(SEARCH_SPACE), "k": K, "box": BOX_NAME, "ixx_v_rule": IXX_V_RULE,
        "ixx_v_factor": IXX_V_FACTOR, "codes_of": str(REF_RUN), "levels": list(LEVELS), "xtr": config["xtr"],
        "xtr_fallback": None, "foil": "RIGID", "degree": args.degree, "attitude_box": vpp.box[:3].tolist(),
        "profile": str(PROFILE), "conditions": conditions, "condition_weights": weights.tolist(),
        "sobol": {"scramble": True, "seed": SOBOL_SEED, "box_lower": family.lower.tolist(),
                  "box_upper": family.upper.tolist()},
        "named": {n: z.tolist() for n, z in named}, "z_current": z_current.tolist()}, indent=1),
        encoding="utf-8")

    n_round = itertools.count(1)

    def run_codes(x, levels):
        y, infos = runner.run_tasks(x, levels, tag=f"carte_r{next(n_round)}")
        return y, np.array([i["time_s"] for i in infos]), [i["error"] for i in infos]

    def solve(coefficients):
        return vpp.solve_coefficients([coefficients])[0]

    contains = lambda z: family.contains(pca.decode(z))                    # noqa: E731
    sections = section_list(named, contains, family.lower, family.upper)
    TruthMap(args.out, run_codes, solve, vpp.box, args.degree, conditions, weights, z_current, pca.decode,
             per_round=args.per_round, log=log).run(sections, deadline, args.max_sections)
    runner.close()


if __name__ == "__main__":
    main()
