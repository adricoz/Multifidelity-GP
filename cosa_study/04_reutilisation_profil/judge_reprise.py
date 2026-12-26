"""
Judge of a finished run of run_reprise.py under an operating profile (--profile): cosa/scripts/judge_run.py with
carte_verite.PROFILE pointed at that profile, map folder <run>/results/judge_map_<profile stem>.

Sections judged: the run's final section (<run>_best), the Intens section (current) and, for case R, the resumed
run's section (<resumed run>_best); judge_run's map also holds best_ref_1cond (its standard named section).
A section's code surfaces do not depend on the profile: the sections already judged under ANOTHER profile (current
and best_ref_1cond in carte_lot_F, the resumed run's section in that run's own judge map, all read only) are not
computed again: their surfaces are re-solved by the VPP at the profile's conditions (carte_verite.TruthMap.finish)
into the reference map maps/<profile stem> of this folder, then copied into the run's map before judge_run runs
(judge_run --seed-from that reference map). A record of another profile never enters a map: checked at the end.

Speeds afterwards: <run>/results/judge.txt (final section, L1 and L2, weighted mean and per condition) and
<run>/results/judge_map_<stem>/carte.csv (one row per section, id column: L1_V_weighted, L2_V_weighted,
L1_<twa>_<tws>_V, L2_<twa>_<tws>_V, statuses L1_status / L2_status, L{1,2}_n_solved).

Usage: ..\\..\\.venv-mds\\Scripts\\python judge_reprise.py ..\\..\\cosa\\runs\\<run> --profile
       ../cosa_study/04_reutilisation_profil/profile_v5_fort.json [--workers 2]
"""
import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
STUDY1 = HERE.parent / "01_ameliorations_cosa"
for _path in (COSA / "scripts", STUDY1):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import carte_verite as cv  # noqa: E402  (puts cosa and mfego on sys.path; judge_run imports this same module)
import judge_run  # noqa: E402
import point_fixe as pf  # noqa: E402

DEGREE = 4                                  # judge_run's surfaces (carte_verite default degree)
STANDARD_SOURCE = STUDY1 / "carte_lot_F"    # judge_run's default --seed-from (profile_v5 records)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_record(source: Path, map_dir: Path, new_id: str, vpp, conditions, weights) -> None:
    """The record of a section judged under another profile, its VPP re-solved at `conditions` (same surfaces)."""
    rec = pickle.loads(source.read_bytes())
    if rec["degree"] != DEGREE or not np.allclose(rec["box"], vpp.box):
        raise SystemExit(f"{source}: degree {rec['degree']} / box {rec['box']} differ from the judge's")
    rec["id"] = new_id
    for info in rec["levels"].values():
        info.pop("states", None)
        if info.get("surface") is not None and info["surface"]["coefficients"] is not None:
            info["status"] = "ok"           # a former "vpp error" is solved again
            info.pop("error", None)
    tm = cv.TruthMap(map_dir, None, lambda c: vpp.solve_coefficients([c])[0], vpp.box, DEGREE, conditions,
                     weights, rec["scores"], None)
    tm.finish(rec)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--profile", required=True, help="operating profile JSON (relative to cosa/ or absolute)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hours", type=float, default=3.0)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    profile = (COSA / args.profile).resolve()
    stem = profile.stem
    # carte_verite reads PROFILE in its main() only, in this process; its code workers never read it
    cv.PROFILE = profile
    from src.operating_profile import OperatingProfile  # noqa: PLC0415
    nodes = OperatingProfile.from_json(str(profile)).nodes()
    conditions = [(float(n["twa"]), float(n["tws"])) for n in nodes]
    weights = np.array([n["weight"] for n in nodes], dtype=float)
    config = read_json(run / "config.json")
    if not np.allclose(np.array(config["conditions"], dtype=float), np.array(conditions)):
        raise SystemExit(f"{run.name} was searched on other conditions than {profile.name}")

    ref_map, run_map = HERE / "maps" / stem, run / "results" / f"judge_map_{stem}"
    (ref_map / "sections").mkdir(parents=True, exist_ok=True)
    sources = {sid: STANDARD_SOURCE / "sections" / f"{sid}.pkl" for sid in ("current", "best_ref_1cond")}
    reprise = read_json(run / "results" / "reprise.json") if (run / "results" / "reprise.json").exists() else {}
    resumed = None
    if reprise.get("case") == "R" and reprise.get("seeds"):
        resume = Path(reprise["resume_from"])
        resumed = (f"{resume.name}_best", np.asarray(reprise["seeds"][0], dtype=float))
        source = resume / "results" / "judge_map" / "sections" / f"{resumed[0]}.pkl"
        if source.exists():
            if not np.allclose(pickle.loads(source.read_bytes())["scores"], resumed[1], rtol=0.0, atol=1e-9):
                raise SystemExit(f"{source}: not the resumed run's section")
            sources[resumed[0]] = source
    missing = [sid for sid, src in sources.items() if src.exists() and not (ref_map / "sections" / f"{sid}.pkl").exists()]
    if missing:
        vpp = pf.VPPSolver(ref_map / "vpp", conditions, n_workers=0)
        for sid in missing:
            resolve_record(sources[sid], ref_map, sid, vpp, conditions, weights)

    # the run's map: the known sections first (judge_run then copies nothing from --seed-from: its folder exists)
    (run_map / "sections").mkdir(parents=True, exist_ok=True)
    best = read_json(run / "results" / "best_section.json")
    final_id = f"{run.name}_best"
    for path in ref_map.glob("sections/*.pkl"):
        if path.stem in ("current", "best_ref_1cond") or (resumed and path.stem == resumed[0]):
            target = run_map / "sections" / path.name
            if not target.exists():
                shutil.copy2(path, target)
            rec = pickle.loads(path.read_bytes())
            final = run_map / "sections" / f"{final_id}.pkl"
            if not final.exists() and np.allclose(rec["scores"], best["scores"], rtol=0.0, atol=1e-9):
                rec["id"] = rec["row"]["id"] = final_id        # the final section is a known one: not computed again
                final.write_bytes(pickle.dumps(rec))
    if resumed and not (run_map / "sections" / f"{resumed[0]}.pkl").exists():   # no judged record to re-solve
        named = run / "results" / "judge_resumed_named.json"
        named.write_text(json.dumps({resumed[0]: resumed[1].tolist()}), encoding="utf-8")
        # map prefix: current, best_ref_1cond, then the named section (judge_run's rule without optima.json)
        assert not (cv.REF_RUN / "results" / "optima.json").exists()
        cv.main([str(run_map), "--named-json", str(named), "--max-sections", "3", "--workers", str(args.workers),
                 "--hours", str(args.hours)])
        shutil.copy2(run_map / "sections" / f"{resumed[0]}.pkl", ref_map / "sections" / f"{resumed[0]}.pkl")

    judge_run.main([str(run), "--map", str(run_map), "--seed-from", str(ref_map), "--workers", str(args.workers),
                    "--hours", str(args.hours)])

    for path in run_map.glob("sections/*.pkl"):           # no record of another profile in the map
        rec = pickle.loads(path.read_bytes())
        if not np.allclose(np.array(rec["conditions"], dtype=float), np.array(conditions)):
            raise SystemExit(f"{path}: solved at other conditions than {profile.name}")
    print(f"speeds: {run / 'results' / 'judge.txt'} (final section); {run_map / 'carte.csv'} (rows: current, "
          f"{final_id}" + (f", {resumed[0]}" if resumed else "") + ")", flush=True)


if __name__ == "__main__":
    main()
