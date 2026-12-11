"""
Cpmin and cavitation margin of the sections of a finished run at its VPP states (Adrian, 26/11/2026).

For every section of results/profile_<profile>.csv (its own VPP equilibria: attitude, speed) the AVL x XFOIL level of
bdfoil_v1 is run at the TRUE speed of the state (not the fixed 8.49 m/s of the surrogate codes), rigid and with the
iterative FSI of bdfoil_v1 (structure block of Antoine's case cfoil_r9800_fsi.json: composite section, stiffness of
THIS section by bdStructure). Kept per strip: s, z, cl, Re, Cpmin (XFOIL polar at its cl and Re) and sigma
(bdfoil_v1: (p_atm + rho g h - p_v) / q, h = free_surface_height - z of the quarter chord). Margin = sigma + Cpmin
(< 0: cavitation). Transition of the run (VPP_FOIL_XTR), and Adrian's fallback: a state whose XFOIL polars fail at
3 % is run again at 5 % (FoilCodes._needs_fallback rule).

Run (.venv-mds): python scripts/cpmin_eval.py <run folder> [workers]
Output: <run>/cpmin_eval/results.jsonl (one line per section x state), stiffness.json, log.txt.
"""
import copy
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("VPP_FOIL_XTR", "0.03,0.03")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VPP_DIR = Path(__file__).resolve().parents[1]
CODE_ADRI = VPP_DIR.parents[1]
for p in (VPP_DIR, CODE_ADRI / "bdToolbox"):       # bdStructure is cloned in Code-Adri/bdToolbox (18/11)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FSI_CASE = CODE_ADRI / "bdfoil_v1" / "cases" / "cfoil_r9800_fsi.json"
XTR_FALLBACK = [0.05, 0.05]
_W = {}


def _init(work_dir):
    import psutil  # noqa: PLC0415
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    _W["codes"] = FoilCodes(work_dir, levels=[CODE_LEVELS["nf_llt"][0], CODE_LEVELS["avl"][0]])
    _W["work"] = Path(work_dir)


def _session(folder: Path, speed: float, xtr):
    """bdfoil_v1 Session of the AVL x XFOIL level with the FSI structure, coupling at this speed, polars at xtr."""
    backend = _W["codes"].simulator.backends[1]
    if backend.cache_dir is not None:
        os.environ["BDFOIL_V1_CACHE"] = str(backend.cache_dir.resolve())
    case = copy.deepcopy(backend.case)
    case["structure"] = copy.deepcopy(json.loads(FSI_CASE.read_text(encoding="utf-8"))["structure"])
    case["solver"]["avl"]["coupling_speed"] = float(speed)
    case["polars"]["xtr"] = [float(v) for v in xtr]
    case["attitudes"] = {"list": [{"cant": 0.0, "rake": 0.0, "yaw": 0.0, "sink": 0.0, "speed": float(speed)}]}
    case["appendage"]["planform"].update({"csv": str(folder / "planform.csv"), "section_dirs": [str(folder)]})
    study = backend.package.study.from_dict(case, base_dir=folder)
    return backend.package.session.Session(study)


def _strips(result) -> dict:
    t = result.strips
    width = t["width [m]"].to_numpy(dtype=float)
    out = {"s": (np.cumsum(width) - 0.5 * width).tolist()}
    for key, col in (("z", "z [m]"), ("cl", "cl [-]"), ("Re", "Re [-]"), ("cpmin", "Cpmin [-]"),
                     ("sigma", "sigma [-]")):
        out[key] = t[col].astype(float).tolist()
    return out


def _is_xfoil(error: str) -> bool:
    return "XFOIL" in error or "Polar" in error


def _one(task):
    name, weights, state = task
    from pipelines.bdtoolbox_foil.geometry import write_xf  # noqa: PLC0415
    from pipelines.bdtoolbox_foil.planform import write_planform_csv  # noqa: PLC0415
    codes = _W["codes"]
    folder = _W["work"].parents[1] / "cpmin_eval" / "sections" / name
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "planform.csv").exists():
        xf = write_xf(codes.section(np.asarray(weights)), folder)
        write_planform_csv(codes.simulator.stations, xf.name, folder / "planform.csv")
    speed = float(state["speed_kt"]) * 0.514444
    row = {"section": name, **{k: state[k] for k in ("mode", "twa", "tws", "weight", "speed_kt", "cant_eff",
                                                    "rake_eff", "yaw_eff")}}
    t0 = time.perf_counter()
    errors = []
    for xtr in (codes.flow["xtr"], XTR_FALLBACK):
        try:
            session = _session(folder, speed, xtr)
            att = session.attitudes[0].__class__(cant=float(state["cant_eff"]), rake=float(state["rake_eff"]),
                                                 yaw=float(state["yaw_eff"]), sink=0.0, speed=speed)
            rigid = session.evaluate(att)
            if not rigid.ok:
                raise RuntimeError(f"rigid: {rigid.error}")
            fsi = session.evaluate_fsi(att)
            row.update({"xtr": list(xtr), "rigid": {"cpmin_p20": float(rigid.values["Cpmin [-]"]), **_strips(rigid)},
                        "fsi_status": fsi.status, "fsi_error": fsi.error,
                        "tip_deflection_m": float(fsi.indicators.get("tip deflection [m]", np.nan)),
                        "tip_twist_deg": float(fsi.indicators.get("tip twist [deg]", np.nan))})
            if fsi.case is not None and fsi.case.strips is not None:
                row["fsi"] = {"cpmin_p20": float(fsi.case.values["Cpmin [-]"]), **_strips(fsi.case)}
            if "stiffness" not in _W.setdefault("done", {}).get(name, {}):
                st = session.fsi_setup().stiffness
                mid = st[len(st) // 2]
                _W["done"][name] = {"stiffness": {k: float(getattr(mid, k)) for k in ("EI1", "EI2", "GJ", "EA")
                                                  if hasattr(mid, k)}}
                row["stiffness_mid_station"] = _W["done"][name]["stiffness"]
            row["errors"] = errors
            row["seconds"] = time.perf_counter() - t0
            return row
        except Exception as error:  # noqa: BLE001
            msg = f"{type(error).__name__}: {error}"[:400]
            errors.append({"xtr": list(xtr), "error": msg})
            if not _is_xfoil(msg):
                break
    row.update({"errors": errors, "seconds": time.perf_counter() - t0, "trace": traceback.format_exc()[-800:]})
    return row


def main():
    run = Path(sys.argv[1]).resolve()
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out = run / "cpmin_eval"
    out.mkdir(exist_ok=True)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    profile = config.get("profile") or ["profiles/profile_v2.json"]
    profile = Path(profile[0] if isinstance(profile, list) else profile).stem
    states = pd.read_csv(run / "results" / f"profile_{profile}.csv")
    states = states[states["success"].astype(bool)]
    sections = {}
    best = json.loads((run / "results" / "best_section.json").read_text(encoding="utf-8"))
    sections["best"] = best["kulfan_upper"] + best["kulfan_lower"]
    from src.section_domain import load_search_space  # noqa: PLC0415
    family, _, _ = load_search_space(VPP_DIR / config["search_box"], int(config["k"]))
    sections["current_section"] = np.asarray(family.domain.reference).tolist()
    for c in config.get("compare") or []:
        b = json.loads((VPP_DIR / c).read_text(encoding="utf-8"))
        sections["best_" + Path(c).parents[1].name] = b["kulfan_upper"] + b["kulfan_lower"]
    tasks = [(name, w, r) for name, w in sections.items() for r in states[states["section"] == name].to_dict("records")]
    if len(sys.argv) > 3:                       # smoke: the first n states of each section
        n = int(sys.argv[3])
        tasks = [t for name in sections for t in [t for t in tasks if t[0] == name][:n]]
        out = out / "smoke"
        out.mkdir(exist_ok=True)
    log = (out / "log.txt").open("a", encoding="utf-8")
    log.write(f"{time.ctime()}: {len(tasks)} states, sections {list(sections)}, workers {workers}\n")
    log.flush()
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(run / "data" / "codes"),)) as pool, \
            (out / "results.jsonl").open("a", encoding="utf-8") as f:
        futures = [pool.submit(_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            log.write(f"[{(time.time() - t0) / 60:6.1f} min] {i}/{len(tasks)} {row['section']} {row['twa']:.0f}/"
                      f"{row['tws']:.0f} {row.get('fsi_status', 'FAILED')} xtr {row.get('xtr')} "
                      f"{row['seconds']:.0f} s {row['errors'][-1]['error'][:120] if row['errors'] else ''}\n")
            log.flush()
    log.write(f"{time.ctime()}: done in {(time.time() - t0) / 60:.1f} min\n")


if __name__ == "__main__":
    main()
