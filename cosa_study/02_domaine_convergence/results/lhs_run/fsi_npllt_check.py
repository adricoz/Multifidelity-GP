"""Step 1 of option A (FSI in the derived chain, Adrian 07/12/2026): Antoine's FSI loop of bdfoil_v1
(fsi.coupling.evaluate, unchanged) with the NP-LLT as its aero, on MC2 at its VPP states of run
2026-11-25_1957 (cpmin_eval: AVL x XFOIL, xtr 3 %, 48 states, all converged), kept at the 36 single-equilibrium
nodes of the chain's objective (no VPP here: the attitudes and speeds are fixed inputs).

Three aero legs, same structure (cfoil_r9800_fsi.json: composite section, stiffness of MC2 by bdStructure), same section
(cpmin_eval/sections/current_section), each state at its TRUE speed, rigid and FSI:
  avl_xfoil   : AVL x XFOIL with the lift coupling (session.evaluate_fsi, exactly as cpmin_eval) - the reference;
  npllt_xfoil : NP-LLT x the same XFOIL tables - the solver effect alone;
  npllt_nf    : NP-LLT x NeuralFoil xxxlarge, confidence cut off (the codes of the derived chain).
The NP-LLT aero callable is avl_aero with the AVL run replaced by campaign.run_case's NP-LLT branch (same positioning,
postprocess with the jig wall, strip loads, near-field gap); raw=None because NplltRaw has no AVL text. The deformed
foil goes through the hull wall and is cut at z = 0 (through_wall, option A of 07/12), so its root stays on the wall.
Per leg and state: the 6 bdfoil coefficients + Cpmin p20, rigid and FSI; tip deflection, tip twist, max twist,
iterations, near-field gap, seconds.

Run (.venv-mds, from anywhere): python fsi_npllt_check.py [n_states] [workers]
  n_states: the first n states by TWA/TWS (smoke), default all. Output: fsi_npllt_check/results.jsonl, log.txt.
"""
import copy
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("VPP_FOIL_XTR", "0.03,0.03")       # the transition of the 48 reference states
os.environ.setdefault("NUMBA_NUM_THREADS", "4")          # shared machine: 4 workers x 4 threads
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE_ADRI = HERE.parents[4]
VPP_DIR = CODE_ADRI / "Multifidelity-GP-Clean" / "cosa"
for p in (VPP_DIR, CODE_ADRI / "bdToolbox"):            # bdStructure is cloned in Code-Adri/bdToolbox (18/11)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
RUN = VPP_DIR / "runs" / "2026-11-25_1957_ixxv095_rigidcodes_fsi_k10"
FSI_CASE = CODE_ADRI / "bdfoil_v1" / "cases" / "cfoil_r9800_fsi.json"
OUT = HERE / "fsi_npllt_check"
LEGS = {"npllt_nf": "nf_llt", "npllt_xfoil": "xfoil_llt", "avl_xfoil": "avl"}     # leg -> foil_codes level
_W = {}


def _init():
    import psutil  # noqa: PLC0415
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    _W["codes"] = FoilCodes(OUT / "codes", levels=[CODE_LEVELS[name][0] for name in LEGS.values()])
    _W["structure"] = json.loads(FSI_CASE.read_text(encoding="utf-8"))["structure"]


def _session(leg: str, speed: float):
    """bdfoil_v1 Session of a leg (cpmin_eval._session, any level); the FSI structure on the AVL leg only: bdfoil_v1
    refuses a structure block with another solver (its own FSI loop is wired on AVL), the NP-LLT legs take the FSI
    set-up of the AVL session (it depends only on the planform and the section files, the same)."""
    backend = _W["codes"].simulator.backends[list(LEGS).index(leg)]
    if backend.cache_dir is not None:
        os.environ["BDFOIL_V1_CACHE"] = str(backend.cache_dir.resolve())
    if leg == "npllt_nf":       # the pipeline sets the NeuralFoil confidence cut per process at evaluate (0 = none)
        backend._set_neuralfoil_confidence()
        from bdfoil_v1 import neuralfoil_polars  # noqa: PLC0415
        from src.foil_codes import NEURALFOIL_MIN_CONFIDENCE  # noqa: PLC0415
        assert backend.case["polars"].get("min_confidence", neuralfoil_polars.MIN_CONFIDENCE) == NEURALFOIL_MIN_CONFIDENCE, "the chain's NeuralFoil polars (no cut)"
    case = copy.deepcopy(backend.case)
    if leg == "avl_xfoil":
        case["structure"] = copy.deepcopy(_W["structure"])
        case["solver"]["avl"]["coupling_speed"] = float(speed)
    case["polars"]["xtr"] = list(_W["codes"].flow["xtr"])
    case["attitudes"] = {"list": [{"cant": 0.0, "rake": 0.0, "yaw": 0.0, "sink": 0.0, "speed": float(speed)}]}
    folder = OUT / "section"
    case["appendage"]["planform"].update({"csv": str(folder / "planform.csv"), "section_dirs": [str(folder)]})
    return backend.package.session.Session(backend.package.study.from_dict(case, base_dir=folder))


def through_wall(planform):
    """The deformed foil continued through the hull wall, as the real one (option A, Adrian 07/12): one station
    prepended one root segment beyond the root along the root leading-edge line, chord, twist and section of the root.
    geometry.position then cuts the immersed foil at z = 0 (its free-surface trim, linear at the crossing), so the
    deformed root lies ON the wall as the rigid one and the NP-LLT applies its wall end rule. Without it, a root
    0.05 mm under the wall is a free end for the NP-LLT (line.py: root_on = root LE z == 0.0): Cy -6.5 % at 32/14."""
    import dataclasses  # noqa: PLC0415
    le0 = np.array([planform.x[0], planform.y[0], planform.z[0]])
    ext = 2.0 * le0 - np.array([planform.x[1], planform.y[1], planform.z[1]])
    keys = ("c", "twist", "section_idx", "ms", "flap_group", "flap_perc")
    return dataclasses.replace(planform, **{k: np.concatenate(([v], getattr(planform, k)))
                                            for k, v in zip("xyz", ext)},
                               **{k: np.concatenate((getattr(planform, k)[:1], getattr(planform, k))) for k in keys})


def npllt_aero(session, setup, attitude, tables):
    """coupling.avl_aero with the NP-LLT in place of AVL (module docstring), the deformed foil through the wall."""
    import dataclasses  # noqa: PLC0415
    from bdfoil_v1 import campaign, geometry  # noqa: PLC0415
    from bdfoil_v1.fsi import coupling, transfer as trf  # noqa: PLC0415
    nb = campaign._npllt_backend()
    npllt = session.npllt
    settings = campaign._npllt_mesh(session.settings, npllt)
    # the resample count of the jig, not of the planform with its extra wall station
    settings = dataclasses.replace(settings, n_mesh=settings.resolved_n_mesh(len(setup.planform.x)))
    post, refs = session.post, setup.refs
    speed = float(attitude.speed)
    q = 0.5 * post.fluid.rho * speed ** 2
    wall = geometry.position(setup.planform, attitude, settings)
    assert wall.z[0] == 0.0, "the jig root is on the wall (C-foil at the hull)"
    jig = geometry.position(through_wall(setup.planform), attitude, settings)
    for k in ("x", "y", "z", "c", "twist", "ainc"):        # undeformed: the same stations as the rigid foil
        assert np.allclose(getattr(jig, k), getattr(wall, k), rtol=0.0, atol=1e-9), f"through_wall changes {k}"

    def aero(planform):
        t0 = time.perf_counter()
        stations = geometry.position(through_wall(planform), attitude, settings)
        assert stations.z[0] == 0.0, "the deformed root on the wall"
        raw = nb.solve(nb.geometry(stations, npllt, zsym=settings.zsym), tables, refs, speed=speed, fluid=post.fluid,
                       settings=npllt)
        case = campaign.postprocess(planform, campaign.GeometricSolve(stations=stations, raw=raw), tables, refs,
                                    attitude, settings, post=post, wall_stations=wall)
        loads = trf.strip_loads(raw.strips, case.strips, q)
        return coupling.AeroLoads(loads=loads, case=case, raw=None, stations=stations,
                                  seconds=time.perf_counter() - t0,
                                  nearfield=trf.nearfield_gap(loads, raw.ft, float(stations.zref)))
    return aero


def _values(case) -> dict:
    from src.foil_codes import BDFOIL_NAMES  # noqa: PLC0415
    return {n: float(case.values[n]) for n in [*BDFOIL_NAMES, "Cpmin [-]"]}


def _one(task):
    leg, state = task
    from bdfoil_v1 import campaign  # noqa: PLC0415
    from bdfoil_v1.fsi import coupling  # noqa: PLC0415
    speed = float(state["speed_kt"]) * 0.514444
    row = {"leg": leg, **{k: state[k] for k in ("mode", "twa", "tws", "speed_kt", "cant_eff", "rake_eff", "yaw_eff")}}
    t0 = time.perf_counter()
    try:
        session = _session(leg, speed)
        att = session.attitudes[0].__class__(cant=float(state["cant_eff"]), rake=float(state["rake_eff"]),
                                             yaw=float(state["yaw_eff"]), sink=0.0, speed=speed)
        rigid = session.evaluate(att)
        if not rigid.ok:
            raise RuntimeError(f"rigid: {rigid.error}")
        if leg == "avl_xfoil":
            fsi = session.evaluate_fsi(att)
        else:
            tables, _ = campaign.polar_tables_for(
                session.planform, session.polar_spec, session._polar_attitudes([att]), session.settings,
                session.fluid, per_decade=session.study.polars.re_per_decade, timeout=session.study.polars.timeout,
                provider=session.study.polars.provider)
            if "setup" not in _W:                       # once per worker: the structure does not depend on the state
                _W["setup"] = _session("avl_xfoil", speed).fsi_setup()
            setup = _W["setup"]
            assert np.array_equal(np.c_[setup.planform.x, setup.planform.y, setup.planform.z],
                                  np.c_[session.planform.x, session.planform.y, session.planform.z]), "same jig"
            fsi = coupling.evaluate(setup, att, aero=npllt_aero(session, setup, att, tables))
        ind = fsi.indicators
        clamped = {k: {n: float((c.si or {}).get(n, np.nan)) for n in ("n alpha clamped", "n cl clamped")}
                   for k, c in (("rigid", rigid), ("fsi", fsi.case)) if c is not None}
        row.update({"rigid": _values(rigid), "clamped": clamped, "fsi_status": fsi.status, "fsi_error": fsi.error,
                    "n_iter": fsi.n_iter,
                    "fsi": None if fsi.case is None else _values(fsi.case),
                    **{k: float(ind.get(name, np.nan)) for k, name in (
                        ("tip_deflection_m", "tip deflection [m]"), ("tip_twist_deg", "tip twist [deg]"),
                        ("max_twist_deg", "max twist [deg]"), ("nearfield_gap_f", "near-field gap F [-]"),
                        ("conservation_f", "conservation F [-]"))}})
    except Exception as error:  # noqa: BLE001
        row.update({"error": f"{type(error).__name__}: {error}"[:400], "trace": traceback.format_exc()[-800:]})
    row["seconds"] = time.perf_counter() - t0
    return row


def main():
    n_states = int(sys.argv[1]) if len(sys.argv) > 1 else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    OUT.mkdir(exist_ok=True)
    if not (OUT / "section").exists():                  # copies: the old run is only read
        shutil.copytree(RUN / "cpmin_eval" / "sections" / "current_section", OUT / "section")
        shutil.copytree(RUN / "data" / "codes" / "polar_cache", OUT / "codes" / "polar_cache")
    rows = [json.loads(line) for line in (RUN / "cpmin_eval" / "results.jsonl").open(encoding="utf-8")]
    states = sorted((r for r in rows if r["section"] == "current_section"), key=lambda r: (r["twa"], r["tws"]))
    assert len(states) == 48 and all(r["fsi_status"] == "converged" for r in states), "the 48 reference states"
    # only the single-equilibrium nodes of the chain's objective (exact_ascent): a two-equilibrium node is a VPP
    # aberration, ignored (rule of 04/12)
    import pandas as pd  # noqa: PLC0415
    nodes = pd.read_csv(HERE / "profile_profile_v2_mc2.csv")
    single = pd.read_csv(HERE.parent / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
    keep = {(round(t, 3), round(s, 3)) for t, s in nodes.loc[nodes["node"].isin(single), ["twa", "tws"]].to_numpy()}
    states = [r for r in states if (round(r["twa"], 3), round(r["tws"], 3)) in keep]
    assert len(states) == 36, f"36 single-equilibrium nodes expected, got {len(states)}"
    states = states[:n_states]
    tasks = [(leg, s) for s in states for leg in LEGS]
    log = (OUT / "log.txt").open("a", encoding="utf-8")
    log.write(f"{time.ctime()}: {len(states)} states x {len(LEGS)} legs, workers {workers}\n")
    log.flush()
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init) as pool, \
            (OUT / ("results.jsonl" if n_states is None else "smoke.jsonl")).open("a", encoding="utf-8") as f:
        for i, fut in enumerate(as_completed([pool.submit(_one, t) for t in tasks]), 1):
            row = fut.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            log.write(f"[{(time.time() - t0) / 60:6.1f} min] {i}/{len(tasks)} {row['leg']:11s} {row['twa']:5.1f}/"
                      f"{row['tws']:4.1f} {row.get('fsi_status', 'FAILED'):9s} it {row.get('n_iter', '-')} "
                      f"twist {row.get('tip_twist_deg', float('nan')):+.3f} {row['seconds']:5.0f} s "
                      f"{row.get('error', '')[:120]}\n")
            log.flush()
    log.write(f"{time.ctime()}: done in {(time.time() - t0) / 60:.1f} min\n")


if __name__ == "__main__":
    main()
