"""Reference FSI states of step 2 (option A): the finite differences of fd_chain.py and the check of bdfoil_v1's
Session.fsi_sensitivity (checks/check_bdfoil_entry.py); the fsiad port they first served now lives in bdfoil_v1.sensitivity.

One state = bdfoil_v1's FSI loop (bdfoil_v1 fsi.coupling.evaluate, unchanged) with the NP-LLT x NeuralFoil aero of step 1
(results/lhs_run/fsi_npllt_check.py: foil through the hull wall, fixed resample count), converged with TIGHT tolerances
(FSI tol_u = tol_theta = 1e-11, tol_f = 1e-9; Newton of the NP-LLT 1e-13), then one more iteration done here at the final
displacement u with every intermediate object kept. Nothing of bdfoil_v1 or bdStructure is modified.

    from reference import load_state, STATES
    ref = load_state(32.0, 14.0)      # dict, cached in reference/state_<twa>_<tws>.pkl

Keys of the dict:
  twa, tws, speed [m/s], attitude, setup (FsiSetup), tables (PolarTables, one per section), npllt (NplltSettings),
  settings (bdfoil_v1 Settings of position, n_mesh fixed), post (PostOptions), refs, wall (jig stations),
  weights (16 Kulfan weights of the section), xf (path of the .xf), structure (case 'structure' block),
  u (294,) displacement at which the last aero solve is done (global DOFs, 6 per fibre node),
  planform (deformed planform), extended (through_wall(planform)), stations (positioned), geom (NplltGeometry:
  line, v_mat), raw (NplltRaw: circulation G...), case (CaseResult: values = the coefficients, strips),
  loads (StripLoads BD), body (StripLoads body frame), def_frames, def_q, p_jig, labels, tr (Transferred),
  results (bdStructure Results3D of the solve), u_next = results.u, fsi (FsiResult of the tight loop),
  fixed_point_gap = max |u_next - u|.
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LHS = HERE.parent / "results" / "lhs_run"
sys.path.insert(0, str(LHS))
import fsi_npllt_check as chk  # noqa: E402  (sets sys.path for cosa and bdToolbox, env of step 1)

CACHE = HERE / "reference"
LEG = "npllt_nf"
# states of the FD checks: low load, mid, the largest deflection/twist (7 iterations), the largest NPLLT/AVL gap
STATES = [(32.0, 14.0), (52.9004, 12.4633), (91.5022, 15.4471), (110.0, 14.0)]
MC2_WEIGHTS = np.array([0.274243, 0.28368614, 0.27462886, 0.25452283, 0.23081974, 0.21097129, 0.20242914, 0.212645,
                        -0.057965, -0.06740814, -0.05835086, -0.03824483, -0.01454174, 0.00530671, 0.01384886,
                        0.003633])
FSI_TOL = {"tol_u": 1e-11, "tol_theta": 1e-11, "tol_f": 1e-9, "max_iter": 200}
NPLLT_TOL = 1e-13


def _state_row(twa: float, tws: float) -> dict:
    rows = [json.loads(line) for line in (chk.OUT / "results.jsonl").open(encoding="utf-8")]
    hit = [r for r in rows if r["leg"] == LEG and abs(r["twa"] - twa) < 1e-3 and abs(r["tws"] - tws) < 1e-3]
    if len(hit) != 1:
        raise KeyError(f"state {twa}/{tws}: {len(hit)} rows of leg {LEG} in step 1")
    return hit[0]


def aero_factory(session, setup, attitude, tables, keep: dict, npllt=None):
    """chk.npllt_aero with the internals of the last call kept in ``keep`` (and an optional NplltSettings)."""
    import time  # noqa: PLC0415
    from bdfoil_v1 import campaign, geometry  # noqa: PLC0415
    from bdfoil_v1.fsi import coupling, transfer as trf  # noqa: PLC0415
    nb = campaign._npllt_backend()                                         # noqa: SLF001
    npllt = npllt or session.npllt
    settings = campaign._npllt_mesh(session.settings, npllt)              # noqa: SLF001
    settings = dataclasses.replace(settings, n_mesh=settings.resolved_n_mesh(len(setup.planform.x)))
    post, refs = session.post, setup.refs
    speed = float(attitude.speed)
    q = 0.5 * post.fluid.rho * speed ** 2
    wall = geometry.position(setup.planform, attitude, settings)
    keep.update(settings=settings, post=post, refs=refs, wall=wall, npllt=npllt, q=q)

    def aero(planform):
        t0 = time.perf_counter()
        extended = chk.through_wall(planform)
        stations = geometry.position(extended, attitude, settings)
        assert stations.z[0] == 0.0, "the deformed root on the wall"
        geom = nb.geometry(stations, npllt, zsym=settings.zsym)
        raw = nb.solve(geom, tables, refs, speed=speed, fluid=post.fluid, settings=npllt)
        case = campaign.postprocess(planform, campaign.GeometricSolve(stations=stations, raw=raw), tables, refs,
                                    attitude, settings, post=post, wall_stations=wall)
        loads = trf.strip_loads(raw.strips, case.strips, q)
        keep.update(planform=planform, extended=extended, stations=stations, geom=geom, raw=raw, case=case,
                    loads=loads)
        return coupling.AeroLoads(loads=loads, case=case, raw=None, stations=stations,
                                  seconds=time.perf_counter() - t0,
                                  nearfield=trf.nearfield_gap(loads, raw.ft, float(stations.zref)))
    return aero


def transfer_step(setup, attitude, keep: dict, u: np.ndarray) -> np.ndarray:
    """One structural half-iteration of coupling.evaluate at the aero kept in ``keep`` (solved at displacement u)."""
    from bdfoil_v1.fsi import bdstructure as bds, interface as itf, transfer as trf  # noqa: PLC0415
    planform = keep["planform"]
    body = trf.to_body(keep["loads"], attitude)
    le_k = np.column_stack([planform.x, planform.y, planform.z])
    def_frames = itf.section_frames(setup.frames.S, le_k, planform.twist)
    def_q = itf.c4_line(le_k, planform.c, def_frames.chat)
    p_jig, labels, _ = itf.pull_back(body.P, setup.jig_q, setup.frames, def_q, def_frames)
    tr = trf.transfer(setup.fibre, p_jig, body.F, body.M)
    results = bds.solve(setup.system, bds.load_set(setup.fibre, tr))
    keep.update(u=u, body=body, def_frames=def_frames, def_q=def_q, p_jig=p_jig, labels=labels, tr=tr,
                results=results, u_next=np.asarray(results.u, float))
    return keep["u_next"]


def build_state(twa: float, tws: float) -> dict:
    if "codes" not in chk._W:                                              # noqa: SLF001
        chk._init()                                                        # noqa: SLF001  (puts bdfoil_v1 on the path)
    from bdfoil_v1 import campaign  # noqa: PLC0415
    from bdfoil_v1.fsi import coupling, interface as itf  # noqa: PLC0415
    row = _state_row(twa, tws)
    speed = float(row["speed_kt"]) * 0.514444
    session = chk._session(LEG, speed)                                     # noqa: SLF001
    att = session.attitudes[0].__class__(cant=float(row["cant_eff"]), rake=float(row["rake_eff"]),
                                         yaw=float(row["yaw_eff"]), sink=0.0, speed=speed)
    tables, _ = campaign.polar_tables_for(
        session.planform, session.polar_spec, session._polar_attitudes([att]), session.settings,   # noqa: SLF001
        session.fluid, per_decade=session.study.polars.re_per_decade, timeout=session.study.polars.timeout,
        provider=session.study.polars.provider)
    setup = chk._session("avl_xfoil", speed).fsi_setup()                   # noqa: SLF001
    tight = dataclasses.replace(setup, params=dataclasses.replace(setup.params, **FSI_TOL))
    npllt = dataclasses.replace(session.npllt, tolerance=NPLLT_TOL)
    keep: dict = {}
    fsi = coupling.evaluate(tight, att, aero=aero_factory(session, setup, att, tables, keep, npllt=npllt))
    if fsi.status != "converged":
        raise RuntimeError(f"{twa}/{tws}: tight FSI {fsi.status} after {fsi.n_iter} iterations ({fsi.error})")
    u = np.asarray(fsi.u, float)
    planform, _ = itf.deform_planform(setup.planform, setup.frames, setup.sc, setup.fibre, u, loc=setup.sc_loc)
    aero_factory(session, setup, att, tables, keep, npllt=npllt)(planform)
    u_next = transfer_step(setup, att, keep, u)
    xf = next((chk.OUT / "section").glob("*.xf"))
    keep.update(twa=twa, tws=tws, speed=speed, attitude=att, setup=setup, tables=tables, weights=MC2_WEIGHTS.copy(),
                xf=xf, structure=chk._W["structure"], fsi=fsi,                # noqa: SLF001
                fixed_point_gap=float(np.abs(u_next - u).max()))
    return keep


def load_state(twa: float, tws: float, rebuild: bool = False) -> dict:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"state_{twa:g}_{tws:g}.pkl"
    if "codes" not in chk._W:                                              # noqa: SLF001
        chk._init()                                                        # noqa: SLF001  (bdfoil_v1 on sys.path)
    if path.exists() and not rebuild:
        with path.open("rb") as f:
            return pickle.load(f)
    state = build_state(twa, tws)
    with path.open("wb") as f:
        pickle.dump(state, f)
    return state


if __name__ == "__main__":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)     # below normal, shared machine
    for twa, tws in STATES[: int(sys.argv[1]) if len(sys.argv) > 1 else None]:
        s = load_state(twa, tws, rebuild=True)
        print(f"{twa}/{tws}: FSI {s['fsi'].status} in {s['fsi'].n_iter} it, fixed-point gap {s['fixed_point_gap']:.2e} m, "
              f"NPLLT residual {s['raw'].circulation.residual_max:.1e}, Cy {s['case'].values['Cy [-]']:.6f}", flush=True)
