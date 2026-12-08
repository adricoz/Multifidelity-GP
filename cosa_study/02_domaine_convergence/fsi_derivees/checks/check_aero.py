"""fsiad.aero (module 1) against bdfoil_v1's NP-LLT chain (reference.aero_factory, without a session).

1. Values at the reference state: R, Y (case.values), Ps/F/M (loads), the intermediates (stations, influence matrix,
   alpha, cl), and the same outputs with bdfoil_v1's own lifting line fed to the post-velocity piece (isolates the port of
   everything after the geometry from the round-off of the geometry, which the tip panels amplify).
2. Total derivatives dY = Y_x - Y_G R_G^-1 R_x (same for Ps, F, M) along random directions in (le, twist) and in P
   against central finite differences of the full reference chain solved to 1e-13.

python checks/check_aero.py [all]        default states (32, 14) and (91.5022, 15.4471); `all`: reference.STATES
Writes checks/results/aero.json.
"""
import ctypes
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)          # shared machine: below normal
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import casadi as ca  # noqa: E402
import numpy as np  # noqa: E402
import reference  # noqa: E402

KEYS = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]"]
OUT = HERE / "checks" / "results" / "aero.json"
STEPS = [4e-6, 2e-6, 1e-6, 5e-7, 2.5e-7, 1.2e-7]      # le [m]; the twist [deg] moves 100 times more
STEPS_P = [1e-3, 1e-4, 1e-5]
TWIST_SCALE = 100.0


def rel(a, b):
    """max |a - b| / max |b| (the magnitude of the compared quantity)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def reference_chain(ref, le, twist, P=None):
    """bdfoil_v1's NP-LLT chain at a deformed planform (reference.aero_factory without a session)."""
    from bdfoil_v1 import campaign, geometry  # noqa: PLC0415
    from bdfoil_v1.fsi import transfer as trf  # noqa: PLC0415
    from fsiad import polars  # noqa: PLC0415
    chk = reference.chk
    nb = campaign._npllt_backend()                                                  # noqa: SLF001
    pf = dataclasses.replace(ref["planform"], x=le[:, 0], y=le[:, 1], z=le[:, 2], twist=twist.ravel())
    tables = ref["tables"] if P is None else polars.replaced(ref["tables"], np.asarray(P).ravel())
    stations = geometry.position(chk.through_wall(pf), ref["attitude"], ref["settings"])
    raw = nb.solve(nb.geometry(stations, ref["npllt"], zsym=ref["settings"].zsym), tables, ref["refs"],
                   speed=ref["speed"], fluid=ref["post"].fluid, settings=ref["npllt"])
    case = campaign.postprocess(pf, campaign.GeometricSolve(stations=stations, raw=raw), tables, ref["refs"],
                                ref["attitude"], ref["settings"], post=ref["post"], wall_stations=ref["wall"])
    loads = trf.strip_loads(raw.strips, case.strips, ref["q"])
    return {"Y": np.array([case.values[k] for k in KEYS]), "Ps": loads.P, "F": loads.F, "M": loads.M,
            "G": raw.circulation.G, "converged": raw.circulation.converged, "raw": raw, "pf": pf, "tables": tables}


def check_values(ref, model, f, dbg, x, rec):
    out = f(x["le"], x["twist"], x["G"], x["P"])
    R, Y, Ps, F, M = (np.array(o) for o in out)
    loads, case = ref["loads"], ref["case"]
    circ, geom, stn = ref["raw"].circulation, ref["geom"], ref["stations"]
    scale_cl = float(np.abs(circ.cl).max())
    v = {"R_abs_max": float(np.abs(R).max()), "R_rel_to_max_cl": float(np.abs(R).max() / scale_cl),
         "ref_residual_max_reference": float(circ.residual_max)}
    v["Y_rel"] = rel(Y.ravel(), [case.values[k] for k in KEYS])
    v["Y_abs"] = float(np.abs(Y.ravel() - [case.values[k] for k in KEYS]).max())
    v["Ps_rel"], v["F_rel"], v["M_rel"] = rel(Ps, loads.P), rel(F, loads.F), rel(M, loads.M)
    d = dbg(x["le"], x["twist"], x["G"], x["P"])
    o = {n: np.array(d[i]) for i, n in enumerate(dbg.name_out())}
    v["stations_rel"] = {k: rel(o["st_" + k].ravel(), getattr(stn, k)) for k in ("s", "x", "y", "z", "c", "ainc")}
    v["stations_abs"] = {k: float(np.abs(o["st_" + k].ravel() - getattr(stn, k)).max())
                         for k in ("s", "x", "y", "z", "c", "ainc")}
    v["nodes_abs"] = float(np.abs(o["nodes"] - geom.line.nodes).max())
    v["cps_abs"] = float(np.abs(o["cps"] - geom.line.control_points).max())
    vmat = np.stack([o["vx"], o["vy"], o["vz"]], axis=2)
    v["v_mat_rel_max"] = rel(vmat, geom.v_mat)
    v["alpha_rel"] = rel(o["alpha"].ravel(), circ.alpha)
    v["cl_rel"] = rel(o["cl"].ravel(), circ.cl)
    v["re_rel"] = rel(o["re"].ravel(), circ.re)
    # post-geometry piece on bdfoil_v1's own lifting line and influence matrix
    tail = model._build()["tail_fn"]                                                # noqa: SLF001
    outs = tail(*model.line_arguments(geom.line, geom.v_mat, x["G"], x["P"]))
    names = tail.name_out()
    t = {n: np.array(outs[i]) for i, n in enumerate(names)}
    v["tail_on_reference_geometry"] = {
        "R_abs_max": float(np.abs(t["R"]).max()), "alpha_rel": rel(t["alpha"].ravel(), circ.alpha),
        "cl_rel": rel(t["cl"].ravel(), circ.cl), "Y_rel": rel(t["Y"].ravel(), [case.values[k] for k in KEYS]),
        "Y_abs": float(np.abs(t["Y"].ravel() - [case.values[k] for k in KEYS]).max()),
        "Ps_rel": rel(t["Ps"], loads.P), "F_rel": rel(t["F"], loads.F), "M_rel": rel(t["M"], loads.M)}
    # bdfoil_v1's own residual at its G (kernels.induced_state + section_lift), the scale of R
    from bdfoil_v1.solvers.npllt import kernels, solver as nsolver  # noqa: PLC0415
    line = geom.line
    w, vn, va, alpha = kernels.induced_state(line.n, np.array([1.0, 0, 0]), geom.v_mat, circ.G, line.zeta, line.u_n,
                                             line.u_a)
    cl, *_ = nsolver.section_lift(ref["tables"], line.section_idx, alpha, circ.re)
    r_ant = 2.0 * np.linalg.norm(w, axis=1) * circ.G - cl
    v["R_reference_abs_max"] = float(np.abs(r_ant).max())
    # bdfoil_v1's own code with 1e-15 absolute noise on the nodes and control points: the conditioning of R (tip panels
    # are ~4e-4 m wide on coordinates of ~3 m), i.e. the floor of any reimplementation of the geometry
    noise = {}
    for amp in (1e-16, 1e-15):
        r2 = []
        for seed in range(5):
            g = np.random.default_rng(seed)
            v2 = kernels.velocity_matrix(line.nodes + amp * g.standard_normal(line.nodes.shape),
                                         line.control_points + amp * g.standard_normal(line.control_points.shape),
                                         np.array([1.0, 0.0, 0.0]), line.c_bar, zsym=geom.zsym, z_surface=0.0)
            w2, _, _, al2 = kernels.induced_state(line.n, np.array([1.0, 0, 0]), v2, circ.G, line.zeta, line.u_n,
                                                  line.u_a)
            cl2, *_ = nsolver.section_lift(ref["tables"], line.section_idx, al2, circ.re)
            r2.append(float(np.abs(2.0 * np.linalg.norm(w2, axis=1) * circ.G - cl2).max()))
        noise[f"{amp:g}"] = {"R_abs_max_min": min(r2), "R_abs_max_max": max(r2)}
    v["reference_R_under_geometry_noise"] = noise
    rec["values"] = v
    return v


def signature_at(ref, a, AeroModel):
    """Decision signature of the model built at the state of a reference solve ``a`` (None: a frozen test is false)."""
    ref2 = {**ref, "planform": a["pf"], "raw": a["raw"], "tables": a["tables"]}
    try:
        return AeroModel(ref2).signature()
    except NotImplementedError:
        return None


def same(a, b):
    return a is not None and a.shape == b.shape and bool(np.all(a == b))


def check_derivs(ref, model, x, rec, rng, dirs=("mixed_1", "mixed_2", "le_only", "twist_only"), n_p=3):
    from fsiad.aero import AeroModel  # noqa: PLC0415
    t0 = time.perf_counter()
    jf = model.jacobian_function()
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    J_le, J_tw, J_G, J_P = (np.array(j) for j in jf(x["le"], x["twist"], x["G"], x["P"]))
    t_eval = time.perf_counter() - t0
    t0 = time.perf_counter()
    jf(x["le"], x["twist"], x["G"], x["P"])
    t_eval2 = time.perf_counter() - t0
    rec["times"].update({"jacobian_function_build_s": t_build, "jacobian_first_eval_s": t_eval,
                         "jacobian_second_eval_s": t_eval2})
    sp = model.split_jacobian
    n = model.n_p
    Jx = np.hstack([J_le, J_tw])                          # columns: vec(le) column-major, then twist
    RG = sp(J_G)["R"]
    rec["cond_R_G"] = float(np.linalg.cond(RG))
    n_st = len(ref["planform"].x)
    sig0 = model.signature()
    rec["signature_length"] = int(sig0.size)
    outs = ("Y", "Ps", "F", "M")

    def total(dx, dP):
        """AD total derivative along (dx, dP): dG = -R_G^-1 (R_x dx + R_P dP) closes the NP-LLT solve."""
        rx = sp(Jx)["R"] @ dx + sp(J_P)["R"] @ dP
        dG = -np.linalg.solve(RG, rx)
        return {k: sp(Jx)[k] @ dx + sp(J_P)[k] @ dP + sp(J_G)[k] @ dG for k in outs}

    def shape(k, v):
        return v if k == "Y" else v.reshape(3, n).T      # column-major vec of an (n, 3) array

    def run(name, d_le, d_tw, dP, steps, ad):
        """Central differences of bdfoil_v1's chain at each step, with the check that no frozen decision changed."""
        per_h, fds = {}, {}
        for h in steps:
            pts = []
            for sgn in (1.0, -1.0):
                a = reference_chain(ref, x["le"] + sgn * h * d_le, x["twist"] + sgn * h * d_tw,
                            None if dP is None else x["P"].ravel() + sgn * h * dP)
                assert a["converged"]
                pts.append((a, same(signature_at(ref, a, AeroModel), sig0)))
            fd = {k: (pts[0][0][k] - pts[1][0][k]) / (2 * h) for k in outs}
            valid = pts[0][1] and pts[1][1]
            fds[h] = (fd, valid)
            per_h[f"{h:g}"] = {"same_decisions": bool(valid), **{k: rel(shape(k, ad[k]), fd[k]) for k in outs}}
        good = [h for h in steps if fds[h][1]]
        best = {}
        pairs = {}
        for h1, h2 in zip(good[:-1], good[1:]):         # Richardson on consecutive valid steps (error ~ h^2)
            r = (h1 / h2) ** 2
            rich = {k: (r * fds[h2][0][k] - fds[h1][0][k]) / (r - 1.0) for k in outs}
            pairs[f"{h1:g},{h2:g}"] = {k: rel(shape(k, ad[k]), rich[k]) for k in outs}
        if pairs:
            best["richardson_pairs"] = pairs
            best["richardson_best"] = {k: min(p_[k] for p_ in pairs.values()) for k in outs}
        if good:
            best["smallest_valid_step"] = good[-1]
            best["smallest_valid_plain"] = {k: per_h[f"{good[-1]:g}"][k] for k in outs}
        return {"direction": name, "ad_norm": {k: float(np.abs(ad[k]).max()) for k in outs}, "steps": per_h,
                "best": best}

    results = []
    for name in dirs:
        d_le, d_tw = rng.normal(size=(n_st, 3)), rng.normal(size=(n_st, 1))
        if name == "le_only":
            d_tw[:] = 0.0
        if name == "twist_only":
            d_le[:] = 0.0
        sc = max(np.abs(d_le).max(), np.abs(d_tw).max())
        d_le, d_tw = d_le / sc, d_tw / sc * TWIST_SCALE
        dx = np.concatenate([d_le.reshape(-1, order="F"), d_tw.ravel()])
        ad = total(dx, np.zeros(model.n_pol))
        results.append(run(name, d_le, d_tw, None, STEPS, ad))
    rec["derivatives_x"] = results
    resP = []
    zle, ztw = np.zeros((n_st, 3)), np.zeros((n_st, 1))
    for i in range(n_p):
        dP = rng.normal(size=model.n_pol)
        ad = total(np.zeros(3 * n_st + n_st), dP)
        resP.append(run(f"P_{i + 1}", zle, ztw, dP, STEPS_P, ad))
    rec["derivatives_P"] = resP


def freeze_summary(model):
    fz = model.fz
    return {"ends": fz.ends, "trim_crossing_segment": fz.k_cross, "kept_stations": len(fz.keep),
            "waterline_index": fz.idx_wl, "anchor_alloc": fz.alloc.tolist(), "n_resampled": len(fz.s_new),
            "z_snapped_stations": np.flatnonzero(fz.z_snap).tolist(), "end_node_snaps": fz.node_snap,
            "chord_factor_segments_none": int(sum(j is None for j in fz.chord_j)),
            "n_panels": model.n_p, "n_polar_cells": model.n_pol,
            "panels_beyond_branch": int(model.circ.alpha_clamped.sum()),
            "panels_re_clamped": int(model.circ.re_clamped.sum()), "wave_drag": bool(model.post.wave_drag)}


def make_variant(ref, name):
    """Reference dict with one branch of the port exercised that the reference states do not reach (wave drag on, Reynolds
    numbers outside the polar nodes on either side, a one-node polar table); bdfoil_v1's chain is re-solved there."""
    from bdfoil_v1 import polartable as pt  # noqa: PLC0415
    r = dict(ref)
    att = ref["attitude"]
    if name == "wave_drag":
        r["post"] = dataclasses.replace(ref["post"], wave_drag=True)
    elif name in ("speed_3", "speed_9"):
        v = {"speed_3": 3.0, "speed_9": 9.0}[name]
        r.update(attitude=dataclasses.replace(att, speed=v), speed=v, q=0.5 * ref["post"].fluid.rho * v * v)
    elif name == "single_node":
        r["tables"] = [pt.PolarTable(t.section, t.re[:1], t.polars[:1]) for t in ref["tables"]]
    else:
        raise KeyError(name)
    pf = ref["planform"]
    a = reference_chain(r, np.column_stack([pf.x, pf.y, pf.z]), np.asarray(pf.twist).reshape(-1, 1))
    r["raw"] = a["raw"]
    return r, a


def check_variant(ref, name, rng):
    from fsiad.aero import AeroModel  # noqa: PLC0415
    r, a = make_variant(ref, name)
    model = AeroModel(r)
    f = model.function()
    x = model.reference_inputs()
    R, Y, Ps, F, M = (np.array(o) for o in f(x["le"], x["twist"], x["G"], x["P"]))
    circ = r["raw"].circulation
    rec = {"times": {}, "frozen": freeze_summary(model),
           "values": {"R_abs_max": float(np.abs(R).max()), "Y_rel": rel(Y.ravel(), a["Y"]), "Ps_rel": rel(Ps, a["Ps"]),
                      "F_rel": rel(F, a["F"]), "M_rel": rel(M, a["M"]),
                      "panels_re_clamped": int(circ.re_clamped.sum()), "panels_beyond_branch": int(circ.alpha_clamped.sum())}}
    check_derivs(r, model, x, rec, rng, dirs=("mixed_1",), n_p=1)
    return rec


def show(rec):
    for r in rec["derivatives_x"] + rec["derivatives_P"]:
        print(r["direction"], "AD norms", {k: f"{v:.3g}" for k, v in r["ad_norm"].items()})
        print("   best", json.dumps(r["best"].get("richardson_best")), "smallest valid step", r["best"].get("smallest_valid_step"),
              json.dumps(r["best"].get("smallest_valid_plain")))
        for h, e in r["steps"].items():
            print(f"   h={h:>8s} same={e['same_decisions']!s:5s} " + " ".join(f"{k}:{e[k]:.1e}" for k in ("Y", "Ps", "F", "M")))


def main():
    from fsiad.aero import AeroModel  # noqa: PLC0415  (after load_state: bdfoil_v1 is on the path)
    states = reference.STATES if "all" in sys.argv[1:] else [(32.0, 14.0), (91.5022, 15.4471)]
    results = {}
    for twa, tws in states:
        key = f"{twa:g}_{tws:g}"
        ref = reference.load_state(twa, tws)
        rec = {"times": {}}
        t0 = time.perf_counter()
        model = AeroModel(ref)
        rec["times"]["model_freeze_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        f = model.function()
        dbg = model.debug_function()
        rec["times"]["function_build_s"] = time.perf_counter() - t0
        x = model.reference_inputs()
        t0 = time.perf_counter()
        f(x["le"], x["twist"], x["G"], x["P"])
        rec["times"]["first_eval_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(20):
            f(x["le"], x["twist"], x["G"], x["P"])
        rec["times"]["eval_s"] = (time.perf_counter() - t0) / 20
        t0 = time.perf_counter()
        reference_chain(ref, x["le"], x["twist"])
        rec["times"]["reference_solve_s"] = time.perf_counter() - t0
        rec["frozen"] = freeze_summary(model)
        v = check_values(ref, model, f, dbg, x, rec)
        print(f"== state {key}  frozen: {rec['frozen']}")
        print("values:", json.dumps({k: v[k] for k in v if not isinstance(v[k], dict)}, indent=1))
        print("  stations rel", v["stations_rel"])
        print("  tail on the bdfoil_v1 geometry", v["tail_on_reference_geometry"])
        print("  bdfoil_v1 R under geometry noise", v["reference_R_under_geometry_noise"])
        check_derivs(ref, model, x, rec, np.random.default_rng(1234))
        show(rec)
        print("times", rec["times"], "cond(R_G)", rec["cond_R_G"], flush=True)
        results[key] = rec
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    ref = reference.load_state(*states[0])
    results["variants_" + f"{states[0][0]:g}_{states[0][1]:g}"] = var = {}
    for name in ("wave_drag", "speed_3", "speed_9", "single_node"):
        var[name] = rec = check_variant(ref, name, np.random.default_rng(99))
        print(f"== variant {name}: frozen {rec['frozen']}")
        print("   values", rec["values"])
        show(rec)
        OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
