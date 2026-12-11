"""fsiad.section against bdStructure section_composite (values, mesh, derivatives vs central finite differences of
bdStructure's foil_section, Kulfan map, timings). Writes checks/results/section.json.

Run (.venv-mds):  python checks/check_section.py
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

os.environ["NUMBA_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)        # below normal, shared machine
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import reference  # noqa: E402  (puts bdfoil_v1, bdStructure and cosa on sys.path)
from fsiad import section as S  # noqa: E402
from bdStructure.Code import section_composite as sc  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
CHORDS = (0.7, 0.5, 0.9)                 # the reference planform is constant-chord 0.7: two more chords
PROPS = S.PROPS


def reference_chain(profile, chord, structure, frozen_on=None):
    """bdStructure foil_section with the arguments bdfoil_v1 composite_stiffness gives it -> (props (7,), mesh).
    ``frozen_on`` = a SectionModel: bdStructure's _inner_skin is then monkeypatched (this process only) so that the
    solid columns keep the argmax sample of the reference profile (near the trailing edge the distance is a plateau
    at the 1e-19 noise level, so the numpy argmax flips under any perturbation) and every cell keeps its reference
    diagonal (near-ties): the finite differences are taken on the frozen piece, like the derivative."""
    if frozen_on is not None:
        frozen = {float(x): b[1] for x, b in zip(frozen_on.raw["xs"], frozen_on.raw["branches"]) if b[0] == "solid"}
        orig_skin, orig_mesh = sc._inner_skin, sc.structured_mesh

        def skin(x, y_lo, y_up, poly, e, n_samples=64):
            j = frozen.get(float(x))
            if j is None:
                return orig_skin(x, y_lo, y_up, poly, e, n_samples)
            ym = float(np.linspace(y_lo, y_up, n_samples + 1)[j])
            return ym, ym

        def mesh(X, Y, region=None, region_names=("section",)):
            """structured_mesh with the diagonal of every cell taken from the reference (frozen_on.short)."""
            ni, nj = X.shape[0] - 1, X.shape[1] - 1
            idx = np.arange((ni + 1) * (nj + 1)).reshape(ni + 1, nj + 1)
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            t = np.where(frozen_on.short[..., None, None], np.stack([a, b, c, a, c, d], -1).reshape(ni, nj, 2, 3),
                         np.stack([a, b, d, b, c, d], -1).reshape(ni, nj, 2, 3))
            ok = region >= 0
            return sc._clean(np.column_stack([X.ravel(), Y.ravel()]), t[ok].reshape(-1, 3),
                             np.repeat(region[ok], 2), tuple(region_names))
        sc._inner_skin, sc.structured_mesh = skin, mesh
        try:
            return reference_chain(profile, chord, structure)
        finally:
            sc._inner_skin, sc.structured_mesh = orig_skin, orig_mesh
    sec = structure["sections"]
    mats = {m["name"]: sc.SectionMaterial(m["name"], m["E"], m["G"], m["rho"]) for m in structure["materials"]}
    regions = {"skin": mats[sec["skin"]["material"]]}
    spar = None
    if sec["spar"] is not None:
        regions["spar"] = mats[sec["spar"]["material"]]
        spar = (float(sec["spar"]["x1"]), float(sec["spar"]["x2"]))
    if sec["interior"] == "core":
        regions["core"] = mats[sec["core_material"]]
    m = sec["mesh"]
    props, mesh = sc.foil_section(profile, round(float(chord), 9), skin_thickness=sec["skin"]["thickness"],
                                  materials=regions, spar=spar, interior=sec["interior"], n_columns=m["n_columns"],
                                  n_skin_layers=m["n_skin_layers"], n_interior_layers=m["n_interior_layers"])
    return np.array([props.EA, props.EI1, props.EI2, props.GJ, props.beta, *props.shear_centre]), mesh


def rel(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(np.abs(b), 1e-300)


STEPS = (1e-6, 3e-6, 1e-5)               # y/c steps (max |dy| of the unit direction) of the 3-point central differences


def fd_check(model, profile, chord, structure, dirs, label, A=None):
    """Directional derivatives J dy (dy = unit sup-norm direction in y, or A dw normalised) against 3-point central
    differences of reference_chain() (decisions frozen, see reference_chain) at the steps STEPS (in y/c)."""
    J = model.jacobian()
    d0 = model.decisions(profile[:, 1])
    out = []
    for name, du in dirs:
        dy = du if A is None else A @ du
        scale = float(np.abs(dy).max())
        dy = dy / scale
        pred = J @ dy
        rows = {}
        for h in STEPS:
            vals, same = [], True
            for k in (1, -1):
                p = profile.copy()
                p[:, 1] += k * h * dy
                same &= SectionModel_same(model, d0, p[:, 1])
                vals.append(reference_chain(p, chord, structure, frozen_on=model)[0])
            fd = (vals[0] - vals[1]) / (2.0 * h)
            err = np.abs(pred - fd) / np.maximum(np.maximum(np.abs(pred), np.abs(fd)), 1e-300)
            rows[f"{h:.0e}"] = dict(same_decisions=bool(same), rel_err=err.tolist(), max_rel_err=float(err.max()))
        out.append(dict(direction=name, direction_max_abs_dy=scale, pred=pred.tolist(), steps=rows))
        print(f"  {label} {name}: " + "  ".join(f"h={k}:{r['max_rel_err']:.1e}{'' if r['same_decisions'] else '(!)'}"
                                                 for k, r in rows.items()), flush=True)
    return out


def function_noise(model, profile, chord, structure):
    """Round-off noise of bdStructure's own function: relative std of the residual of a quadratic fit of the props over 9
    profiles spaced by 1e-9 (y/c) along a random direction (the true function is smooth there): the finite
    differences cannot do better than noise / h."""
    u = np.random.default_rng(5).normal(size=len(profile))
    u /= np.abs(u).max()
    ks = np.arange(-4, 5)
    V = []
    for k in ks:
        p = profile.copy()
        p[:, 1] += k * 1e-9 * u
        V.append(reference_chain(p, chord, structure, frozen_on=model)[0])
    V = np.array(V)
    return {nm: float(np.std(V[:, o] - np.polyval(np.polyfit(ks, V[:, o], 2), ks)) / abs(V[4, o]))
            for o, nm in enumerate(PROPS)}


def SectionModel_same(model, d0, y):
    return S.SectionModel.same_decisions(d0, model.decisions(y))


def main():
    t_start = time.perf_counter()
    res = {}
    ref = reference.load_state(32.0, 14.0)
    structure, xf, weights = ref["structure"], ref["xf"], ref["weights"]
    profile = S.read_profile(xf)
    pf = ref["setup"].planform
    res["planform_chords"] = dict(n=len(pf.c), min=float(np.min(pf.c)), max=float(np.max(pf.c)))

    # ---------------------------------------------------------------- Kulfan map
    A, y0 = S.kulfan_affine(weights)
    from src.foil_codes import FoilCodes
    exact = np.asarray(FoilCodes.section(weights).coordinates)
    rng = np.random.default_rng(1)
    sd = []
    for _ in range(20):
        u, v = rng.normal(size=16), rng.normal(size=16)
        a, b = rng.uniform(0.01, 0.3, 2)
        f = lambda w: FoilCodes.section(w).coordinates[:, 1]
        sd.append(np.abs(f(weights + a * u + b * v) - f(weights + a * u) - f(weights + b * v) + f(weights)).max())
    w2 = weights + rng.normal(scale=0.05, size=16)
    res["kulfan"] = dict(
        n_points=int(A.shape[0]), shape=list(A.shape),
        second_difference_max=float(max(sd)),
        affine_residual_at_weights=float(np.abs(A @ weights + y0 - exact[:, 1]).max()),
        affine_residual_at_random_weights=float(np.abs(A @ w2 + y0 - FoilCodes.section(w2).coordinates[:, 1]).max()),
        x_independent_of_w=bool(np.array_equal(exact[:, 0], FoilCodes.section(w2).coordinates[:, 0])),
        max_abs_y_xf_minus_exact=float(np.abs(profile[:, 1] - exact[:, 1]).max()),
        max_abs_x_xf_minus_exact=float(np.abs(profile[:, 0] - exact[:, 0]).max()))
    print("kulfan:", res["kulfan"], flush=True)

    # ---------------------------------------------------------------- values at every station chord of the setup
    t = time.perf_counter()
    props_st, dpdw_st = S.station_jacobians(ref)
    res["time_station_jacobians_s"] = time.perf_counter() - t
    stiff = ref["setup"].stiffness
    want = np.array([[s.EA, s.EI1, s.EI2, s.GJ, s.beta, *s.sc] for s in stiff])
    err = rel(props_st, want)
    res["values_stations"] = dict(n_stations=len(stiff), max_rel_err=float(err.max()),
                                  max_rel_err_by_prop=dict(zip(PROPS, err.max(axis=0).tolist())),
                                  dprops_dw_shape=list(dpdw_st.shape))
    print("values vs setup.stiffness (all stations):", res["values_stations"], flush=True)

    # ---------------------------------------------------------------- models at the chords; mesh + values vs the reference
    models, res["chords"] = {}, {}
    for chord in CHORDS:
        t = time.perf_counter()
        m = S.SectionModel(profile, chord, structure)
        t_build = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(20):
            v = m.props()
        t_val = (time.perf_counter() - t) / 20
        t = time.perf_counter()
        for _ in range(20):
            m.jacobian()
        t_jac = (time.perf_counter() - t) / 20
        t = time.perf_counter()
        want_c, mesh = reference_chain(profile, chord, structure)
        t_ant = time.perf_counter() - t
        mesh_err = float(np.abs(np.column_stack([m.xn, m.y0_nodes]) - mesh.nodes).max())
        models[chord] = m
        res["chords"][str(chord)] = dict(
            info={k: (v if not isinstance(v, tuple) else list(v)) for k, v in m.info.items()},
            max_rel_err_values=float(rel(v, want_c).max()), rel_err_by_prop=dict(zip(PROPS, rel(v, want_c).tolist())),
            mesh_nodes_max_abs_diff=mesh_err, mesh_triangles_equal=bool(np.array_equal(m.tri, mesh.triangles)),
            mesh_regions_equal=bool(np.array_equal(m.region, mesh.region)) and m.region_names == mesh.region_names,
            time_build_s=t_build, time_value_s=t_val, time_value_and_jacobian_s=t_jac, time_reference_foil_section_s=t_ant)
        print(f"chord {chord}: values {res['chords'][str(chord)]['max_rel_err_values']:.1e}, mesh {mesh_err:.1e}, "
              f"tri equal {res['chords'][str(chord)]['mesh_triangles_equal']}, build {t_build:.2f}s, value {t_val*1e3:.1f}ms, "
              f"value+jac {t_jac*1e3:.1f}ms (reference {t_ant:.2f}s)", flush=True)

    # ---------------------------------------------------------------- exact analytic test: vertical translation
    res["translation"] = {}
    for chord in CHORDS:
        Jt = models[chord].jacobian() @ np.ones(len(profile))             # props shift by (0, ..., 0, chord) in sc_y
        want_t = np.zeros(7)
        want_t[6] = chord
        res["translation"][str(chord)] = dict(J_times_ones=Jt.tolist(), max_abs_err=float(np.abs(Jt - want_t).max()),
                                              abs_err_sc_y_relative=float(abs(Jt[6] - chord) / chord))
        print(f"translation chord {chord}: J 1 = {Jt}, max abs err {np.abs(Jt - want_t).max():.1e} "
              f"(EA, EI, GJ scale ~1e6..1e9: error relative to props {np.abs(Jt[:4]).max() / models[chord].props()[0]:.1e})",
              flush=True)
    res["function_noise_relative_chord_0.7"] = function_noise(models[0.7], profile, 0.7, structure)
    print("noise of bdStructure's function (relative):", res["function_noise_relative_chord_0.7"], flush=True)

    # ---------------------------------------------------------------- derivatives vs finite differences of the reference code
    rng = np.random.default_rng(7)
    dirs_y = [("y_noise_%d" % k, (lambda u: u / np.abs(u).max())(rng.normal(size=len(profile)))) for k in range(2)]
    smooth = np.cos(np.pi * np.linspace(0, 1, len(profile)) * rng.integers(1, 4)) * rng.normal()
    dirs_y.append(("y_smooth", smooth / np.abs(smooth).max()))
    dirs_w = [("w_random_%d" % k, (lambda u: u / np.abs(u).max())(rng.normal(size=16))) for k in range(3)]
    res["derivatives"] = {}
    for chord in CHORDS:
        print(f"derivatives at chord {chord}", flush=True)
        m = models[chord]
        res["derivatives"][str(chord)] = dict(
            y=fd_check(m, profile, chord, structure, dirs_y, "dy", None),
            w=fd_check(m, profile, chord, structure, dirs_w, "dw", A))

    # ---------------------------------------------------------------- another section (other frozen decisions)
    wb = weights + 0.04 * np.random.default_rng(3).normal(size=16)
    pb = profile.copy()
    pb[:, 1] = A @ wb + y0
    mb = S.SectionModel(pb, 0.7, structure)
    want_b, _ = reference_chain(pb, 0.7, structure)
    res["other_section"] = dict(max_rel_err_values=float(rel(mb.props(), want_b).max()), info=mb.info)
    print("other section: values", res["other_section"]["max_rel_err_values"], mb.info["branches"], flush=True)
    res["derivatives"]["other_section_0.7"] = dict(
        w=fd_check(mb, pb, 0.7, structure, dirs_w[:2], "dw", A))

    # summary: per direction the best step among those whose decisions all stay on the reference piece
    best = []
    for k, v in res["derivatives"].items():
        for kind in ("y", "w"):
            for d in v.get(kind, []):
                ok = [r["max_rel_err"] for r in d["steps"].values() if r["same_decisions"]]
                best.append(min(ok) if ok else np.nan)
    res["derivative_summary"] = dict(n_directions=len(best), worst_best_step_max_rel_err=float(np.nanmax(best)),
                                     median_best_step_max_rel_err=float(np.nanmedian(best)))
    res["total_time_s"] = time.perf_counter() - t_start
    OUT.mkdir(exist_ok=True)
    (OUT / "section.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("derivative summary:", res["derivative_summary"], f"total {res['total_time_s']:.0f}s")


if __name__ == "__main__":
    main()
