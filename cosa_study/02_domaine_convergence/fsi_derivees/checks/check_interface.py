"""fsiad.interface.StructureModel against the reference code (bdfoil_v1 fsi + bdStructure) on two reference states.

1. values at the reference: every output vs the objects of ``ref`` (setup, planform, p_jig, tr, bdStructure's results.F);
2. derivatives: CasADi forward derivatives vs central finite differences of the REFERENCE functions along random directions
   (u; Ps; F; M; the stiffness inputs sprops through coupling.build_setup re-run with coupling._station_stiffness
   monkeypatched in this process).

Run: python checks/check_interface.py   (writes checks/results/interface.json)
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)          # below normal: shared machine
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import casadi as ca  # noqa: E402
import numpy as np  # noqa: E402
import reference  # noqa: E402  (puts bdfoil_v1, bdStructure and cosa on sys.path)
from fsiad import interface  # noqa: E402

STATES = [(32.0, 14.0), (91.5022, 15.4471)]
STEPS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)    # relative step: the perturbation is h * direction * scale of the input
N_DIR = 2
GEOM_TOL = 1e-9


# ------------------------------------------------------------------ reference chain (the oracle)
class Oracle:
    def __init__(self, ref, structure):
        from bdfoil_v1.fsi import bdstructure as bds, coupling, interface as itf, transfer as trf  # noqa: PLC0415
        self.bds, self.coupling, self.itf, self.trf = bds, coupling, itf, trf
        self.ref, self.structure = ref, structure
        self.stiff0 = ref["setup"].stiffness

    def setup_for(self, sprops):
        """coupling.build_setup re-run with the station stiffness of ``sprops``."""
        from bdfoil_v1.fsi import bdstructure as bds  # noqa: PLC0415
        st = tuple(bds.SectionStiffness(EA=r[0], EI1=r[1], EI2=r[2], GJ=r[3], beta=r[4], sc=(r[5], r[6]),
                                        centroid=s0.centroid, mass=s0.mass)
                   for r, s0 in zip(np.asarray(sprops, float), self.stiff0))
        saved = self.coupling._station_stiffness
        self.coupling._station_stiffness = lambda planform, structure: st
        try:
            return self.coupling.build_setup(self.ref["setup"].planform, self.structure)
        finally:
            self.coupling._station_stiffness = saved

    def __call__(self, setup, u, Ps, F, M) -> dict:
        itf, trf, bds, ref = self.itf, self.trf, self.bds, self.ref
        new, _ = itf.deform_planform(setup.planform, setup.frames, setup.sc, setup.fibre, np.ravel(u), loc=setup.sc_loc)
        le_k = np.column_stack([new.x, new.y, new.z])
        ld = ref["loads"]
        body = trf.to_body(trf.StripLoads(P=Ps, F=F, M=M, F_induced=ld.F_induced, j=ld.j, frame="BD", q=ld.q),
                           ref["attitude"])
        fr = itf.section_frames(setup.frames.S, le_k, new.twist)
        dq = itf.c4_line(le_k, new.c, fr.chat)
        p_jig, _, _ = itf.pull_back(body.P, setup.jig_q, setup.frames, dq, fr)
        tr = trf.transfer(setup.fibre, p_jig, body.F, body.M)
        res = bds.solve(setup.system, bds.load_set(setup.fibre, tr), n_stations=2)
        fib = setup.fibre
        axes = np.vstack([np.eye(3) if s.axes is None else np.asarray(s.axes, float) for s in setup.supports])
        props = setup.elements[["EA [N]", "EI1 [N.m^2]", "EI2 [N.m^2]", "GJ [N.m^2]"]].to_numpy(float)
        # signature of the discrete decisions the port freezes (a step that changes it crosses a kink of the function)
        P, a = np.asarray(body.P, float), dq[:-1]
        ab = dq[1:] - a
        t = np.clip(np.einsum("msk,sk->ms", P[:, None, :] - a[None], ab) / (ab * ab).sum(axis=1)[None, :], 0.0, 1.0)
        seg = np.argmin(np.linalg.norm(P[:, None, :] - (a[None] + t[:, :, None] * ab), axis=2), axis=1)
        raw_t = np.einsum("mk,mk->m", P - a[seg], ab[seg]) / (ab[seg] ** 2).sum(axis=1)
        Lk = fib.L[tr.element]
        self.signature = np.concatenate([seg, np.where(raw_t <= 0, -1, np.where(raw_t >= 1, 1, 0)), tr.element,
                                         (tr.s <= 0.0) * -1 + (tr.s >= Lk) * 1, (tr.s <= GEOM_TOL) * -1 + (tr.s >= Lk - GEOM_TOL) * 1])
        return dict(le=le_k, twist=np.asarray(new.twist, float), Fg=np.asarray(res.F, float), X=fib.X, ref=fib.ref,
                    props=props, axes=axes, sc=setup.sc, R=fib.R.reshape(-1, 3), L=fib.L, s_sc=setup.sc_loc.s,
                    e_sc=setup.sc_loc.offset, p_jig=p_jig, s_ld=tr.s, m_ld=tr.m)


# ------------------------------------------------------------------ helpers
def cols(name, a):
    a = np.asarray(a, float)
    return a.reshape(-1, 6) if name == "Fg" else a.reshape(a.shape[0], -1)


def value_err(name, a, b, scale=None):
    """max |a - b| over the max of |b| (or of ``scale``), column by column, the worst column."""
    a, b = cols(name, a), cols(name, b)
    s = np.abs(b).max(axis=0) if scale is None else np.full(b.shape[1], np.abs(scale).max())
    return float((np.abs(a - b).max(axis=0) / np.maximum(s, 1e-300)).max())


def deriv_err(name, ad, fd, val, h):
    """max |AD - FD| over max(max |FD|, FD noise), column by column, the worst column; FD noise = 10 eps max|value| / h
    (a derivative below it is null for the finite difference: the error then measures the noise, not the derivative)."""
    ad, fd, val = cols(name, ad), cols(name, fd), cols(name, val)
    vmax = np.abs(val).max(axis=0) if name != "xb_sc" else np.full(val.shape[1], np.abs(val).max())
    den = np.maximum(np.abs(fd).max(axis=0), 10.0 * np.finfo(float).eps * vmax / h + 1e-300)
    return float((np.abs(ad - fd).max(axis=0) / den).max())


def is_null(name, ad, val, h):
    """True when the derivative is below the resolution of the finite difference at step h (10 eps max|value| / h)."""
    ad, val = cols(name, ad), cols(name, val)
    vmax = np.abs(val).max(axis=0) if name != "xb_sc" else np.full(val.shape[1], np.abs(val).max())
    return bool((np.abs(ad).max(axis=0) <= 10.0 * np.finfo(float).eps * vmax / h).all())


def dir_deriv(f, inp, dirs):
    """Forward derivative of the outputs of ``f`` at ``inp`` along ``dirs`` (dict, zero for the other inputs)."""
    ins = [inp[n] for n in f.name_in()]
    outs = f(*ins)
    seeds = [dirs.get(n, np.zeros_like(inp[n])) for n in f.name_in()]
    res = f.forward(1)(*ins, *outs, *seeds)
    return {n: np.asarray(r.full(), float) for n, r in zip(f.name_out(), res)}


def run_state(twa, tws):
    t_all = time.time()
    ref = reference.load_state(twa, tws)
    reference.chk._init()                                                      # noqa: SLF001
    structure = reference.chk._session("avl_xfoil", ref["speed"]).study.structure   # noqa: SLF001
    su = ref["setup"]
    model = interface.StructureModel(ref)
    t0 = time.time()
    f = model.function()
    inp = model.reference_inputs()
    out = {k: np.asarray(v.full(), float) for k, v in f(**inp).items()}
    info = dict(build_seconds=time.time() - t0, n_instructions=int(f.n_instructions()),
                n_st=model.n_st, n_nodes=model.n_nodes, n_el=model.n_el, n_strip=model.n_strip, n_sup=model.n_sup)
    orc = Oracle(ref, structure)
    base = orc(su, inp["u"], inp["Ps"], inp["F"], inp["M"])
    sig0 = orc.signature
    pf = ref["planform"]
    r = {"state": [twa, tws], "info": info}

    # ---- frozen decisions (counts)
    r["frozen"] = dict(
        sc_clip_low=int((model.side_sc < 0).sum()), sc_clip_high=int((model.side_sc > 0).sum()),
        load_clip_low=int((model.side_ld < 0).sum()), load_clip_high=int((model.side_ld > 0).sum()),
        tau_clip_low=int((model.side_tau < 0).sum()), tau_clip_high=int((model.side_tau > 0).sum()),
        hoisted_to_node_i=int((model.hoist < 0).sum()), hoisted_to_node_j=int((model.hoist > 0).sum()),
        zero_rotation_rows=int((np.linalg.norm(model.theta_ref, axis=1) == 0).sum()),
        pchip_le_branches=dict(zero_slopes=int((model.pchip_le.br.interior == 0).sum() + (model.pchip_le.br.ends == 0).sum())),
        pchip_fibre_branches=dict(zero_slopes=int((model.pchip_fibre.br.interior == 0).sum() + (model.pchip_fibre.br.ends == 0).sum())))

    # ---- 1. values at the reference state
    vals = {}
    vals["le vs ref['planform']"] = value_err("le", out["le"], np.column_stack([pf.x, pf.y, pf.z]))
    vals["twist vs ref['planform']"] = value_err("twist", out["twist"], pf.twist)
    vals["Fg vs ref['results'].F (bdStructure assembly of ref['tr'])"] = value_err("Fg", out["Fg"], ref["results"].F)
    solved = su.system.solve(orc.bds.load_set(su.fibre, ref["tr"]), n_stations=2).F
    vals["Fg vs bdStructure re-assembly of ref['tr']"] = value_err("Fg", out["Fg"], solved)
    vals["p_jig vs ref['p_jig']"] = value_err("p_jig", out["p_jig"], ref["p_jig"])
    vals["s_ld vs ref['tr'].s"] = value_err("s_ld", out["s_ld"], ref["tr"].s)
    vals["m_ld vs ref['tr'].m"] = value_err("m_ld", out["m_ld"], ref["tr"].m)
    for k in ("X", "ref", "props", "axes", "sc", "R", "L", "s_sc"):
        vals[f"{k} vs setup"] = value_err(k, out[k], base[k])
    vals["e_sc vs setup.sc_loc.offset (scale = |sc|)"] = value_err("e_sc", out["e_sc"], su.sc_loc.offset, scale=su.sc)
    vals["base oracle Fg == ref['results'].F"] = value_err("Fg", base["Fg"], ref["results"].F)
    # rebuilding the set-up with the reference stiffness (patched build_setup) gives the reference set-up back
    s2 = orc.setup_for(inp["sprops"])
    vals["rebuild identity: X"] = value_err("X", s2.fibre.X, su.fibre.X)
    vals["rebuild identity: supports axes"] = value_err("axes", orc(s2, inp["u"], inp["Ps"], inp["F"], inp["M"])["axes"], base["axes"])
    r["values"] = vals

    # ---- 2. derivatives
    scale = {"u": np.abs(inp["u"]).max(), "Ps": np.abs(inp["Ps"]).max(), "F": np.abs(inp["F"]).max(),
             "M": np.abs(inp["M"]).max()}
    sp0 = inp["sprops"]
    sp_scale = np.array([np.abs(sp0[:, 0]).max(), np.abs(sp0[:, 1]).max(), np.abs(sp0[:, 2]).max(),
                         np.abs(sp0[:, 3]).max(), 0.1, 0.05, 0.05])        # beta [rad], xs, ys [m]
    rng = np.random.default_rng(12345)

    n_st = inp["sprops"].shape[0]

    def direction(kind):
        name = "sprops" if kind.startswith("sprops") else kind
        d = rng.normal(size=inp[name].shape)
        if kind == "sprops_uniform":                               # one value per column, the same at every station
            return np.tile(d[:1], (n_st, 1)) * sp_scale[None, :]
        if kind == "sprops_stiffness":                             # per station, EA EI1 EI2 GJ beta only (X unchanged)
            d[:, 5:] = 0.0
        return d * (sp_scale[None, :] if name == "sprops" else scale[name])

    def run_oracle(args, rebuild):
        setup = orc.setup_for(args["sprops"]) if rebuild else su
        o = orc(setup, args["u"], args["Ps"], args["F"], args["M"])
        o["xb_sc"] = o["sc"] - o["e_sc"]
        return {k: v for k, v in o.items() if k not in ("s_sc", "e_sc")}, orc.signature

    base = dict(base, xb_sc=base["sc"] - base["e_sc"])
    keys = [k for k in base if k not in ("s_sc", "e_sc")]
    tests = {}
    for kind in ("u", "Ps", "F", "M", "sprops_uniform", "sprops_stiffness", "sprops_all"):
        name = "sprops" if kind.startswith("sprops") else kind
        for idir in range(N_DIR):
            d = direction(kind)
            ad = dir_deriv(f, inp, {name: d})
            ad["xb_sc"] = ad["sc"] - ad["e_sc"]
            per_step, valid = {}, {}
            for h in STEPS:
                args = [dict(inp, **{name: inp[name] + sgn * h * d}) for sgn in (+1.0, -1.0)]
                (p, sp), (m, sm) = (run_oracle(a, name == "sprops") for a in args)
                valid[h] = bool(np.array_equal(sp, sig0) and np.array_equal(sm, sig0))
                per_step[h] = {k: deriv_err(k, ad[k], (p[k] - m[k]) / (2.0 * h), base[k], h) for k in keys}
            ok = [h for h in STEPS if valid[h]]
            null = [k for k in keys if is_null(k, ad[k], base[k], max(ok))] if ok else []
            best = {k: min(per_step[h][k] for h in ok) for k in keys} if ok else None
            t = dict(per_step={f"{h:g}": dict(valid=valid[h], worst=max(v for k, v in per_step[h].items() if k not in null))
                               for h in STEPS},
                     ad_norm={k: float(np.abs(ad[k]).max()) for k in keys}, null_outputs=null)
            if best is not None:
                live = {k: v for k, v in best.items() if k not in null}
                t.update(best=best, worst_output=max(live, key=live.get), worst=max(live.values()),
                         worst_without_axes=max(v for k, v in live.items() if k != "axes"))
            tests[f"d/d{kind} dir{idir}"] = t
    r["derivatives"] = tests
    r["config"] = dict(steps=STEPS, n_dir=N_DIR, scales={k: float(v) for k, v in scale.items()},
                       sprops_scale=sp_scale.tolist(), seed=12345)
    r["summary"] = dict(max_value_error=max(vals.values()), max_derivative_error=max(t["worst"] for t in tests.values()),
                        seconds=time.time() - t_all)
    return r


if __name__ == "__main__":
    results = [run_state(*s) for s in STATES]
    out = HERE / "checks" / "results"
    out.mkdir(exist_ok=True)
    (out / "interface.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    for r in results:
        print(f"== state {r['state']}: {r['info']}")
        print("   frozen:", r["frozen"])
        for k, v in r["values"].items():
            print(f"   value {k}: {v:.2e}")
        for k, t in r["derivatives"].items():
            print(f"   deriv {k}: worst {t['worst']:.2e} ({t['worst_output']}); by step "
                  + ", ".join(f"{h}{'' if v['valid'] else '(kink)'}: {v['worst']:.1e}" for h, v in t["per_step"].items())
                  + f"; null (below FD noise): {t['null_outputs']}")
        print("   summary:", r["summary"])
