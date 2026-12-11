"""Module 1 of the fsiad port: the NP-LLT aero of bdfoil_v1 (deformed planform -> residual, coefficients, strip loads).

Port of the chain reference.aero_factory (through_wall -> geometry.position -> line.build_line -> kernels.velocity_matrix
-> Phillips residual with PolarTable.at_alpha -> backend.solve forces -> campaign.postprocess (post.strip_post,
forces.coefficients) -> transfer.strip_loads), exact on the active piece: every discrete decision of bdfoil_v1's code is
FROZEN at the numbers of the reference state ``ref`` (recomputed here with his own functions, see ``_Frozen``).

    model = AeroModel(ref)
    f = model.function()      # inputs le (n_st,3), twist (n_st,1) [deg], G (n_p,1), P (polars layout size,1)
                              # outputs R (n_p,1), Y (6,1), Ps, F, M (n_p,3)
    model.reference_inputs()  # the numeric inputs at the reference state
    model.debug_function()    # + stations s,x,y,z,c,ainc, nodes, control points, the influence matrix, alpha, cl, Re

Frozen decisions: root-side trim crossing segment and kept stations; waterline index of the arc length; MS-anchor grid
(order, allocation counts); PCHIP branches and intervals; nearest section; streamwise-chord crossing segment per
station; root/|z|<1e-12 snaps; end rule branch of the lifting line (none / cut / extension); `den > 0` tests of the
Biot-Savart kernel; polar read: lower Reynolds node, clip side of the ln Re weight, branch, segment or beyond-branch end
of every panel.

The graph is built in three SX pieces (geometry, one Biot-Savart pair, post velocity) assembled in MX with a map of the
pair kernel: the n x n influence matrix inlined in SX is 1.5 M nodes and its forward AD is out of reach, the map keeps
the derivative of the kernel (10 inputs) tiny. Call the Function with DM or MX arguments.
"""
from __future__ import annotations

import dataclasses
import math

import casadi as ca
import numpy as np

from . import cas
from . import polars as pol
from .cas import SX, dm

RAD = math.pi / 180.0
DEG = 180.0 / math.pi
TO_BD = np.array([-1.0, -1.0, 1.0])
U_INF = np.array([1.0, 0.0, 0.0])
Z_END_TOL = 1e-12            # line.Z_END_TOL
NODE_SNAP = 1e-9             # line.build_line: end node z snap


def _cols(*a):
    return ca.horzcat(*a)


def _tables_list(tables):
    if isinstance(tables, dict):
        if list(tables.keys()) != list(range(len(tables))):
            raise NotImplementedError("tables as a dict: keys must be 0..K-1 (section_idx indexes the tables)")
        return list(tables.values())
    return list(tables)


# =====================================================================================================================
# numeric replay of bdfoil_v1's code: the frozen decisions
# =====================================================================================================================
@dataclasses.dataclass
class _Frozen:
    """Decisions of the discrete choices of the chain at the reference state (all numpy/python, no symbols)."""

    M: np.ndarray            # attitude rotation
    sink: float
    c_ext: np.ndarray        # extended planform chord (constant)
    k_cross: int | None      # root-side crossing segment of the rotated extended track (None: no trim)
    keep: list               # indices of the kept (z < 0) stations
    track: dict              # numeric trimmed track (x, y, z, c, twist, ms, section_idx)
    s_ori: np.ndarray        # numeric arc length of the trimmed track
    idx_wl: int              # waterline index of arc_length
    anchors_src: list        # indices into [s_ori[0], s_ori[specific]..., s_ori[-1]] of the sorted unique anchors
    alloc: np.ndarray        # points allotted to each bay by the MS anchor grid
    s_new: np.ndarray        # numeric resampling grid
    pchip_idx: np.ndarray    # PCHIP intervals of the grid
    res: dict                # numeric resampled track
    section_idx: np.ndarray  # nearest section of each resampled station
    chord_j: list            # per resampled station: crossing segment of the streamwise chord factor (None: k = 1)
    z_snap: np.ndarray       # bool: z of the stations set to 0.0 (root snap, |z| < 1e-12)
    stations: object         # numeric Stations (reference)
    line: object             # numeric LiftingLine (reference)
    geom: object             # numeric NplltGeometry
    ends: dict               # {'root': kind, 'tip': kind}, kind in none / cut / extend
    node_snap: list          # indices (0 / -1) of the end nodes whose z is snapped to 0.0
    root_on: bool
    tip_on: bool


def _chord_segments(x, y, z, c, m):
    """Crossing segment j of geometry.streamwise_chord_factor for every station (None: k stays 1)."""
    n = len(x)
    le = np.vstack([x, y, z])
    pb = m.T @ le
    db = np.empty_like(pb)
    db[:, 1:-1] = pb[:, 2:] - pb[:, :-2]
    db[:, 0] = pb[:, 1] - pb[:, 0]
    db[:, -1] = pb[:, -1] - pb[:, -2]
    hyp = np.hypot(db[1], db[2])
    n0 = np.vstack([np.zeros(n), -db[2] / hyp, db[1] / hyp])
    nr = m @ n0
    nu = np.vstack([np.zeros(n), -nr[2], nr[1]])
    nu = nu / np.hypot(nu[1], nu[2])
    te = le - np.outer(m[:, 0], c)
    out = []
    for i in range(n):
        if c[i] <= 0.0:
            out.append(None)
            continue
        f = nu[:, i] @ (te - le[:, [i]])
        if f[i] == 0.0:
            out.append(None)
            continue
        cross = np.flatnonzero(np.signbit(f[:-1]) != np.signbit(f[1:]))
        if cross.size:
            j = int(cross[np.argmin(np.abs(cross + 0.5 - i))])
        else:
            j = min(max(i, 0), n - 2) if i < n - 1 else n - 2
        if f[j] == f[j + 1]:
            raise NotImplementedError("trailing edge parallel to a streamwise plane")
        out.append(j)
    return out


def _freeze(planform, ext, att, settings, npllt, zsym):
    """Run bdfoil_v1's geometry/line numerically at the reference and record every decision."""
    from bdfoil_v1 import geometry as geo  # noqa: PLC0415
    from bdfoil_v1.model import kind_rules  # noqa: PLC0415
    from bdfoil_v1.solvers.npllt import backend as nb, line as nline  # noqa: PLC0415

    if not planform.calage.is_zero:
        raise NotImplementedError("planform.calage is not supported")
    if np.any(planform.flap_group != 0) or att.flaps:
        raise NotImplementedError("flaps are not supported")
    rules = kind_rules(planform.kind)
    m = geo.rotation_matrix(att.cant, att.rake, att.yaw)

    track = geo._rotate_track(geo.planform_track(ext), att, calage=ext.calage)   # noqa: SLF001
    z = np.asarray(track["z"], float) + 0.0
    k_cross, keep = None, list(range(len(z)))
    if float(np.amax(z)) > 0.0:
        if not np.any(z < 0.0):
            raise NotImplementedError("foil fully emerged")
        cross = np.where(np.diff(np.signbit(z)))[0]
        root = [int(k) for k in cross if z[k] >= 0.0 > z[k + 1]]
        tip = [int(k) for k in cross if z[k] < 0.0 <= z[k + 1]]
        if len(cross) != 1 or len(root) != 1 or tip:
            raise NotImplementedError(f"crossing pattern other than one root-side crossing: segments {cross.tolist()}")
        k_cross, keep = root[0], np.flatnonzero(z < 0.0).tolist()
        trimmed, _ = geo.trim_free_surface(track)
    else:
        trimmed = {k: np.array(v, copy=True) for k, v in track.items()}
    n = settings.resolved_n_mesh(len(planform.x))

    # resample: waterline index, anchors, allocation
    x, y, zt = (np.asarray(trimmed[k], float) for k in "xyz")
    s_ori = geo.arc_length(x, y, zt)
    idx_wl = geo._first_waterline(zt)                                               # noqa: SLF001
    idx_wl = int(np.argmin(np.abs(zt))) if idx_wl is None else idx_wl
    if len(np.unique(s_ori)) < len(s_ori):
        raise NotImplementedError("duplicate arc length")
    ms = np.asarray(trimmed["ms"])
    ms_index = [i for i in range(len(ms)) if ms[i] == 1]
    specific = ms_index[1:-1]
    cand = np.concatenate([[s_ori[0]], [s_ori[k] for k in specific], [s_ori[-1]]]).astype("float64")
    uniq, first = np.unique(cand, return_index=True)
    spare = n - len(uniq)
    if spare < 0:
        raise NotImplementedError("MS anchors do not fit in n_mesh (linspace + snap fallback of resample)")
    gaps = np.diff(uniq)
    raw = spare * gaps / gaps.sum()
    alloc = np.floor(raw).astype(int)
    short = spare - int(alloc.sum())
    if short > 0:
        alloc[np.argsort(alloc - raw)[:short]] += 1
    res = geo.resample(trimmed, n)
    s_new = np.asarray(res["s"], float)
    pchip_idx = cas.pchip_interval(s_ori, s_new)
    nearest = np.array([int(np.abs(s_ori - s).argmin()) for s in s_new], dtype=int)
    section_idx = np.asarray(trimmed["section_idx"])[nearest]

    chord_j = _chord_segments(np.asarray(res["x"], float), np.asarray(res["y"], float), np.asarray(res["z"], float),
                              np.asarray(res["c"], float), m)
    zr = np.array(res["z"], float, copy=True)
    snap = np.zeros(len(zr), bool)
    if rules.snap_root and zr[0] >= 0:
        snap[0], zr[0] = True, 0.0
    snap |= np.abs(zr) < 1e-12

    stations = geo.position(ext, att, settings)
    geom = nb.geometry(stations, npllt, zsym=zsym)
    line = geom.line

    # end rule: re-derive the branch exactly as line._end does
    curve = line.curve
    le_st = np.column_stack([stations.x, stations.y, stations.z]) * TO_BD
    root_on, tip_on = bool(le_st[0, 2] == 0.0), bool(le_st[-1, 2] == 0.0)
    ends = {}
    for name, root, on in (("root", True, root_on), ("tip", False, tip_on)):
        s0 = float(curve.s[0] if root else curve.s[-1])
        z0 = curve.qz(s0)
        if not on or abs(z0) <= Z_END_TOL or (z0 < 0.0 and zsym == 0):
            ends[name] = "none"
        elif z0 > 0.0:
            ends[name] = "cut"
        else:
            ends[name] = "extend"
    q_nodes = curve.quarter(line.s_nodes)
    node_snap = [e for e, on in ((0, root_on), (-1, tip_on)) if on and abs(q_nodes[e, 2]) <= NODE_SNAP]
    return _Frozen(M=m, sink=float(att.sink), c_ext=np.asarray(ext.c, float), k_cross=k_cross, keep=keep,
                   track=trimmed, s_ori=s_ori, idx_wl=idx_wl, anchors_src=[int(i) for i in first],
                   alloc=alloc, s_new=s_new, pchip_idx=pchip_idx, res=res, section_idx=section_idx,
                   chord_j=chord_j, z_snap=snap, stations=stations, line=line, geom=geom, ends=ends,
                   node_snap=node_snap, root_on=root_on, tip_on=tip_on), specific


# =====================================================================================================================
# symbolic pieces
# =====================================================================================================================
class _SymCurve:
    """line._Curve in SX: PCHIP of s through (leading edge (3), chord, Ainc) with the frozen branches / intervals; the
    leading edge is continued along its end tangent and chord/Ainc/tangent held outside [s_0, s_N]."""

    def __init__(self, s_sym, data_sym, s_ref, data_ref):
        self.br = cas.PchipBranches(s_ref, data_ref)
        self.s_ref = np.asarray(s_ref, float)
        self.s, self.y = s_sym, data_sym
        self.d = cas.pchip_slopes(s_sym, data_sym, self.br)

    def at(self, q, q_ref):
        """LE (m,3) with extrapolation, dLE (m,3) at the clipped point, chord (m,1), Ainc [deg] (m,1) at q."""
        q_ref = np.atleast_1d(np.asarray(q_ref, float))
        lo, hi = self.s_ref[0], self.s_ref[-1]
        idx = cas.pchip_interval(self.s_ref, np.clip(q_ref, lo, hi))
        ins = ca.vertcat(*[q[i] if lo <= v <= hi else (self.s[0] if v < lo else self.s[-1])
                           for i, v in enumerate(q_ref)])
        val = cas.pchip_eval(self.s, self.y, self.d, ins, idx, 0)
        der = cas.pchip_eval(self.s, self.y[:, :3], self.d[:, :3], ins, idx, 1)
        le = val[:, :3] + cas.scale_rows(q - ins, der)
        return {"le": le, "dle": der, "c": val[:, 3], "a": val[:, 4]}


def _frames(dle, a_deg):
    """curve.frames: (phi, u_a, u_n) in AVL axes."""
    phi = ca.atan2(dle[:, 2], dle[:, 1])
    i = a_deg * RAD
    sp, cp, si, ci = ca.sin(phi), ca.cos(phi), ca.sin(i), ca.cos(i)
    zero = SX.zeros(phi.size1(), 1)
    n0 = _cols(zero, -sp, cp)
    one = SX.ones(phi.size1(), 1)
    u_a = cas.scale_rows(ci, _cols(one, zero, zero)) - cas.scale_rows(si, n0)
    u_n = cas.scale_rows(si, _cols(one, zero, zero)) + cas.scale_rows(ci, n0)
    return phi, u_a, u_n


def _quarter(pt):
    """Q = LE + c/4 u_a for a dict of curve values."""
    phi, u_a, _ = _frames(pt["dle"], pt["a"])
    return pt["le"] + 0.25 * cas.scale_rows(pt["c"], u_a)


def _sym_end(curve, kind, root, s_ref_end, s0_ref):
    """line._end: spanwise parameter of the end after the end rule (SX scalar)."""
    s0 = curve.s[0] if root else curve.s[-1]
    if kind == "none":
        return s0
    pt = curve.at(s0, [s0_ref])
    z0 = _quarter(pt)[0, 2]
    if kind == "extend":
        return s0 - z0 / pt["dle"][0, 2]
    sd = SX.sym("sd")                                                              # cut: root of Q_z, Newton
    q = curve.at(sd, [s_ref_end])
    f = _quarter(q)[0, 2]
    df = ca.jacobian(f, sd)
    s = SX(float(s_ref_end))
    for _ in range(2):
        s = s - ca.substitute(f, sd, s) / ca.substitute(df, sd, s)
    return s


def _horseshoe(p, a, b, u, with_bound):
    """kernels._horseshoe_velocity (times 4 pi) with the den > 0 tests frozen (checked true at the reference)."""
    r1, r2 = p - a, p - b
    r1n, r2n = ca.sqrt(ca.dot(r1, r1)), ca.sqrt(ca.dot(r2, r2))
    uc = SX(dm(u))
    v = ca.cross(uc, r2) / (r2n * (r2n - ca.dot(uc, r2))) - ca.cross(uc, r1) / (r1n * (r1n - ca.dot(uc, r1)))
    if with_bound:
        den = r1n * r2n * (r1n * r2n + ca.dot(r1, r2))
        v = v + ca.cross(r1, r2) * ((r1n + r2n) / den)
    return v


def _kernel(zsym, with_bound):
    """Influence of horseshoe (a, b) and its image on a control point p (3), scaled by c_bar / 4 pi: v_ij (Eq. 6)."""
    p, a, b = SX.sym("p", 3), SX.sym("a", 3), SX.sym("b", 3)
    cbar = SX.sym("cbar")
    v = _horseshoe(p, a, b, U_INF, with_bound)
    if zsym != 0:
        scale = np.array([1.0, 1.0, -1.0])
        sign = 1.0 if zsym == -1 else -1.0
        v = v + sign * _horseshoe(p, a * dm(scale), b * dm(scale), U_INF * scale, True)
    return ca.Function("K" if with_bound else "K0", [p, a, b, cbar], [v * (cbar / (4.0 * math.pi))])


def _check_den(line, zsym):
    """kernels: the `den > 0` tests must be true at the reference (off the own bound segment): else not frozen."""
    nodes, cps = line.nodes, line.control_points
    n = len(cps)
    a, b = nodes[:-1][None, :, :], nodes[1:][None, :, :]
    p = cps[:, None, :]
    sets = [(a, b, np.ones(3), True)]
    if zsym != 0:
        sc = np.array([1.0, 1.0, -1.0])
        sets.append((a * sc, b * sc, U_INF * sc, False))
    for a_, b_, u, real in sets:
        r1, r2 = p - a_, p - b_
        r1n, r2n = np.linalg.norm(r1, axis=2), np.linalg.norm(r2, axis=2)
        u = U_INF if real else u
        d1 = r2n * (r2n - (r2 * u).sum(axis=2))
        d2 = r1n * (r1n - (r1 * u).sum(axis=2))
        bound = r1n * r2n * (r1n * r2n + (r1 * r2).sum(axis=2))
        off = ~np.eye(n, dtype=bool) if real else np.ones((n, n), bool)
        if not (np.all(d1 > 0.0) and np.all(d2 > 0.0) and np.all(bound[off] > 0.0)):
            raise NotImplementedError("a den > 0 test of the Biot-Savart kernel is false at the reference")


# --------------------------------------------------------------------------------------------------- polar read
class _PolarPlan:
    """Frozen read of the PolarTables for every panel: section, lower Re node, clip side, branch, segments."""

    def __init__(self, tables, section_idx, re_ref, alpha_deg_ref, cl_ref, P_ref, speed, nu):
        from bdfoil_v1 import polartable as pt  # noqa: PLC0415
        self.tabs = _tables_list(tables)
        self.lay = pol.layout(tables)
        self.P_ref = np.asarray(P_ref, float).ravel()
        self.sec = np.asarray(section_idx, int)
        self.speed, self.nu = float(speed), float(nu)
        n = len(self.sec)
        self.panel = []
        for i in range(n):
            tab = self.tabs[int(self.sec[i])]
            nodes = tab.re
            k, w, _ = pt._ln_re_weights(nodes, np.array([re_ref[i]]))           # noqa: SLF001
            k, w = int(k[0]), float(w[0])
            clipped, ln = None, None
            if nodes.size > 1:
                ln = np.log(nodes)
                raw = (np.log(re_ref[i]) - ln[k]) / (ln[k + 1] - ln[k])
                clipped = raw < 0.0 or raw > 1.0
            used = []
            for j in range(nodes.size):
                weight = pt._node_weights(j, np.array([k]), np.array([w]), nodes.size)[0]   # noqa: SLF001
                if weight > 0.0:
                    used.append(j)
            info = {"tab": int(self.sec[i]), "k": k, "w": w, "clipped": clipped, "ln": ln, "nodes": nodes, "used": used,
                    "polar": {}}
            for j in used:
                polar = tab.polars[j]
                br = pt._branch(polar)                                                    # noqa: SLF001
                ap = np.asarray(polar.alpha, float)[br]
                cp = np.asarray(polar.cl, float)[br]
                cl_off = self.lay.offsets[self.lay.keys.index((info["tab"], j, "cl"))]
                cols = {c: self.lay.offsets[self.lay.keys.index((info["tab"], j, c))] for c in pol.COLUMNS}
                info["polar"][j] = {"br": br, "ap": ap, "xp_cl": cp, "cols": cols,
                                    "code_alpha": cas.interp_freeze(alpha_deg_ref[i], ap),
                                    "code_cl": cas.interp_freeze(cl_ref[i], cp)}
            self.panel.append(info)

    def signature(self) -> np.ndarray:
        out = []
        for info in self.panel:
            out += [info["tab"], info["k"], -1 if info["clipped"] is None else int(info["clipped"]), *info["used"]]
            for j in info["used"]:
                d = info["polar"][j]
                out += [d["br"].start, d["br"].stop, int(d["code_alpha"][0]), int(d["code_cl"][0])]
        return np.array(out, int)

    def weights(self, re):
        """Per panel {node j: weight (SX)} for the SX Reynolds numbers re (n,1)."""
        out = []
        for i, info in enumerate(self.panel):
            nodes = info["nodes"]
            if nodes.size == 1:
                out.append({0: SX(1.0)})
                continue
            if info["clipped"]:
                w = SX(info["w"])
            else:
                w = (ca.log(re[i]) - info["ln"][info["k"]]) / (info["ln"][info["k"] + 1] - info["ln"][info["k"]])
            k = info["k"]
            ws = {}
            for j in info["used"]:
                ws[j] = (1.0 - w) if j == k else w
            out.append(ws)
        return out

    def _slice(self, P, info, j, col):
        d = info["polar"][j]
        off = d["cols"][col]
        return P[off + d["br"].start: off + d["br"].stop]

    def cl_at_alpha(self, alpha_deg, ws, P):
        """PolarTable.at_alpha cl: linear on the monotone branch (alpha fixed grid), frozen beyond its ends."""
        out = []
        for i, info in enumerate(self.panel):
            acc = SX(0.0)
            for j in info["used"]:
                d = info["polar"][j]
                fp = self._slice(P, info, j, "cl")
                acc = acc + ws[i][j] * cas.interp_eval(alpha_deg[i], d["ap"], fp, np.array([d["code_alpha"][0]]))
            out.append(acc)
        return ca.vertcat(*out)

    def lookup(self, cl, ws, P, column):
        """PolarTable.lookup column at cl: interpolation on the branch of each node (abscissa = the polar's cl cells)."""
        out = []
        for i, info in enumerate(self.panel):
            acc = SX(0.0)
            for j in info["used"]:
                d = info["polar"][j]
                xp = self._slice(P, info, j, "cl")
                fp = self._slice(P, info, j, column)
                acc = acc + ws[i][j] * cas.interp_eval(cl[i], xp, fp, np.array([d["code_cl"][0]]))
            out.append(acc)
        return ca.vertcat(*out)


# =====================================================================================================================
class AeroModel:
    """NP-LLT aero of the deformed planform as a CasADi Function (see the module docstring)."""

    def __init__(self, ref: dict):
        self.ref = ref
        pf, att, settings = ref["planform"], ref["attitude"], ref["settings"]
        self.npllt, self.post, self.refs = ref["npllt"], ref["post"], ref["refs"]
        self.tables = ref["tables"]
        if self.npllt.residual_form != "phillips":
            raise NotImplementedError("only the 'phillips' residual form (the case-file one)")
        if self.post.force_integral != "near_field":
            raise NotImplementedError("the NP-LLT has no Trefftz plane: force_integral must be near_field")
        self.zsym = int(settings.zsym)
        self.speed = float(att.speed)
        self.rho, self.nu, self.g = self.post.fluid.rho, self.post.fluid.nu, self.post.fluid.g
        self.q = 0.5 * self.rho * self.speed ** 2
        self.pf = pf
        self.n_st = len(pf.x)
        self.ext = self._through_wall(pf)
        self.fz, self.specific = _freeze(pf, self.ext, att, settings, self.npllt, self.zsym)
        self.att, self.settings = att, settings
        self.n_p = self.fz.line.n
        circ = ref["raw"].circulation
        self.circ = circ
        self.P_ref = pol.vector(self.tables)
        _check_den(self.fz.line, self.zsym)
        line = self.fz.line
        re_ref = self.speed * line.chord / self.nu
        self.plan = _PolarPlan(self.tables, line.section_idx, re_ref, np.degrees(circ.alpha), circ.cl, self.P_ref,
                               self.speed, self.nu)
        self.n_pol = int(pol.layout(self.tables).size)
        self._built = None

    # ---------------------------------------------------------------------------------------------- inputs
    @staticmethod
    def _through_wall(planform):
        """fsi_npllt_check.through_wall (numeric copy)."""
        le0 = np.array([planform.x[0], planform.y[0], planform.z[0]])
        ext = 2.0 * le0 - np.array([planform.x[1], planform.y[1], planform.z[1]])
        keys = ("c", "twist", "section_idx", "ms", "flap_group", "flap_perc")
        return dataclasses.replace(planform, **{k: np.concatenate(([v], getattr(planform, k)))
                                                for k, v in zip("xyz", ext)},
                                   **{k: np.concatenate((getattr(planform, k)[:1], getattr(planform, k)))
                                      for k in keys})

    def reference_inputs(self) -> dict:
        pf = self.pf
        return {"le": np.column_stack([pf.x, pf.y, pf.z]), "twist": np.asarray(pf.twist, float).reshape(-1, 1),
                "G": np.asarray(self.circ.G, float).reshape(-1, 1), "P": np.asarray(self.P_ref, float).reshape(-1, 1)}

    # ---------------------------------------------------------------------------------------------- geometry
    def _stations(self, le, twist):
        """geometry.position of the through-wall planform: dict of (n, 1) SX (s, x, y, z, c, twist, ainc, z_raw)."""
        fz = self.fz
        le_ext = ca.vertcat(2.0 * le[0, :] - le[1, :], le)
        tw = ca.vertcat(twist[0], twist)
        c_ext = SX(dm(fz.c_ext))
        p = ca.mtimes(le_ext, dm(fz.M.T))
        x, y, z = p[:, 0], p[:, 1], p[:, 2] + fz.sink
        if fz.k_cross is not None:
            k = fz.k_cross

            def head(v):                                                           # np.interp(0, z[k:k+2][::-1], .)
                return ((v[k] - v[k + 1]) / (z[k] - z[k + 1])) * (0.0 - z[k + 1]) + v[k + 1]
            keep = fz.keep
            X, Y = ca.vertcat(head(x), x[keep]), ca.vertcat(head(y), y[keep])
            Z, C = ca.vertcat(SX(0.0), z[keep]), ca.vertcat(head(c_ext), c_ext[keep])
            T = ca.vertcat(head(tw), tw[keep])
        else:
            X, Y, Z, C, T = x, y, z, c_ext, tw
        m = X.size1()
        d = ca.sqrt((X[1:] - X[:-1]) ** 2 + (Y[1:] - Y[:-1]) ** 2 + (Z[1:] - Z[:-1]) ** 2)
        idx = fz.idx_wl
        s = [None] * m
        s[idx] = SX(0.0)
        acc = SX(0.0)
        for i in range(idx + 1, m):
            acc = acc + d[i - 1]
            s[i] = acc
        acc = SX(0.0)
        for i in range(idx - 1, -1, -1):
            acc = acc + d[i]
            s[i] = -acc
        s_ori = ca.vertcat(*s)
        # MS anchor grid (frozen order and allocation); the values are continuous functions of s_ori
        cand = [s_ori[0]] + [s_ori[k] for k in self.specific] + [s_ori[-1]]
        anch = [cand[i] for i in fz.anchors_src]
        grid = []
        for i in range(len(anch) - 1):
            step = (anch[i + 1] - anch[i]) / (int(fz.alloc[i]) + 1)
            grid += [anch[i] + kk * step for kk in range(int(fz.alloc[i]) + 1)]
        grid.append(anch[-1])
        s_new = ca.vertcat(*grid)
        tr = fz.track
        data_ref = np.column_stack([tr["x"], tr["y"], tr["z"], tr["c"], tr["twist"]]).astype(float)
        pch = cas.Pchip(fz.s_ori, data_ref, fz.s_new)
        out = pch(s_ori, _cols(X, Y, Z, C, T), s_new)
        xr, yr, zr, cr, tr_ = out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4]
        # incidence (raw PCHIP z), streamwise chord factor
        mrot = dm(fz.M)
        pb = ca.mtimes(_cols(xr, yr, zr), mrot)                                    # (M^T p) rows
        db = ca.vertcat(pb[1, :] - pb[0, :], pb[2:, :] - pb[:-2, :], pb[-1, :] - pb[-2, :])
        hyp = ca.sqrt(db[:, 1] ** 2 + db[:, 2] ** 2)
        t_rad = tr_ * RAD
        n0 = _cols(ca.sin(t_rad), -db[:, 2] / hyp * ca.cos(t_rad), db[:, 1] / hyp * ca.cos(t_rad))
        nx = ca.mtimes(n0, dm(fz.M[0, :].reshape(3, 1)))
        ainc = ca.asin(nx) * DEG
        kfac = self._chord_factor(xr, yr, zr, cr)
        chord = cr * kfac
        zs = ca.vertcat(*[SX(0.0) if fz.z_snap[i] else zr[i] for i in range(zr.size1())])
        return {"s": s_new, "x": xr, "y": yr, "z": zs, "c": chord, "twist": tr_, "ainc": ainc, "z_raw": zr, "k": kfac}

    def _chord_factor(self, x, y, z, c):
        """geometry.streamwise_chord_factor with the frozen crossing segments."""
        fz = self.fz
        n = x.size1()
        m = fz.M
        le = _cols(x, y, z)                                                        # (n, 3)
        pb = ca.mtimes(le, dm(m))
        db = ca.vertcat(pb[1, :] - pb[0, :], pb[2:, :] - pb[:-2, :], pb[-1, :] - pb[-2, :])
        hyp = ca.sqrt(db[:, 1] ** 2 + db[:, 2] ** 2)
        a1, a2 = -db[:, 2] / hyp, db[:, 1] / hyp                                    # n0 = (0, a1, a2)
        nr1 = m[1, 1] * a1 + m[1, 2] * a2                                           # nr = M n0
        nr2 = m[2, 1] * a1 + m[2, 2] * a2
        nn = ca.sqrt(nr1 ** 2 + nr2 ** 2)
        nu1, nu2 = -nr2 / nn, nr1 / nn                                              # nu = (0, nu1, nu2)
        te = le - ca.mtimes(c, dm(m[:, 0].reshape(1, 3)))
        out = []
        for i in range(n):
            j = fz.chord_j[i]
            if j is None:
                out.append(SX(1.0))
                continue
            li = le[i, :]
            f0 = nu1[i] * (te[j, 1] - li[1]) + nu2[i] * (te[j, 2] - li[2])
            f1 = nu1[i] * (te[j + 1, 1] - li[1]) + nu2[i] * (te[j + 1, 2] - li[2])
            w = f0 / (f0 - f1)
            cut = te[j, :] + w * (te[j + 1, :] - te[j, :])
            out.append(ca.sqrt(ca.sum2((cut - li) ** 2)) / c[i])
        return ca.vertcat(*out)

    def _line(self, st):
        """line.build_line on SX stations: dict of the lifting-line arrays (AVL axes)."""
        fz = self.fz
        ref_line = fz.line
        le_st = _cols(-st["x"], -st["y"], st["z"])
        seg = ca.sqrt((le_st[1:, 1] - le_st[:-1, 1]) ** 2 + (le_st[1:, 2] - le_st[:-1, 2]) ** 2)
        s_list = [SX(0.0)]
        for i in range(seg.size1()):
            s_list.append(s_list[-1] + seg[i])
        s_st = ca.vertcat(*s_list)
        stn = fz.stations
        le_ref = np.column_stack([stn.x, stn.y, stn.z]) * TO_BD
        data_sym = _cols(le_st, st["c"], st["ainc"])
        data_ref = np.column_stack([le_ref, stn.c, stn.ainc])
        curve = _SymCurve(s_st, data_sym, ref_line.curve.s, data_ref)
        s_a = _sym_end(curve, fz.ends["root"], True, ref_line.s_nodes[0], ref_line.curve.s[0])
        s_b = _sym_end(curve, fz.ends["tip"], False, ref_line.s_nodes[-1], ref_line.curve.s[-1])
        n = ref_line.n
        from bdfoil_v1.solvers.npllt.line import spacing_fractions  # noqa: PLC0415
        u_nodes, u_cp = spacing_fractions(self.npllt.resolved_n_panels(len(stn.x)), ref_line.spacing)
        s_nodes = ca.vertcat(s_a, s_a + dm(u_nodes[1:-1]) * (s_b - s_a), s_b)
        s_cp = s_a + dm(u_cp) * (s_b - s_a)
        pn = curve.at(s_nodes, ref_line.s_nodes)
        nodes = _quarter(pn)
        for e in fz.node_snap:
            nodes[e if e == 0 else nodes.size1() - 1, 2] = 0.0
        c_nodes = pn["c"]
        pc = curve.at(s_cp, ref_line.s_cp)
        frac = (s_cp - s_nodes[:-1]) / (s_nodes[1:] - s_nodes[:-1])
        dl = nodes[1:, :] - nodes[:-1, :]
        cps = nodes[:-1, :] + cas.scale_rows(frac, dl)
        phi, u_a, u_n = _frames(pc["dle"], pc["a"])
        c1, c2 = c_nodes[:-1], c_nodes[1:]
        chord = 0.5 * (c1 + c2)
        width = ca.sqrt(dl[:, 1] ** 2 + dl[:, 2] ** 2)
        area = chord * width
        c_bar = (2.0 / 3.0) * (c1 ** 2 + c1 * c2 + c2 ** 2) / (c1 + c2)
        zeta = cas.scale_rows(c_bar / area, dl)
        le_strip = cps - 0.25 * cas.scale_rows(chord, u_a)
        return {"nodes": nodes, "cps": cps, "c_bar": c_bar, "zeta": zeta, "u_a": u_a, "u_n": u_n, "chord": chord,
                "width": width, "area": area, "phi": phi, "inc": pc["a"], "le": le_strip}

    # ---------------------------------------------------------------------------------------------- post velocity
    def _tail(self, geo, V, G, P):
        """Residual, coefficients and strip loads from the induced velocity V (n,3); geo: the line dict (SX)."""
        n = self.n_p
        refs, post = self.refs, self.post
        zref = float(self.fz.stations.zref)
        w = cas.cross(V, geo["zeta"])
        norm_w = ca.sqrt(ca.sum2(w * w))
        vn, va = cas.dot(V, geo["u_n"]), cas.dot(V, geo["u_a"])
        alpha = ca.atan2(vn, va)
        re = self.speed * geo["chord"] / self.nu
        ws = self.plan.weights(re)
        cl = self.plan.cl_at_alpha(alpha * DEG, ws, P)
        R = 2.0 * norm_w * G - cl
        area, chord, c_bar, phi = geo["area"], geo["chord"], geo["c_bar"], geo["phi"]
        q = self.q
        # backend.solve
        cm = self.plan.lookup(cl, ws, P, "cm")
        force = cas.scale_rows(2.0 * q * G * area, w)
        couple = cas.scale_rows(-(cm * q * c_bar * area), cas.cross(geo["u_a"], geo["u_n"]))
        zrow = ca.repmat(SX(dm([0.0, 0.0, zref])).T, n, 1)
        lever = geo["cps"] - zrow
        f_tot = ca.sum1(force)
        m_tot = ca.sum1(cas.cross(lever, force) + couple)
        qs = q * refs.sref
        cd_ind, cy_ft, cl_tot = f_tot[0] / qs, f_tot[1] / qs, f_tot[2] / qs
        cl_roll, cm_pitch, cn_yaw = m_tot[0] / (qs * refs.bref), m_tot[1] / (qs * refs.cref), m_tot[2] / (qs * refs.bref)
        sp, cph = ca.sin(phi), ca.cos(phi)
        zero, one = SX.zeros(n, 1), SX.ones(n, 1)
        n0_avl = _cols(zero, -sp, cph)
        qa = q * area
        cn = ca.sum2(force * n0_avl) / qa
        ca_ = force[:, 0] / qa
        cm_c4 = cm * c_bar / chord
        # post.strip_geometry
        inc = geo["inc"] * RAD
        le_avl = geo["le"]
        t_avl = cas.scale_rows(ca.cos(inc), _cols(one, zero, zero)) - cas.scale_rows(ca.sin(inc), n0_avl)
        q_avl = le_avl + 0.25 * cas.scale_rows(chord, t_avl)
        to_bd = SX(dm(TO_BD)).T
        qc = q_avl * ca.repmat(to_bd, n, 1)
        n_bd = _cols(zero, sp, cph)
        # post.strip_post
        cd = self.plan.lookup(cl, ws, P, "cd")
        depth = post.free_surface_height - qc[:, 2]
        if post.wave_drag:
            clv = cl * cph
            dpos = ca.vertcat(*[depth[i] if float(post.free_surface_height - self._qc_ref[i]) > 0.0 else SX(0.0)
                                for i in range(n)])
            cw = clv ** 2 * self.g * chord / (2.0 * self.speed ** 2) * ca.exp(-2.0 * self.g * dpos / self.speed ** 2)
        else:
            cw = zero
        r = qc - zrow
        xhat = _cols(one, zero, zero)
        f_visc = -cas.scale_rows(cd * area / refs.sref, xhat)
        f_wave = -cas.scale_rows(cw * area / refs.sref, xhat)
        m_visc = ca.sum1(cas.cross(r, f_visc)).T
        m_wave = ca.sum1(cas.cross(r, f_wave)).T
        cdvisc = ca.sum1(cd * area) / refs.sref
        cw_tot = -ca.sum1(cw * area) / refs.sref
        # forces.coefficients (near field)
        cx = -(cdvisc + cd_ind) + cw_tot
        induced_m = ca.vertcat(-cl_roll * refs.bref, -cm_pitch * refs.cref, cn_yaw * refs.bref)
        mom = induced_m + m_visc + m_wave
        Y = ca.vertcat(cx, -cy_ft, cl_tot, mom)
        # transfer.strip_loads
        drag = cd + cw
        span = _cols(zero, -cph, sp)
        f_ind = cas.scale_rows(q * area, cas.scale_rows(cn, n_bd) - cas.scale_rows(ca_, xhat))
        F = f_ind - cas.scale_rows(q * area * drag, xhat)
        M = cas.scale_rows(q * area * chord * cm_c4, span)
        return {"R": R, "Y": Y, "Ps": qc, "F": F, "M": M, "alpha": alpha, "cl": cl, "re": re}

    # ---------------------------------------------------------------------------------------------- assembly
    def _build(self):
        if self._built is not None:
            return self._built
        n, n_st, n_pol = self.n_p, self.n_st, self.n_pol
        zsym = self.zsym
        # SX 1: geometry
        le_s, tw_s = SX.sym("le", n_st, 3), SX.sym("twist", n_st, 1)
        st = self._stations(le_s, tw_s)
        geo = self._line(st)
        gkeys = list(geo)
        skeys = ["s", "x", "y", "z", "c", "twist", "ainc"]
        geo_fn = ca.Function("geo", [le_s, tw_s], [geo[k] for k in gkeys] + [st[k] for k in skeys], ["le", "twist"],
                             [f"g_{k}" for k in gkeys] + [f"st_{k}" for k in skeys])
        # SX 3: post velocity (needs the quarter-chord point for the wave drag decision)
        self._qc_ref = self._reference_qc()
        V_s, G_s, P_s = SX.sym("V", n, 3), SX.sym("G", n, 1), SX.sym("P", n_pol, 1)
        geo_in = {k: SX.sym(f"g_{k}", *geo[k].shape) for k in gkeys}
        tail = self._tail(geo_in, V_s, G_s, P_s)
        tkeys = list(tail)
        tail_fn = ca.Function("tail", [geo_in[k] for k in gkeys] + [V_s, G_s, P_s], [tail[k] for k in tkeys],
                              [f"g_{k}" for k in gkeys] + ["V", "G", "P"], tkeys)
        # kernels
        K, K0 = _kernel(zsym, True), _kernel(zsym, False)
        diag = np.arange(n) * n + np.arange(n)
        pair = np.arange(n * n)
        I = np.tile(np.arange(n), n)                      # control point (fast index), pair c = j * n + i
        J = np.repeat(np.arange(n), n)
        off = np.setdiff1d(pair, diag)
        order = np.concatenate([off, diag])
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        Kmap, K0map = K.map(len(off)), K0.map(n)
        # MX
        le, tw = ca.MX.sym("le", n_st, 3), ca.MX.sym("twist", n_st, 1)
        G, P = ca.MX.sym("G", n, 1), ca.MX.sym("P", n_pol, 1)
        g = geo_fn.call({"le": le, "twist": tw})
        nodes, cps, cbar = g["g_nodes"], g["g_cps"], g["g_c_bar"]
        cpT, aT, bT, cT = cps.T, nodes[:-1, :].T, nodes[1:, :].T, cbar.T
        o_off = Kmap(cpT[:, I[off].tolist()], aT[:, J[off].tolist()], bT[:, J[off].tolist()], cT[:, J[off].tolist()])
        o_dia = K0map(cpT, aT, bT, cT)
        allv = ca.horzcat(o_off, o_dia)[:, inv.tolist()]
        vm = [ca.reshape(allv[c, :], n, n) for c in range(3)]
        Vx = U_INF[0] + ca.mtimes(vm[0], G)
        Vy = U_INF[1] + ca.mtimes(vm[1], G)
        Vz = U_INF[2] + ca.mtimes(vm[2], G)
        V = ca.horzcat(Vx, Vy, Vz)
        t = tail_fn.call({**{f"g_{k}": g[f"g_{k}"] for k in gkeys}, "V": V, "G": G, "P": P})
        self._built = {"le": le, "twist": tw, "G": G, "P": P, "g": g, "t": t, "vm": vm, "skeys": skeys,
                       "tail_fn": tail_fn, "gkeys": gkeys}
        return self._built

    def function(self, name: str = "aero") -> ca.Function:
        """(le, twist, G, P) -> (R, Y, Ps, F, M); call with DM or MX arguments."""
        b = self._build()
        t = b["t"]
        return ca.Function(name, [b["le"], b["twist"], b["G"], b["P"]], [t["R"], t["Y"], t["Ps"], t["F"], t["M"]],
                           ["le", "twist", "G", "P"], ["R", "Y", "Ps", "F", "M"])

    def debug_function(self, name: str = "aero_debug") -> ca.Function:
        """Same inputs; outputs the stations (s, x, y, z, c, ainc), the line (nodes, cps), the influence matrix
        (vx, vy, vz), alpha, cl, re and R, Y."""
        b = self._build()
        outs = {f"st_{k}": b["g"][f"st_{k}"] for k in b["skeys"]}
        outs.update({"nodes": b["g"]["g_nodes"], "cps": b["g"]["g_cps"], "vx": b["vm"][0], "vy": b["vm"][1],
                     "vz": b["vm"][2], "alpha": b["t"]["alpha"], "cl": b["t"]["cl"], "re": b["t"]["re"],
                     "R": b["t"]["R"], "Y": b["t"]["Y"]})
        return ca.Function(name, [b["le"], b["twist"], b["G"], b["P"]], list(outs.values()),
                           ["le", "twist", "G", "P"], list(outs))

    def signature(self) -> np.ndarray:
        """Every frozen decision as one integer vector: two models built at nearby states are on the same smooth piece
        (same Jacobian formula, finite differences valid) iff their signatures are equal."""
        fz = self.fz
        tr = fz.track
        br1 = cas.PchipBranches(fz.s_ori, np.column_stack([tr["x"], tr["y"], tr["z"], tr["c"], tr["twist"]]))
        stn = fz.stations
        cs = fz.line.curve.s
        br2 = cas.PchipBranches(cs, np.column_stack([np.column_stack([stn.x, stn.y, stn.z]) * TO_BD, stn.c, stn.ainc]))
        qi = []
        for q in (fz.line.s_nodes, fz.line.s_cp, [cs[0]], [cs[-1]]):
            q = np.asarray(q, float)
            qi += [cas.pchip_interval(cs, np.clip(q, cs[0], cs[-1])), np.where(q < cs[0], -1, np.where(q > cs[-1], 1, 0))]
        kind = {"none": 0, "cut": 1, "extend": 2}
        parts = [[-1 if fz.k_cross is None else fz.k_cross], fz.keep, [fz.idx_wl], fz.anchors_src, fz.alloc,
                 fz.pchip_idx, [-1 if j is None else j for j in fz.chord_j], fz.z_snap, [kind[fz.ends["root"]],
                 kind[fz.ends["tip"]]], fz.node_snap, br1.interior, br1.ends, br2.interior, br2.ends, *qi,
                 self.plan.signature()]
        return np.concatenate([np.asarray(p_, int).ravel() for p_ in parts])

    def jacobian_function(self, name: str = "aero_jac") -> ca.Function:
        """(le, twist, G, P) -> (J_le, J_twist, J_G, J_P): jacobians of stack = [R; Y; vec(Ps); vec(F); vec(M)]
        (column-major vec of the (n, 3) arrays, as casadi.vec). Split with ``split_jacobian``. One factory call per
        output cannot be used (casadi 3.6.5 asserts on several jacobians of an MX map), ca.jacobian per input works."""
        b = self._build()
        t = b["t"]
        stack = ca.vertcat(t["R"], t["Y"], ca.vec(t["Ps"]), ca.vec(t["F"]), ca.vec(t["M"]))
        ins = [b["le"], b["twist"], b["G"], b["P"]]
        return ca.Function(name, ins, [ca.jacobian(stack, s) for s in ins], ["le", "twist", "G", "P"],
                           ["J_le", "J_twist", "J_G", "J_P"])

    def split_jacobian(self, J) -> dict:
        """Rows of a stacked jacobian (or vector) split into the blocks R, Y, Ps, F, M."""
        n = self.n_p
        sizes = {"R": n, "Y": 6, "Ps": 3 * n, "F": 3 * n, "M": 3 * n}
        out, a = {}, 0
        for k, m in sizes.items():
            out[k] = J[a:a + m]
            a += m
        return out

    def line_arguments(self, line, v_mat, G, P) -> list:
        """Numeric arguments of the post-velocity piece (tail) built from bdfoil_v1's own LiftingLine and influence
        matrix: isolates the port of everything after the geometry from the geometry round-off."""
        b = self._build()
        geo = {"nodes": line.nodes, "cps": line.control_points, "c_bar": np.asarray(line.c_bar).reshape(-1, 1),
               "zeta": line.zeta, "u_a": line.u_a, "u_n": line.u_n, "chord": np.asarray(line.chord).reshape(-1, 1),
               "width": np.asarray(line.width).reshape(-1, 1), "area": np.asarray(line.area).reshape(-1, 1),
               "phi": np.radians(np.asarray(line.dihedral)).reshape(-1, 1),
               "inc": np.asarray(line.incidence).reshape(-1, 1), "le": line.le}
        G = np.asarray(G, float).reshape(-1)
        V = U_INF[None, :] + np.einsum("ijk,j->ik", v_mat, G)
        return [geo[k] for k in b["gkeys"]] + [V, G.reshape(-1, 1), np.asarray(P, float).reshape(-1, 1)]

    def _reference_qc(self):
        """Quarter-chord point of the strips at the reference (BD): only used by the wave-drag depth decision."""
        from bdfoil_v1 import post as bpost  # noqa: PLC0415
        raw = self.ref["raw"]
        return bpost.strip_geometry(raw.strips)[1][:, 2]
