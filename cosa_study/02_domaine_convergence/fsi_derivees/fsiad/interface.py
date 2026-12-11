"""StructureModel: the structural side of the FSI of bdfoil_v1 as one CasADi function (SX), every discrete decision
frozen at the reference state.

    sprops (n_st, 7) [EA, EI1, EI2, GJ, beta, xs, ys] per planform station (setup.stiffness; sc = (xs, ys), beta [rad])
    u      (6 n_nodes, 1) global DOFs of the beam (6 per fibre node, body axes)
    Ps, F, M (n_strip, 3) strip loads in the BD frame (the aero outputs)
        ->
    le (n_st, 3), twist (n_st, 1) [deg]   fsi.interface.deform_planform
    Fg (6 n_nodes, 1)                     the global load vector bdStructure assembles from bds.load_set(fibre, tr)
    X (n_nodes, 3), ref (n_el, 3), props (n_el, 4) [EA, EI1, EI2, GJ], axes (3 n_sup, 3) rows e1, e2, e3 of every support
    extras: sc (n_st, 3), R (3 n_el, 3) element axes rows, L (n_el, 1), s_sc / e_sc (abscissa and offset of the shear
    centres on the fibre), p_jig (n_strip, 3), s_ld (n_strip, 1), m_ld (n_strip, 3) transferred loads (s, M + e x F).

Port of bdfoil_v1 fsi.coupling.build_setup (the part that depends on the stiffness), interface.deform_planform /
point_motion / interpolation_matrices, coupling.evaluate's load path (transfer.to_body, interface.section_frames,
c4_line, pull_back, transfer.transfer) and bdStructure's assembly of a LoadSet3D (solver3d.LinearSystem3D.solve).

Constants (they do not depend on sprops): the jig planform, labels, jig frames, JigLine (dry arc extension), the fibre
labels, the support nodes and hints, the attitude (to_body).
Frozen at the reference (numbers of ``ref``): the element and the clip side (0 / L) of every projection on the fibre
(shear centres, loads), the segment and the clip side of tau of every pull-back, the np.interp segments, the PCHIP
branches (tangent of the deformed leading edges, of the fibre), the hoisting of end point loads to nodal loads
(bdStructure's GEOM_TOL), the zero-rotation rows of the Rodrigues increment.
Limit: the PCHIP branches of the fibre tangent are those of the reference, where the x column of the jig fibre is exactly
constant (all interior slopes zero). Exact for any change of sprops that keeps it constant (uniform along the span) and for
the support axes of the case (the supports sit on nodes where that slope stays zero), not for a general per-station change
of (xs, ys) at the other nodes (this tangent only feeds the support axes).
"""
from __future__ import annotations

import casadi as ca
import numpy as np

from . import cas
from .cas import SX, dm

GEOM_TOL = 1e-9                                  # bdStructure model3d.GEOM_TOL: end point loads become nodal loads
_SIGN_W = (1.0, -1.0, 1.0, -1.0)                 # theta_y = -w'
OUTPUTS = ("le", "twist", "Fg", "X", "ref", "props", "axes", "sc", "R", "L", "s_sc", "e_sc", "p_jig", "s_ld", "m_ld")


def _R(ex, ey, ez, k, v):
    """R[k] v for a row vector v (1, 3): rows x_hat, y_hat, z_hat of element k."""
    return ca.horzcat(ca.dot(ex[k, :], v), ca.dot(ey[k, :], v), ca.dot(ez[k, :], v))


def _RT(ex, ey, ez, k, w):
    """R[k]^T w for a row vector w (1, 3)."""
    return w[0] * ex[k, :] + w[1] * ey[k, :] + w[2] * ez[k, :]


def _H(s, L) -> SX:
    """(6, 12) interpolation_matrices(s, L) of one point: local (u, v, w, th_x, th_y, th_z) from the 12 local DOFs."""
    xi = s / L
    nl = (1.0 - xi, xi)
    nh = (1.0 - 3.0 * xi ** 2 + 2.0 * xi ** 3, L * (xi - 2.0 * xi ** 2 + xi ** 3),
          3.0 * xi ** 2 - 2.0 * xi ** 3, L * (-(xi ** 2) + xi ** 3))
    dnh = ((-6.0 * xi + 6.0 * xi ** 2) / L, 1.0 - 4.0 * xi + 3.0 * xi ** 2,
           (6.0 * xi - 6.0 * xi ** 2) / L, -2.0 * xi + 3.0 * xi ** 2)
    H = SX.zeros(6, 12)
    for a, c in zip(nl, (0, 6)):
        H[0, c] = a
    for a, c in zip(nl, (3, 9)):
        H[3, c] = a
    for j, c in enumerate((1, 5, 7, 11)):
        H[1, c] = nh[j]
        H[5, c] = dnh[j]
    for j, c in enumerate((2, 4, 8, 10)):
        H[2, c] = nh[j] * _SIGN_W[j]
        H[4, c] = -dnh[j] * _SIGN_W[j]
    return H


def _clip(raw, state, lo, hi):
    """np.clip(raw, lo, hi) with the frozen side: -1 = lo, +1 = hi, 0 = raw."""
    return lo if state < 0 else (hi if state > 0 else raw)


def _side(raw, lo, hi) -> np.ndarray:
    return np.where(raw <= lo, -1, np.where(raw >= hi, 1, 0))


class StructureModel:
    """See the module docstring. ``ref`` = reference.load_state(twa, tws)."""

    def __init__(self, ref: dict):
        from bdfoil_v1 import geometry  # noqa: PLC0415
        from bdfoil_v1.fsi import interface as itf  # noqa: PLC0415
        self.ref = ref
        su = self.su = ref["setup"]
        pf, fr, fib, line = su.planform, su.frames, su.fibre, su.line
        self.n_st, self.n_nodes = len(pf.x), fib.n_nodes
        self.n_el = self.n_nodes - 1
        self.ndof = 6 * self.n_nodes
        self.n_strip = len(ref["loads"].P)
        self.S = np.asarray(fr.S, float)
        self.chord = np.asarray(pf.c, float)
        self.twist0 = np.asarray(pf.twist, float)

        # supports: node and hint of the 'fibre' axes (None = body axes)
        spec = {s["name"]: s for s in ref["structure"]["supports"]}
        self.supports = []
        for p in su.supports:
            kind = spec[p.name]["axes"]
            if kind not in ("fibre", "global") or (kind == "fibre") != (p.axes is not None):
                raise NotImplementedError(f"support {p.name}: axes {kind!r}")
            self.supports.append((int(p.node), tuple(map(float, spec[p.name]["hint"])) if kind == "fibre" else None))
        self.n_sup = len(self.supports)

        # constants of build_setup: which nodes are stations, frames of the other labels and of the mid-elements
        at_node = {int(k): i for i, k in enumerate(fib.station_node) if k >= 0}
        self.node_station = [at_node.get(k) for k in range(self.n_nodes)]
        self.other = [k for k in range(self.n_nodes) if k not in at_node]
        self.fo = line.frames_at(fib.S[self.other]) if self.other else None
        self.code_other = cas.interp_freeze(fib.S[self.other], line.S)
        self.mid = 0.5 * (fib.S[:-1] + fib.S[1:])
        self.code_mid = cas.interp_freeze(self.mid, line.S)
        self.fm = line.frames_at(self.mid)

        # frozen PCHIP of the fibre tangent (supports) and of the deformed leading edges (section frames)
        self.pchip_fibre = cas.Pchip(fib.S, fib.X, fib.S)
        le_ref = np.column_stack([ref["planform"].x, ref["planform"].y, ref["planform"].z])
        self.pchip_le = cas.Pchip(self.S, le_ref, self.S)

        # frozen projections of the shear centres on the fibre
        loc = su.sc_loc
        self.k_sc = np.asarray(loc.element, int)
        self.side_sc = _side(self._raw_s(su.sc, self.k_sc), 0.0, fib.L[self.k_sc])
        self.theta_ref = itf.point_motion(fib, ref["u"], loc)[1]

        # attitude (to_body), frozen pull-back (segment, clip of tau) and projection of the loads
        att = ref["attitude"]
        self.rot = np.asarray(geometry.rotation_matrix(att.cant, att.rake, att.yaw), float)
        self.shift = np.array([0.0, 0.0, att.sink])
        P, dq = np.asarray(ref["body"].P, float), np.asarray(ref["def_q"], float)
        a, ab = dq[:-1], dq[1:] - dq[:-1]
        t = np.clip(np.einsum("msk,sk->ms", P[:, None, :] - a[None], ab) / (ab * ab).sum(axis=1)[None, :], 0.0, 1.0)
        dist = np.linalg.norm(P[:, None, :] - (a[None] + t[:, :, None] * ab), axis=2)    # as interface.pull_back
        self.seg = np.argmin(dist, axis=1)
        raw_t = (np.einsum("mk,mk->m", P - a[self.seg], ab[self.seg]) / (ab[self.seg] ** 2).sum(axis=1))
        self.side_tau = _side(raw_t, 0.0, 1.0)
        tr = ref["tr"]
        self.k_ld = np.asarray(tr.element, int)
        self.side_ld = _side(self._raw_s(ref["p_jig"], self.k_ld), 0.0, fib.L[self.k_ld])
        Lk = fib.L[self.k_ld]
        self.hoist = np.where(np.asarray(tr.s) <= GEOM_TOL, -1, np.where(np.asarray(tr.s) >= Lk - GEOM_TOL, 1, 0))

    def _raw_s(self, P, k) -> np.ndarray:
        fib = self.su.fibre
        return ((np.asarray(P, float) - fib.X[:-1][k]) * fib.R[k, 0, :]).sum(axis=1)

    # ------------------------------------------------------------------ reference inputs
    def reference_inputs(self) -> dict:
        su, ref = self.su, self.ref
        sprops = np.array([[s.EA, s.EI1, s.EI2, s.GJ, s.beta, s.sc[0], s.sc[1]] for s in su.stiffness], float)
        ld = ref["loads"]
        return {"sprops": sprops, "u": np.asarray(ref["u"], float).reshape(-1, 1), "Ps": np.asarray(ld.P, float),
                "F": np.asarray(ld.F, float), "M": np.asarray(ld.M, float)}

    # ------------------------------------------------------------------ pieces
    def _setup_chain(self, sprops) -> dict:
        """The stiffness-dependent part of coupling.build_setup."""
        su, fib, line, fr = self.su, self.su.fibre, self.su.line, self.su.frames
        EA, EI1, EI2, GJ, beta, xs, ys = (sprops[:, j] for j in range(7))
        sc = dm(fr.le) + cas.scale_rows(xs, dm(fr.chat)) + cas.scale_rows(ys, dm(fr.s_hat))
        if self.other:
            fo = self.fo
            xo = cas.interp_eval(fib.S[self.other], line.S, xs, self.code_other)
            yo = cas.interp_eval(fib.S[self.other], line.S, ys, self.code_other)
            Xo = dm(fo.le) + cas.scale_rows(xo, dm(fo.chat)) + cas.scale_rows(yo, dm(fo.s_hat))
        rows, j = [], 0
        for k in range(self.n_nodes):
            if self.node_station[k] is not None:
                rows.append(sc[self.node_station[k], :])
            else:
                rows.append(Xo[j, :])
                j += 1
        X = ca.vertcat(*rows)
        prop = [cas.interp_eval(self.mid, line.S, c, self.code_mid) for c in (EA, EI1, EI2, GJ, beta)]
        fm = self.fm
        axis1 = cas.scale_rows(ca.cos(prop[4]), dm(fm.chat)) + cas.scale_rows(ca.sin(prop[4]), dm(fm.s_hat))
        refv = -axis1
        # build_fibre / local_axes
        d = X[1:, :] - X[:-1, :]
        L = cas.norm(d)
        ex = d / ca.repmat(L, 1, 3)
        yv = refv - cas.scale_rows(cas.dot(refv, ex), ex)
        ey = yv / ca.repmat(cas.norm(yv), 1, 3)
        ez = cas.cross(ex, ey)
        # support axes from the smooth fibre tangent
        tg = self.pchip_fibre(fib.S, X, fib.S, nu=1)
        tg = tg / ca.repmat(cas.norm(tg), 1, 3)
        axes = []
        for node, hint in self.supports:
            if hint is None:
                axes.append(SX(dm(np.eye(3))))
                continue
            a = tg[node, :] / cas.norm(tg[node, :])
            h = SX(dm(np.asarray(hint, float)).T)
            b = h - ca.dot(h, a) * a
            b = b / cas.norm(b)
            axes.append(ca.vertcat(a, b, cas.cross(a, b)))
        return dict(sc=sc, X=X, ref=refv, props=ca.horzcat(*prop[:4]), axes=ca.vertcat(*axes), L=L, ex=ex, ey=ey, ez=ez)

    def _locate(self, ch, P, k, side):
        """interface.locate with the frozen element ``k`` and clip ``side``: abscissa (m, 1) and offset P - xb (m, 3)."""
        X, L, ex = ch["X"], ch["L"], ch["ex"]
        ss, off = [], []
        for i, ki in enumerate(map(int, k)):
            a = X[ki, :]
            s = _clip(ca.dot(P[i, :] - a, ex[ki, :]), side[i], SX(0.0), L[ki])
            ss.append(s)
            off.append(P[i, :] - (a + s * ex[ki, :]))
        return ca.vertcat(*ss), ca.vertcat(*off)

    def _point_motion(self, ch, u, s, off, k):
        """interface.point_motion of the points rigidly attached to the beam at (element k, abscissa s, offset off)."""
        ex, ey, ez, L = ch["ex"], ch["ey"], ch["ez"], ch["L"]
        d, th = [], []
        for i, ki in enumerate(map(int, k)):
            ue = u[6 * ki:6 * ki + 12]
            loc = ca.horzcat(*[_R(ex, ey, ez, ki, ue[3 * b:3 * b + 3].T) for b in range(4)]).T
            l6 = ca.mtimes(_H(s[i], L[ki]), loc)
            delta, theta = _RT(ex, ey, ez, ki, l6[0:3].T), _RT(ex, ey, ez, ki, l6[3:6].T)
            d.append(delta + cas.cross(theta, off[i, :]))
            th.append(theta)
        return ca.vertcat(*d), ca.vertcat(*th)

    def _frames(self, le, twist):
        """interface.section_frames with the PCHIP tangent: (chat, n, u)."""
        tau = self.pchip_le(self.S, le, self.S, nu=1)
        tau = tau / ca.repmat(cas.norm(tau), 1, 3)
        u = ca.horzcat(SX.zeros(self.n_st, 1), tau[:, 1], tau[:, 2])
        u = u / ca.repmat(cas.norm(u), 1, 3)
        n0 = cas.cross(np.array([[1.0, 0.0, 0.0]]), u)
        t = twist * (np.pi / 180.0)
        xh = ca.repmat(SX(dm([1.0, 0.0, 0.0]).T), self.n_st, 1)
        chat = -cas.scale_rows(ca.cos(t), xh) + cas.scale_rows(ca.sin(t), n0)
        n = cas.scale_rows(ca.cos(t), n0) + cas.scale_rows(ca.sin(t), xh)
        return chat, n, u

    def _pull_back(self, P, def_q, df):
        """interface.pull_back with the frozen segment and tau clip: P_jig (m, 3)."""
        fr = self.su.frames
        jf = (fr.chat, fr.n, fr.u)
        out = []
        for m, i in enumerate(map(int, self.seg)):
            a, ab = def_q[i, :], def_q[i + 1, :] - def_q[i, :]
            tau = _clip(ca.dot(P[m, :] - a, ab) / ca.dot(ab, ab), self.side_tau[m], SX(0.0), SX(1.0))
            qd = a + tau * ab
            c0, c1, c2 = ((1.0 - tau) * v[i, :] + tau * v[i + 1, :] for v in df)
            r = P[m, :] - qd
            det = ca.dot(c0, cas.cross(c1, c2))
            loc = (ca.dot(r, cas.cross(c1, c2)) / det, ca.dot(r, cas.cross(c2, c0)) / det,
                   ca.dot(r, cas.cross(c0, c1)) / det)
            qj = (1.0 - tau) * dm(self.su.jig_q[i]).T + tau * dm(self.su.jig_q[i + 1]).T
            pj = qj
            for lj, v in zip(loc, jf):
                pj = pj + lj * ((1.0 - tau) * dm(v[i]).T + tau * dm(v[i + 1]).T)
            out.append(pj)
        return ca.vertcat(*out)

    def _global_load(self, ch, s, f, m):
        """The global load vector bdStructure assembles from the MemberPointLoad3D (global axes) of the transferred loads
        (end point loads hoisted to nodal loads, the others by the consistent load H^T and T^T)."""
        ex, ey, ez, L = ch["ex"], ch["ey"], ch["ez"], ch["L"]
        acc = [[] for _ in range(self.n_nodes)]
        for i, k in enumerate(map(int, self.k_ld)):
            if self.hoist[i] != 0:
                acc[k if self.hoist[i] < 0 else k + 1].append(ca.horzcat(f[i, :], m[i, :]).T)
                continue
            w = ca.horzcat(_R(ex, ey, ez, k, f[i, :]), _R(ex, ey, ez, k, m[i, :])).T          # local (f, m)
            p = ca.mtimes(_H(s[i], L[k]).T, w)                                                # local 12 consistent load
            for b, node in enumerate((k, k + 1)):
                acc[node].append(ca.horzcat(_RT(ex, ey, ez, k, p[6 * b:6 * b + 3].T),
                                            _RT(ex, ey, ez, k, p[6 * b + 3:6 * b + 6].T)).T)
        return ca.vertcat(*[sum(a, SX.zeros(6, 1)) for a in acc])

    # ------------------------------------------------------------------ function
    def function(self, name: str = "structure") -> ca.Function:
        su, fr = self.su, self.su.frames
        sprops = SX.sym("sprops", self.n_st, 7)
        u = SX.sym("u", self.ndof, 1)
        Ps, F, M = (SX.sym(n, self.n_strip, 3) for n in ("Ps", "F", "M"))

        ch = self._setup_chain(sprops)
        s_sc, e_sc = self._locate(ch, ch["sc"], self.k_sc, self.side_sc)
        d, theta = self._point_motion(ch, u, s_sc, e_sc, self.k_sc)
        # deform_planform: LE' = LE + d + (R(theta) - I)(LE - SC), twist' = twist + theta . u
        shift = d + cas.rodrigues_increment(theta, dm(fr.le) - ch["sc"], self.theta_ref)
        le = dm(fr.le) + shift
        twist = dm(self.twist0) + (180.0 / np.pi) * cas.dot(theta, fr.u)

        # load path of coupling.evaluate
        n = self.n_strip
        sh = ca.repmat(SX(dm(self.shift).T), n, 1)
        rot = dm(self.rot)
        Pb, Fb, Mb = ca.mtimes(Ps - sh, rot), ca.mtimes(F, rot), ca.mtimes(M, rot)
        chat, nn, uu = self._frames(le, twist)
        def_q = le + 0.25 * cas.scale_rows(self.chord, chat)
        p_jig = self._pull_back(Pb, def_q, (chat, nn, uu))
        s_ld, e_ld = self._locate(ch, p_jig, self.k_ld, self.side_ld)
        m_ld = Mb + cas.cross(e_ld, Fb)
        Fg = self._global_load(ch, s_ld, Fb, m_ld)

        R = ca.vertcat(*[ca.vertcat(ch["ex"][k, :], ch["ey"][k, :], ch["ez"][k, :]) for k in range(self.n_el)])
        out = dict(le=le, twist=twist, Fg=Fg, X=ch["X"], ref=ch["ref"], props=ch["props"], axes=ch["axes"], sc=ch["sc"],
                   R=R, L=ch["L"], s_sc=s_sc, e_sc=e_sc, p_jig=p_jig, s_ld=s_ld, m_ld=m_ld)
        return cas.fn(name, dict(sprops=sprops, u=u, Ps=Ps, F=F, M=M), {k: out[k] for k in OUTPUTS})
