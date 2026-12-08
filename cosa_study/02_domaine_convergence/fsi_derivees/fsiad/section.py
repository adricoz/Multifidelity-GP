"""Module 4 of the fsiad port: composite section stiffness of bdStructure as a function of the profile.

``SectionModel(profile_xy, chord, structure).function()`` maps the profile ordinates y/c (n, 1) (abscissae fixed) to
props (7, 1) = [EA, EI1, EI2, GJ, beta, sc_x, sc_y] of bdStructure ``section_composite.foil_section`` (the SectionStiffness
of bdfoil_v1 ``fsi.bdstructure.composite_stiffness``): airfoil_mesh + section_properties (E-weighted centroid, bending
tensor, principal axes) + Saint-Venant torsion (linear-triangle warping, sparse system) + Trefftz shear centre.

Exact derivative with every discrete decision FROZEN at the reference profile (exact on the active piece):
  * leading-edge index, upper/lower side, np.interp segments of y_lo / y_up, duplicate-point removal of the contour;
  * per column the _inner_skin branch: 'plain' (e <= 0), 'flat' (y_up <= y_lo), 'solid' (argmax sample, ym linear in
    y_lo / y_up) or 'roots' (the two bisection roots of distance = e, replaced by Newton steps from the reference root
    on the distance to the frozen nearest polygon segment: exact root and exact implicit derivative);
  * the diagonal of each cell, the _clean merge map / flips / dropped triangles, the beta wrap, the pinned nodes and the
    connected parts of the Saint-Venant system.
Known jumps of bdStructure's function (not smooth, hence frozen, see ``decisions``): the argmax sample of the solid
columns (a plateau / 1e-19 noise near the trailing edge) and the diagonal of cells with nearly equal diagonals move the
mesh nodes by up to a layer thickness under a tiny perturbation; the derivative is that of the reference piece.
The Saint-Venant system (~4000 nodes) is an MX sparse ``solve(K, f, 'csparse')`` (CasADi differentiates it exactly,
no dense inverse). Nothing here uses finite differences.

``kulfan_matrix(weights)`` is the exact linear map w -> profile y of the cosa section (aerosandbox Kulfan, x fixed);
``station_jacobians(ref)`` returns the props and d(props)/dw of every station of the reference planform.
"""
from __future__ import annotations

import math
from pathlib import Path

import casadi as ca
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from . import cas

_MERGE_TOL = 1e-12
_AREA_TOL = 1e-14
_BISECT = 60
_N_SAMPLES = 64
PROPS = ("EA", "EI1", "EI2", "GJ", "beta", "sc_x", "sc_y")


class SectionError(ValueError):
    """Invalid section definition (same meaning as bdStructure's SectionError)."""


# ------------------------------------------------------------------ numeric port of section_composite (decisions)
def read_profile(path) -> np.ndarray:
    """(n, 2) unit-chord coordinates of a .xf / Selig .dat file (port of section_composite.read_profile)."""
    pts = []
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) != 2:
            continue
        try:
            pts.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if len(pts) < 5:
        raise SectionError(f"{path}: moins de 5 points de profil lus")
    return np.array(pts)


def _surfaces_idx(p: np.ndarray):
    """Indices (into the profile) of the upper and lower surfaces, x ascending from the leading edge (_surfaces)."""
    i_le = int(np.argmin(p[:, 0]))
    ia = np.arange(i_le, -1, -1)
    ib = np.arange(i_le, len(p))
    if len(ia) < 2 or len(ib) < 2:
        raise SectionError("profil : le bord d'attaque (x minimal) est en bout de liste")
    for br in (ia, ib):
        if np.any(np.diff(p[br, 0]) < -1e-12):
            raise SectionError("profil : x non monotone sur un extrados ou un intrados")
    a, b = p[ia], p[ib]
    xm = 0.5 * (p[:, 0].min() + min(a[-1, 0], b[-1, 0]))
    if np.interp(xm, a[:, 0], a[:, 1]) >= np.interp(xm, b[:, 0], b[:, 1]):
        return ia, ib
    return ib, ia


def _column_x(x_te: float, n_columns: int, forced) -> np.ndarray:
    k = np.arange(n_columns + 1)
    xs = 0.5 * x_te * (1.0 - np.cos(np.pi * k / n_columns))
    for xf in forced:
        if not (0.0 < xf < x_te):
            continue
        j = int(np.searchsorted(xs, xf))
        h = xs[min(j, len(xs) - 1)] - xs[max(j - 1, 0)]
        xs = xs[np.abs(xs - xf) > 0.3 * h]
        xs = np.sort(np.append(xs, xf))
    xs[0], xs[-1] = 0.0, x_te
    return xs


def _distance(points: np.ndarray, poly: np.ndarray, detail: bool = False):
    """Distance from each point (K, 2) to the closed polygon (M, 2) (_distance); ``detail`` also returns, per point,
    the nearest segment and the clip state of t there (-1: t = 0, 0: interior, +1: t = 1)."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    L2 = (ab ** 2).sum(axis=1)
    if np.any(L2 == 0.0):
        raise NotImplementedError("contour with a zero-length segment")
    ap = points[:, None, :] - a[None, :, :]
    raw = (ap * ab[None]).sum(axis=2) / L2[None]
    t = np.clip(raw, 0.0, 1.0)
    d = ap - t[..., None] * ab[None]
    dist = np.sqrt((d ** 2).sum(axis=2))
    if not detail:
        return dist.min(axis=1)
    seg = dist.argmin(axis=1)
    r = raw[np.arange(len(points)), seg]
    return dist.min(axis=1), seg, np.where(r <= 0.0, -1, np.where(r >= 1.0, 1, 0))


def _skin_columns(xs, y_lo, y_up, poly, e, solid_j=None):
    """(y_sl, y_su, branches) of _inner_skin for every column (same floating-point operations, bisections batched);
    ``branches[k]`` = the frozen decision: ('plain',), ('flat',), ('solid', j) or ('roots', (seg, clip, s), (seg, clip, s)).
    ``solid_j`` {column: j} forces the argmax sample of the solid columns (used to re-run the decisions at a perturbed
    profile on the frozen piece: near the trailing edge the distance is a plateau / noise at 1e-19, so the argmax of
    the numpy code flips under any perturbation)."""
    n = len(xs)
    sl, su, branches, todo = y_lo.copy(), y_up.copy(), [None] * n, []
    for k, x in enumerate(xs):
        if e <= 0.0:
            branches[k] = ("plain",)
        elif y_up[k] - y_lo[k] <= 0.0:
            su[k] = y_lo[k]
            branches[k] = ("flat",)
        else:
            ys = np.linspace(y_lo[k], y_up[k], _N_SAMPLES + 1)
            d = _distance(np.column_stack([np.full_like(ys, x), ys]), poly)
            if d.max() < e:
                j = int(np.argmax(d)) if solid_j is None else solid_j.get(k, -1)
                sl[k] = su[k] = float(ys[j])
                branches[k] = ("solid", j)
            else:
                above = np.nonzero(d >= e)[0]
                i_bot, i_top = int(above[0]), int(above[-1])
                todo.append((k, ys[i_bot - 1], ys[i_bot], ys[i_top + 1], ys[i_top]))
    if todo:
        ks = np.array([t[0] for t in todo])
        px = np.repeat(xs[ks], 2)                                   # per root: bottom then top
        lo = np.array([[t[1], t[3]] for t in todo]).ravel()
        hi = np.array([[t[2], t[4]] for t in todo]).ravel()
        for _ in range(_BISECT):
            mid = 0.5 * (lo + hi)
            below = _distance(np.column_stack([px, mid]), poly) < e
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        s = 0.5 * (lo + hi)
        _, seg, st = _distance(np.column_stack([px, s]), poly, detail=True)
        for i, k in enumerate(ks):
            sl[k], su[k] = s[2 * i], s[2 * i + 1]
            branches[k] = ("roots", (int(seg[2 * i]), int(st[2 * i]), float(s[2 * i])),
                           (int(seg[2 * i + 1]), int(st[2 * i + 1]), float(s[2 * i + 1])))
    return sl, su, branches


def _lin(a, b, num):
    """np.linspace(a, b, num) as a list (a + j step, last = b) for SX or float a, b."""
    step = (b - a) / (num - 1)
    return [a + j * step for j in range(num - 1)] + [b]


def _newton(f, s_ref: float, steps: int):
    """Root of the scalar SX function f(s) from the numeric reference root s_ref (steps Newton iterations). The symbols
    of f other than s may be free: exact root at the reference, exact implicit derivative -f_p / f_s (cas.newton_root
    builds an ca.Function of s alone, which fails when f depends on other symbols)."""
    sym = ca.SX.sym("s")
    fs = f(sym)
    ds = ca.jacobian(fs, sym)
    s = ca.SX(s_ref)
    for _ in range(steps):
        s = s - ca.substitute(fs, sym, s) / ca.substitute(ds, sym, s)
    return s


def _sp(mat) -> ca.DM:
    mat = sparse.csc_matrix(mat)
    mat.sort_indices()
    return ca.DM(ca.Sparsity(mat.shape[0], mat.shape[1], mat.indptr.tolist(), mat.indices.tolist()), mat.data)


def _D(a) -> ca.DM:
    return ca.DM(np.asarray(a, float).reshape(-1, 1))


# ------------------------------------------------------------------ the model
class SectionModel:
    """Composite section stiffness of a foil profile, CasADi with frozen decisions (see the module docstring).

    profile_xy: (n, 2) numeric .xf profile (read_profile); chord [m]; structure: the case's 'structure' dict
    (materials, sections: composite skin / spar / interior / mesh). ``function()`` : y (n,1) -> props (7,1);
    ``jac`` : y -> (props, d props / d y (7, n)). ``decisions(y)`` recomputes the frozen decisions at another profile,
    to check that a perturbation stays on the same piece (finite-difference checks)."""

    def __init__(self, profile_xy, chord: float, structure: dict, newton_steps: int = 2):
        self.p = np.array(profile_xy, float)
        self.chord = float(chord)
        sec = structure["sections"]
        if sec.get("source") != "composite":
            raise NotImplementedError("only sections.source == 'composite' depends on the profile")
        mats = {m["name"]: (float(m["E"]), float(m["G"]), float(m["rho"])) for m in structure["materials"]}
        self.e = float(sec["skin"]["thickness"])
        self.regions = {"skin": mats[sec["skin"]["material"]]}
        self.spar = None
        if sec.get("spar") is not None:
            self.regions["spar"] = mats[sec["spar"]["material"]]
            self.spar = (float(sec["spar"]["x1"]), float(sec["spar"]["x2"]))
        self.interior = sec["interior"]
        if self.interior == "core":
            self.regions["core"] = mats[sec["core_material"]]
        m = sec["mesh"]
        self.n_columns, self.ns, self.ni = int(m["n_columns"]), int(m["n_skin_layers"]), int(m["n_interior_layers"])
        if self.interior not in ("void", "core"):
            raise SectionError(f"interior doit valoir 'void' ou 'core', recu {self.interior!r}")
        if not self.chord > 0.0 or self.e < 0.0:
            raise SectionError("chord > 0 et skin_thickness >= 0 attendus")
        self.n = len(self.p)
        self.y_ref = self.p[:, 1].copy()
        self._freeze()
        self._build_geometry(newton_steps)
        self._build_properties()

    # ---------------------------------------------------------- numeric pass: raw nodes + frozen decisions
    def _raw_nodes(self, p: np.ndarray, solid_j=None):
        """Port of airfoil_mesh up to the structured grid: (xs, X, Y, reg, per-column branches, geometry arrays)."""
        c, e = self.chord, self.e
        iu, il = _surfaces_idx(p)
        up, lo = p[iu] * c, p[il] * c
        x_te = float(min(up[-1, 0], lo[-1, 0]))
        forced = []
        if self.spar is not None:
            x1, x2 = self.spar[0] * c, self.spar[1] * c
            if not (0.0 < x1 < x2 < x_te):
                raise SectionError(f"spar = {self.spar} hors de ]0, bord de fuite[ ou x1 >= x2")
            forced = [x1, x2]
        xs = _column_x(x_te, self.n_columns, forced)
        ip = np.concatenate([iu, il[::-1][:-1]])
        poly = np.vstack([up, lo[::-1][:-1]])
        keep = np.ones(len(poly), dtype=bool)
        keep[1:] = np.any(np.abs(np.diff(poly, axis=0)) > 0.0, axis=1)
        poly, ip = poly[keep], ip[keep]
        if len(poly) > 1 and np.all(poly[0] == poly[-1]):
            poly, ip = poly[:-1], ip[:-1]
        if len(ip) != len(iu) + len(il) - 1:
            raise NotImplementedError("contour with duplicate points removed (closed trailing edge): not frozen here")
        ns = self.ns if e > 0.0 else 0
        nrow = 2 * ns + self.ni + 1
        X, Y = np.empty((len(xs), nrow)), np.empty((len(xs), nrow))
        y_lo = np.interp(xs, lo[:, 0], lo[:, 1])
        y_up = np.interp(xs, up[:, 0], up[:, 1])
        y_sl, y_su, branches = _skin_columns(xs, y_lo, y_up, poly, e, solid_j)
        for k, x in enumerate(xs):
            X[k] = x
            Y[k] = np.concatenate([np.linspace(y_lo[k], y_sl[k], ns + 1)[:-1] if ns else np.empty(0),
                                   np.linspace(y_sl[k], y_su[k], self.ni + 1),
                                   np.linspace(y_su[k], y_up[k], ns + 1)[1:] if ns else np.empty(0)])
        reg = np.empty((len(xs) - 1, nrow - 1), dtype=int)
        for k in range(len(xs) - 1):
            xm = 0.5 * (xs[k] + xs[k + 1])
            in_spar = self.spar is not None and forced[0] <= xm <= forced[1]
            inner = 1 if in_spar else (2 if self.interior == "core" else -1)
            reg[k, :ns] = 0
            reg[k, ns:ns + self.ni] = inner
            reg[k, ns + self.ni:] = 0
        if np.all(reg < 0):
            raise SectionError("aucune region maillee : skin_thickness = 0, interior 'void' et pas de barreau")
        return dict(xs=xs, X=X, Y=Y, reg=reg, branches=branches, iu=iu, il=il, up=up, lo=lo, ip=ip, poly=poly, ns=ns,
                    nrow=nrow)

    @staticmethod
    def _mesh_decisions(X, Y, reg, short=None):
        """Port of structured_mesh + _clean on the raw grid: final node -> raw index, triangles, regions and the
        diagonal choice of every cell (``short``: True = split a-c; given = the frozen choice of the reference)."""
        ni, nj = X.shape[0] - 1, X.shape[1] - 1
        idx = np.arange((ni + 1) * (nj + 1)).reshape(ni + 1, nj + 1)
        nodes = np.column_stack([X.ravel(), Y.ravel()])
        a, b, cc, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        if short is None:
            # bdStructure's rule since 2026-12-08 (THEORY.md §10.5): the diagonal follows the parity of i + j, no longer
            # the lengths of the diagonals, so it is the same for every profile (nothing to freeze any more)
            short = (np.add.outer(np.arange(ni), np.arange(nj)) % 2) == 0
        t = np.where(short[..., None, None], np.stack([a, b, cc, a, cc, d], -1).reshape(ni, nj, 2, 3),
                     np.stack([a, b, d, b, cc, d], -1).reshape(ni, nj, 2, 3))
        ok = reg >= 0
        tri = t[ok].reshape(-1, 3)
        regs = np.repeat(reg[ok], 2)
        span = float(np.ptp(nodes, axis=0).max())
        key = np.round(nodes / (_MERGE_TOL * max(span, 1e-300))).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        nodes_u = nodes[first]
        tri = inverse[tri]
        good = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
        tri, regs = tri[good], regs[good]
        p = nodes_u[tri]
        area = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                      - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        flip = area < 0.0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        keep = np.abs(area) > _AREA_TOL * max(span, 1e-300) ** 2
        tri, regs = tri[keep], regs[keep]
        used = np.unique(tri)
        renum = -np.ones(len(nodes_u), dtype=int)
        renum[used] = np.arange(len(used))
        return first[used], renum[tri], regs, short

    def _freeze(self) -> None:
        r = self._raw_nodes(self.p)
        self.raw = r
        self.solid_j = {k: b[1] for k, b in enumerate(r["branches"]) if b[0] == "solid"}
        self.src, tri, regs, self.short = self._mesh_decisions(r["X"], r["Y"], r["reg"])
        names = ("skin", "spar", "core")
        used = sorted(set(regs.tolist()))                       # airfoil_mesh: keep the regions present, renumbered
        self.region_names = tuple(names[k] for k in used)
        missing = [nm for nm in self.region_names if nm not in self.regions]
        if missing:
            raise SectionError(f"materiau manquant pour les regions {missing}")
        remap = -np.ones(len(names), dtype=int)
        remap[used] = np.arange(len(used))
        self.tri, self.region = tri, remap[regs]
        self.xn = r["X"].ravel()[self.src]
        self.E = np.array([self.regions[self.region_names[k]][0] for k in self.region])
        self.G = np.array([self.regions[self.region_names[k]][1] for k in self.region])
        self.y0_nodes = r["Y"].ravel()[self.src]
        if not np.all(self._areas(self.y0_nodes) > 0.0):
            raise SectionError("triangle(s) d'aire nulle ou negative")

    def _areas(self, yn):
        t, x = self.tri, self.xn
        return 0.5 * ((x[t[:, 1]] - x[t[:, 0]]) * (yn[t[:, 2]] - yn[t[:, 0]])
                      - (x[t[:, 2]] - x[t[:, 0]]) * (yn[t[:, 1]] - yn[t[:, 0]]))

    def decisions(self, y) -> dict:
        """The frozen decisions of the numeric pass at the profile ordinates y (n,), as a comparable dict (the argmax
        sample of the solid columns and the diagonal of every cell kept at their reference values: both are ties
        or near-ties of the numpy code, see _skin_columns)."""
        p = self.p.copy()
        p[:, 1] = np.asarray(y, float).ravel()
        r = self._raw_nodes(p, self.solid_j)
        src, tri, regs, _ = self._mesh_decisions(r["X"], r["Y"], r["reg"], self.short)
        M = len(r["ip"])

        def feat(seg, st):                                    # nearest feature: an edge interior or a vertex
            return ("e", seg) if st == 0 else ("v", seg if st < 0 else (seg + 1) % M)
        br = [("roots", feat(*b[1][:2]), feat(*b[2][:2])) if b[0] == "roots" else b for b in r["branches"]]
        return dict(iu=r["iu"], il=r["il"], ip=r["ip"], branches=br, src=src, tri=tri, regs=regs, M=M)

    @staticmethod
    def same_decisions(d1: dict, d2: dict) -> bool:
        """Same piece: identical surfaces, contour, merge map, triangles, regions and column branches. A root whose
        nearest feature passes between an edge interior and one of its end vertices stays on the same C1 piece of the
        distance function (the value and the gradient of the distance to the line and to the vertex agree there), so
        it is compatible."""
        M = d1["M"]

        def compatible(f, g):
            if f == g:
                return True
            if f[0] == g[0]:
                return False
            e, v = (f, g) if f[0] == "e" else (g, f)
            return v[1] in (e[1], (e[1] + 1) % M)
        same = all(np.array_equal(d1[k], d2[k]) for k in ("iu", "il", "ip", "src", "tri", "regs"))
        for b1, b2 in zip(d1["branches"], d2["branches"]):
            if b1[0] != b2[0]:
                return False
            if b1[0] == "solid":
                same &= b1 == b2
            elif b1[0] == "roots":
                same &= compatible(b1[1], b2[1]) and compatible(b1[2], b2[2])
        return bool(same)

    # ---------------------------------------------------------- symbolic geometry: y -> node ordinates
    def _build_geometry(self, steps: int) -> None:
        r, c = self.raw, self.chord
        y = ca.SX.sym("y", self.n)
        sy = y * c
        lo_y, up_y = sy[r["il"].tolist()], sy[r["iu"].tolist()]
        poly_x, poly_y = r["poly"][:, 0], sy[r["ip"].tolist()]
        xs = r["xs"]
        y_lo = cas.interp_eval(xs, r["lo"][:, 0], lo_y, cas.interp_freeze(xs, r["lo"][:, 0]))
        y_up = cas.interp_eval(xs, r["up"][:, 0], up_y, cas.interp_freeze(xs, r["up"][:, 0]))
        ns, ni, e, M = r["ns"], self.ni, self.e, len(poly_x)

        def root(x, seg, st, s_ref):
            j = (seg + 1) % M
            ax, bx = float(poly_x[seg]), float(poly_x[j])
            ay, by = poly_y[seg], poly_y[j]

            def dist(s):
                apx, apy, abx, aby = x - ax, s - ay, bx - ax, by - ay
                t = (apx * abx + apy * aby) / (abx * abx + aby * aby) if st == 0 else float(st > 0)
                dx, dy = apx - t * abx, apy - t * aby
                return ca.sqrt(dx * dx + dy * dy) - e
            return _newton(dist, s_ref, steps)

        cols = []
        for k, x in enumerate(xs):
            lo_k, up_k, br = y_lo[k], y_up[k], r["branches"][k]
            if br[0] == "plain":
                sl, su = lo_k, up_k
            elif br[0] == "flat":
                sl = su = lo_k
            elif br[0] == "solid":
                j = br[1]
                sl = su = lo_k if j == 0 else (up_k if j == _N_SAMPLES else lo_k + j * ((up_k - lo_k) / _N_SAMPLES))
            else:
                sl, su = (root(float(x), *br[1]), root(float(x), *br[2]))
            col = ((_lin(lo_k, sl, ns + 1)[:-1] if ns else []) + _lin(sl, su, ni + 1)
                   + (_lin(su, up_k, ns + 1)[1:] if ns else []))
            cols.append(ca.vertcat(*col))
        yraw = ca.vertcat(*cols)
        self.geom = ca.Function("geom", [y], [yraw[self.src.tolist()]], ["y"], ["y_nodes"])
        err = np.abs(np.asarray(self.geom(self.y_ref)).ravel() - self.y0_nodes).max()
        if err > 1e-12 * c:
            raise RuntimeError(f"symbolic nodes differ from the numeric pass by {err:.2e}")
        self.node_error = float(err)

    # ---------------------------------------------------------- properties (MX, sparse Saint-Venant solve)
    def _build_properties(self) -> None:
        y = ca.MX.sym("y", self.n)
        yn = self.geom(y)
        t, E, G, n_all = self.tri, self.E, self.G, len(self.xn)
        Ed, Gd = _D(E), _D(G)
        gx = [_D(self.xn[t[:, k]]) for k in range(3)]
        gy = [yn[t[:, k].tolist()] for k in range(3)]
        area = 0.5 * ((gx[1] - gx[0]) * (gy[2] - gy[0]) - (gx[2] - gx[0]) * (gy[1] - gy[0]))

        def int_fg(a, f, g):
            return a / 12.0 * ((f[0] * g[0] + f[1] * g[1] + f[2] * g[2]) + (f[0] + f[1] + f[2]) * (g[0] + g[1] + g[2]))

        EA = ca.sum1(Ed * area)
        xc = ca.sum1(Ed * area * ((gx[0] + gx[1] + gx[2]) / 3.0)) / EA
        yc = ca.sum1(Ed * area * ((gy[0] + gy[1] + gy[2]) / 3.0)) / EA
        Xc, Yc = [g - xc for g in gx], [g - yc for g in gy]
        EIxx = ca.sum1(Ed * int_fg(area, Yc, Yc))
        EIyy = ca.sum1(Ed * int_fg(area, Xc, Xc))
        EIxy = ca.sum1(Ed * int_fg(area, Xc, Yc))
        inertia = ca.Function("inertia", [y], [EIxx, EIyy, EIxy])
        ixx, iyy, ixy = (float(v) for v in inertia(self.y_ref))
        beta0 = 0.5 * math.atan2(2.0 * ixy, iyy - ixx)
        wrap = -math.pi / 2.0 if beta0 > math.pi / 4.0 else (math.pi / 2.0 if beta0 <= -math.pi / 4.0 else 0.0)
        self.beta_wrap = wrap
        beta = 0.5 * ca.atan2(2.0 * EIxy, EIyy - EIxx) + wrap
        cb, sb = ca.cos(beta), ca.sin(beta)
        EI1 = EIxx * cb * cb + EIyy * sb * sb - 2.0 * EIxy * sb * cb
        EI2 = EIxx * sb * sb + EIyy * cb * cb + 2.0 * EIxy * sb * cb

        # ---- Saint-Venant: the active (G > 0) triangles, local node numbering, parts and pinned nodes (frozen)
        act = np.nonzero(G > 0.0)[0]
        if act.size == 0:
            raise NotImplementedError("no shear-carrying region (G = 0 everywhere): GJ = 0")
        sub = (lambda v: v) if act.size == len(G) else (lambda v: v[act.tolist()])
        used = np.unique(t[act])
        loc = -np.ones(n_all, dtype=int)
        loc[used] = np.arange(len(used))
        tl = loc[t[act]]
        nl, m = len(used), len(act)
        ii, jj = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
        rows, cols = tl[:, ii].ravel(), tl[:, jj].ravel()
        n_parts, labels = connected_components(sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(nl, nl)),
                                               directed=False)
        pinned = np.zeros(nl, dtype=bool)
        pinned[np.unique(labels, return_index=True)[1]] = True
        free = np.nonzero(~pinned)[0]
        nf = len(free)
        fid = -np.ones(nl, dtype=int)
        fid[free] = np.arange(nf)

        a_, G_ = sub(area), sub(Gd)
        x_ = [sub(g) for g in Xc]
        y_ = [sub(g) for g in Yc]
        b = [y_[1] - y_[2], y_[2] - y_[0], y_[0] - y_[1]]
        cc = [x_[2] - x_[1], x_[0] - x_[2], x_[1] - x_[0]]
        dNdx, dNdy = [v / (2.0 * a_) for v in b], [v / (2.0 * a_) for v in cc]
        xm, ym = (x_[0] + x_[1] + x_[2]) / 3.0, (y_[0] + y_[1] + y_[2]) / 3.0
        ga = G_ * a_
        ke = [ga * (dNdx[i] * dNdx[j] + dNdy[i] * dNdy[j]) for i in range(3) for j in range(3)]
        fe = [ga * (dNdx[i] * ym - dNdy[i] * xm) for i in range(3)]
        cvec = ca.vec(ca.horzcat(*ke).T)                                   # contribution q = 3 m' 3 + 3 i + j
        fvec = ca.vec(ca.horzcat(*fe).T)                                   # contribution q = 3 m' + i
        r_, c_ = fid[rows].reshape(m, 9), fid[cols].reshape(m, 9)
        q = np.flatnonzero(((r_ >= 0) & (c_ >= 0)).ravel())
        keys = c_.ravel()[q] * nf + r_.ravel()[q]                           # CSC order: column major
        ukeys, slot = np.unique(keys, return_inverse=True)
        colind = np.concatenate([[0], np.cumsum(np.bincount(ukeys // nf, minlength=nf))])
        sp_k = ca.Sparsity(nf, nf, colind.tolist(), (ukeys % nf).tolist())
        S = sparse.csc_matrix((np.ones(q.size), (slot.ravel(), q)), shape=(len(ukeys), 9 * m))
        K = ca.MX(sp_k, ca.mtimes(_sp(S), cvec))
        qf = np.flatnonzero((fid[tl] >= 0).ravel())
        Sf = sparse.csc_matrix((np.ones(qf.size), (fid[tl].ravel()[qf], qf)), shape=(nf, 3 * m))
        omega_f = ca.solve(K, ca.mtimes(_sp(Sf), fvec), "csparse")
        omega = ca.mtimes(_sp(sparse.csc_matrix((np.ones(nf), (free, np.arange(nf))), shape=(nl, nf))), omega_f)
        # per connected part: E-weighted mean of omega set to zero (area weights when the part has E = 0)
        tri_part, E_act = labels[tl[:, 0]], E[act]
        shifts = []
        for k in range(n_parts):
            sel = np.nonzero(tri_part == k)[0].tolist()
            wgt = (_D(E_act[sel]) if np.any(E_act[sel] > 0.0) else _D(np.ones(len(sel)))) * a_[sel]
            wm = sum(omega[tl[sel, i].tolist()] for i in range(3)) / 3.0
            shifts.append(ca.sum1(wgt * wm) / ca.sum1(wgt))
        omega = omega - ca.mtimes(_sp(sparse.csc_matrix((np.ones(nl), (np.arange(nl), labels)),
                                                        shape=(nl, n_parts))), ca.vertcat(*shifts))
        w = [omega[tl[:, k].tolist()] for k in range(3)]
        dwdx = dNdx[0] * w[0] + dNdx[1] * w[1] + dNdx[2] * w[2]
        dwdy = dNdy[0] * w[0] + dNdy[1] * w[1] + dNdy[2] * w[2]
        r2 = int_fg(a_, x_, x_) + int_fg(a_, y_, y_)
        GJ = ca.sum1(G_ * (r2 + dwdy * a_ * xm - dwdx * a_ * ym))
        # ---- Trefftz shear centre (all triangles; omega = 0 on the nodes of inactive regions)
        omega_all = ca.mtimes(_sp(sparse.csc_matrix((np.ones(nl), (used, np.arange(nl))), shape=(n_all, nl))), omega)
        W = [omega_all[t[:, k].tolist()] for k in range(3)]
        Bx = ca.sum1(Ed * int_fg(area, W, Xc))
        By = ca.sum1(Ed * int_fg(area, W, Yc))
        det = EIyy * EIxx - EIxy * EIxy                                    # M = [[EIxy, -EIyy], [EIxx, -EIxy]]
        xp = (Bx * EIxy - EIyy * By) / det
        yp = (EIxx * Bx - EIxy * By) / det
        props = ca.vertcat(EA, EI1, EI2, GJ, beta, xc + xp, yc + yp)
        self.f = ca.Function("section", [y], [props], ["y"], ["props"])
        self.jac = ca.Function("section_jac", [y], [props, ca.jacobian(props, y)], ["y"], ["props", "dprops_dy"])
        self.info = dict(n_nodes=n_all, n_triangles=len(t), n_free=nf, n_parts=int(n_parts), beta_wrap=wrap,
                         regions=self.region_names, node_error=self.node_error,
                         branches={k: sum(b[0] == k for b in self.raw["branches"])
                                   for k in ("plain", "flat", "solid", "roots")})

    # ---------------------------------------------------------- interface
    def function(self) -> ca.Function:
        """y (n,1) profile y/c -> props (7,1) = [EA, EI1, EI2, GJ, beta, sc_x, sc_y]."""
        return self.f

    def props(self, y=None) -> np.ndarray:
        """Numeric props (7,) at y (default: the reference profile)."""
        return np.asarray(self.f(self.y_ref if y is None else np.asarray(y, float))).ravel()

    def jacobian(self, y=None) -> np.ndarray:
        """Numeric d(props)/dy (7, n) at y (default: the reference profile)."""
        return np.asarray(self.jac(self.y_ref if y is None else np.asarray(y, float))[1])


# ------------------------------------------------------------------ Kulfan map and per-station Jacobians
def _coords(w) -> np.ndarray:
    from src.foil_codes import FoilCodes  # noqa: PLC0415  (cosa on sys.path: import reference)
    return np.asarray(FoilCodes.section(np.asarray(w, float)).coordinates)


def kulfan_affine(weights=None):
    """(A (n, 16), y0 (n,)): the profile ordinates of the cosa section are y = A w + y0 (y0 = the trailing-edge
    thickness term), exactly (aerosandbox Kulfan is linear in the weights, x fixed). A[:, j] = y(e_j) - y(0)."""
    base = _coords(np.zeros(16))
    A = np.column_stack([_coords(np.eye(16)[j])[:, 1] - base[:, 1] for j in range(16)])
    return A, base[:, 1]


def kulfan_matrix(weights=None) -> np.ndarray:
    """The exact linear map w -> profile y (n, 16) of the cosa section (``weights`` is not needed: the map is linear and
    x is fixed; accepted for the interface). The profile is y = A w + y0, with y0 from ``kulfan_affine``."""
    return kulfan_affine(weights)[0]


def station_jacobians(ref: dict):
    """(props (n_st, 7), dprops_dw (n_st, 7, 16)) at the reference of every station of ref['setup'].planform: one
    SectionModel per distinct (chord rounded to 1e-9 m, section), as bdfoil_v1 memoises the composite stiffness."""
    pf = ref["setup"].planform
    A = kulfan_matrix(ref["weights"])
    cache, out_p, out_j = {}, [], []
    for c, k in zip(np.asarray(pf.c, float), pf.section_idx):
        key = (round(float(c), 9), int(k))
        if key not in cache:
            path = Path(pf.sections[key[1]].path)
            if path.resolve() != Path(ref["xf"]).resolve():
                raise NotImplementedError(f"section {path} is not the Kulfan section of the weights")
            model = SectionModel(read_profile(path), key[0], ref["structure"])
            cache[key] = (model.props(), model.jacobian() @ A)
        out_p.append(cache[key][0])
        out_j.append(cache[key][1])
    return np.array(out_p), np.array(out_j)
