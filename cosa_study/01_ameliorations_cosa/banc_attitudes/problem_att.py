"""
Attitude bench: the problem family of ../benchmark/problems.py (imported, unchanged) with n_att attitude unknowns,
non-linear balance efforts, C wind conditions and L code levels with a cost table per level.

Inputs x = (z_1..z_K, cant, rake, yaw) as in the loops' model. Unknowns, in this order: yaw, cant, rake (the first
n_att of them); the others stay at cant 4, rake 0. Level l has the "lowness" f_l = mu (L - l) / (L - 1) (mu =
bias_scale, 1 by default; f_1 = mu, top level = truth), b_l = 1 + 0.05 f_l:
    phi_i(s) = (1 - nl) s + nl r_i tanh(s / r_i)        softening law, nl in [0, 1) (0 = linear), r = (4, 3, 1.5) deg
    s_y = yaw + C z_1,  s_c = cant - 4 + 0.3 C z_2,  s_r = rake + 0.15 C z_1    (zero-force attitudes move with z)
    Fy = b S0 phi_y(s_y) (1 + 0.02 (cant - 4))                                   balanced by yaw:  Fy = T_j
    Mx = 0.3 Fy + [n_att >= 2] b R0 phi_c(s_c)                                   balanced by cant: Mx = 0.3 T_j + E_cj
    My = [n_att >= 3] (0.1 Fy + b P0 phi_r(s_r)), else 0.05 z_1 + 0.01 yaw       balanced by rake: My = 0.1 T_j + E_rj
    Fx = -[cd0_l(z) + ki_l(z) Fy^2 + KD ((Mx - 0.3 Fy)^2 + [n_att >= 3] (My - 0.1 Fy)^2)]
         - [n_att < 3] 0.002 rake^2 - 0.0005 f z_2
    Fz = 0.5 Fy + 0.01 z_2,  Mz = 0.2 Fx,  output 7 = -1 - 0.1 s_y^2  (as problems.py)
With n_att = 1 and nl = 0 this is exactly problems.Problem.truth (test_banc.py checks it).
E_cj = R0 phi_c(0.8 + 1.2 q_j), E_rj = P0 phi_r(0.4 + 0.3 q_j), q_j = (T_j - 0.10) / 0.15: the top-level s_c, s_r.
At an equilibrium the balanced extra terms equal E_cj, E_rj, so the speed keeps the closed form of problems.py plus a
constant per condition, V_l(z) = mean_j [V0 - G (cd0_l + ki_l T_j^2 + KD (E_cj^2 + E_rj^2) + 0.0005 f z_2)], and the
same exact gradient; the equilibrium attitudes are exact too (triangular: s_c, s_r, then s_y, each a monotone scalar
inversion of phi solved by Newton to round-off). Existence = the attitudes inside the box of the loops' model.
Cost of a run at level l: per_attitude_s (every run) + per_section_s (the first run of a section at that level).

Standard cases (common ground of comparison), StdProblem: "forrester" (K = 1) and "hartmann6" (K = 6). The z-part of
the profile drag is a standard multi-fidelity test function g_l of x = (z + BOX) / (2 BOX) in [0, 1]^K, the repo's own
levels: Forrester f_low / f_high (benchmarks/cokriging/forrester_checks.py), Hartmann 6 U_k(x + delta / k), k = 1..L-1,
then Hartmann itself (benchmarks/bench_lib.HartmannMF, delta 0.05):
    cd0_l(z) = 0.02 + STD_DEPTH (g_l(x) - g_max) / (g_max - g_min),   [g_min, g_max] = range of g_L over the box
STD_DEPTH = 0.003, so the true speed spans G STD_DEPTH = 0.3 kt over the box (the global depth of the other cases).
The bench's own level biases are off (bias_scale 0, beta 0): V_l(z) = a - G STD_DEPTH g_l(x) / (g_max - g_min) with
the same a at every level, so optimum, local optima and ranking are those of g_L (test_banc.py checks it).
"""
import ast
import functools
import hashlib
from dataclasses import dataclass, fields

import numpy as np

import _paths  # noqa: F401  (benchmark folder, mfego, cosa on sys.path)
import problems as pb

ATT_BOX = np.array([(0.0, 8.0), (-1.5, 1.5), (-6.0, 6.0)])      # cant, rake, yaw (vpp_optimize.ATTITUDE_BOUNDS)
ATT_DEFAULT = np.array([4.0, 0.0, 0.0])                         # cant, rake, yaw
UNKNOWN_COL = [2, 0, 1]          # unknown i (yaw, cant, rake) -> attitude column (cant, rake, yaw order)
BALANCED = [1, 3, 4]             # unknown i -> the effort it balances (Fy, Mx, My)
SREF = np.array([4.0, 3.0, 1.5])  # phi's softening scale per unknown (yaw, cant, rake) [deg]
R0, P0, KD = 0.05, 0.2, 0.2
# the present two levels (two_basins.CODE_TIMES) and a CFD-type level: no per-section cost, T per attitude
LEVEL_COSTS = [{"per_section_s": 0.0, "per_attitude_s": 0.4}, {"per_section_s": 220.0, "per_attitude_s": 8.0}]


def cost_table(n_levels, cfd_s=None):
    if n_levels == 2:
        return [dict(c) for c in LEVEL_COSTS]
    if n_levels == 3 and cfd_s:
        return [dict(c) for c in LEVEL_COSTS] + [{"per_section_s": 0.0, "per_attitude_s": float(cfd_s)}]
    raise ValueError("presets: 2 levels, or 3 levels with cfd_s (per-attitude time of the CFD-type level)")


def _z2(z):
    """z_2 (0 for a one-dimensional section space)."""
    return z[:, 1] if z.shape[1] > 1 else np.zeros(len(z))


def phi(s, i, nl):
    return (1.0 - nl) * s + nl * SREF[i] * np.tanh(s / SREF[i])


def phi_inv(y, i, nl):
    """s with phi_i(s) = y (phi odd, increasing, concave for s > 0: Newton from s = y converges monotonically)."""
    y = np.asarray(y, dtype=float)
    s = y.copy()
    for _ in range(100):
        d = (1.0 - nl) + nl / np.cosh(s / SREF[i]) ** 2
        step = (phi(s, i, nl) - y) / d
        s = s - step
        if np.all(np.abs(step) <= 1e-15 * (1.0 + np.abs(s))):
            break
    assert np.allclose(phi(s, i, nl), y, rtol=0, atol=1e-13), "phi inversion did not converge"
    return s


@dataclass
class AttProblem(pb.Problem):
    n_att: int = 1
    nl: float = 0.0
    bias_scale: float = 1.0
    costs: list = None               # one {"per_section_s", "per_attitude_s"} per level

    def __post_init__(self):
        assert 1 <= self.n_att <= 3 and 0.0 <= self.nl < 1.0
        if self.costs is None:
            self.costs = cost_table(self.n_levels)
        assert len(self.costs) == self.n_levels

    # --- layout ---------------------------------------------------------------------------------------------------
    @property
    def unknown_cols(self):          # columns of x of the unknown attitudes
        return [self.k + UNKNOWN_COL[i] for i in range(self.n_att)]

    @property
    def balanced(self):
        return BALANCED[:self.n_att]

    @property
    def box(self):                   # (n_att, 2) box of the unknowns
        return ATT_BOX[[UNKNOWN_COL[i] for i in range(self.n_att)]]

    @property
    def code_times(self):            # the Runner's format (two_basins.CODE_TIMES)
        return {"run": {l + 1: c["per_attitude_s"] for l, c in enumerate(self.costs)},
                "polar": {l + 1: c["per_section_s"] for l, c in enumerate(self.costs) if c["per_section_s"] > 0}}

    def q(self):
        return (np.asarray(self.targets) - 0.10) / 0.15

    def extra_targets(self):
        """(C, 2): E_c, E_r of each condition (0 where the unknown does not exist)."""
        e_c = R0 * phi(0.8 + 1.2 * self.q(), 1, self.nl) * (self.n_att >= 2)
        e_r = P0 * phi(0.4 + 0.3 * self.q(), 2, self.nl) * (self.n_att >= 3)
        return np.column_stack([e_c, e_r])

    def balance_targets(self):
        """(C, n_att): the targets of the balanced efforts (Fy, Mx, My)."""
        t = np.asarray(self.targets, dtype=float)
        e = self.extra_targets()
        return np.column_stack([t, 0.3 * t + e[:, 0], 0.1 * t + e[:, 1]])[:, :self.n_att]

    def x_default(self, z):
        return np.r_[np.asarray(z, dtype=float), ATT_DEFAULT]

    def fingerprint(self) -> str:
        extra = np.array([self.n_att, self.nl, self.bias_scale] + [v for c in self.costs for v in c.values()])
        return hashlib.sha1((super().fingerprint() + extra.tobytes().hex()).encode()).hexdigest()[:12]

    # --- the analytic codes -----------------------------------------------------------------------------------------
    def lowness(self, level):
        return self.bias_scale * super().lowness(level)

    def truth(self, x, level):
        x, k, f, n, nl = np.atleast_2d(x), self.k, self.lowness(level), self.n_att, self.nl
        z, cant, rake, yaw = x[:, :k], x[:, k], x[:, k + 1], x[:, k + 2]
        c, b = self.c_shift, 1 + 0.05 * f
        s_y = yaw + c * z[:, 0]
        fy = b * pb.S0 * phi(s_y, 0, nl) * (1 + 0.02 * (cant - 4.0))
        ki = (1 - 0.1 * f) * pb.KI * (1 + self.beta * z[:, 0] / pb.BOX)
        e_c = b * R0 * phi(cant - 4.0 + 0.3 * c * _z2(z), 1, nl) if n >= 2 else 0.0 * fy
        e_r = b * P0 * phi(rake + 0.15 * c * z[:, 0], 2, nl) if n >= 3 else 0.0 * fy
        mx = 0.3 * fy + e_c
        my = 0.1 * fy + e_r if n >= 3 else 0.05 * z[:, 0] + 0.01 * yaw
        fx = -(self.cd0(z, level) + ki * fy ** 2 + KD * (e_c ** 2 + e_r ** 2)) \
            - (0.002 * rake ** 2 if n < 3 else 0.0) - 0.0005 * f * _z2(z)
        return np.column_stack([fx, fy, 0.5 * fy + 0.01 * _z2(z), mx, my, 0.2 * fx, -1.0 - 0.1 * s_y ** 2])

    def equilibrium(self, z, level):
        """Exact equilibrium attitudes (m, C, 3) in the (cant, rake, yaw) order, on the code of `level`."""
        z, f, nl, c = np.atleast_2d(z), self.lowness(level), self.nl, self.c_shift
        b, e = 1 + 0.05 * f, self.extra_targets()
        out = np.zeros((len(z), len(self.targets), 3))
        for j, t in enumerate(self.targets):
            cant = 4.0 + (phi_inv(e[j, 0] / (b * R0), 1, nl) - 0.3 * c * _z2(z) if self.n_att >= 2 else 0.0 * z[:, 0])
            rake = phi_inv(e[j, 1] / (b * P0), 2, nl) - 0.15 * c * z[:, 0] if self.n_att >= 3 else 0.0 * z[:, 0]
            yaw = phi_inv(t / (b * pb.S0 * (1 + 0.02 * (cant - 4.0))), 0, nl) - c * z[:, 0]
            out[:, j] = np.column_stack([cant, rake, yaw])
        return out

    def level_speed(self, z, level):
        """Exact VPP speed on level `level` (closed form + constant per condition), NaN outside the admissible set or
        when an equilibrium attitude leaves the box of the unknowns."""
        z, f = np.atleast_2d(z), self.lowness(level)
        ki = (1 - 0.1 * f) * pb.KI * (1 + self.beta * z[:, 0] / pb.BOX)
        base = self.cd0(z, level) + 0.0005 * f * _z2(z)
        cols = [UNKNOWN_COL[i] for i in range(self.n_att)]
        att = self.equilibrium(z, level)[:, :, cols]                       # (m, C, n_att)
        inside = np.all((att >= self.box[:, 0]) & (att <= self.box[:, 1]), axis=2)
        extra = KD * (self.extra_targets() ** 2).sum(1)
        speeds = [np.where(inside[:, j], pb.V0 - pb.G * (base + ki * t ** 2 + extra[j]), np.nan)
                  for j, t in enumerate(self.targets)]
        return np.where(self.contains(z), np.mean(speeds, axis=0), np.nan)
    # level_gradient (closed form of problems.py) holds unchanged: the extra terms are constants in z


# --- standard multi-fidelity test functions (module docstring) ---------------------------------------------------------
STD_CASES = {"forrester": 1, "hartmann6": 6}       # name: dimension of the section space
STD_DEPTH = 0.003                                  # cd0 span over the box: G STD_DEPTH = 0.3 kt of true speed
STD_DEFAULTS = {"n_att": 3, "nl": 0.5, "n_cond": 1, "n_levels": 2}


@functools.lru_cache(maxsize=None)
def _forrester_levels():
    """(f_low, f_high) of benchmarks/cokriging/forrester_checks.py: only their two definitions are executed (the file
    runs its checks when imported)."""
    path = pb.REPO / "benchmarks" / "cokriging" / "forrester_checks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("f_low", "f_high")]
    ns = {"np": np}
    exec(compile(tree, str(path), "exec"), ns)      # noqa: S102  (the repo's own source, definitions only)
    return ns["f_low"], ns["f_high"]


def _bench_lib():
    import sys                                                         # noqa: PLC0415
    if str(pb.REPO / "benchmarks") not in sys.path:
        sys.path.append(str(pb.REPO / "benchmarks"))
    import bench_lib                                                   # noqa: PLC0415
    return bench_lib


def std_level(name, x, level, n_levels):
    """g_level(x) (m,) of a standard case on x (m, K) in [0, 1]^K, level 1..n_levels (top = the standard function)."""
    x = np.atleast_2d(x)
    if name == "forrester":
        assert n_levels == 2, "Forrester has two levels"
        return _forrester_levels()[level - 1](x[:, 0])
    return _bench_lib().HartmannMF(ks=tuple(range(1, n_levels)) + (np.inf,))(x, level)


def std_range(name):
    """(g_min, g_max) of the top level over [0, 1]^K, and the minimiser x* (K,)."""
    if name == "forrester":
        x = np.linspace(0.0, 1.0, 200_001)[:, None]
        g = std_level(name, x, 2, 2)
        return float(g.min()), float(g.max()), x[int(np.argmin(g))]
    bl = _bench_lib()
    return bl.H6_MIN, 0.0, bl.H6_XOPT.copy()      # Hartmann < 0 everywhere: 0 is its supremum bound


@dataclass
class StdProblem(AttProblem):
    """A standard function as the z-part of the profile drag (module docstring); the bench's other biases are off."""

    def __post_init__(self):
        super().__post_init__()
        assert self.name in STD_CASES and self.bias_scale == 0.0 and self.beta == 0.0
        self.g_min, self.g_max, _ = std_range(self.name)

    def cd0(self, z, level):
        g = std_level(self.name, (np.atleast_2d(z) + pb.BOX) / (2 * pb.BOX), level, self.n_levels)
        return 0.02 + STD_DEPTH * (g - self.g_max) / (self.g_max - self.g_min)

    def level_gradient(self, z, level):
        # shortcut: centred differences of cd0 (step 1e-6, error ~1e-9 relative), exact only up to that; the repo's
        # standard functions have no gradient. Valid because beta = 0 and the level tilt is off (V = const - G cd0).
        z, e = np.asarray(z, dtype=float), 1e-6 * np.eye(self.k)
        return -pb.G * np.array([(self.cd0(z + ei, level) - self.cd0(z - ei, level))[0] for ei in e]) / 2e-6


def make_std_problem(case, n_att=3, n_cond=1, n_levels=2, cfd_s=None, nl=0.5):
    """A standard case: the whole box admissible, one centre = the known minimiser (true_optimum's first start), no
    seed dependence (only the algorithms' seeds change, as the two_basins layout)."""
    _, _, x_star = std_range(case)
    k = STD_CASES[case]
    targets = (0.15,) if n_cond in (None, 1) else tuple(np.linspace(0.10, 0.25, n_cond))
    problem = StdProblem(case, (2 * pb.BOX * np.asarray(x_star, dtype=float) - pb.BOX).reshape(1, k), np.ones(1),
                         np.zeros(1), np.zeros(1), targets, n_levels=n_levels, n_att=n_att, nl=nl, bias_scale=0.0,
                         costs=cost_table(n_levels, cfd_s))
    problem.redraws = 0
    return problem


def make_att_problem(case, seed, n_att=1, n_cond=None, n_levels=2, cfd_s=None, nl=0.0, bias_scale=1.0):
    """Instance `seed` of a case of problems.py (its layout and redraw rules), with n_att unknowns, the softening nl,
    n_cond conditions (None: the case's; 1: T = 0.15; else linspace(0.10, 0.25, n_cond), with beta = 0.25 as the case
    four_conditions so that the conditions disagree), n_levels levels (preset costs, cfd_s = T of the CFD level).
    Standard cases (STD_CASES): make_std_problem (bias_scale and seed unused, beta stays 0)."""
    if case in STD_CASES:
        return make_std_problem(case, n_att, n_cond, n_levels, cfd_s, nl)
    base = pb.make_problem(case, seed)
    kw = {f.name: getattr(base, f.name) for f in fields(pb.Problem)}
    if n_cond is not None:
        kw["targets"] = (0.15,) if n_cond == 1 else tuple(np.linspace(0.10, 0.25, n_cond))
        if n_cond > 1:
            kw["beta"] = 0.25
    kw.update(n_levels=n_levels, n_att=n_att, nl=nl, bias_scale=bias_scale, costs=cost_table(n_levels, cfd_s))
    problem = AttProblem(**kw)
    problem.redraws = base.redraws
    return problem


def case_id(case, n_att, n_cond, n_levels, cfd_s, nl):
    return f"{case}_a{n_att}_c{n_cond or 'case'}_L{n_levels}" + (f"_T{cfd_s:g}" if n_levels == 3 else "") + f"_nl{nl:g}"
