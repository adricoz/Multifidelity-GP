"""
Family of analytic multi-basin problems for the COSA benchmark (generalises cosa/tests/two_basins.py, which is imported
and left unchanged). Everything is known in closed form, so the true optimum and the true speed of any section are exact.

Section x = (z_1..z_K, cant, rake, yaw), K section scores in the box [-BOX, BOX]^K. Levels l = 1..L (L = top = truth),
f_l = (L - l) / (L - 1) the "lowness" of level l (1 at level 1, 0 at the top):
    cd0_l(z) = 0.02 - sum_b A_{l,b} exp(-|z - c_b|^2 / (2 w_b^2)),   A_{l,b} = f_l A^low_b + (1 - f_l) A^high_b
    Fy_l     = (1 + 0.05 f_l) S0 (yaw + C z_1) (1 + 0.02 (cant - 4))
    ki_l(z)  = (1 - 0.1 f_l) KI (1 + beta z_1 / BOX)
    Fx_l     = -[cd0_l(z) + ki_l(z) Fy_l^2] - 0.002 rake^2 - 0.0005 f_l z_2
    outputs  = [Fx, Fy, 0.5 Fy + 0.01 z_2, 0.3 Fy, 0.05 z_1 + 0.01 yaw, 0.2 Fx, -1 - 0.1 (yaw + C z_1)^2]
With L = 2, beta = 0 and the two_basins layout this is exactly two_basins.truth (test_benchmark.py checks it).
VPP of condition j (side force T_j asked): yaw solves Fy_l = T_j, speed V_j = V0 + G Fx_l at that yaw (cant 4, rake 0):
    V_l(z) = mean_j [V0 - G (cd0_l(z) + ki_l(z) T_j^2 + 0.0005 f_l z_2)]   (exact, closed form)
The true speed is V_L on the admissible set (NaN outside); the true optimum is its maximum (multi-start SLSQP).
Admissible set: the box, intersected (option) with an ellipsoid {z: |R^T (z - m) / a|^2 <= 1} of given volume fraction.
High-level failure region (option): every run above level 1 of a section closer than r to a centre fails (NaN).
"""
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COSA = REPO / "cosa"
for _path in (REPO / "mfego", COSA, COSA / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import two_basins as tb  # noqa: E402  (the original bench: its constants, unchanged)

S0, KI, G, V0, BOX = tb.S0, tb.KI, tb.G, tb.V0, tb.BOX
TOL_GLOBAL = 1e-3                    # kt: a section "is at the true optimum" within this loss (test_two_basins.py)


@dataclass
class Problem:
    name: str
    centres: np.ndarray              # (B, K) basin centres
    widths: np.ndarray               # (B,)
    amp_high: np.ndarray             # (B,) depths at the top level
    amp_low: np.ndarray              # (B,) depths at level 1
    targets: tuple                   # side force asked by each condition
    c_shift: float = 1.0
    beta: float = 0.0
    domain: dict = None              # None or {"centre": (K,), "rotation": (K, K), "axes": (K,)}
    fail_region: tuple = None        # None or (centre (K,), radius)
    n_levels: int = 2
    seed: int = 0                    # instance seed (layout); recorded

    @property
    def k(self):
        return self.centres.shape[1]

    @property
    def conditions(self):            # labels only (the analytic VPP reads the target); j = 0, 1 give two_basins'
        return [(45.0 + 15.0 * j, 12.0 + 4.0 * j) for j in range(len(self.targets))]

    @property
    def target(self):
        return dict(zip(self.conditions, self.targets))

    def fingerprint(self) -> str:
        parts = [self.centres, self.widths, self.amp_high, self.amp_low, np.array(self.targets),
                 np.array([self.c_shift, self.beta, self.n_levels])]
        if self.domain:
            parts += [self.domain["centre"], self.domain["rotation"], self.domain["axes"]]
        if self.fail_region:
            parts += [np.asarray(self.fail_region[0]), np.array([self.fail_region[1]])]
        return hashlib.sha1(b"".join(np.ascontiguousarray(p, dtype=float).tobytes() for p in parts)).hexdigest()[:12]

    # --- the analytic codes -----------------------------------------------------------------------------------------
    def lowness(self, level):
        return (self.n_levels - level) / (self.n_levels - 1)

    def cd0(self, z, level):
        z, f = np.atleast_2d(z), self.lowness(level)
        amp = f * self.amp_low + (1 - f) * self.amp_high
        d2 = ((z[:, None, :] - self.centres[None]) ** 2).sum(-1)
        return 0.02 - (amp * np.exp(-d2 / (2 * self.widths ** 2))).sum(1)

    def truth(self, x, level):
        x, k, f = np.atleast_2d(x), self.k, self.lowness(level)
        z, cant, rake, yaw = x[:, :k], x[:, k], x[:, k + 1], x[:, k + 2]
        s = yaw + self.c_shift * z[:, 0]
        fy = (1 + 0.05 * f) * S0 * s * (1 + 0.02 * (cant - 4.0))
        ki = (1 - 0.1 * f) * KI * (1 + self.beta * z[:, 0] / BOX)
        fx = -(self.cd0(z, level) + ki * fy ** 2) - 0.002 * rake ** 2 - 0.0005 * f * z[:, 1]
        return np.column_stack([fx, fy, 0.5 * fy + 0.01 * z[:, 1], 0.3 * fy, 0.05 * z[:, 0] + 0.01 * yaw,
                                0.2 * fx, -1.0 - 0.1 * s ** 2])

    def level_speed(self, z, level):
        """Exact VPP speed of sections z on level `level` (closed form), NaN outside the admissible set or when a
        condition has no equilibrium in the yaw box [-6, 6] deg."""
        z, f = np.atleast_2d(z), self.lowness(level)
        ki = (1 - 0.1 * f) * KI * (1 + self.beta * z[:, 0] / BOX)
        base = self.cd0(z, level) + 0.0005 * f * z[:, 1]
        speeds = []
        for t in self.targets:
            yaw = t / ((1 + 0.05 * f) * S0) - self.c_shift * z[:, 0]
            speeds.append(np.where(np.abs(yaw) <= 6.0, V0 - G * (base + ki * t ** 2), np.nan))
        return np.where(self.contains(z), np.mean(speeds, axis=0), np.nan)

    def level_gradient(self, z, level):
        """Exact gradient dV_l/dz of level_speed (closed form; = the implicit-function derivative through the VPP)."""
        z, f = np.asarray(z, dtype=float), self.lowness(level)
        amp = f * self.amp_low + (1 - f) * self.amp_high
        e = amp * np.exp(-((z - self.centres) ** 2).sum(1) / (2 * self.widths ** 2))
        grad_cd0 = ((e / self.widths ** 2)[:, None] * (z - self.centres)).sum(0)
        grad = grad_cd0.copy()
        grad[1] += 0.0005 * f
        grad[0] += (1 - 0.1 * f) * KI * self.beta / BOX * np.mean(np.square(self.targets))
        return -G * grad

    def true_speed(self, z):
        return self.level_speed(z, self.n_levels)

    # --- admissible set -----------------------------------------------------------------------------------------------
    def domain_value(self, z):
        """1 - |u|^2 >= 0 inside the ellipsoid (+inf without one)."""
        z = np.atleast_2d(z)
        if not self.domain:
            return np.full(len(z), np.inf)
        u = (z - self.domain["centre"]) @ self.domain["rotation"] / self.domain["axes"]
        return 1.0 - (u ** 2).sum(1)

    def contains(self, z):
        z = np.atleast_2d(z)
        return np.all(np.abs(z) <= BOX + 1e-12, axis=1) & (self.domain_value(z) >= -1e-9)

    def sample(self, n, seed):
        """n points uniform in the admissible set (uniform in the box, rejection), rng default_rng(seed)."""
        rng, out = np.random.default_rng(seed), []
        while sum(len(o) for o in out) < n:
            z = rng.uniform(-BOX, BOX, (max(4 * n, 1024), self.k))
            out.append(z[self.contains(z)])
        return np.vstack(out)[:n]

    def volume_fraction(self, n=200_000, seed=12345):
        return float(self.contains(np.random.default_rng(seed).uniform(-BOX, BOX, (n, self.k))).mean())

    # --- truth: optimum and basins ------------------------------------------------------------------------------------
    def local_max(self, z0, level=None):
        """Local maximum of V_level (top by default) from z0 by SLSQP in the admissible set, exact gradient."""
        level = level or self.n_levels
        cons = [] if not self.domain else [{"type": "ineq", "fun": lambda z: self.domain_value(z)[0],
                                            "jac": lambda z: self._domain_grad(z)}]
        res = minimize(lambda z: -self.level_speed(z, level)[0] if self.contains(z)[0] else
                       -self._unconstrained(z, level), np.clip(z0, -BOX, BOX),
                       jac=lambda z: -self.level_gradient(z, level), method="SLSQP", bounds=[(-BOX, BOX)] * self.k,
                       constraints=cons, options={"maxiter": 500, "ftol": 1e-13})
        z = np.clip(res.x, -BOX, BOX)
        return z, float(self.level_speed(z, level)[0])

    def _unconstrained(self, z, level):          # the speed formula without the admissibility mask (SLSQP iterates)
        saved, self.domain = self.domain, None
        try:
            return float(self.level_speed(np.clip(z, -BOX, BOX), level)[0])
        finally:
            self.domain = saved

    def _domain_grad(self, z):
        r, a = self.domain["rotation"], self.domain["axes"]
        u = (z - self.domain["centre"]) @ r / a
        return -2.0 * r @ (u / a)

    def true_optimum(self, level=None):
        """(z*, V*): best local maximum from the basin centres and 32 admissible Sobol points (seed 7)."""
        key = f"_opt{level}"
        if not hasattr(self, key):
            sob = qmc.Sobol(self.k, scramble=True, seed=7).random(4096) * 2 * BOX - BOX
            starts = list(self.centres) + list(sob[self.contains(sob)][:32])
            best = max((self.local_max(s, level) for s in starts), key=lambda t: t[1] if np.isfinite(t[1]) else -1e9)
            setattr(self, key, best)
        return getattr(self, key)

    def in_global_basin(self, z):
        """True when the local ascent of the true speed from z ends at the true optimum (within TOL_GLOBAL kt)."""
        if not self.contains(z)[0]:
            return False
        return self.true_optimum()[1] - self.local_max(z)[1] <= TOL_GLOBAL

    def loss(self, z):
        return float(self.true_optimum()[1] - self.true_speed(z)[0])


# --- the cases ------------------------------------------------------------------------------------------------------
TB_TARGETS = (tb.TARGET[12.0], tb.TARGET[16.0])
CASES = {   # name: settings; "tb" = the layout of two_basins (global (2, 1) w 0.8 0.3 kt, local (-1, 0) w 0.8 0.2 kt)
    "two_basins": dict(k=2, layout="tb"),
    "five_basins": dict(k=2, n_basins=5),
    "narrow": dict(k=2, layout="tb", global_width=0.3),
    "deceptive": dict(k=2, layout="tb", deceptive=True),
    "k5": dict(k=5, n_basins=3),
    "fail_region": dict(k=2, layout="tb", fail=((1.0, 0.5), 0.7)),
    "four_conditions": dict(k=2, layout="tb", targets=(0.10, 0.15, 0.20, 0.25), beta=0.25),
    "k5_small_domain": dict(k=5, n_basins=3, domain_fraction=0.016),
    "k10": dict(k=10, n_basins=3),
}
LAYOUT_SEED = 20_000                 # instance s of a random layout: rng = default_rng(LAYOUT_SEED + s)


def _ellipsoid(k, fraction, rng):
    """Random rotation (QR of a Gaussian matrix) and semi-axes proportional to linspace(1, 3, k) scaled by bisection so
    that the ellipsoid, cut by the box, fills `fraction` of the box (Monte Carlo, 200 000 points)."""
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    rot = q * np.sign(np.diag(r))
    shape = np.linspace(1.0, 3.0, k)
    pts = np.random.default_rng(12345).uniform(-BOX, BOX, (200_000, k))
    u0 = pts @ rot
    lo, hi = 0.01, 3.0
    for _ in range(50):
        s = 0.5 * (lo + hi)
        frac = (((u0 / (s * shape)) ** 2).sum(1) <= 1).mean()
        lo, hi = (s, hi) if frac < fraction else (lo, s)
    return {"centre": np.zeros(k), "rotation": rot, "axes": 0.5 * (lo + hi) * shape}


def make_problem(case: str, seed: int) -> Problem:
    """Instance `seed` of a case (see _draw). Random layouts are redrawn (same rng, at most 50 times) until (1) the start
    z = 0 is NOT in the global basin (leaving a local basin is what is tested) and (2) the level-1 optimum lies in the
    top level's global basin: the low level is biased (two_basins' level 1: lift x 1.05, induced drag x 0.9, drag tilt
    0.0005 z_2) but not deceptive; the 'deceptive' case is deceptive by construction. Redraws kept in problem.redraws."""
    cfg = CASES[case]
    rng = np.random.default_rng(LAYOUT_SEED + seed)
    for redraw in range(50):
        problem = _draw(case, seed, rng)
        problem.redraws = redraw
        if cfg.get("layout") == "tb" or (not problem.in_global_basin(np.zeros(problem.k)) and (
                cfg.get("deceptive") or problem.in_global_basin(problem.true_optimum(1)[0]))):
            return problem
    raise RuntimeError(f"{case} seed {seed}: no non-deceptive layout in 50 draws")


def _draw(case: str, seed: int, rng) -> Problem:
    """One draw of a case. tb layouts are the same for every seed (only the algorithms' seeds change); random
    layouts are drawn from rng = default_rng(LAYOUT_SEED + seed), in this order:
      widths w = 0.8 sqrt(K / 2) (the two_basins width scaled with the typical distance in the box);
      depths: global A = 0.003 (0.3 kt), the others U(0.0015, 0.0025); level-1 depths = top-level depths;
      centres: the global one (index 0) uniform in [-2.5, 2.5]^K at least 2 w from the start z = 0; the second one
      uniform in the ball of radius w around the start (the start sits in a local basin, as in two_basins); the others
      uniform in [-2.5, 2.5]^K; all admissible, pairwise distance >= 2 w (relaxed x 0.9 every 2000 rejections);
      small domain: ellipsoid of the given volume fraction, centre 0, the global centre put OUTSIDE it at 1.15 x the
      boundary distance along a uniform random direction (the constrained optimum is then on the boundary, as the
      real optimum is on the Ixx/v constraint)."""
    cfg = CASES[case]
    k = cfg["k"]
    targets = cfg.get("targets", TB_TARGETS)
    domain, fail = None, None
    if cfg.get("layout") == "tb":
        centres = np.array([tb.Z_GLOBAL, tb.Z_LOCAL], dtype=float)
        widths = np.array([cfg.get("global_width", tb.WIDTH), tb.WIDTH])
        amp_high = np.array([tb.A_GLOBAL, tb.A_LOCAL])
    else:
        w, n =0.8 * np.sqrt(k / 2), cfg["n_basins"]
        if cfg.get("domain_fraction"):
            domain = _ellipsoid(k, cfg["domain_fraction"], rng)
        probe = Problem("probe", np.zeros((1, k)), np.ones(1), np.zeros(1), np.zeros(1), targets, domain=domain)
        sep, tries, centres = 2 * w, 0, []
        while len(centres) < n:
            if domain is not None and not centres:              # the global centre outside the ellipsoid
                d = rng.standard_normal(k)
                d /= np.linalg.norm(d)
                u = d @ domain["rotation"] / domain["axes"]
                c = 1.15 * d / np.linalg.norm(u)
            elif len(centres) == 1:                             # the start's basin: centre uniform in the ball (0, w)
                d = rng.standard_normal(k)
                c = w * rng.uniform() ** (1 / k) * d / np.linalg.norm(d)
                if not probe.contains(c)[0]:
                    continue
            else:
                c = rng.uniform(-2.5, 2.5, k)
                if not probe.contains(c)[0] or (not centres and np.linalg.norm(c) < 2 * w):
                    continue
            if all(np.linalg.norm(c - q) >= sep for q in centres):
                centres.append(c)
            tries += 1
            if tries % 2000 == 0:
                sep *= 0.9
        centres = np.array(centres)
        widths = np.full(n, w)
        amp_high = np.concatenate([[0.003], rng.uniform(0.0015, 0.0025, n - 1)])
    amp_low = amp_high.copy()
    if cfg.get("deceptive"):                    # level 1 swaps the depths of the global basin and the deepest other one
        j = 1 + int(np.argmax(amp_high[1:]))
        amp_low[[0, j]] = amp_low[[j, 0]]
    if cfg.get("fail"):
        fail = (np.array(cfg["fail"][0], dtype=float), float(cfg["fail"][1]))
    return Problem(case, centres, widths, amp_high, amp_low, tuple(targets), c_shift=1.0, beta=cfg.get("beta", 0.0),
                   domain=domain, fail_region=fail, seed=seed)
