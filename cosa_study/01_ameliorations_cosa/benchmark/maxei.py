"""
Measurement: would maximising the far expected improvement over the admissible domain (instead of the 64-point
pool) fix the k5 failure of loop v2? The loop and the bench files are left unchanged; everything is a subclass.

MaxEILoop = LoopV2 + a REFERENCE maximiser of the far EI, computed at the moment the loop draws its far pool (same
model, same incumbent, same far definition: no top-level data section within far_scale correlation lengths):
  1. a Sobol set of n_ref admissible far sections (fixed scrambled sequence, seed REF_SEED);
  2. each one solved on the model by a batched copy of the bench's VPP stand-in (harness.Vpp: yaw such that the
     modelled Fy = target in [-6, 6] deg, speed V0 + G Fx, sensitivities [G, -G dFx/dyaw / dFy/dyaw, 0...]);
  3. EI exactly as the loop (mu = loop.gains, sigma = loop.gain_sigmas), in log form (numerically stable);
  4. local refinement (Nelder-Mead on log-EI, box + far constraint) from the n_starts best points.
inject=False: recorded only (M2, the v2 trajectory is unchanged). inject=True (arm v2_maxei, M3): the maximiser is
put first in the far window, so it is in the far pool; having the largest EI it is one of the 3 far sections
selected, the 2 others being the pool's best 2. (Side effect: the far Sobol sequence resumes one point earlier.)
usage (from this folder): python maxei.py <seed> <inject 0|1> <n_ref> [iterations, e.g. 5,15,30] [budget_s]
  -> maxei_k5/<arm>/seed<seed>.pkl
"""
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import erfcx  # noqa: E402
from scipy.stats import qmc  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402  (puts mfego, cosa on sys.path)
import problems as pb  # noqa: E402
import two_basins as tb  # noqa: E402
import src.loop_v2 as lv2  # noqa: E402
from src.loop_v2 import LoopV2  # noqa: E402
from src.section_speed import nearest_data_distance  # noqa: E402
from src.vpp_targeted import latent_mean  # noqa: E402

OUT = HERE / "maxei_k5"
REF_SEED = 271828


def log_ei(mu, sigma):
    """log E[max(G, 0)], G ~ N(mu, sigma^2), stable: log sigma + log phi(u) + log(1 + u Phi(u)/phi(u)), the Mills
    ratio by erfcx (relative error ~ 1e-16 u^2, fine for |u| < 1e6); log(mu+) at sigma = 0."""
    mu, sigma = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
    out = np.full(mu.shape, -np.inf)
    pos = np.isfinite(mu) & (sigma > 0)
    u = mu[pos] / sigma[pos]
    ratio = np.sqrt(np.pi / 2.0) * erfcx(-u / np.sqrt(2.0))
    out[pos] = np.log(sigma[pos]) - 0.5 * u ** 2 - 0.5 * np.log(2 * np.pi) + np.log(np.maximum(1 + u * ratio, 1e-300))
    zero = np.isfinite(mu) & (sigma <= 0) & (mu > 0)
    out[zero] = np.log(mu[zero])
    return out


class MaxEILoop(LoopV2):
    bench, out = None, None                       # the pb.Problem, the pickle path (set by run())
    inject, n_ref, n_starts, maxfev, at_iterations = False, 2 ** 15, 3, 200, None

    # --- batched VPP stand-in on the model ----------------------------------------------------------------------
    def solve_batch(self, z):
        """speed (n, C) NaN where unsolved, attitudes (n, C, 3), sensitivities (n, C, 6), as harness.ExactVpp."""
        z = np.atleast_2d(z)
        n, n_c = len(z), len(self.conditions)
        fx_m, fy_m = self.surrogate.models[0], self.surrogate.models[1]
        x_rows = lambda zz, yaw: np.column_stack([zz, np.full(len(zz), tb.CANT), np.full(len(zz), tb.RAKE), yaw])  # noqa: E731
        x = lambda yaw: x_rows(z, yaw)                                                       # noqa: E731
        speed, att = np.full((n, n_c), np.nan), np.zeros((n, n_c, 3))
        grad = np.full((n, n_c, 6), np.nan)
        for j, cond in enumerate(self.conditions):
            target = self.bench.target[cond]
            lo, hi = np.full(n, -6.0), np.full(n, 6.0)
            flo, fhi = latent_mean(fy_m, x(lo), None) - target, latent_mean(fy_m, x(hi), None) - target
            ok = flo * fhi <= 0                                # harness.Vpp: no sign change -> no equilibrium
            yaw = 0.5 * (lo + hi)
            yp, fp, yc, fc = lo.copy(), flo.copy(), hi.copy(), fhi.copy()      # secant iterates
            act = np.flatnonzero(ok)
            for _ in range(200):           # secant, safeguarded by the sign bracket (bisection when it leaves it)
                if not len(act):
                    break
                a, b = lo[act], hi[act]
                d = fc[act] - fp[act]
                y = yc[act] - fc[act] * (yc[act] - yp[act]) / np.where(d != 0, d, 1.0)
                y = np.where((d != 0) & (y > a) & (y < b), y, 0.5 * (a + b))
                fy = latent_mean(fy_m, x_rows(z[act], y), None) - target
                left = fy * flo[act] > 0                       # root in [y, b]
                lo[act], flo[act] = np.where(left, y, a), np.where(left, fy, flo[act])
                hi[act], fhi[act] = np.where(~left, y, b), np.where(~left, fy, fhi[act])
                yp[act], fp[act], yc[act], fc[act] = yc[act], fc[act], y, fy
                yaw[act] = y
                act = act[~((hi[act] - lo[act] < 1e-10) | (np.abs(fy) < 1e-12))]
            h = 1e-5
            c0 = latent_mean(fx_m, x(yaw), None)
            sp = (latent_mean(fx_m, x(yaw + h), None) - latent_mean(fx_m, x(yaw - h), None)) / (2 * h)
            sy = (latent_mean(fy_m, x(yaw + h), None) - latent_mean(fy_m, x(yaw - h), None)) / (2 * h)
            speed[ok, j] = tb.V0 + tb.G * c0[ok]
            att[:, j] = np.column_stack([np.full(n, tb.CANT), np.full(n, tb.RAKE), yaw])
            grad[ok, j, 0], grad[ok, j, 1] = tb.G, -tb.G * sp[ok] / sy[ok]
            grad[ok, j, 2:] = 0.0
        return speed, att, grad

    def ref_ei(self, z, speed0, inc, chunk=2048):
        """log-EI of the far gain at sections z (n, k), exactly as the loop computes the far EI."""
        out = np.full(len(z), -np.inf)
        for start in range(0, len(z), chunk):
            rows = slice(start, start + chunk)
            speed, att, grad = self.solve_batch(z[rows])
            mu, both = self.gains(speed, speed0)
            ok = np.isfinite(mu)
            if ok.any():
                sigma = self.gain_sigmas(z[rows][ok], np.nan_to_num(att[ok]), np.nan_to_num(grad[ok]), both[ok], inc)
                out[np.arange(start, min(start + chunk, len(z)))[ok]] = log_ei(mu[ok], sigma)
        return out

    def far_mask(self, z):
        k = self.problem.n_scores
        data = self.data_sections(self.far_level)
        if not len(data):
            return np.ones(len(z), dtype=bool)
        box = np.array(self.surrogate.bounds, dtype=float)[:k]
        return nearest_data_distance(z, data, self.far_lengths(), box[:, 0], box[:, 1]) > self.far_scale

    def reference(self):
        """The reference maximiser of the far EI (module docstring) for the current model and incumbent."""
        t0 = time.perf_counter()
        st0 = self.incumbent_states
        _, speed0, att0, grad0 = (a[0] for a in self.arrays([st0]))
        inc = (np.asarray(self.incumbent, dtype=float), np.nan_to_num(att0), grad0)
        if not hasattr(self, "ref_set"):
            raw = qmc.Sobol(self.problem.n_scores, scramble=True, seed=REF_SEED).random(4 * self.n_ref)
            raw = self.lower + raw * (self.upper - self.lower)
            self.ref_set = raw[self.admissible(raw)][:self.n_ref]
        cand = self.ref_set[self.far_mask(self.ref_set)]
        if not len(cand):
            return None
        lei = self.ref_ei(cand, speed0, inc)
        starts = cand[np.argsort(-lei)[:self.n_starts]]
        best_z, best = starts[0], float(lei.max())
        n_eval = len(cand)

        def f(zz):
            zz = np.asarray(zz)
            if np.any(zz < self.lower) or np.any(zz > self.upper) or not self.admissible(zz[None])[0] \
                    or not self.far_mask(zz[None])[0]:
                return 1e10
            v = self.ref_ei(zz[None], speed0, inc)[0]
            return -v if np.isfinite(v) else 1e10

        for s in starts:
            res = minimize(f, s, method="Nelder-Mead", options={"maxfev": self.maxfev, "xatol": 1e-4, "fatol": 1e-6})
            n_eval += res.nfev
            if -res.fun > best:
                best, best_z = float(-res.fun), np.array(res.x)
        return {"z": best_z, "log_ei": best, "log_ei_set_max": float(lei.max()), "n_far_set": int(len(cand)),
                "n_eval": int(n_eval), "seconds": time.perf_counter() - t0, "incumbent": inc[0].copy()}

    # --- hooks ----------------------------------------------------------------------------------------------------
    def iterate(self):
        self._far_mu = self._far = self._ref = None
        original = lv2.sobol_sections

        def hooked(*args, **kwargs):
            out = original(*args, **kwargs)
            if "start" not in kwargs or self._ref is not None:      # only the far window of this iteration
                return out
            due = self.at_iterations is None or self.n_updates in self.at_iterations
            self._ref = self.reference() if due else {}
            if self.inject and self._ref:
                window, index, nxt = out
                return np.vstack([self._ref["z"][None], window]), np.concatenate([[index[0]], index]), nxt
            return out

        lv2.sobol_sections = hooked
        try:
            record = super().iterate()
        finally:
            lv2.sobol_sections = original
        self._save(record)
        return record

    def gains(self, speed, speed0):
        out = super().gains(speed, speed0)
        if getattr(self, "_far_mu", 0) is None and self._ref is not None and len(speed) > 1:
            self._far_mu = out[0].copy()                             # first loop call after the hook: the far pool
        return out

    def gain_sigmas(self, sections, att, grad, both, inc):
        out = super().gain_sigmas(sections, att, grad, both, inc)
        if getattr(self, "_far", 0) is None and self._far_mu is not None and len(sections) == len(self._far_mu):
            self._far = (np.array(sections), self._far_mu, out.copy())
        return out

    def _save(self, record):
        if not hasattr(self, "log"):
            self.log, self.t0 = [], time.perf_counter()
        sel = [x for x in record["selected"] if x["family"] == "far"]
        self.log.append({"iteration": record["iteration"], "ref": self._ref, "far": self._far,
                         "incumbent_after": np.array(record["incumbent"]), "winner": record["winner"],
                         "far_selected": [np.array(x["scores"]) for x in sel],
                         "far_selected_levels": [x["rule_level"] for x in sel],
                         "code_s": self.run.elapsed(), "wall_s": time.perf_counter() - self.t0})
        if self.out is not None:
            Path(self.out).write_bytes(pickle.dumps({"log": self.log}))


def run(seed, inject, n_ref, at_iterations=None, budget_s=harness.BUDGET_S, out=OUT):
    problem = pb.make_problem("k5", seed)
    arm = "v2_maxei" if inject else "v2_ref"
    (out / arm).mkdir(parents=True, exist_ok=True)
    cls = type("Loop", (MaxEILoop,), {"bench": problem, "out": out / arm / f"seed{seed}.pkl", "inject": inject,
                                      "n_ref": n_ref, "at_iterations": at_iterations})
    t0 = time.perf_counter()
    rec = harness.run_loop_arm("v2", problem, seed, budget_s, loop_class=cls)
    data = pickle.loads(cls.out.read_bytes())
    data.update(record=rec, wall_total_s=time.perf_counter() - t0, n_ref=n_ref, inject=inject,
                in_global_basin=bool(problem.in_global_basin(rec["final"]["z"])), loss=problem.loss(rec["final"]["z"]))
    cls.out.write_bytes(pickle.dumps(data))
    print(f"{arm} seed {seed}: in global basin {data['in_global_basin']}, loss {data['loss']:.4f}, "
          f"wall {data['wall_total_s'] / 60:.1f} min")


if __name__ == "__main__":
    a = sys.argv[1:]
    its = set(int(v) for v in a[3].split(",")) if len(a) > 3 and a[3] != "all" else None
    run(int(a[0]), bool(int(a[1])), int(a[2]), its, float(a[4]) if len(a) > 4 else harness.BUDGET_S,
        Path(a[5]) if len(a) > 5 else OUT)
