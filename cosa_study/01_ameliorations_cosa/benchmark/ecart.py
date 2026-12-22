"""
Measurement: does an honest speed uncertainty fix the k5 failure of loop v2? ("discrepancy term on the speed")
Subclasses only: the loop, problems.py, harness.py, variants.py are unchanged; reuses maxei.MaxEILoop.

Model of the speed of a section z: V(z) = V_model(z) + e(z), e a zero-mean Gaussian process over the sections,
independent of the force-model error, with a Matern 5/2 isotropic kernel (the force model's family, mfego CoKriging),
e(z) = 0 known at the sections already evaluated by a fixed point (noise-free conditioning, jitter 1e-10).
  Var[gain z over z0] = gain_covariance(z)  (force model, cross term with the incumbent included, as in the loop)
                      + s^2 Var1[e(z) - e(z0) | Z]   (Var1: unit amplitude: k(z,z)+k(z0,z0)-2k(z,z0) conditioned on Z)
It enters every EI of the loop (near: first_order_scores; far and the reference maximiser: gain_sigmas); the level
rule (level_ratios) is left unchanged.
(s, l) by maximum likelihood on the loop's own one-step-ahead errors: for each section evaluated at iteration t,
err = gain seen after its fixed point - gain predicted before, err ~ N(0, b + s^2 r(l)), b = its force-model variance
then, r = Var1[e(z) - e(z0_t) | Z_t] with Z_t the sections evaluated before iteration t (prequential). Refitted at the
start of each iteration; no error yet -> s = 0 (the loop as today). Bounds of the search (the only choices):
s in [1e-5, 1] kt, l in [0.05, 50] (section coordinates, box [-3, 3]); L-BFGS-B from 4 starting length scales.
usage: python ecart.py <seed> <inject 0|1> [case] [budget_s]  -> ecart_<case>/<arm>/seed<seed>.pkl
"""
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve, solve_triangular  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import qmc  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
import maxei  # noqa: E402
import problems as pb  # noqa: E402
from src.loop_v2 import LoopV2  # noqa: E402

JITTER = 1e-10
S_BOUNDS, L_BOUNDS = (1e-5, 1.0), (0.05, 50.0)


def matern52(a, b, ell):
    r = np.sqrt(5.0) * np.sqrt(np.maximum(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1), 0.0)) / ell
    return (1.0 + r + r ** 2 / 3.0) * np.exp(-r)


def unit_gain_var(z, z0, zs, ell):
    """Var1[e(z) - e(z0) | e(zs) = 0] (n,), unit amplitude, Matern 5/2 of length ell."""
    z, z0 = np.atleast_2d(z), np.asarray(z0, dtype=float)[None]
    prior = 2.0 - 2.0 * matern52(z, z0, ell)[:, 0]
    if not len(zs):
        return np.maximum(prior, 0.0)
    c = cho_factor(matern52(zs, zs, ell) + JITTER * np.eye(len(zs)), lower=True)
    d = matern52(zs, z, ell) - matern52(zs, z0, ell)                  # covariance of the data with e(z) - e(z0)
    return np.maximum(prior - np.einsum("ij,ij->j", d, cho_solve(c, d)), 0.0)


class Discrepancy(LoopV2):
    """The discrepancy term (module docstring) on top of LoopV2; combined with maxei.MaxEILoop below."""

    def _e_var(self, z, z0):
        if not getattr(self, "theta", None):
            return np.zeros(len(np.atleast_2d(z)))
        s, ell = self.theta
        zs = np.array(self.z_eval) if self.z_eval else np.zeros((0, self.problem.n_scores))
        return s ** 2 * unit_gain_var(z, z0, zs, ell)

    def gain_sigmas(self, sections, att, grad, both, inc):
        base = super().gain_sigmas(sections, att, grad, both, inc)
        return np.sqrt(base ** 2 + self._e_var(sections, inc[0])) if len(sections) else base

    def first_order_scores(self, candidates, with_sigma=True):
        mu, sigma = super().first_order_scores(candidates, with_sigma)
        if with_sigma:
            sigma = np.sqrt(sigma ** 2 + self._e_var(candidates, candidates[0]))
        return mu, sigma

    # --- prequential maximum likelihood ----------------------------------------------------------------------------
    def _neg_loglik(self, params):
        s, ell = np.exp(params)
        zs = np.array(self.z_eval)
        r = np.empty(len(self.errors))
        chol = np.linalg.cholesky(matern52(zs, zs, ell) + JITTER * np.eye(len(zs))) if len(zs) else None
        for i, e in enumerate(self.errors):                       # Z_t = the first m sections (prefix: same Cholesky)
            m = e["m"]
            prior = 2.0 - 2.0 * matern52(e["z"][None], e["z0"][None], ell)[0, 0]
            if m:
                d = matern52(zs[:m], e["z"][None], ell)[:, 0] - matern52(zs[:m], e["z0"][None], ell)[:, 0]
                v = solve_triangular(chol[:m, :m], d, lower=True)
                prior -= v @ v
            r[i] = max(prior, 0.0)
        var = np.array([e["b"] for e in self.errors]) + s ** 2 * r
        err = np.array([e["err"] for e in self.errors])
        return float(0.5 * np.sum(np.log(2 * np.pi * var) + err ** 2 / var))

    def fit_theta(self):
        if not self.errors:
            return None
        scale = float(np.clip(np.sqrt(np.mean([e["err"] ** 2 for e in self.errors])), *S_BOUNDS))
        bounds = [tuple(np.log(S_BOUNDS)), tuple(np.log(L_BOUNDS))]
        best = None
        for ell0 in (0.3, 1.0, 3.0, 10.0):
            res = minimize(self._neg_loglik, np.log([scale, ell0]), method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        return tuple(float(v) for v in np.exp(best.x))

    def iterate(self):
        if not hasattr(self, "errors"):
            self.errors, self.z_eval, self.theta_history = [], [], []
        t0 = time.perf_counter()
        self.theta = self.fit_theta()
        self.theta_history.append({"iteration": self.n_updates, "theta": self.theta, "n_errors": len(self.errors),
                                   "fit_s": time.perf_counter() - t0})
        z0, m0 = np.asarray(self.incumbent, dtype=float).copy(), len(self.z_eval)
        record = super().iterate()
        for row in record["selected"]:                        # the one-step-ahead errors of this iteration
            if "fixed_point" not in row or not np.isfinite(row.get("gain_after", np.nan)) or not np.isfinite(row["mu"]):
                continue
            z = np.array(row["scores"])
            b = row["sigma"] ** 2 - self._e_var_at(z, z0, m0)
            self.errors.append({"z": z, "z0": z0, "m": m0, "err": row["gain_after"] - row["mu"], "b": max(b, 0.0),
                                "iteration": record["iteration"], "family": row["family"]})
        new = [np.array(r["scores"]) for r in record["selected"] if "fixed_point" in r]
        new += [z0 for f in record["fairness"] if f.get("lacking") == "incumbent" and "status" not in f]
        for z in new:
            if not any(np.allclose(z, q) for q in self.z_eval):
                self.z_eval.append(np.array(z, dtype=float))
        return record

    def _e_var_at(self, z, z0, m):
        if not self.theta:
            return 0.0
        s, ell = self.theta
        zs = np.array(self.z_eval[:m]) if m else np.zeros((0, len(z)))
        return float(s ** 2 * unit_gain_var(z[None], z0, zs, ell)[0])


class EcartLoop(maxei.MaxEILoop, Discrepancy):
    """MRO: MaxEILoop (reference maximiser, far-pool capture, log) -> Discrepancy -> LoopV2."""
    n_p2 = 256

    def _save(self, record):
        super()._save(record)
        if record["iteration"] % 5 == 4:          # the P2 probe now and then: a run stopped by hand still has one
            self.p2_last = {**self.final_probe(), "iteration": record["iteration"]}
        if self.out is not None:
            data = pickle.loads(Path(self.out).read_bytes())
            data.update(errors=self.errors, theta_history=self.theta_history, z_eval=list(self.z_eval),
                        p2_last=getattr(self, "p2_last", None))
            Path(self.out).write_bytes(pickle.dumps(data))

    def run_loop(self):
        super().run_loop()
        self.p2 = self.final_probe()

    def final_probe(self):
        """End of run, final model: gain over the final incumbent at z* and at n_p2 far Sobol sections: predicted
        mean, force-model sigma, total sigma, true gain."""
        p = self.bench
        raw = qmc.Sobol(p.k, scramble=True, seed=31415).random(8 * self.n_p2)
        raw = self.lower + raw * (self.upper - self.lower)
        raw = raw[self.admissible(raw)]
        cand = raw[self.far_mask(raw)][:self.n_p2]
        z = np.vstack([p.true_optimum()[0][None], cand])
        _, speed0, att0, grad0 = (a[0] for a in self.arrays([self.incumbent_states]))
        inc = (np.asarray(self.incumbent, dtype=float), np.nan_to_num(att0), grad0)
        speed, att, grad = self.solve_batch(z)
        mu, both = self.gains(speed, speed0)
        ok = np.isfinite(mu)
        total, base = np.full(len(z), np.nan), np.full(len(z), np.nan)
        total[ok] = self.gain_sigmas(z[ok], np.nan_to_num(att[ok]), np.nan_to_num(grad[ok]), both[ok], inc)
        base[ok] = LoopV2.gain_sigmas(self, z[ok], np.nan_to_num(att[ok]), np.nan_to_num(grad[ok]), both[ok], inc)
        true = p.true_speed(z) - p.true_speed(inc[0])[0]
        return {"z": z, "mu": mu, "sigma_total": total, "sigma_force": base, "true_gain": true,
                "is_zstar": np.r_[True, np.zeros(len(cand), dtype=bool)], "theta": self.theta}


def run(seed, inject, case="k5", budget_s=harness.BUDGET_S, out=None):
    problem = pb.make_problem(case, seed)
    arm = "v2_ecart_max" if inject else "v2_ecart"
    out = out or HERE / f"ecart_{case}"
    (out / arm).mkdir(parents=True, exist_ok=True)
    path = out / arm / f"seed{seed}.pkl"
    cls = type("Loop", (EcartLoop,), {"bench": problem, "out": path, "inject": inject, "n_ref": 4096,
                                      "at_iterations": None if inject else set()})
    t0 = time.perf_counter()
    holder = {}
    original = cls.run_loop

    def run_loop(self):                    # keep a handle on the loop for its end-of-run probe
        original(self)
        holder["loop"] = self
    cls.run_loop = run_loop
    rec = harness.run_loop_arm("v2", problem, seed, budget_s, loop_class=cls)
    data = pickle.loads(path.read_bytes())
    loop = holder["loop"]
    data.update(record=rec, wall_total_s=time.perf_counter() - t0, inject=inject, case=case, p2=loop.p2,
                errors=loop.errors, theta_history=loop.theta_history, z_eval=list(loop.z_eval),
                in_global_basin=bool(problem.in_global_basin(rec["final"]["z"])), loss=problem.loss(rec["final"]["z"]))
    path.write_bytes(pickle.dumps(data))
    print(f"{arm} {case} seed {seed}: in global basin {data['in_global_basin']}, loss {data['loss']:.4f}, "
          f"wall {data['wall_total_s'] / 60:.1f} min")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]), bool(int(a[1])), a[2] if len(a) > 2 else "k5", float(a[3]) if len(a) > 3 else harness.BUDGET_S,
        Path(a[4]) if len(a) > 4 else None)
