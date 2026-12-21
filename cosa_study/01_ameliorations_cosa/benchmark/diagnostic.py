"""
Diagnostic of the k5 failure of loop v2 (instrumented re-run; the loop, problems.py, harness.py are left unchanged).

DiagLoop = LoopV2 + records, nothing changed in its decisions:
  - the near pool (sections, mu, sigma) and the far pool (sections, mu, sigma) of each iteration, as the loop saw them;
  - after each iteration, on the updated model: the speed read on the model (VPP on the top-level mean, and on the
    level-1 mean) and the gain sigma (gain_covariance) at a fixed probe set = the true optimum z*, the start-design
    sections of the global basin, and every section the loop has computed at level 1 in the global basin;
  - loop.updates (selected candidates, chosen levels, comparison, fairness).
usage (from this folder): python diagnostic.py <seed>   -> diagnostic_k5/seed<seed>.pkl (rewritten after each iteration)
"""
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402  (puts mfego, cosa on sys.path)
import problems as pb  # noqa: E402
from src.loop_v2 import LoopV2  # noqa: E402

OUT = HERE / "diagnostic_k5"


class DiagLoop(LoopV2):
    bench = None            # the pb.Problem (set by run())
    out = None              # pickle path

    def iterate(self):
        self._near = self._far_mu = self._far = None
        record = super().iterate()
        self._probe(record)
        return record

    # captures: the first call of each in an iteration is the near pool / the far pool (loop_v2.iterate order)
    def first_order_scores(self, candidates, with_sigma=True):
        out = super().first_order_scores(candidates, with_sigma)
        if self._near is None:
            self._near = (np.array(candidates[1:]), out[0][1:].copy(), out[1][1:].copy())
        return out

    def gains(self, speed, speed0):
        out = super().gains(speed, speed0)
        if self._far_mu is None:
            self._far_mu = out[0].copy()
        return out

    def gain_sigmas(self, sections, att, grad, both, inc):
        out = super().gain_sigmas(sections, att, grad, both, inc)
        if self._far is None:
            self._far = (np.array(sections), self._far_mu, out.copy())
        return out

    def _probe(self, record):
        p = self.bench
        if not hasattr(self, "diag"):
            n0 = harness.START_SIZES[0]                                  # the start design's level-1 rows come first
            start = np.unique(np.asarray(self.surrogate.x_lists[0])[:n0, :p.k], axis=0)
            self.diag, self.global_l1 = [], [z for z in start if p.in_global_basin(z)]
            self.n_start_global, self.n_l1_seen, self.t0 = len(self.global_l1), n0, time.perf_counter()
        x1 = np.asarray(self.surrogate.x_lists[0])[:, :p.k]
        for z in np.unique(x1[self.n_l1_seen:], axis=0):               # new level-1 sections of the loop
            if p.in_global_basin(z) and not any(np.allclose(z, q) for q in self.global_l1):
                self.global_l1.append(z)
        self.n_l1_seen = len(x1)
        z0 = np.asarray(self.incumbent, dtype=float)
        probes = np.vstack([z0[None], p.true_optimum()[0][None]] + [q[None] for q in self.global_l1])
        states = self.solve_states(list(probes))
        ok, speed, att, grad = self.arrays(states)
        mu, both = self.gains(speed, speed[0])
        inc = (z0, np.nan_to_num(att[0]), grad[0])
        sigma = self.gain_sigmas(probes[1:], np.nan_to_num(att[1:]), np.nan_to_num(grad[1:]), both[1:], inc)
        low = [self.vpp.solve_section(lambda x: self.surrogate.predict(x, 1), z, 1.0, self.conditions)
               for z in probes]
        low_speed = np.array([np.mean([s["speed"] if s["success"] else np.nan for s in st]) for st in low])
        self.diag.append({
            "iteration": record["iteration"], "incumbent": z0, "probes": probes,
            "model_speed": np.nanmean(speed, axis=1), "model_l1_speed": low_speed,
            "mu": mu[1:], "sigma": sigma, "true_speed": p.true_speed(probes), "l1_speed": p.level_speed(probes, 1),
            "near": self._near, "far": self._far, "sizes": list(self.surrogate.sizes),
            "n_start_global": self.n_start_global,
            "code_s": self.run.elapsed(), "wall_s": time.perf_counter() - self.t0})
        if self.out is not None:
            Path(self.out).write_bytes(pickle.dumps({"diag": self.diag, "updates": self.updates}))


def run(seed, budget_s=harness.BUDGET_S, out=OUT):
    problem = pb.make_problem("k5", seed)
    out.mkdir(exist_ok=True)
    DiagLoop.bench, DiagLoop.out = problem, out / f"seed{seed}.pkl"
    rec = harness.run_loop_arm("v2", problem, seed, budget_s, loop_class=DiagLoop)
    data = pickle.loads(DiagLoop.out.read_bytes())
    data["record"] = rec
    saved = pickle.loads((HERE / "results" / "v2" / "k5" / f"seed{seed}.pkl").read_bytes())
    data["same_final_as_saved"] = bool(np.allclose(saved["final"]["z"], rec["final"]["z"]))
    DiagLoop.out.write_bytes(pickle.dumps(data))
    print(f"seed {seed}: done, same final as the saved record: {data['same_final_as_saved']}")


if __name__ == "__main__":
    if len(sys.argv) > 2:                        # smoke test: a short budget, written to a scratch folder
        run(int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))
    else:
        run(int(sys.argv[1]))
