"""
Measure of what one added section brings to the announced speed uncertainty (mesure_incertitude.ipynb). Measurement
only: the loop (src.loop_v2), problems.py and harness.py are imported and left unchanged.

Model states: an instrumented re-run of loop v2 (SnapLoop) saves, at the start of the wanted iterations and after the
refit step of LoopV2.iterate, a copy of the whole loop, and the sections that iteration then chose (rule LOOP).
From a state, n = 1..N_MAX sections are added by a rule (EI, FAR, LOOP) at one level (1, or 1+2 nested as the loop's
fixed points do), and the uncertainty on a fixed reference set R of admissible sections is recorded:
  V1 (v1_curves): hyperparameters fixed AND the linearisation fixed (the attitudes and sensitivities of R, of the
     incumbent and of the added sections are those of the state): the posterior variance after adding points does not
     depend on the observed values (Gaussian conditioning), so it is exact without calling the codes; the mean is
     unchanged (observing the predicted means), E is constant.
  V2 (v2_curves): the real thing: each section by the loop's own fixed point (codes called, values injected by
     conditioning as within an iteration), R re-solved on the updated model; after the last one, the loop's refit rule.
usage (from this folder):
  python mesure_incertitude.py states <case> <seed> <it> [<it> ...]  -> mesure_incertitude/states/<case>_s<seed>_it<it>.pkl
  python mesure_incertitude.py v2 <state.pkl> [...]                 -> mesure_incertitude/v2/<same name>
"""
import copy
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from scipy.stats import qmc  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402  (puts mfego, cosa, cosa/tests on sys.path)
import problems as pb  # noqa: E402
import two_basins as tb  # noqa: E402
from src.loop_v2 import N_EFFORTS, LoopV2  # noqa: E402
from src.section_speed import expected_improvement, gain_covariance  # noqa: E402
from src.sequential_design import to_unit, whitened_data_covariance  # noqa: E402
from src.vpp_targeted import latent_mean  # noqa: E402

OUT = HERE / "mesure_incertitude"
N_REF, N_MAX, REF_SEED = 2000, 12, 4242
RULES = ("EI", "FAR", "LOOP")


# --- model states -------------------------------------------------------------------------------------------------------
class SnapLoop(LoopV2):
    snap_at, prefix = (), None

    def iterate(self):
        it = self.n_updates
        if it not in self.snap_at:
            return super().iterate()
        refit = self.refit_due()               # the first step of LoopV2.iterate, done here so that the copy holds the
        self.fit_now(refit=refit)              # model the iteration chooses with
        if refit:
            self.fitted_size = sum(self.surrogate.sizes)
        snap = copy.deepcopy(self)
        snap.__class__ = LoopV2                # the traced subclass is not picklable
        record = super().iterate()             # refit_due() is False now: it conditions on the same data (no change)
        chosen = [{"family": s["family"], "z": np.array(s["scores"]), "level": s["rule_level"]}
                  for s in record["selected"]]
        Path(f"{self.prefix}_it{it}.pkl").write_bytes(pickle.dumps(
            {"loop": snap, "chosen": chosen, "iteration": it, "sizes": list(snap.surrogate.sizes)}))
        return record


def make_states(case, seed, its):
    (OUT / "states").mkdir(parents=True, exist_ok=True)
    SnapLoop.snap_at, SnapLoop.prefix = set(its), str(OUT / "states" / f"{case}_s{seed}")
    harness.run_loop_arm("v2", pb.make_problem(case, seed), seed, harness.BUDGET_S, loop_class=SnapLoop,
                         options={"max_iterations": max(its) + 1})


# --- the reference set and the exact VPP on the model, vectorised -------------------------------------------------------
def reference_set(problem, n=N_REF, seed=REF_SEED):
    """The first n admissible points of one scrambled Sobol sequence over the score box (same for every rule)."""
    z = qmc.Sobol(problem.k, scramble=True, seed=seed).random(4 * n) * 2 * pb.BOX - pb.BOX
    z = z[problem.contains(z)]
    assert len(z) >= n
    return z[:n]


def solve_many(loop, z):
    """harness.ExactVpp.solve_section for many sections at once: the root of Fy(yaw) = target on [-6, 6] (no sign change:
    no equilibrium), speed V0 + G Fx, sensitivities dV/dF = [G, -G (dFx/dyaw) / (dFy/dyaw), 0, ...] (central
    differences h = 1e-5, as ExactVpp). Illinois iteration to steps < 1e-12 instead of brentq (xtol 1e-10): the same
    root when it is unique in the bracket (checked against ExactVpp in the notebook). Returns ok (n, C), speed, att (n, C, 3), grad."""
    if loop.pending_fit:
        loop.fit_now()
    z = np.atleast_2d(z)
    n, conds, models = len(z), loop.conditions, loop.surrogate.models
    x = lambda yaw: np.column_stack([z, np.full(n, tb.CANT), np.full(n, tb.RAKE), yaw])  # noqa: E731
    ok = np.zeros((n, len(conds)), dtype=bool)
    speed, grad = np.full((n, len(conds)), np.nan), np.full((n, len(conds), N_EFFORTS), np.nan)
    att = np.zeros((n, len(conds), 3))
    att[:, :, 0], att[:, :, 1] = tb.CANT, tb.RAKE
    for c, cond in enumerate(conds):
        target = loop.vpp.problem.target[cond]
        fy = lambda yaw: latent_mean(models[1], x(yaw)) - target  # noqa: E731
        a, b = np.full(n, -6.0), np.full(n, 6.0)
        fa, fb = fy(a), fy(b)
        ok[:, c] = fa * fb <= 0
        yaw, act = b.copy(), ok[:, c].copy()
        for _ in range(60):                                  # Illinois (bracketing regula falsi): the root stays bracketed
            if not act.any():
                break
            r = np.flatnonzero(act)                          # the rows not converged yet
            denom = np.where(fb[r] != fa[r], fb[r] - fa[r], 1.0)
            new = np.where(fb[r] != fa[r], b[r] - fb[r] * (b[r] - a[r]) / denom, b[r])
            step = np.abs(new - yaw[r])
            yaw[r] = new
            f_new = latent_mean(models[1], np.column_stack([z[r], np.full(len(r), tb.CANT),
                                                            np.full(len(r), tb.RAKE), new])) - target
            swap = f_new * fb[r] < 0
            a[r], fa[r] = np.where(swap, b[r], a[r]), np.where(swap, fb[r], fa[r] / 2)
            b[r], fb[r] = new, f_new
            act[r] = step >= 1e-12
        h = 1e-5
        s0 = (latent_mean(models[0], x(yaw + h)) - latent_mean(models[0], x(yaw - h))) / (2 * h)
        s1 = (latent_mean(models[1], x(yaw + h)) - latent_mean(models[1], x(yaw - h))) / (2 * h)
        m = ok[:, c]
        speed[m, c] = tb.V0 + tb.G * latent_mean(models[0], x(yaw))[m]
        att[m, c, 2] = yaw[m]
        grad[m, c] = 0.0
        grad[m, c, 0], grad[m, c, 1] = tb.G, -tb.G * s0[m] / s1[m]
    return ok, speed, att, grad


def speed_of(loop, speed):
    w = loop.condition_weights
    return (speed * w).sum(axis=1) / w.sum()


def state_on_model(loop, z_ref):
    """R and the incumbent solved on the loop's model; valid = an equilibrium at every condition."""
    ok, speed, att, grad = solve_many(loop, z_ref)
    z0 = np.asarray(loop.incumbent, dtype=float)
    ok0, speed0, att0, grad0 = (a[0] for a in solve_many(loop, z0[None]))
    assert ok0.all(), "the incumbent has no equilibrium at some condition"
    return {"valid": ok.all(axis=1), "J": speed_of(loop, speed), "att": att, "grad": np.nan_to_num(grad),
            "z0": z0, "J0": float(speed_of(loop, speed0[None])[0]), "a0": att0, "d0": grad0}


def sigmas(loop, z_ref, s, rows):
    """Announced standard deviations of the speed and of the gain (section_speed.gain_covariance, the loop's function)
    on rows of R. Efforts with zero sensitivity everywhere are left out: their terms are exactly zero."""
    used = [k for k in range(N_EFFORTS) if np.any(s["grad"][rows][:, :, k]) or np.any(s["d0"][:, k])]
    models, w = [loop.surrogate.models[k] for k in used], loop.condition_weights
    g, att = s["grad"][rows][:, :, used], s["att"][rows]
    spd = gain_covariance(models, z_ref[rows], att, g, w, s["z0"], s["a0"], np.zeros_like(s["d0"][:, used]))
    gain = gain_covariance(models, z_ref[rows], att, g, w, s["z0"], s["a0"], s["d0"][:, used])
    return spd, gain


# --- V1: exact conditioning with fixed hyperparameters and fixed linearisation ----------------------------------------
class Conditioning:
    """Posterior variances of the functionals J_i (speed of section i of R) and J_i - J_0 (gain) after adding
    observation points P (x, level), hyperparameters fixed: for each effort model k (independent models),
        Var_new(L) = Var(L) - g^T (Sigma(P, P) + N)^-1 g,   g = Sigma(P, X_L) b_L,
    Sigma = the current posterior covariance, N = the level noises. Does not depend on the observed values."""

    def __init__(self, loop, z_ref, s, rows):
        self.loop, self.rows, n_c = loop, rows, len(loop.conditions)
        w = loop.condition_weights
        self.b = w[None, :, None] * s["grad"][rows] / w.sum()
        self.b0 = w[:, None] * s["d0"] / w.sum()
        self.used = [k for k in range(N_EFFORTS) if np.any(self.b[:, :, k]) or np.any(self.b0[:, k])]
        sd, sg = sigmas(loop, z_ref, s, rows)
        self.var0 = sd ** 2, sg ** 2
        self.x = np.concatenate([np.repeat(z_ref[rows][:, None], n_c, 1), s["att"][rows]], 2).reshape(-1, z_ref.shape[1] + 3)
        self.x0 = np.column_stack([np.repeat(s["z0"][None], n_c, 0), s["a0"]])
        self.cache = {}
        for k in self.used:
            m = loop.surrogate.models[k]
            top = np.full(len(self.x), m.num_levels)
            self.cache[k] = (to_unit(m, self.x), top, whitened_data_covariance(m, self.x, top),
                             to_unit(m, self.x0), whitened_data_covariance(m, self.x0, top[:n_c]))
        self.points, self.levels = [], []

    def add(self, x_points, level):
        """Runs at levels 1..level (nested, as the loop's fixed points) at the points x (m, d)."""
        for lv in range(1, level + 1):
            self.points += list(x_points)
            self.levels += [lv] * len(x_points)

    def variances(self):
        v_spd, v_gain = (v.copy() for v in self.var0)
        if not self.points:
            return v_spd, v_gain
        p, lev = np.array(self.points), np.array(self.levels)
        n, n_c = self.b.shape[:2]
        # pylint: disable=protected-access
        for k in self.used:
            m = self.loop.surrogate.models[k]
            u, top, wr, u0, w0 = self.cache[k]
            up, wp = to_unit(m, p), whitened_data_covariance(m, p, lev)
            s_rp = m._covariance(u, top, up, lev) - wr.T @ wp                       # (n C, P)
            s_0p = m._covariance(u0, top[:n_c], up, lev) - w0.T @ wp                # (C, P)
            g = np.einsum("icp,ic->ip", s_rp.reshape(n, n_c, -1), self.b[:, :, k])  # (n, P)
            g0 = self.b0[:, k] @ s_0p
            noise = np.array([m.gps[lv - 1].get_noise_variance() for lv in lev])
            s_pp = m._covariance(up, lev, up, lev) - wp.T @ wp + np.diag(noise)
            # pseudo-inverse: a point (almost) already known (duplicate, tiny noise) makes s_pp singular; the directions
            # with eigenvalue < 1e-12 x the largest carry no new information and are dropped (exact in that limit)
            lam, vec = np.linalg.eigh(0.5 * (s_pp + s_pp.T))
            keep = lam > 1e-12 * lam.max()
            proj = vec[:, keep] / np.sqrt(lam[keep])
            v_spd -= np.sum((g @ proj) ** 2, axis=1)
            v_gain -= np.sum(((g - g0[None]) @ proj) ** 2, axis=1)
        return np.maximum(v_spd, 0.0), np.maximum(v_gain, 0.0)


def section_cost(n_points, level, new_polar=True):
    t = harness.CODE_TIMES
    return sum(n_points * t["run"][lv] + (t["polar"].get(lv, 0.0) if new_polar else 0.0) for lv in range(1, level + 1))


def data_sections(loop):
    return np.unique(np.vstack([loop.data_sections(lv) for lv in range(1, loop.surrogate.n_levels + 1)]), axis=0)


def metrics(s, sd, true, top_set, rows):
    """U_mean, U_max, U_top (fixed set T0), E (rms of model - exact speed), share |error| > 2 sigma, on rows."""
    err = s["J"][rows] - true[rows]
    keep = np.isin(np.flatnonzero(rows), top_set)
    return {"U_mean": float(sd.mean()), "U_max": float(sd.max()), "U_top": float(sd[keep].mean()) if keep.any() else np.nan,
            "E": float(np.sqrt(np.mean(err ** 2))), "out_2sigma": float(np.mean(np.abs(err) > 2 * sd)),
            "n_valid": int(rows.sum()), "J0": s["J0"]}


def v1_curves(loop, chosen, z_ref, rules=RULES, levels=(1, 2), n_max=N_MAX):
    """V1 curves of every rule and level from one state. Returns {(rule, level): [metrics at n = 0..]}."""
    problem = loop.vpp.problem
    s = state_on_model(loop, z_ref)
    true = problem.true_speed(z_ref)
    rows = s["valid"] & np.isfinite(true)
    idx = np.flatnonzero(rows)
    base = Conditioning(loop, z_ref, s, rows)
    sd0 = np.sqrt(base.var0[0])
    top_set = idx[s["J"][idx] + 2 * sd0 > s["J0"]]
    mu = s["J"][idx] - s["J0"]
    out = {}
    for rule in rules:
        for level in levels:
            cond = copy.copy(base)
            cond.points, cond.levels = [], []
            done, cost, curve = [], 0.0, [{**metrics(s, sd0, true, top_set, rows), "cost_s": 0.0, "n": 0}]
            computed = data_sections(loop)
            v_gain = base.var0[1]
            for n in range(1, (len(chosen) if rule == "LOOP" else n_max) + 1):
                if rule == "LOOP":
                    z = chosen[n - 1]["z"]
                    ok, _, att, _ = solve_many(loop, z[None])
                    xs = np.column_stack([np.repeat(z[None], ok[0].sum(), 0), att[0][ok[0]]])
                else:
                    if rule == "EI":
                        score = expected_improvement(mu, np.sqrt(v_gain))
                    else:
                        score = np.min(np.linalg.norm(z_ref[idx][:, None] - computed[None], axis=2), axis=1)
                    score[done] = -np.inf
                    j = int(np.argmax(score))
                    done.append(j)
                    z = z_ref[idx[j]]
                    xs = np.column_stack([np.repeat(z[None], len(loop.conditions), 0), s["att"][idx[j]]])
                cond.add(xs, level)
                computed = np.vstack([computed, z[None]])
                cost += section_cost(len(xs), level, not loop.has_run(z, 2))
                v_spd, v_gain = cond.variances()
                curve.append({**metrics(s, np.sqrt(v_spd), true, top_set, rows), "cost_s": cost, "n": n,
                              "z": z.copy()})
            out[(rule, level)] = curve
    return out


def v1_check(path, n_add=3, level=1):
    """V1 against a real evaluation: n_add FAR sections whose runs (level 1, at the state's attitudes) are computed by
    the analytic codes and conditioned into the model; sigma on R at the state's linearisation, from (a) the V1
    formula, (b) the conditioned model; and (c) R re-solved on the conditioned model (the linearisation moves)."""
    data = pickle.loads(Path(path).read_bytes())
    loop = data["loop"]
    z_ref = reference_set(loop.vpp.problem)
    s = state_on_model(loop, z_ref)
    rows = s["valid"]
    idx = np.flatnonzero(rows)
    cond = Conditioning(loop, z_ref, s, rows)
    computed, xs_all = data_sections(loop), []
    for _ in range(n_add):
        j = int(np.argmax(np.min(np.linalg.norm(z_ref[idx][:, None] - computed[None], axis=2), axis=1)))
        z = z_ref[idx[j]]
        xs = np.column_stack([np.repeat(z[None], len(loop.conditions), 0), s["att"][idx[j]]])
        cond.add(xs, level)
        xs_all.append(xs)
        computed = np.vstack([computed, z[None]])
    sd_v1 = np.sqrt(cond.variances()[0])
    for xs in xs_all:                          # the real runs, by the loop's runner (analytic codes)
        for lv in range(1, level + 1):
            y, _ = loop.runner.run_tasks(xs, lv, tag="check")
            loop.surrogate.add(lv, xs, y)
    loop.fit_now(refit=False)
    sd_real = sigmas(loop, z_ref, s, rows)[0]
    s2 = state_on_model(loop, z_ref)
    rows2 = rows & s2["valid"]
    sd_resolved = sigmas(loop, z_ref, s2, rows2)[0]
    return {"sd_v1": sd_v1, "sd_real": sd_real, "sd_resolved": sd_resolved, "rows2": rows2[rows],
            "sd0": np.sqrt(cond.var0[0])}


# --- V2: real evaluations by the loop's fixed points --------------------------------------------------------------------
def v2_curves(path, rule, level, n_max=N_MAX):
    data = pickle.loads(Path(path).read_bytes())
    loop, chosen = data["loop"], data["chosen"]
    problem = loop.vpp.problem
    z_ref = reference_set(problem)
    true = problem.true_speed(z_ref)
    s = state_on_model(loop, z_ref)
    rows0 = s["valid"] & np.isfinite(true)
    sd, _ = sigmas(loop, z_ref, s, rows0)
    idx0 = np.flatnonzero(rows0)
    top_set = idx0[s["J"][idx0] + 2 * sd > s["J0"]]
    curve, cost, done = [{**metrics(s, sd, true, top_set, rows0), "cost_s": 0.0, "n": 0}], 0.0, set()
    for n in range(1, (len(chosen) if rule == "LOOP" else n_max) + 1):
        rows = s["valid"] & np.isfinite(true)
        idx = np.flatnonzero(rows)
        if rule == "LOOP":
            z = chosen[n - 1]["z"]
        else:
            if rule == "EI":
                score = expected_improvement(s["J"][idx] - s["J0"], sigmas(loop, z_ref, s, rows)[1])
            else:
                score = np.min(np.linalg.norm(z_ref[idx][:, None] - data_sections(loop)[None], axis=2), axis=1)
            score[np.isin(idx, list(done))] = -np.inf
            j = int(idx[np.argmax(score)])
            done.add(j)
            z = z_ref[j]
        states = loop.solve_states([z])[0]
        rec = loop.fixed_points([z], [states], [level], f"m{n}")[0]
        cost += rec["code_s"]
        s = state_on_model(loop, z_ref)
        rows = s["valid"] & np.isfinite(true)
        sd, _ = sigmas(loop, z_ref, s, rows)
        curve.append({**metrics(s, sd, true, top_set, rows), "cost_s": cost, "n": n, "z": np.array(z),
                      "fp_rounds": rec["rounds"], "fp_status": rec["status"]})
    refit = loop.refit_due()
    if refit:                                   # the loop's rule at the start of its next iteration
        loop.fit_now(refit=True)
        s = state_on_model(loop, z_ref)
        rows = s["valid"] & np.isfinite(true)
        sd, _ = sigmas(loop, z_ref, s, rows)
        curve.append({**metrics(s, sd, true, top_set, rows), "cost_s": cost, "n": curve[-1]["n"], "refit": True})
    return curve


def run_v2(paths):
    (OUT / "v2").mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = OUT / "v2" / Path(path).name
        lock = target.with_suffix(".lock")             # two worker processes share one list
        if target.exists() or lock.exists() or not Path(path).exists():
            continue
        lock.touch()
        t0, res = time.perf_counter(), {}
        for rule in RULES:
            for level in (1, 2):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res[(rule, level)] = v2_curves(path, rule, level)
                print(f"{Path(path).stem} {rule} L{level}: {time.perf_counter() - t0:.0f} s", flush=True)
                target.with_suffix(".part").write_bytes(pickle.dumps(res))   # kept if the worker is stopped
        target.write_bytes(pickle.dumps(res))
        lock.unlink()


if __name__ == "__main__":
    if sys.argv[1] == "states":
        make_states(sys.argv[2], int(sys.argv[3]), [int(a) for a in sys.argv[4:]])
    else:
        run_v2(sys.argv[2:])
