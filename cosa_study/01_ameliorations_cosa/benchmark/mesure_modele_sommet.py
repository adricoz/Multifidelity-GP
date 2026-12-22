"""
Offline measure (mesure_modele_sommet.ipynb): is the wrong, over-confident speed at the unvisited summit z* a property of
HOW the forces are modelled? On the saved loop states of mesure_incertitude (no loop run), three models of the speed:
  M_A  the loop's force model as it is (co-kriging of the efforts in (section, attitude)), speed and sigma as the loop
       computes them (VPP on the mean, first-order propagation, gain_covariance);
  M_B  the same data, the GP fitted on the DEVIATIONS F(z, a) - F(z_ref, a) from the start section z_ref = 0, whose
       force surface in attitude is known (the analytic forces are polynomials of degree <= 4 in the attitude: a degree-4
       surface fitted on 125 runs per level reproduces them exactly, so the exact surface is used; cost counted:
       125 x (0.4 + 8) s + 220 s polar = 1270 s of code); same kernel family and priors, hyperparameters refitted (MAP);
       speed and sigma by the same propagation;
  M_C  what the bench's EGO arm has at the same code time: its mfego MultifidelityModel (squared-exponential, MAP)
       fitted directly on speeds. The ego records hold the run points but not the speeds: the evaluated sections and
       levels are read from the record (runs grouped by section), the start design is regenerated as run_ego does,
       and each speed is recomputed by the same secant fixed point on the analytic code (FP_TOL, FP_MAX of harness).
usage (from this folder): python mesure_modele_sommet.py <case> <seed> <it>   -> mesure_modele_sommet/<case>_s<seed>_it<it>.pkl
"""
import copy
import os
import pickle
import sys
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mesure_incertitude as mi  # noqa: E402  (puts harness, problems, cosa, mfego on sys.path)
import harness  # noqa: E402
import problems as pb  # noqa: E402
import two_basins as tb  # noqa: E402
from src.section_speed import expected_improvement  # noqa: E402
from src.vpp_targeted import latent_mean  # noqa: E402

OUT = HERE / "mesure_modele_sommet"
REF_COST_S = 125 * (harness.CODE_TIMES["run"][1] + harness.CODE_TIMES["run"][2]) + harness.CODE_TIMES["polar"][2]


def probes(loop, problem):
    """z* and 3 sections between the nearest computed section (any level) and z* (t = 0.25, 0.5, 0.75); z* last."""
    z_star = problem.true_optimum()[0]
    data = mi.data_sections(loop)
    near = data[np.argmin(np.linalg.norm(data - z_star, axis=1))]
    pts = np.array([near + t * (z_star - near) for t in (0.25, 0.5, 0.75, 1.0)])
    return pts, near


def ref_force(problem, x, level):
    """Forces of the reference section z = 0 at the attitudes of x (m, k + 3), level `level` (exact analytic code)."""
    k = problem.k
    return problem.truth(np.column_stack([np.zeros((len(x), k)), np.asarray(x)[:, k:]]), level)


def deviation_models(loop, problem):
    """M_B: copy of the loop's surrogate on F - F_ref per level, Fx and Fy models refitted (the only efforts with a
    non-zero speed sensitivity in this bench)."""
    sur = copy.deepcopy(loop.surrogate)
    sur.y_lists = [y - ref_force(problem, x, lv + 1) for lv, (x, y) in enumerate(zip(sur.x_lists, sur.y_lists))]
    sur.n_models, sur.models = 2, None
    sur.fit(refit=True)
    top = sur.n_levels
    return sur.models, (lambda x: ref_force(problem, x, top))


def force_model_metrics(loop, z_all, models=None, offset=None):
    s = mi.state_on_model(loop, z_all, models, offset)
    rows = s["valid"]
    sd, sg = (np.full(len(z_all), np.nan) for _ in range(2))
    sd[rows], sg[rows] = mi.sigmas(loop, z_all, s, rows, models)
    mu = s["J"] - s["J0"]
    ei = np.where(rows, expected_improvement(np.nan_to_num(mu), np.nan_to_num(sg)), np.nan)
    return {"m": np.where(rows, s["J"], np.nan), "sd": sd, "ei": ei, "m0": s["J0"]}


# --- M_C: the EGO arm's speed GP at the same code time -----------------------------------------------------------------
def fixed_point_speed(problem, z, level):
    """harness.run_ego's simulator (secant on the yaw from 0 and 2 deg), on the analytic code without the runner."""
    vs = []
    for t in problem.targets:
        fy = lambda yaw: problem.truth(np.r_[z, tb.CANT, tb.RAKE, yaw][None], level)[0]  # noqa: E731
        y0, y1 = 0.0, 2.0
        r0, r1 = fy(y0), fy(y1)
        converged = False
        for _ in range(harness.FP_MAX - 2):
            if not (np.isfinite(r0[1]) and np.isfinite(r1[1])) or r1[1] == r0[1]:
                break
            y2 = y1 - (r1[1] - t) * (y1 - y0) / (r1[1] - r0[1])
            if abs(y2 - y1) < harness.FP_TOL:
                converged = True
                break
            y0, r0, y1, r1 = y1, r1, y2, fy(y2)
        ok = converged and np.isfinite(r1[0]) and abs(y1) <= 6.0
        vs.append(tb.V0 + tb.G * r1[0] if ok else np.nan)
    return float(np.mean(vs))


def ego_model(case, seed, problem, code_s):
    from src.data_management import ExperimentData  # noqa: PLC0415
    from src.kernels import SquaredExponentialKernel  # noqa: PLC0415
    from src.surrogate_models import MultifidelityModel  # noqa: PLC0415
    rec = pickle.loads(harness.record_path("ego", case, seed).read_bytes())
    k, L = problem.k, problem.n_levels
    data = ExperimentData(bounds=[(-pb.BOX, pb.BOX)] * k, costs=rec["point_costs"])
    feas = (lambda x: problem.contains(x)) if problem.domain else None
    data.generate_initial_design(harness.EGO_START, seed=seed, feasibility=feas, oversampling=300)
    for lv in range(1, L + 1):
        data.x_dict[lv][0] = 0.0
    xs = {lv: list(data.x_dict[lv]) for lv in range(1, L + 1)}
    # evaluations of the loop: consecutive runs at the same section and level, kept if finished by code_s
    pz, pl, ps = rec["points_z"], rec["points_level"], np.cumsum(rec["points_s"])
    i = 0
    while i < len(pz):
        j = i
        while j + 1 < len(pz) and pl[j + 1] == pl[i] and np.allclose(pz[j + 1], pz[i]):
            j += 1
        if ps[j] > code_s:
            break
        xs[int(pl[i])].append(pz[i].copy())
        i = j + 1
    for lv in range(1, L + 1):
        data.x_dict[lv] = np.array(xs[lv])
        data.y_dict[lv] = np.array([-fixed_point_speed(problem, z, lv) for z in xs[lv]])
        data.metrics_dict[lv] = [{} for _ in xs[lv]]
    model = MultifidelityModel(l=L, kernel_class=SquaredExponentialKernel, seed=seed, use_map=True)
    model.fit(data)
    best = -np.nanmin(data.y_dict[L])
    return model, best, {lv: len(xs[lv]) for lv in xs}


def ego_metrics(model, best, z_all, z0):
    f, var, _ = model.predict_batch(np.vstack([z_all, z0[None]]))
    m, sd = -f, np.sqrt(np.maximum(var, 0.0))
    return {"m": m[:-1], "sd": sd[:-1], "ei": expected_improvement(m[:-1] - best, sd[:-1]), "m0": float(m[-1])}


# --- metrics, variance shares, length scales ---------------------------------------------------------------------------
def summary(res, true, n_ref, true0):
    m, sd, ei = res["m"], res["sd"], res["ei"]
    r = slice(0, n_ref)
    err = m - true
    ok = np.isfinite(err[r]) & np.isfinite(sd[r])
    out = {"err_star": float(err[-1]), "sd_star": float(sd[-1]), "z_star": float(err[-1] / sd[-1]),
           "gain_read": float(m[-1] - res["m0"]), "gain_true": float(true[-1] - true0),
           "rms_R": float(np.sqrt(np.mean(err[r][ok] ** 2))), "within2_R": float(np.mean(np.abs(err[r][ok]) <= 2 * sd[r][ok])),
           "rank_speed": float(np.mean(np.nan_to_num(m[r], nan=-np.inf) > m[-1])) if np.isfinite(m[-1]) else 1.0,
           "rank_ei": float(np.mean(np.nan_to_num(ei[r], nan=-np.inf) > ei[-1])) if np.isfinite(ei[-1]) else 1.0,
           "probes_err": err[n_ref:].tolist(), "probes_sd": sd[n_ref:].tolist()}
    out["inside2"] = bool(abs(out["z_star"]) <= 2.0)
    return out


def variance_shares(problem, z_ref, bounds, models_a=None, models_b=None, offset_b=None, n=150, seed=0):
    """Share of the variance of Fx and Fy explained by the section alone (Var_z E_a F / Var F) and by the attitude alone
    (Var_a E_z F / Var F), over n sections of R x n attitudes uniform in the model's attitude box (top level):
    for the true forces, their deviation from z_ref = 0, the M_A mean and the M_B mean."""
    k, top = problem.k, problem.n_levels
    rng = np.random.default_rng(seed)
    z = z_ref[rng.choice(len(z_ref), n, replace=False)]
    lo, hi = np.array(bounds)[k:, 0], np.array(bounds)[k:, 1]
    a = lo + rng.uniform(size=(n, 3)) * (hi - lo)
    x = np.column_stack([np.repeat(z, n, 0), np.tile(a, (n, 1))])
    fields = {"true": problem.truth(x, top)[:, :2]}
    fields["true deviation"] = fields["true"] - ref_force(problem, x, top)[:, :2]
    if models_a is not None:
        fields["M_A mean"] = np.column_stack([latent_mean(models_a[j], x) for j in range(2)])
    if models_b is not None:
        fields["M_B mean of the deviation"] = np.column_stack([latent_mean(models_b[j], x) for j in range(2)])
    out = {}
    for name, f in fields.items():
        for j, eff in enumerate(("Fx", "Fy")):
            g = f[:, j].reshape(n, n)
            v = g.var()
            out[(name, eff)] = (float(g.mean(1).var() / v), float(g.mean(0).var() / v))
    return out


def run_state(case, seed, it):
    data = pickle.loads((mi.OUT / "states" / f"{case}_s{seed}_it{it}.pkl").read_bytes())
    loop = data["loop"]
    problem = loop.vpp.problem
    k = problem.k
    z_ref = mi.reference_set(problem)
    pts, near = probes(loop, problem)
    z_all = np.vstack([z_ref, pts])
    true = problem.true_speed(z_all)
    z0 = np.asarray(loop.incumbent, dtype=float)
    true0 = float(problem.true_speed(z0[None])[0])
    width = 2 * pb.BOX
    out = {"key": (case, seed, it), "code_s": loop.run.t, "sizes": list(loop.surrogate.sizes), "near": near,
           "z_star": pts[-1], "basin_width": float(problem.widths[0]), "dist_near_star": float(np.linalg.norm(pts[-1] - near))}
    res_a = force_model_metrics(loop, z_all)
    out["M_A"] = summary(res_a, true, len(z_ref), true0)
    out["M_A"]["ls"] = {eff: [(float(np.min(gp.kernel.lengthscale[:k] * width)), float(np.mean(gp.kernel.lengthscale[:k] * width)))
                              for gp in loop.surrogate.models[j].gps] for j, eff in enumerate(("Fx", "Fy"))}
    models_b, offset_b = deviation_models(loop, problem)
    res_b = force_model_metrics(loop, z_all, models_b, offset_b)
    out["M_B"] = summary(res_b, true, len(z_ref), true0)
    out["M_B"]["ls"] = {eff: [(float(np.min(gp.kernel.lengthscale[:k] * width)), float(np.mean(gp.kernel.lengthscale[:k] * width)))
                              for gp in models_b[j].gps] for j, eff in enumerate(("Fx", "Fy"))}
    out["M_B"]["ref_cost_s"] = REF_COST_S
    model_c, best, n_eval = ego_model(case, seed, problem, loop.run.t)
    res_c = ego_metrics(model_c, best, z_all, z0)
    out["M_C"] = summary(res_c, true, len(z_ref), true0)
    out["M_C"]["ls"] = {"speed": [(float(np.min(gp.kernel.lengthscale * width)), float(np.mean(gp.kernel.lengthscale * width)))
                                  for gp in model_c.gps]}
    out["M_C"]["n_eval"] = n_eval
    out["shares"] = variance_shares(problem, z_ref, loop.surrogate.bounds, loop.surrogate.models, models_b)
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    case, seed, it = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_state(case, seed, it)
    (OUT / f"{case}_s{seed}_it{it}.pkl").write_bytes(pickle.dumps(res))
    print(case, seed, it, {m: (round(res[m]["err_star"], 4), round(res[m]["z_star"], 2), round(res[m]["rank_ei"], 3))
                           for m in ("M_A", "M_B", "M_C")}, flush=True)
