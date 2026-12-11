"""First-order KKT certificate of a section for the problem of exact_ascent.py (same objective, same constraints, same
variables u in mm rms, so the same metric).

Problem: maximise G(u) subject to c_i(u) >= 0 (the linear rules of the section domain, Ixx / v >= MC2's; cavitation is
read from the run, it is inactive). At a constrained maximum: grad G + sum_i lambda_i grad c_i = 0, lambda_i >= 0 on the
active constraints (KKT). Here: lambda = argmin_{lambda >= 0} |grad G + N lambda| (non-negative least squares, N = the
active gradients). The residual r = grad G + N lambda is the projection of grad G on the cone of feasible directions
(Moreau): |r| [kt per mm] is the largest first-order gain still available along a feasible direction. |r| = 0 <=> KKT.
Gradient: exact (exact_ascent.Evaluator). Check: centred finite differences of the whole chain along r / |r|.
Writes RUN/kkt_certificate.json and RUN/kkt_active.csv.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/kkt_certificate.py [RUN_FOLDER]"""
import ctypes
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
from exact_ascent import CHORD_MM, Evaluator, metric, st, stiffness, vm  # noqa: E402

TOLERANCES_MM = (1e-8, 1e-6, 1e-4, 1e-2)       # a linear rule closer than this to the section counts as active [mm rms]
STIFF_TOL = 1e-8                                # Ixx / v ratio - 1 below this: active
H_MM = (0.2, 0.05, 0.0125)                      # finite-difference steps along r [mm rms]


def problem():
    """The problem of exact_ascent.main: nodes, weights, MC2's speeds, the variables u [mm rms], the linear rules in u."""
    data = st.load(45.0)
    mc2 = pd.read_csv(vm.MC2_FILE)
    efforts_file = np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")
    w0, grid = efforts_file["weights"], efforts_file["attitudes"]
    single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
    nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
    L = np.linalg.cholesky(metric())
    W = np.linalg.inv(L.T) / CHORD_MM                                       # w = w0 + W u, |u| = mm rms
    domain = data.family.domain
    return SimpleNamespace(data=data, nodes=nodes, weight=nodes["weight"].to_numpy(), V0=nodes["speed"].to_numpy(),  # MC2 = file to 2e-10 kt
                           w0=w0, grid=grid, L=L, W=W, domain=domain, A_u=domain.g @ W, b_u=domain.h - domain.g @ w0,
                           s0=stiffness(w0)[0])


def feasible(P, w, g, tol=1e-6):
    """Active constraints at w (linear rules closer than tol mm rms, Ixx / v within STIFF_TOL of MC2's), lambda >= 0 and
    r = g + N lambda, the projection of g on the cone of feasible directions. Returns lin, distance, on_stiff, stiff_grad, N,
    lam, r."""
    u = CHORD_MM * P.L.T @ (w - P.w0)
    distance = (P.A_u @ u - P.b_u) / np.linalg.norm(P.A_u, axis=1)         # mm rms to each rule's plane
    stiff, stiff_grad = stiffness(w)
    on_stiff, stiff_grad = bool(stiff / P.s0 - 1.0 < STIFF_TOL), stiff_grad @ P.W / P.s0
    lin = np.flatnonzero(distance < tol)
    N = np.column_stack([P.A_u[lin].T] + ([stiff_grad[:, None]] if on_stiff else [])) if len(lin) or on_stiff else np.zeros((len(g), 0))
    lam = nnls(N, -g, maxiter=50 * N.shape[1])[0] if N.shape[1] else np.zeros(0)
    return lin, distance, on_stiff, stiff_grad, N, lam, g + N @ lam


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    cd.start_memory_guard()
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/exact_ascent_2026-12-04").resolve()
    best = json.loads((run / "best.json").read_text())
    w = np.array(best["weights"])
    P = problem()
    nodes, weight, V0, W, domain, A_u = P.nodes, P.weight, P.V0, P.W, P.domain, P.A_u
    stiff_gap = stiffness(w)[0] / P.s0 - 1.0

    # the run's equilibria of this section, to check that we are on the same ones
    ev = pd.read_csv(run / "evaluations.csv")
    run_id = int(ev[(ev["iteration"] == best["iteration"]) & (ev["accepted"] == True)]["id"].iloc[0])  # noqa: E712
    run_speed = pd.read_csv(run / "nodes.csv").query("id == @run_id").set_index("node").loc[nodes["node"], "speed"].to_numpy()
    cav = float(ev.loc[ev["id"] == run_id, "cav_margin"].iloc[0])

    evaluate = Evaluator(nodes, P.grid)
    res = evaluate(w, evaluate.first)
    assert res["ok"], "the section does not converge at every node"
    gain = float(weight @ (res["V"] - V0))
    g = weight @ res["dV"] @ W                                              # kt per mm
    print(f"gain {gain:+.6f} kt (run: {best['gain']:+.6f}), speeds vs the run {np.abs(res['V'] - run_speed).max():.1e} kt, "
          f"VPP KKT residual {res['kkt']:.1e}, |grad G| {np.linalg.norm(g):.4e} kt/mm", flush=True)

    # the certificate for each tolerance on the active linear rules
    results, kept = [], None
    for tol in TOLERANCES_MM:
        lin, distance, on_stiff, stiff_grad, N, lam, r = feasible(P, w, g, tol)
        sv = np.linalg.svd(N, compute_uv=False)
        results.append({"tol_mm": tol, "n_linear_active": int(len(lin)), "stiffness_active": on_stiff,
                        "rank": int((sv > 1e-10 * sv[0]).sum()), "smallest_singular_value": float(sv[-1]),
                        "residual_kt_per_mm": float(np.linalg.norm(r)), "residual_over_gradient": float(np.linalg.norm(r) / np.linalg.norm(g)),
                        "r_dot_g_over_r2": float(g @ r / max(r @ r, 1e-300)), "min_grad_c_dot_r": float((N.T @ r).min())})
        print(results[-1], flush=True)
        if tol == 1e-6:
            kept = (lin, lam, r, distance, stiff_grad)

    lin, lam, r, distance, stiff_grad = kept
    names = list(domain.row_names[lin]) + (["Ixx/v >= MC2"] if stiff_gap < STIFF_TOL else [])
    rows = list(lin) + ([-1] if stiff_gap < STIFF_TOL else [])
    active = pd.DataFrame({"row": rows, "name": names, "lambda": lam,
                           "distance_mm": list(distance[lin]) + ([np.nan] if stiff_gap < STIFF_TOL else []),
                           "grad_norm": np.linalg.norm(np.column_stack([A_u[lin].T] + ([stiff_grad[:, None]] if stiff_gap < STIFF_TOL else [])), axis=0)})
    active.to_csv(run / "kkt_active.csv", index=False)
    near = pd.Series(domain.row_names[distance < 0.1]).value_counts().to_dict()
    box = active["name"] == "kulfan_box"                                   # rows 0-15: w_j >= lower_j, 16-31: w_j <= upper_j
    j = active.loc[box, "row"] % 16
    active.loc[box, "weight"] = j.map(lambda k: f"{'upper' if k < 8 else 'lower'} surface w{k % 8}")
    active.loc[box, "bound"] = np.where(active.loc[box, "row"] < 16, "lower", "upper")
    active.loc[box, "box_half_width"] = ((domain.box_upper - domain.box_lower) / 2)[j]
    active.loc[box, "gain_if_10pct_wider_kt"] = active.loc[box, "lambda"] * 0.1 * active.loc[box, "box_half_width"]
    active.to_csv(run / "kkt_active.csv", index=False)
    print(active.to_string(), flush=True)

    # whole-chain finite differences along the remaining feasible direction
    fd = {}
    if np.linalg.norm(r) > 0:
        e = r / np.linalg.norm(r)
        for h in H_MM:
            plus = evaluate(w + h * W @ e, res["X"], gradient=False)
            minus = evaluate(w - h * W @ e, res["X"], gradient=False)
            fd[h] = float(weight @ (plus["V"] - minus["V"]) / (2 * h))
            print(f"slope along r/|r|: exact {g @ e:.4e}, finite differences (h {h} mm) {fd[h]:.4e} kt/mm, "
                  f"one-sided +{(weight @ (plus['V'] - res['V'])) / h:.4e} / -{(weight @ (res['V'] - minus['V'])) / h:.4e}", flush=True)

    out = {"section": str(run / "best.json"), "gain_kt": gain, "gain_run_kt": best["gain"],
           "speed_gap_vs_run_kt": float(np.abs(res["V"] - run_speed).max()), "vpp_kkt_residual": res["kkt"],
           "grad_norm_kt_per_mm": float(np.linalg.norm(g)), "grad_norm_at_mc2_kt_per_mm": 0.2390,
           "stiffness_ratio_minus_1": float(stiff_gap), "cavitation_margin": cav, "rules_within_0.1_mm": near,
           "certificate": results, "kept_tolerance_mm": 1e-6,
           "lambda": {f"{n} #{i}": float(v) for n, i, v in zip(names, rows, lam)},
           "fd_slope_along_r_kt_per_mm": {str(k): v for k, v in fd.items()}}
    (run / "kkt_certificate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("lambda", "rules_within_0.1_mm")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
