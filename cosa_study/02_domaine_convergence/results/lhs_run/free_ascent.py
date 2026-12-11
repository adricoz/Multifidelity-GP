"""Exact ascent of the profile gain in a parametrisation whose EVERY section is acceptable: no constraint is given to
the optimiser, the two conditions kept (09/12) are built into the variables.

  camber     8 Fourier modes K_1 .. K_8 of the camber line (K_1 = alpha0), free. They are linear in the Kulfan camber
             weights c_i = (up_i + lo_i) / 2, so K -> c is an exact matrix (the camber block of outils_sections.modes_of).
  thickness  t(x) = t_TE x + C(x) k S(x), C = sqrt(x) (1 - x) the Kulfan class function, with
             S(x) = x a(x)^2 + (1 - x) b(x)^2, a and b cubics (8 coefficients): S >= 0 on the chord whatever a and b, so
             the faces never cross. Every polynomial of degree 7 that is >= 0 on [0, 1] has this form (Lukacs), so no
             section of the Kulfan family without crossing is lost.
  amplitude  k is not a variable: it is solved so that Ixx / v equals MC2's (same formula as exact_ascent.stiffness).

Variables p = (camber modes in standard deviations of the LHS cloud, coefficients of a, coefficients of b): 16 numbers,
15 that matter (scaling a and b together is undone by k). The section stays in the Kulfan family, so the chain and its
exact gradient are unchanged: dG/dp = J^T dG/dw with J = dw/dp (implicit function theorem for k).
Method: the trust region of exact_ascent.py without constraints; the length of a step is the rms displacement of the two
faces it produces [mm] (the metric of section_direction.py pulled back by J). A step is refused only when the VPP does
not converge or an equilibrium leaves the response-surface box (validity of the computation, not a section rule).
Usage, from the folder 02_domaine_convergence:
  python results/lhs_run/free_ascent.py --check            tests of the parametrisation (no chain call) + one gradient check
  python results/lhs_run/free_ascent.py RUN_FOLDER [--hours 1] [--iterations 150] [--resume OLD_RUN/best.json]
A failure of the chain on a candidate (SolverFailure: strips past stall, ...) refuses the step and shrinks the radius.
Plot of the profiles:  python results/lhs_run/plot_free_ascent.py RUN_FOLDER [RUN_FOLDER ...]"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import comb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_ascent as ea  # noqa: E402

st, vm = ea.st, ea.vm
T0, T_MIN, T_MAX, ETA, MIN_PREDICTED = 1.0, 0.01, 8.0, 0.05, 1e-6      # trust radius [mm rms] and tests: those of exact_ascent.py
P = np.block([[np.eye(8), np.eye(8) / 2], [np.eye(8), -np.eye(8) / 2]])     # weights = P (camber weights c, thickness weights tau)
NODES = (1 - np.cos((2 * np.arange(8) + 1) * np.pi / 16)) / 2               # 8 points of (0, 1): a polynomial of degree 7 is fixed by them
bernstein = lambda x, n: np.array([comb(n, i) * x ** i * (1 - x) ** (n - i) for i in range(n + 1)]).T
TO_BERNSTEIN, CUBIC = np.linalg.inv(bernstein(NODES, 7)), bernstein(NODES, 3)


def shape(q):
    """Bernstein weights (degree 7) of S = x a^2 + (1 - x) b^2, q = (4 Bernstein weights of a, 4 of b), and d weights / dq."""
    a, b = CUBIC @ q[:4], CUBIC @ q[4:]
    d = np.hstack([(2 * NODES * a)[:, None] * CUBIC, (2 * (1 - NODES) * b)[:, None] * CUBIC])
    return TO_BERNSTEIN @ (NODES * a ** 2 + (1 - NODES) * b ** 2), TO_BERNSTEIN @ d


class Parametrisation:
    """p (16,) -> Kulfan weights (16,) and the Jacobian dw/dp."""

    def __init__(self, data):
        w0 = data.weights[0]
        modes = lambda w: st.modes_of(w, 8).to_numpy()
        camber_block = (np.array([modes(w0 + e)[0] - modes(w0)[0] for e in np.eye(16)]).T @ P)[:8, :8]       # dK / dc, exact (K is linear in c)
        self.spread = modes(data.weights)[:, :8].std(axis=0)                # one unit of a camber variable = its spread in the LHS cloud
        self.to_camber = np.linalg.inv(camber_block) * self.spread          # dc / dp_K
        self.c0, self.tau0 = np.linalg.solve(P, w0)[:8], np.linalg.solve(P, w0)[8:]
        self.s0 = ea.stiffness(w0)[0]

    def amplitude(self, c, tau):
        ratio = lambda k: ea.stiffness(P @ np.r_[c, k * tau])[0] / self.s0 - 1.0
        hi = 1.0
        while ratio(hi) < 0:
            hi *= 2
        lo = hi / 2
        while ratio(lo) > 0:
            lo /= 2
            if lo < 1e-6:           # the camber term alone already gives MC2's Ixx / v (v = half the maximum thickness): no amplitude
                raise ArithmeticError("Ixx/v of MC2 reached with no thickness: the camber carries it")
        return brentq(ratio, lo, hi, xtol=1e-15, rtol=1e-14)

    def __call__(self, p):
        c = self.c0 + self.to_camber @ p[:8]
        tau, d_tau = shape(p[8:])
        k = self.amplitude(c, tau)
        w = P @ np.r_[c, k * tau]
        gs = ea.stiffness(w)[1] @ P                                         # d(Ixx / v) / d(c, thickness weights)
        dk_dc, dk_dtau = -gs[:8] / (gs[8:] @ tau), -k * gs[8:] / (gs[8:] @ tau)       # Ixx / v stays at MC2's value: implicit function theorem
        jac = np.vstack([np.hstack([self.to_camber, np.zeros((8, 8))]),
                         np.hstack([np.outer(tau, dk_dc @ self.to_camber), (k * np.eye(8) + np.outer(tau, dk_dtau)) @ d_tau])])
        return w, P @ jac, k

    def start(self, w=None):
        """p of a section (MC2 by default): its camber modes, and a and b such that x a^2 + (1 - x) b^2 is its thickness shape
        (it exists when that shape is positive). A section whose Ixx/v differs from MC2's comes back rescaled by the amplitude."""
        c, tau = np.linalg.solve(P, w)[:8] if w is not None else self.c0, np.linalg.solve(P, w)[8:] if w is not None else self.tau0
        target = bernstein(NODES, 7) @ tau
        first = np.linalg.lstsq(CUBIC, np.sqrt(target), rcond=None)[0]
        fit = least_squares(lambda q: shape(q)[0] - tau, np.r_[first, first], jac=lambda q: shape(q)[1], xtol=1e-15, ftol=1e-15, gtol=1e-15)
        return np.r_[np.linalg.solve(self.to_camber, c - self.c0), fit.x]


def problem():
    data = st.load(45.0)
    mc2 = pd.read_csv(vm.MC2_FILE)
    efforts = np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")
    single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
    nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
    return data, nodes, efforts["attitudes"]


def faces(w):
    return [v[0] for v in st.shape_of(w)[:2]]


def check(with_chain=True):
    data, nodes, grid = problem()
    par, w0, rng = Parametrisation(data), data.weights[0], np.random.default_rng(0)
    x = st.X[1:-1]
    mine = np.sqrt(x) * (1 - x) * (bernstein(x, 7) @ par.tau0) + st.TE_THICKNESS * x
    print(f"1. thickness formula C(x) S(x) + t_TE x against the family's own: largest gap {ea.CHORD_MM * np.abs(mine - st.shape_of(w0)[3][0][1:-1]).max():.1e} mm")
    p0 = par.start()
    w, jac, k = par(p0)
    up, lo = faces(w)
    up0, lo0 = faces(w0)
    print(f"2. MC2 written in the new variables: largest face gap {ea.CHORD_MM * max(np.abs(up - up0).max(), np.abs(lo - lo0).max()):.1e} mm, amplitude k = {k:.12f}, "
          f"weights gap {np.abs(w - w0).max():.1e}")
    h, worst = 1e-6, 0.0
    for p in [p0] + [p0 + 0.1 * rng.standard_normal(16) for _ in range(5)]:
        fd = np.array([(par(p + h * e)[0] - par(p - h * e)[0]) / (2 * h) for e in np.eye(16)]).T
        worst = max(worst, np.abs(fd - par(p)[1]).max() / np.abs(fd).max())
    print(f"3. Jacobian dw/dp against finite differences at 6 points: largest relative gap {worst:.1e}; rank at MC2 {np.linalg.matrix_rank(jac, tol=1e-8)} of 16")
    ratios, thinnest, tmax, failed = [], [], [], 0
    for scale in (0.3, 1.0, 3.0):
        for _ in range(100):
            try:
                w = par(p0 + scale * rng.standard_normal(16))[0]
            except ArithmeticError:
                failed += 1
                continue
            t = st.shape_of(w)[3][0][1:-1]
            ratios.append(ea.stiffness(w)[0] / par.s0)
            thinnest.append(ea.CHORD_MM * (t - st.TE_THICKNESS * x).min())
            tmax.append(ea.CHORD_MM * t.max())
    print(f"4. 300 random sections (steps of 0.3, 1 and 3 on every variable): Ixx/v over MC2's from {min(ratios):.12f} to {max(ratios):.12f}; "
          f"lowest thickness above the trailing-edge wedge {min(thinnest):+.2e} mm (never negative = no crossing); maximum thickness {min(tmax):.0f} to {max(tmax):.0f} mm; {failed} with no amplitude (camber alone reaches MC2's Ixx/v)")
    if with_chain:
        evaluate = ea.Evaluator(nodes, grid)
        weight = nodes["weight"].to_numpy()
        gain = lambda w, X: weight @ evaluate(w, X, gradient=False)["V"]
        res = evaluate(w0, evaluate.first)
        g = jac.T @ (weight @ res["dV"])
        d = rng.standard_normal(16)
        d *= 0.02 / np.linalg.norm(d)
        slope = (gain(par(p0 + d)[0], res["X"]) - gain(par(p0 - d)[0], res["X"])) / 2
        print(f"5. gradient dG/dp at MC2 along a random direction: exact {g @ d:+.6f} kt, centred differences of the chain {slope:+.6f} kt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--resume", help="best.json of an earlier run: start from its p instead of MC2 (gains stay counted from MC2)")
    args = parser.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    if args.check:
        return check()
    ea.cd.start_memory_guard()
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    deadline, t_start = time.time() + 3600 * args.hours, time.time()

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(run / "ascent.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    data, nodes, grid = problem()
    par, w0, weight, M = Parametrisation(data), data.weights[0], nodes["weight"].to_numpy(), ea.metric()
    rms_mm = lambda w: float(ea.CHORD_MM * np.sqrt((w - w0) @ M @ (w - w0)))
    confidence = lambda w: float(np.min(st.neuralfoil_polar(w, alphas=np.arange(-4.0, 3.01, 0.5))["analysis_confidence"]))
    length = lambda jac: ea.CHORD_MM ** 2 * jac.T @ M @ jac + 1e-9 * np.eye(16)      # |d|^2 = d . length . d = (rms displacement of the faces [mm])^2
    evaluate = ea.Evaluator(nodes, grid)
    rows, node_rows = [], []

    def record(kind, iteration, w, k, res, gain, extra):
        thickness = st.shape_of(w)[3][0]
        rows.append({"id": len(rows), "kind": kind, "iteration": iteration, "gain": gain, "radius_mm": extra.get("t"), "step_mm": extra.get("step"),
                     "predicted": extra.get("predicted"), "rho": extra.get("rho"), "accepted": extra.get("accepted"), "alpha0": float(st.alpha0_of(w)[0]),
                     "ixxv_ratio": ea.stiffness(w)[0] / par.s0, "amplitude": k, "thickness_max_mm": ea.CHORD_MM * thickness.max(),
                     "thickness_95_mm": ea.CHORD_MM * float(np.interp(0.95, st.X, thickness)), "cav_margin": np.nan, "nf_confidence_min": confidence(w),
                     "out_of_box": res["out_of_box"], "vpp_ok": res["ok"], "kkt_max": res["kkt"], "rms_mm": rms_mm(w),
                     **{f"p{j}": v for j, v in enumerate(extra["p"])}, **{f"w{j}": v for j, v in enumerate(w)}})
        for i, node in nodes.iterrows():
            node_rows.append({"id": rows[-1]["id"], "node": node["node"], "twa": node["twa"], "tws": node["tws"], "weight": node["weight"],
                              "speed": res["V"][i], "heel": res["X"][i, 2], "cant": res["attitudes"][i, 0], "rake": res["attitudes"][i, 1], "yaw": res["attitudes"][i, 2]})
        pd.DataFrame(rows).to_csv(run / "evaluations.csv", index=False)
        pd.DataFrame(node_rows).to_csv(run / "nodes.csv", index=False)

    p_k = par.start()
    w_k, jac, k = par(p_k)
    res = evaluate(w0, evaluate.first)
    assert res["ok"], "MC2 does not converge at every node"
    V0 = res["V"].copy()
    log(f"start: {len(nodes)} single-equilibrium nodes; MC2 written in the new variables to {np.abs(w_k - w0).max():.1e} on the weights (amplitude {k:.9f}); "
        f"no constraint, Ixx/v held at MC2's value by the amplitude")
    if args.resume:
        saved = json.loads(Path(args.resume).read_text())                 # a best.json of this script (with p) or any section (weights only)
        p_k = np.array(saved["p"], dtype=float) if "p" in saved else par.start(np.array(saved["weights"]))
        w_k, jac, k = par(p_k)
        gap = ea.CHORD_MM * np.abs(np.array(saved["weights"]) - w_k).max() if "weights" in saved else 0.0
        log(f"resume from {args.resume}: {rms_mm(w_k):.3g} mm rms from MC2, written in the new variables to {gap:.1e} mm on the weights x chord "
            f"(amplitude {k:.9f}; the curvature model starts afresh)")
    res = evaluate(w_k, res["X"])
    assert res["ok"], "the starting section does not converge at every node"
    G_k, current_X = float(weight @ (res["V"] - V0)), res["X"]
    g_k, L_k = jac.T @ (weight @ res["dV"]), length(jac)
    record("start", 0, w_k, k, res, G_k, {"p": p_k, "accepted": True})
    slope = float(np.sqrt(g_k @ np.linalg.solve(L_k, g_k)))
    log(f"MC2: gain {G_k:+.1e} kt, slope {slope:.4f} kt per mm rms ({time.time() - t_start:.0f} s)")
    B, t, best = L_k * slope / (4 * T0), T0, (G_k, 0)

    for iteration in range(1, args.iterations + 1):
        if time.time() > deadline or (run / "STOP").exists() or t < T_MIN:
            break
        steepest = np.linalg.solve(L_k, g_k)
        found = minimize(lambda d: -(g_k @ d - 0.5 * d @ B @ d), 0.1 * t * steepest / np.sqrt(g_k @ steepest), jac=lambda d: -(g_k - B @ d), method="SLSQP",
                         options=dict(maxiter=500, ftol=1e-14), constraints=[{"type": "ineq", "fun": lambda d: t ** 2 - d @ L_k @ d, "jac": lambda d: -2 * L_k @ d}])
        d = found.x * min(1.0, t / max(np.sqrt(found.x @ L_k @ found.x), 1e-15))
        step, predicted = float(np.sqrt(d @ L_k @ d)), float(g_k @ d - 0.5 * d @ B @ d)
        if predicted < MIN_PREDICTED:
            log(f"iteration {iteration}: the model predicts {predicted:+.1e} kt in the ball of {t:.3g} mm -> converged")
            break
        try:
            w, jac, k = par(p_k + d)
        except ArithmeticError as error:                                 # the step leaves the part of the space where the amplitude exists
            log(f"iteration {iteration}: radius {t:.3g} mm -> refused ({error})")
            t /= 4
            continue
        try:
            res = evaluate(w, current_X)
        except Exception as error:                                       # e.g. SolverFailure: strips past stall -> the chain has no valid value here
            log(f"iteration {iteration}: radius {t:.3g} mm, step {step:.3g} mm -> refused, the chain failed ({type(error).__name__}: {error}) "
                f"({time.time() - t_start:.0f} s)")
            t /= 4
            continue
        gain = float(weight @ (res["V"] - V0)) if res["ok"] else np.nan
        rho = (gain - G_k) / predicted if np.isfinite(gain) else np.nan
        accepted = bool(np.isfinite(rho) and rho > ETA and gain > G_k and res["out_of_box"] == 0)
        record("candidate", iteration, w, k, res, gain, {"p": p_k + d, "t": t, "step": step, "predicted": predicted, "rho": rho, "accepted": accepted})
        if res["ok"]:                                                    # curvature from both gradients (damped BFGS), as exact_ascent.py
            g_new = jac.T @ (weight @ res["dV"])
            y, Bs = -(g_new - g_k), B @ d
            sBs, sy = d @ Bs, d @ y
            if sBs > 0:
                theta = 1.0 if sy >= 0.2 * sBs else 0.8 * sBs / (sBs - sy)
                y = theta * y + (1 - theta) * Bs
                B = B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / (d @ y)
        last = rows[-1]
        log(f"iteration {iteration}: radius {t:.3g} mm, step {step:.3g} mm, {last['rms_mm']:.3g} mm rms from MC2, predicted {predicted:+.5f}, gain {gain:+.5f} kt (rho {rho:.2f}) -> "
            f"{'ACCEPTED' if accepted else 'refused'}; alpha0 {last['alpha0']:.3f} deg, Ixx/v {last['ixxv_ratio']:.6f}, thickness max {last['thickness_max_mm']:.1f} mm, "
            f"at 95 % {last['thickness_95_mm']:.2f} mm, NeuralFoil confidence {last['nf_confidence_min']:.3f}"
            + (f", {res['out_of_box']} equilibria OUT OF THE SURFACE BOX" if res["out_of_box"] else "") + ("" if res["ok"] else ", a node did not converge")
            + f" ({time.time() - t_start:.0f} s)")
        if accepted:
            on_edge = step > 0.95 * t
            p_k, G_k, g_k, current_X, L_k = p_k + d, gain, g_new, res["X"], length(jac)
            if gain > best[0]:
                best = (gain, iteration)
                (run / "best.json").write_text(json.dumps({"gain": gain, "iteration": iteration, "weights": w.tolist(), "p": p_k.tolist()}, indent=1))
            t = min(T_MAX, 2 * t) if rho > 0.75 and on_edge else (t / 2 if rho < 0.25 else t)
        else:
            t /= 4
    log(f"end: gain {best[0]:+.5f} kt at iteration {best[1]}, radius {t:.3g} mm")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
