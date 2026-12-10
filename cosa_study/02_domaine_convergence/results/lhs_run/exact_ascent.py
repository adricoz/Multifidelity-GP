"""Constrained ascent of the profile gain over the 16 Kulfan weights with the EXACT gradient of the chain
(chaine_invariance_derivees.ipynb, parts 4 and 6). Rigid foil, fixed Reynolds number.

Objective (maximised): gain(w) = sum over the single-equilibrium nodes c of profile_v2 of p_c (V_c(w) - V_c(MC2)).
V_c: the chain NPLLT x NeuralFoil at the 125 attitudes -> response surface -> VPP of MDS written in CasADi (SLSQP,
started at the node's previous equilibrium, so the equilibrium branch is followed; a heel change above FLIP is logged).
Gradient: exact, in the same pass as the gain: NeuralFoil dP/dw by CasADi, NP-LLT by the implicit function theorem at
the 125 attitudes, the surface (linear), the VPP by its multipliers (envelope theorem).
Variables: u = CHORD_MM L^T (w - w_MC2) [mm], M = L L^T the metric of section_direction.py: |u| is the rms displacement
of the two faces in mm. No other penalty on the shape. With --metric weights the length is the ordinary one of a gradient
ascent, the Euclidean norm of the weight changes: u = (w - w_MC2) / WEIGHT_UNIT, and every length (radius, step, distance)
is in units of WEIGHT_UNIT; the column rms_mm of evaluations.csv always gives the distance from MC2 in mm rms.
Constraints: the linear rules of the section domain (leading edge, no crossing, Kulfan box: exact); Ixx / v >=
STIFFNESS_MIN x MC2's (exact value, exact gradient, same formula and stations as cosa's section_stiffness); cavitation by
XFOIL (rule of night_search.py / coupled_ascent.py): a candidate that breaks it is refused and the radius reduced.
Method: trust region. Model m(d) = g.d - 1/2 d^T B d (B: damped BFGS from the exact gradients); the step is the best d
with |d| <= t inside the constraints (SLSQP, no chain call); the candidate is computed by the real chain and accepted if
the real gain rises with rho = real / predicted > ETA; t doubles when rho > 0.75 on the boundary, halves when
rho < 0.25, is quartered on a refusal. Stops when the model predicts less than MIN_PREDICTED in the ball (converged),
when t < T_MIN, at the deadline, after the iterations, or on RUN/STOP.
Run folder: ascent.log, evaluations.csv (every section computed), nodes.csv (every equilibrium), best.json; at the end,
the best section of the coupled ascents of 03/12 is computed on the same objective.
Usage, from the folder 02_domaine_convergence:
  python results/lhs_run/exact_ascent.py RUN_FOLDER [--hours 1.5] [--iterations 60] [--metric rms|weights] [--start SECTION] [--box 2]
--start: a section of the LHS cloud (name of its efforts file) or the best.json of a run, instead of MC2; the gain and
Ixx / v stay relative to MC2. --box K: the Kulfan box K times wider around MC2 than the section domain's, the other rules unchanged.
--confidence C: guard on the polar model, NeuralFoil's analysis confidence (lowest over the incidences -4 .. 3 deg) >= C.
It enters the step as a constraint linearised at the current section (as an SQP method treats a non-linear constraint),
so the ascent slides along it; the exact value is then checked on the candidate, refused without chain call if it fails."""
import argparse
import ctypes
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
import vpp_multipliers as vm  # noqa: E402
from chain_structure import Chain, st  # noqa: E402
from section_direction import CHORD_MM, metric  # noqa: E402
from src.section_pca import THICKNESS_STATIONS, surface_matrix  # noqa: E402  (cosa, on st's path)
from mds.solve.polar import SPEED_GRAD, kkt_multipliers  # noqa: E402

STIFFNESS_MIN = 1.0                                   # Ixx / v over MC2's (decided 04/12, as the ascent of 03/12)
CAV_LIFTS, CAV_K, CAV_SLACK = [0.2, 0.45, 0.8], 9.2, 0.02     # the cavitation rule of night_search.py / coupled_ascent.py
FLIP = 1.0                                            # heel change taken as another equilibrium branch [deg]
T0, T_MIN, T_MAX = 1.0, 0.01, 8.0                     # trust radius [mm rms, or WEIGHT_UNIT with --metric weights]
WEIGHT_UNIT = 0.02                                    # --metric weights: Euclidean weight change of one length unit (at MC2 the
                                                      # steepest step of that metric is 0.0235 per mm rms: same order of radius)
ETA = 0.05
MIN_PREDICTED = 1e-6                                  # stop when the model sees less than this gain in the ball [kt]
COLS = ("cl", "cd", "cm")

# Ixx / v exactly as cosa's section_stiffness (trapezoid on THICKNESS_STATIONS), with its gradient
XS = np.asarray(THICKNESS_STATIONS, float)
A_S, B_S = surface_matrix(XS, 8, st.TE_THICKNESS)
NS = len(XS)
Q = np.zeros(NS)
Q[:-1] += np.diff(XS) / 2
Q[1:] += np.diff(XS) / 2
D_TAU, D_CAM = A_S[:NS] - A_S[NS:], (A_S[:NS] + A_S[NS:]) / 2


def stiffness(w):
    """Ixx / v of a section and its exact gradient. dIxx = sum q (tau^2/4 + (c - y_g)^2) dtau + 2 q tau (c - y_g) dc:
    the term of the centroid y_g vanishes (sum q tau (c - y_g) = 0); v = tau(x_k) / 2 at the thickest station k."""
    y = A_S @ w + B_S
    tau, cam = y[:NS] - y[NS:], (y[:NS] + y[NS:]) / 2
    yg = (Q @ (tau * cam)) / (Q @ tau)
    ixx = Q @ (tau ** 3 / 12 + tau * (cam - yg) ** 2)
    k = int(np.argmax(tau))
    v = tau[k] / 2
    d_ixx = (Q * (tau ** 2 / 4 + (cam - yg) ** 2)) @ D_TAU + (Q * 2 * tau * (cam - yg)) @ D_CAM
    return ixx / v, d_ixx / v - ixx * (D_TAU[k] / 2) / v ** 2


class Evaluator:
    """Gain and exact gradient of a section: the chain at the 125 attitudes, the surface, the VPP at the nodes."""

    def __init__(self, nodes, grid):
        self.nodes, self.grid = nodes, grid
        self.chain = Chain()
        cd.spy_on_npllt()
        cwd = os.getcwd()
        os.chdir(st.ROOT / "cosa")
        self.vpp = vm.IntensSYVPP("CFoilFSI", with_hvol=False)
        os.chdir(cwd)
        self.f, self.fx, self.fq = vm.residual_functions(self.vpp, None)
        gv = self.vpp.system.global_variables
        self.setting = np.array([float(gv["Foil_Cant [°]"]), float(gv["Foil_Rake [°]"]), float(gv["Foil_Yaw [°]"])])
        unit = lambda a: 2 * (np.atleast_2d(a) - vm.BOX[:, 0]) / (vm.BOX[:, 1] - vm.BOX[:, 0]) - 1
        self.basis = lambda a: cheb.chebvander3d(*unit(a).T, [vm.DEGREE] * 3)[0]
        self.vander = cheb.chebvander3d(*unit(grid).T, [vm.DEGREE] * 3)
        self.first = nodes[vm.SOLVE_VARS].to_numpy(float)                  # MC2's equilibria (profile file)

    def attitude(self, x):
        """Foil attitude (cant, rake, yaw) of the VPP unknowns x = (speed, leeway, heel, trim, ...)."""
        return np.array([x[2], x[3], x[1]]) + self.setting

    def solve_node(self, p, start):
        x, ok = vm.solve(self.f, self.fx, p, start, self.vpp.lower, self.vpp.upper)
        if not ok and np.abs(np.asarray(self.f(x, p))).max() < 1e-9:    # SLSQP short of its ftol at a solution
            ok = kkt_multipliers(np.asarray(self.fx(x, p)), SPEED_GRAD, x, self.vpp.lower, self.vpp.upper)["residual"] < 1e-8
        return x, ok

    def __call__(self, w, starts, gradient=True):
        chain = self.chain
        _, sha = chain.run(w, self.grid[0])
        keys = list(chain.tables(sha))
        polars = [chain.nfp._MEMO[k][0] for k in keys]                                       # noqa: SLF001
        fit = next(f for f in chain.nfp._FITS.values() if f.sha256 == sha)                    # noqa: SLF001
        dP_dw = cd.neuralfoil_jacobian(fit.parameters, polars)[1] if gradient else None
        n = len(self.grid)
        Y, dY, rebuild = np.zeros((n, 6)), np.zeros((n, 6, 16)), 0.0
        for a, att in enumerate(self.grid):
            out, _ = chain.run(w, att)
            Y[a] = [out[k] for k in cd.OUTPUTS]
            if gradient:
                for k in range(16):
                    values, d = cd.efforts(dict(zip(COLS, dP_dw[..., k])))
                    dY[a, :, k] = d[:6]
                rebuild = max(rebuild, float(np.abs(values[:6] - Y[a]).max()))
        C = np.linalg.solve(self.vander, Y)
        dC = np.linalg.solve(self.vander, dY.reshape(n, -1)).reshape(n, 6, 16)
        V, dV, X, ok_all, kkt = np.full(len(self.nodes), np.nan), np.zeros((len(self.nodes), 16)), [], True, 0.0
        for i, (_, node) in enumerate(self.nodes.iterrows()):
            p = np.r_[node["twa"], node["tws"], np.zeros(6), C.ravel()]                     # basis-major: vm.residual_functions
            x, ok = self.solve_node(p, starts[i])
            if not ok:
                x, ok = self.solve_node(p, self.first[i])
            X.append(x)
            ok_all &= ok
            if not ok:
                continue
            V[i] = x[0]
            if gradient:
                m = kkt_multipliers(np.asarray(self.fx(x, p)), SPEED_GRAD, x, self.vpp.lower, self.vpp.upper)
                kkt = max(kkt, float(m["residual"]))
                dVdq = -np.asarray(self.fq(x, p)).T @ m["lam"]
                dV[i] = dVdq @ np.einsum("m,mck->ck", self.basis(self.attitude(x)), dC)
        X = np.array(X)
        att = np.array([self.attitude(x) for x in X])
        out_of_box = int(((att < vm.BOX[:, 0] - 1e-9) | (att > vm.BOX[:, 1] + 1e-9)).any(axis=1).sum())
        return dict(V=V, dV=dV, X=X, attitudes=att, ok=bool(ok_all), out_of_box=out_of_box, rebuild=rebuild, kkt=kkt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--metric", choices=("rms", "weights"), default="rms")
    parser.add_argument("--start", default=None, help="section of the LHS cloud to start from (its efforts file) or a best.json; MC2 if omitted")
    parser.add_argument("--box", type=float, default=1.0, help="width of the Kulfan box over the section domain's")
    parser.add_argument("--confidence", type=float, default=0.0, help="lowest NeuralFoil confidence allowed (0: no guard)")
    args = parser.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    cd.start_memory_guard()
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 3600 * args.hours

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(run / "ascent.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # the problem
    data = st.load(45.0)
    mc2 = pd.read_csv(vm.MC2_FILE)
    efforts_file = np.load(st.EFFORTS / f"{mc2['section_file'].iloc[0]}.npz")
    w0, grid = efforts_file["weights"], efforts_file["attitudes"]
    single = pd.read_csv(st.OUT / "vpp_multipliers.csv").dropna(subset=["dV_dq_exact"])["node"].unique()
    nodes = mc2[mc2["node"].isin(single)].sort_values(["twa", "tws"]).reset_index(drop=True)
    weight = nodes["weight"].to_numpy()
    M = metric()
    if args.metric == "rms":                                            # w = w0 + W u, u in mm rms
        W, unit = np.linalg.inv(np.linalg.cholesky(M).T) / CHORD_MM, "mm"
    else:                                                               # ordinary gradient ascent: |u| = |w - w0| / WEIGHT_UNIT
        W, unit = WEIGHT_UNIT * np.eye(16), "units"
    rms_mm = lambda u: float(CHORD_MM * np.sqrt((W @ u) @ M @ (W @ u)))
    weights_of = lambda u: w0 + W @ u
    domain = data.family.domain
    h_rules = domain.h.copy()                                             # --box: rows w_j >= lower_j and -w_j >= -upper_j, unit norm
    h_rules[domain.row_names == "kulfan_box"] -= (args.box - 1) * np.tile((domain.box_upper - domain.box_lower) / 2, 2)
    A_u, b_u = domain.g @ W, h_rules - domain.g @ w0                      # rules: A_u u - b_u >= 0
    row_norm = np.linalg.norm(A_u, axis=1)
    s0 = stiffness(w0)[0]
    stiff = lambda u: stiffness(weights_of(u))[0] / s0
    stiff_grad = lambda u: (stiffness(weights_of(u))[1] @ W) / s0
    h = 1e-6
    fd = np.array([(stiffness(w0 + h * e)[0] - stiffness(w0 - h * e)[0]) / (2 * h) for e in np.eye(16)])
    log(f"start: {len(nodes)} single-equilibrium nodes (weights sum {weight.sum():.4f}); {len(b_u)} linear rules, MC2 margin "
        f"{(A_u @ np.zeros(16) - b_u).min():.3g}; Ixx/v exact = cosa's to {abs(s0 - st.stiffness(w0)[1][0]) / s0:.1e}, gradient vs "
        f"finite differences {np.abs(fd - stiffness(w0)[1]).max() / np.abs(fd).max():.1e}; Kulfan box x {args.box:g}; "
        f"NeuralFoil confidence guard {args.confidence:g}")

    def pressure(w):
        polar = st.xfoil_polar(w, alpha=(-8.0, 14.0, 0.5))
        if polar is None or len(polar) < 20 or polar["cl"].max() < max(CAV_LIFTS) or polar["cl"].min() > min(CAV_LIFTS):
            return np.full(len(CAV_LIFTS), np.nan)
        return st.at_lift(polar["alpha"].to_numpy(), polar["cl"].to_numpy(), polar["cpmin"].to_numpy(), CAV_LIFTS)

    cp_limit = np.minimum(pressure(w0), -CAV_K * np.array(CAV_LIFTS))
    cavitation = lambda w: float(np.min(pressure(w) - cp_limit))

    def confidence(w):
        nf = st.neuralfoil_polar(w, alphas=np.arange(-4.0, 3.01, 0.5))
        return float(np.min(nf["analysis_confidence"]))

    def confidence_grad(u, h=1e-3):                                      # centred differences in u: 32 NeuralFoil calls, no chain call
        return np.array([(confidence(weights_of(u + h * e)) - confidence(weights_of(u - h * e))) / (2 * h) for e in np.eye(16)])

    CONF_TOL = 0.002                                                    # slack of the exact check on the candidate (the step sees a linear model)
    evaluate = Evaluator(nodes, grid)
    rows, node_rows = [], []

    def record(kind, iteration, u, res, extra):
        w = weights_of(u)
        gain = float(weight @ (res["V"] - V0)) if res["ok"] else np.nan
        heel_jump = float(np.nanmax(np.abs(res["X"][:, 2] - current_X[:, 2])))
        rows.append({"id": len(rows), "kind": kind, "iteration": iteration, "gain": gain, "radius_mm": extra.get("t"),
                     "step_mm": float(np.linalg.norm(u - u_k)), "predicted": extra.get("predicted"), "rho": extra.get("rho"),
                     "accepted": extra.get("accepted"), "alpha0": float(st.alpha0_of(w)[0]), "ixxv_ratio": stiff(u),
                     "cav_margin": extra.get("cav"), "nf_confidence_min": extra.get("conf"), "heel_jump_max": heel_jump,
                     "out_of_box": res["out_of_box"], "vpp_ok": res["ok"], "rebuild_gap": res["rebuild"], "kkt_max": res["kkt"],
                     "distance_mm": float(np.linalg.norm(u)), "rms_mm": rms_mm(u), **{f"u{j}": v for j, v in enumerate(u)}, **{f"w{j}": v for j, v in enumerate(w)}})
        for i, node in nodes.iterrows():
            node_rows.append({"id": rows[-1]["id"], "node": node["node"], "twa": node["twa"], "tws": node["tws"], "weight": node["weight"],
                              "speed": res["V"][i], "heel": res["X"][i, 2], "cant": res["attitudes"][i, 0],
                              "rake": res["attitudes"][i, 1], "yaw": res["attitudes"][i, 2]})
        pd.DataFrame(rows).to_csv(run / "evaluations.csv", index=False)
        pd.DataFrame(node_rows).to_csv(run / "nodes.csv", index=False)
        return gain

    # MC2
    u_k = np.zeros(16)
    current_X = evaluate.first.copy()
    t_start = time.time()
    res = evaluate(w0, current_X)
    assert res["ok"], "MC2 does not converge at every node"
    V0 = res["V"].copy()
    G_k = record("reference" if args.start else "start", 0, u_k, res, {"cav": cavitation(w0), "conf": confidence(w0), "accepted": True})
    g_k = weight @ res["dV"] @ W                                        # kt per mm
    current_X = res["X"]
    log(f"MC2: gain 0, speeds against the profile file {np.abs(V0 - nodes['speed'].to_numpy()).max():.1e} kt, "
        f"slope {np.linalg.norm(g_k):.4f} kt per {unit} (metric {args.metric}), efforts rebuilt to {res['rebuild']:.1e}, KKT residual "
        f"{res['kkt']:.1e}, {res['out_of_box']} equilibria out of the surface box ({time.time() - t_start:.0f} s)")
    if args.start:                                                      # another start: MC2 stays the reference of the gain and of Ixx / v
        w_start = (np.array(json.loads(Path(args.start).read_text())["weights"]) if args.start.endswith(".json")
                   else np.load(st.EFFORTS / f"{args.start}.npz")["weights"])
        u_k = np.linalg.solve(W, w_start - w0)
        assert (A_u @ u_k - b_u).min() >= -1e-9 and stiff(u_k) >= STIFFNESS_MIN - 1e-10, "the start section breaks the constraints"
        assert confidence(w_start) >= args.confidence, "the start section is below the confidence guard"
        res = evaluate(w_start, current_X)
        assert res["ok"], "the start section does not converge at every node"
        G_k = record("start", 0, u_k, res, {"cav": cavitation(w_start), "conf": confidence(w_start), "accepted": True})
        g_k, current_X = weight @ res["dV"] @ W, res["X"]
        log(f"start {args.start}: gain {G_k:+.5f} kt, alpha0 {rows[-1]['alpha0']:.3f} deg, Ixx/v {rows[-1]['ixxv_ratio']:.4f}, cavitation margin "
            f"{rows[-1]['cav_margin']:.3f}, {rms_mm(u_k):.2f} mm rms from MC2, slope {np.linalg.norm(g_k):.4f} kt per {unit}, heel jump "
            f"{rows[-1]['heel_jump_max']:.2f} deg, {res['out_of_box']} equilibria out of the surface box ({time.time() - t_start:.0f} s)")
    c_k = confidence(weights_of(u_k))                                   # the guard at the current section: value and gradient
    gc_k = confidence_grad(u_k) if args.confidence else np.zeros(16)
    B = np.eye(16) * np.linalg.norm(g_k) / (4 * T0)                    # model optimum 4 radii away: the radius rules the first steps
    t, best = T0, (G_k, u_k.copy(), 0)

    for iteration in range(1, args.iterations + 1):
        if time.time() > deadline or (run / "STOP").exists() or t < T_MIN:
            break
        # the step: best model value in the ball, inside the rules and the stiffness (no chain call)
        near = A_u @ u_k - b_u < 1.5 * t * row_norm + 1e-9
        A, b = A_u[near], b_u[near]
        found = minimize(lambda d: -(g_k @ d - 0.5 * d @ B @ d), 0.1 * t * st.unit(g_k), jac=lambda d: -(g_k - B @ d), method="SLSQP",
                         options=dict(maxiter=500, ftol=1e-14),
                         constraints=[{"type": "ineq", "fun": lambda d: t ** 2 - d @ d, "jac": lambda d: -2 * d},
                                      {"type": "ineq", "fun": lambda d: A @ (u_k + d) - b, "jac": lambda d: A},
                                      {"type": "ineq", "fun": lambda d: stiff(u_k + d) - STIFFNESS_MIN, "jac": lambda d: stiff_grad(u_k + d)}]
                         + ([{"type": "ineq", "fun": lambda d: c_k + gc_k @ d - args.confidence, "jac": lambda d: gc_k}] if args.confidence else []))
        d = found.x * min(1.0, t / max(np.linalg.norm(found.x), 1e-15))
        for _ in range(40):                                              # pull back inside if the solver left a violation
            if np.all(A @ (u_k + d) - b >= -1e-10) and stiff(u_k + d) >= STIFFNESS_MIN - 1e-10:      # all: no rule may be near
                break
            d *= 0.7
        predicted = float(g_k @ d - 0.5 * d @ B @ d)
        if predicted < MIN_PREDICTED:                                    # nothing left to gain in the ball: converged
            log(f"iteration {iteration}: the model predicts {predicted:+.1e} kt in the ball of {t:.3g} {unit} -> converged")
            break
        u = u_k + d
        conf_new = confidence(weights_of(u))
        if conf_new < args.confidence - CONF_TOL:                           # the linear model of the guard was too optimistic: shorter step
                                                                            # (against the guard itself, not the last value: no drift)
            rows.append({"id": len(rows), "kind": "refused: confidence", "iteration": iteration, "radius_mm": t, "nf_confidence_min": conf_new,
                         "step_mm": float(np.linalg.norm(d)), **{f"u{j}": v for j, v in enumerate(u)}})
            pd.DataFrame(rows).to_csv(run / "evaluations.csv", index=False)
            log(f"iteration {iteration}: radius {t:.3g} {unit}, NeuralFoil confidence {conf_new:.3f} below the guard -> refused")
            t /= 4
            continue
        cav = cavitation(weights_of(u))
        if not np.isfinite(cav) or cav < -CAV_SLACK:
            rows.append({"id": len(rows), "kind": "refused: cavitation", "iteration": iteration, "radius_mm": t, "cav_margin": cav,
                         "step_mm": float(np.linalg.norm(d)), **{f"u{j}": v for j, v in enumerate(u)}})
            pd.DataFrame(rows).to_csv(run / "evaluations.csv", index=False)
            log(f"iteration {iteration}: radius {t:.3g} {unit}, cavitation margin {cav:.3f} -> refused")
            t /= 4
            continue
        res = evaluate(weights_of(u), current_X)
        extra = {"t": t, "predicted": predicted, "cav": cav, "conf": conf_new}
        gain = float(weight @ (res["V"] - V0)) if res["ok"] else np.nan
        rho = (gain - G_k) / predicted if predicted > 0 and np.isfinite(gain) else np.nan
        accepted = bool(np.isfinite(rho) and rho > ETA and gain > G_k and res["out_of_box"] == 0)
        extra.update(rho=rho, accepted=accepted)
        record("candidate", iteration, u, res, extra)
        jump = float(np.nanmax(np.abs(res["X"][:, 2] - current_X[:, 2])))
        if res["ok"]:                                                    # curvature from both gradients (damped BFGS)
            g_new = weight @ res["dV"] @ W
            y, Bs = -(g_new - g_k), B @ d
            sBs, sy = d @ Bs, d @ y
            if sBs > 0:
                theta = 1.0 if sy >= 0.2 * sBs else 0.8 * sBs / (sBs - sy)
                y = theta * y + (1 - theta) * Bs
                B = B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / (d @ y)
        log(f"iteration {iteration}: radius {t:.3g} {unit}, step {np.linalg.norm(d):.3g} {unit}, {rms_mm(u):.3g} mm rms from MC2, predicted {predicted:+.5f}, gain {gain:+.5f} kt "
            f"(rho {rho:.2f}) -> {'ACCEPTED' if accepted else 'refused'}; alpha0 {rows[-1]['alpha0']:.3f} deg, Ixx/v {rows[-1]['ixxv_ratio']:.4f}, "
            f"cavitation margin {cav:.3f}, NeuralFoil confidence {extra['conf']:.3f}, heel jump {jump:.2f} deg"
            + (f" (BRANCH CHANGE at {int((np.abs(res['X'][:, 2] - current_X[:, 2]) > FLIP).sum())} nodes)" if jump > FLIP else "")
            + (f", {res['out_of_box']} equilibria OUT OF THE SURFACE BOX" if res["out_of_box"] else "")
            + ("" if res["ok"] else ", a node did not converge") + f" ({time.time() - t_start:.0f} s)")
        if accepted:
            on_edge = np.linalg.norm(d) > 0.95 * t
            u_k, G_k, g_k, current_X = u, gain, g_new, res["X"]
            c_k, gc_k = conf_new, (confidence_grad(u) if args.confidence else gc_k)
            if gain > best[0]:
                best = (gain, u.copy(), iteration)
                (run / "best.json").write_text(json.dumps({"gain": gain, "iteration": iteration, "weights": weights_of(u).tolist(),
                                                           "distance_mm": float(np.linalg.norm(u))}, indent=1))
            t = min(T_MAX, 2 * t) if rho > 0.75 and on_edge else (t / 2 if rho < 0.25 else t)
        else:
            t /= 4
    log(f"end: gain {best[0]:+.5f} kt at iteration {best[2]}, {rms_mm(best[1]):.3f} mm rms from MC2, radius {t:.3g} {unit}")

    # the best section of the coupled ascents of 03/12, on the same objective
    found = pd.concat([pd.read_csv(f) for f in glob.glob(str(st.OUT / "coupled_ascent_2026-12-03*" / "evaluations.csv"))])
    found = found[np.isfinite(found["gain"]) & (found["cav_margin"] >= -CAV_SLACK)].sort_values("gain").iloc[-1]
    z = found[[f"z{j}" for j in range(10)]].to_numpy(float)
    w_old = data.weights[0] + (z - data.scores[0]) @ data.B_z
    res = evaluate(w_old, evaluate.first, gradient=False)
    u_old = np.linalg.solve(W, w_old - w0)
    gain_old = record("best of 03/12", -1, u_old, res, {"cav": float(found["cav_margin"]), "conf": confidence(w_old)})
    log(f"best section of the ascents of 03/12 (its own gain {found['gain']:+.4f} kt, rule 'fastest' on every node): "
        f"{gain_old:+.5f} kt on this objective, {rms_mm(u_old):.3f} mm rms from MC2, Ixx/v {stiff(u_old):.4f}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
