"""Coupled ascent of the profile gain in the geometric characteristics of the section, by the full chain only.

Objective (maximised): gain(x) = sum over the nodes c of the profile of w_c (V_c(x) - V_c(MC2)): COSA's own objective.
V_c comes from the chain NPLLT x NeuralFoil -> response surface -> VPP (rigid), with the rule "fastest" of
night_worker.py (the fastest converged equilibrium among several starts), for MC2 as for every section. No law of the
speed, no law of the drag.
Variables: x = the n geometric characteristics of outils_sections.characteristics (alpha0, Cm0, camber modes, thickness
modes) minus MC2's, each in units of its spread over the hypercube. They rebuild the section exactly (linear,
invertible), and alpha0 is the first coordinate: it moves together with the others (coupled), inside CHAR_BOUNDS.
One iteration:
  1  gradient of the gain by central finite differences of the chain (2 n sections, step H); at a node where a
     neighbour sits on another equilibrium branch than the current section (heel changed by more than FLIP), the
     one-sided difference with the neighbour of the same branch is used (none: the node is left out of that component);
  2  for several radii t: the point that maximises the linear model g . d in the ball |d| <= t, INSIDE the constraints
     (rules of the section domain and box of the scores: linear, exact; Ixx / v >= STIFFNESS_MIN x MC2: exact);
  3  the gain of these points by the chain, their cavitation by XFOIL (rule of night_search.py); the best one is kept
     if it is better than the current section, otherwise the radius is divided and the same gradient is used again.
Everything is written in the run folder: ascent.log, history.csv (one row per iteration), evaluations.csv (every
section computed), nodes_w*.csv (every equilibrium), best.json.
The ascent starts from MC2, or from any admissible section (--start FILE.csv:ID, scores z0..z9); the gain is always
counted over MC2.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/coupled_ascent.py RUN_FOLDER [--hours 1] ..."""
import argparse
import ctypes
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402
import profile_vpp as pv  # noqa: E402

H = 0.05                                          # finite-difference step [spreads of a characteristic]
T0 = 0.2                                          # first radius of the step [spreads]
RADII = (0.5, 1.0, 2.0, 4.0)                      # radii tried at every iteration, times the current radius
T_MIN = 0.01                                      # the ascent stops when the radius falls below
MIN_GAIN = 5e-4                                   # a step is kept if it gains at least this much [kt]
STIFFNESS_MIN = 1.0                               # Ixx / v of an admissible section over MC2's (v = half the maximum thickness)
CHAR_BOUNDS = {}                                  # optional margins on a characteristic, e.g. {"K1": (-2.5, -1.2)} (alpha0 [deg])
CAV_LIFTS, CAV_K, CAV_SLACK = [0.2, 0.45, 0.8], 9.2, 0.02     # the cavitation rule of night_search.py
FLIP = 1.0                                        # a heel change above this between two neighbouring sections = another equilibrium [deg]


def setup():
    """The geometry of the problem: characteristics, maps to scores and weights, linear constraints A x >= b."""
    data = st.load(45.0)
    ch = st.characteristics(data)
    n = len(ch.keys)
    T_z = ch.to_scores.T                                             # x @ T_z = shift of the scores
    T_w = T_z @ data.B_z                                             # x @ T_w = shift of the Kulfan weights
    domain = data.family.domain
    rows = [(domain.g @ T_w.T, domain.h - domain.g @ data.weights[0], list(domain.row_names)),
            (T_z.T, data.family.lower - data.scores[0], ["score box"] * T_z.shape[1]),
            (-T_z.T, data.scores[0] - data.family.upper, ["score box"] * T_z.shape[1])]
    for key, (low, high) in CHAR_BOUNDS.items():
        e = np.eye(n)[[ch.keys.index(key)]]
        f0, s = ch.values[0][ch.keys.index(key)], ch.spread[ch.keys.index(key)]
        rows += [(e, np.array([(low - f0) / s]), [f"bound of {key}"]), (-e, np.array([(f0 - high) / s]), [f"bound of {key}"])]
    A, b = np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    ixxv_mc2 = st.stiffness(data.weights[0])[1][0]
    weights_of = lambda x: data.weights[0] + np.atleast_2d(x) @ T_w
    return dict(data=data, ch=ch, n=n, A=A, b=b, row_names=np.array(sum((r[2] for r in rows), [])), row_norm=np.linalg.norm(A, axis=1),
                weights_of=weights_of, scores_of=lambda x: data.scores[0] + np.atleast_2d(x) @ T_z,
                stiff=lambda x: st.stiffness(weights_of(x))[1][0] / ixxv_mc2)


def feasible(p, x, tolerance=1e-7):
    return bool(np.all(p["A"] @ x - p["b"] >= -tolerance) and p["stiff"](x) >= STIFFNESS_MIN - tolerance)


def step(p, x, g, t):
    """The point that maximises g . (x' - x) in the ball of radius t around x, inside the constraints. x is feasible;
    the result is feasible (pulled back toward x if the solver left a violation)."""
    near = p["A"] @ x - p["b"] < 1.5 * t * p["row_norm"]              # the other linear rules cannot be reached in the ball
    A, b = p["A"][near], p["b"][near]
    found = minimize(lambda d: -g @ d, 0.5 * t * st.unit(g), jac=lambda d: -g, method="SLSQP", options=dict(maxiter=300, ftol=1e-12),
                     constraints=[{"type": "ineq", "fun": lambda d: t ** 2 - d @ d, "jac": lambda d: -2 * d},
                                  {"type": "ineq", "fun": lambda d: A @ (x + d) - b, "jac": lambda d: A},
                                  {"type": "ineq", "fun": lambda d: p["stiff"](x + d) - STIFFNESS_MIN}])
    d = found.x * min(1.0, t / max(np.linalg.norm(found.x), 1e-12))
    for _ in range(30):
        if feasible(p, x + d):
            break
        d = 0.7 * d
    return x + d


def active(p, x, tolerance=1e-5):
    names = set(p["row_names"][p["A"] @ x - p["b"] < tolerance * p["row_norm"]])
    return sorted(names | ({"Ixx/v"} if p["stiff"](x) < STIFFNESS_MIN + 1e-4 else set()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--profile", default="profile_v2")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--sections", type=int, default=None, help="budget: no new iteration once this many sections are computed")
    parser.add_argument("--start", default=None, help="FILE.csv:ID, a section given by its scores z0..z9 in a csv (default: MC2)")
    args = parser.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 3600 * args.hours

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(run_dir / "ascent.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    p = setup()
    data, ch, n = p["data"], p["ch"], p["n"]
    weight, _ = pv.profile_weights(args.profile)

    def pressure(x):
        polar = st.xfoil_polar(p["weights_of"](x)[0], alpha=(-8.0, 14.0, 0.5))
        if polar is None or len(polar) < 20 or polar["cl"].max() < max(CAV_LIFTS) or polar["cl"].min() > min(CAV_LIFTS):
            return np.full(len(CAV_LIFTS), np.nan)
        return st.at_lift(polar["alpha"].to_numpy(), polar["cl"].to_numpy(), polar["cpmin"].to_numpy(), CAV_LIFTS)

    cp_limit = np.minimum(pressure(np.zeros(n)), -CAV_K * np.array(CAV_LIFTS))

    def cavitation(xs):
        with ThreadPoolExecutor(6) as pool:
            return [float(np.min(cp - cp_limit)) for cp in pool.map(pressure, xs)]

    def describe(x):
        w = p["weights_of"](x)[0]
        return {**{f"x{j}": v for j, v in enumerate(x)}, **dict(zip(ch.keys, ch.values[0] + x * ch.spread)),
                **dict(zip(st.SCORE_NAMES, p["scores_of"](x)[0])), "alpha0": float(st.alpha0_of(w)[0]), "ixxv": float(p["stiff"](x)),
                "thickness": float(100 * st.shape_of(w)[3].max())}

    workers = pv.start_workers(run_dir, args.profile, "fastest")
    evaluations, history = [], []

    def run(points):
        """Chain on points [(id, x)]: returns the speeds and heels at the nodes of the profile (DataFrames id x node)."""
        errors = pv.evaluate(run_dir, [{"id": i, "z": list(map(float, p["scores_of"](x)[0]))} for i, x in points], workers)
        for i, error in errors.items():
            if error:
                log(f"   {i}: {error}")
        speed, heel = pv.node_speeds(run_dir)
        return speed.reindex(columns=weight.index), heel.reindex(columns=weight.index)

    try:
        x, base, t, gain, g, it = np.zeros(n), "mc2", T0, 0.0, None, 0
        if args.start:                                               # another start than MC2: its characteristics
            file, start_id = args.start.rsplit(":", 1)
            z = pd.read_csv(file).astype({"id": str}).set_index("id").loc[start_id, st.SCORE_NAMES].to_numpy(float)
            x, base = ((ch.of(data.weights[0] + (z - data.scores[0]) @ data.B_z) - ch.values[0]) / ch.spread)[0], "start"
            assert feasible(p, x), "the start is not admissible (rules of the domain, box of the scores or Ixx / v)"
            log(f"start: {start_id} of {file}; Ixx/v {p['stiff'](x):.3f} x MC2, alpha0 {describe(x)['alpha0']:.2f} deg")
        log(f"{n} characteristics: {ch.keys}; {len(p['b'])} linear rules; MC2 feasible: {feasible(p, x)}; cavitation limits {np.round(cp_limit, 2)}")
        computed = lambda: 1 + 2 * n * len({h['id'] for h in history}) + len(evaluations)      # MC2, the gradients, the candidates
        while (it < args.iterations and t >= T_MIN and time.time() < deadline - 420
               and (args.sections is None or computed() < args.sections)):
            it += 1
            started = time.time()
            if g is None:                                             # 1. the gradient by the chain
                points = [(f"i{it:02d}_g{j}{s}", x + sign * H * np.eye(n)[j]) for j in range(n) for s, sign in (("p", 1.0), ("m", -1.0))]
                first = ([("mc2", np.zeros(n))] + ([("start", x)] if base == "start" else [])) if it == 1 else []
                speed, heel = run(first + points)
                nodes = speed.columns[speed.loc["mc2"].notna()]       # the nodes of the objective: where MC2 has an equilibrium
                w = weight[nodes] / weight[nodes].sum()
                ids = {s: [f"i{it:02d}_g{j}{s}" for j in range(n)] for s in "pm"}
                plus, minus, here = speed.loc[ids["p"], nodes].to_numpy(), speed.loc[ids["m"], nodes].to_numpy(), speed.loc[base, nodes].to_numpy()
                # a derivative exists on ONE equilibrium branch: a neighbour that changed branch (heel) is not used
                same_p, same_m = (np.isfinite(v) & (np.abs(heel.loc[ids[s], nodes].to_numpy() - heel.loc[base, nodes].to_numpy()) <= FLIP)
                                  for s, v in (("p", plus), ("m", minus)))
                slope = np.where(same_p & same_m, (plus - minus) / (2 * H),
                                 np.where(same_p, (plus - here) / H, np.where(same_m, (here - minus) / H, 0.0)))
                g = (slope * w.to_numpy()).sum(axis=1)
                flips, missing = int((~same_p).sum() + (~same_m).sum()), int((~same_p & ~same_m).sum())
            gain_of = lambda i: float(((speed.loc[i, nodes] - speed.loc["mc2", nodes]) * w).sum()) if speed.loc[i, nodes].notna().all() else np.nan
            if it == 1:
                gain = gain_of(base)                                  # 0 for MC2
            # 2. the candidates: one per radius, inside the constraints
            candidates = []
            for r in RADII:
                x_new = step(p, x, g, r * t)
                if np.linalg.norm(x_new - x) > 1e-6 and all(np.linalg.norm(x_new - c[2]) > 1e-6 for c in candidates):
                    candidates.append((f"i{it:02d}_c{len(candidates)}", r * t, x_new))
            margins = cavitation([c[2] for c in candidates])
            speed, heel = run([(i, c) for i, _, c in candidates])     # 3. their gain by the chain
            rows = [{"id": i, "iteration": it, "radius": radius, "moved": float(np.linalg.norm(c - x)), "predicted": float(g @ (c - x)),
                     "gain": gain_of(i), "cav_margin": m, **describe(c)} for (i, radius, c), m in zip(candidates, margins)]
            evaluations.extend(rows)
            ok = [r for r in rows if np.isfinite(r["gain"]) and np.isfinite(r["cav_margin"]) and r["cav_margin"] >= -CAV_SLACK]
            best = max(ok, key=lambda r: r["gain"]) if ok else None
            accepted = best is not None and best["gain"] > gain + MIN_GAIN
            history.append({"iteration": it, "id": base, "gain": gain, **describe(x), **{f"g{j}": v for j, v in enumerate(g)},
                            "slope": float(np.linalg.norm(g)), "share_alpha0": float(g[0] ** 2 / (g @ g)), "radius": t, "flips": flips,
                            "missing": missing, "accepted": accepted, "active": ", ".join(active(p, x)),
                            "predicted": best["predicted"] if best else np.nan, "obtained": best["gain"] - gain if best else np.nan})
            log(f"iteration {it}: gain {gain:+.4f} kt, alpha0 {history[-1]['alpha0']:.2f} deg, slope {np.linalg.norm(g):.3f} kt per spread "
                f"({100 * history[-1]['share_alpha0']:.0f} % along alpha0), {flips} neighbours on another equilibrium and {missing} (component, node) pairs left out of the gradient | "
                f"radius {t:.3f}: candidates " + ", ".join(f"{r['gain'] - gain:+.4f} (model {r['predicted']:+.4f})" for r in rows)
                + f" | {'kept ' + best['id'] if accepted else 'none kept'} | active: {history[-1]['active'] or 'none'} | {time.time() - started:.0f} s")
            if accepted:
                x, base, gain, t, g = np.array([best[f"x{j}"] for j in range(n)]), best["id"], best["gain"], best["radius"], None
            else:
                t = t * min(RADII) / 4
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            pd.DataFrame(evaluations).to_csv(run_dir / "evaluations.csv", index=False)
            w_best = p["weights_of"](x)[0]
            (run_dir / "best.json").write_text(json.dumps({"id": base, "gain_vs_mc2_kt": gain, "iteration": it, **describe(x),
                                                           "kulfan_upper": w_best[:8].tolist(), "kulfan_lower": w_best[8:].tolist(),
                                                           "te_thickness": st.TE_THICKNESS, "profile": args.profile, "rule": "fastest"}, indent=1))
        history.append({"iteration": it + 1, "id": base, "gain": gain, **describe(x), "active": ", ".join(active(p, x))})   # the last section
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log(f"end: gain {gain:+.4f} kt after {it} iterations, radius {t:.4f}" + (" (deadline)" if time.time() >= deadline - 420 else ""))
    finally:
        pv.stop_workers(run_dir, workers)


if __name__ == "__main__":
    main()
