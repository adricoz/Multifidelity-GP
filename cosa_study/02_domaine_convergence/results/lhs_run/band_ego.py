"""Global EGO of the profile gain restricted to a band of zero-lift angle, with ONE level of fidelity: the full chain.

Objective (maximised): gain(x) = sum over the nodes c of the profile of w_c (V_c(x) - V_c(MC2)), by the chain
NPLLT x NeuralFoil -> response surface -> VPP (rigid, rule "fastest" of night_worker.py). No law of the speed: the
Gaussian process of mfego is fitted on chain values only (MultifidelityModel with one level).
Search domain: the admissible sections (rules of the section domain, box of the scores, Ixx / v >= STIFFNESS_MIN x MC2)
whose zero-lift angle lies in ALPHA0_BAND. alpha0 is exactly linear in the scores: the band is an exact bound. The
default band is where the night search of 02/12 put 95 % of its sections.
Variables of the Gaussian process: the geometric characteristics of outils_sections.characteristics, gap to MC2 in
spreads (alpha0 first).
The band can also come from the first gradients of a coupled ascent alone (--band_from: the "combo", see
band_from_gradients). With --around the search is local, in a ball around the end of an ascent.
One iteration: fit of the model on every section computed; candidates drawn UNIFORMLY in the band (global search) and
around the best sections (refinement), all admissible; q of them chosen by mfego's merit one after the other (kriging
believer); their cavitation by XFOIL (rule of night_search.py), then their gain by the chain.
Everything is written in the run folder: search.log, evaluations.csv (every section), nodes_w*.csv, best.json.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/band_ego.py RUN_FOLDER [--sections 220] ..."""
import argparse
import ctypes
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402
import profile_vpp as pv  # noqa: E402
from coupled_ascent import CAV_K, CAV_LIFTS, CAV_SLACK, STIFFNESS_MIN, setup  # noqa: E402
from night_search import ConstrainedAcquisition, ExperimentData, Matern52Kernel, MultifidelityModel, PoolEGO  # noqa: E402

ALPHA0_BAND = (-2.80, -1.66)                      # [deg]: the central 95 % of the alpha0 of the 4 107 sections of the night search
N_INITIAL = 40                                    # sections of the initial design, uniform in the band
BATCH = 12                                        # sections chosen per iteration
POOL_UNIFORM, POOL_LOCAL = 4000, 1000             # candidates per iteration: uniform in the band; around the best ones (per sigma)
LOCAL_SIGMAS = (0.3, 0.1)                         # standard deviations of the local candidates [unit of score]
N_BEST = 5                                        # best sections around which the local candidates are drawn
SEED = 0


def sampler(p, band, rng, ball=None):
    """Returns draw(n, centres=None, sigma=None): n admissible sections of the search domain, as characteristics x (n, d).
    The domain: alpha0 in `band` (None: no band; exact, linear), and, if `ball` = (centre x, radius) is given, within
    this distance of the centre [spreads of the characteristics]; always the rules of the section domain and Ixx / v.
    centres None: uniform in the domain (in the ball, or in the box of the scores); else Gaussian of standard deviation
    sigma around the centres (scores), kept if in the domain."""
    data, ch = p["data"], p["ch"]
    lower, upper, z0 = data.family.lower, data.family.upper, data.scores[0]
    ixxv_mc2 = st.stiffness(data.weights[0])[1][0]
    to_x = lambda z: ((z - z0) @ ch.M.T) / ch.spread

    def draw(n, centres=None, sigma=None):
        found = np.empty((0, len(z0)))
        for _ in range(200):
            if centres is not None:
                z = centres[rng.integers(len(centres), size=20000)] + sigma * rng.standard_normal((20000, len(z0)))
            elif ball is not None:                                    # uniform in the ball: a direction, a radius R U^(1/d)
                u = rng.standard_normal((20000, len(z0)))
                x = ball[0] + ball[1] * u / np.linalg.norm(u, axis=1, keepdims=True) * rng.random((20000, 1)) ** (1.0 / len(z0))
                z = z0 + (x * ch.spread) @ np.linalg.inv(ch.M).T
            else:
                z = lower + rng.random((20000, len(z0))) * (upper - lower)
            z = z[np.all((z >= lower) & (z <= upper), axis=1)]
            if band is not None:
                alpha0 = data.alpha0[0] + (z - z0) @ data.c
                z = z[(alpha0 >= band[0]) & (alpha0 <= band[1])]
            if ball is not None:
                z = z[np.linalg.norm(to_x(z) - ball[0], axis=1) <= ball[1]]
            w = data.weights[0] + (z - z0) @ data.B_z
            ok = data.family.contains(w)
            ok[ok] = st.stiffness(w[ok])[1] >= STIFFNESS_MIN * ixxv_mc2
            found = np.vstack([found, z[ok]])
            if len(found) >= n:
                break
        return to_x(found[:n])

    return draw


def band_from_gradients(run_dir, n_gradients, loss, spread_alpha0):
    """Band of alpha0 from the first gradients of a coupled ascent (no other information).
    The slope of the gain along alpha0, s = d gain / d alpha0 [kt per deg], is read at the first n_gradients sections of
    the ascent and taken linear in alpha0 (least squares; two gradients: the straight line through them):
    s(alpha0) = kappa (alpha0 - top), kappa < 0. Then gain = gain_top + kappa / 2 (alpha0 - top)^2 along alpha0, and the
    band is where this parabola loses less than `loss` [kt]: top +- sqrt(2 loss / -kappa).
    Returns (low, high), top, kappa, and the number of sections these gradients cost (MC2, the neighbours of the
    gradients, the candidates of the steps between them)."""
    history, tried = pd.read_csv(Path(run_dir) / "history.csv"), pd.read_csv(Path(run_dir) / "evaluations.csv")
    steps = history.dropna(subset=["slope"]).drop_duplicates("id").head(n_gradients)
    kappa, intercept = np.polyfit(steps["alpha0"], steps["g0"] / spread_alpha0, 1)
    assert kappa < 0, "the slope along alpha0 does not decrease: no top of the gain along alpha0 between these gradients"
    top, half = -intercept / kappa, float(np.sqrt(2 * loss / -kappa))
    n_x = sum(c[0] == "g" and c[1:].isdigit() for c in history.columns)
    cost = 1 + 2 * n_x * len(steps) + int((tried["iteration"] < steps["iteration"].iloc[-1]).sum())
    return (float(top - half), float(top + half)), float(top), float(kappa), cost


def ascent_points(run_dir, profile):
    """Every section a coupled ascent computed by the chain, with its characteristics x: the sections kept, the
    candidates and the finite-difference neighbours. DataFrame id, gain, x0.., from a run folder of coupled_ascent.py."""
    from coupled_ascent import H  # noqa: PLC0415
    history, tried = pd.read_csv(Path(run_dir) / "history.csv"), pd.read_csv(Path(run_dir) / "evaluations.csv")
    names = [c for c in history.columns if c[0] == "x" and c[1:].isdigit()]
    points = [tried[["id", *names]], history.drop_duplicates("id")[["id", *names]]]
    for _, row in history[history["slope"].notna()].drop_duplicates("id").iterrows():     # the neighbours of each gradient
        base = row[names].to_numpy(float)
        points.append(pd.DataFrame([{"id": f"i{int(row['iteration']):02d}_g{j}{s}", **dict(zip(names, base + sign * H * np.eye(len(names))[j]))}
                                    for j in range(len(names)) for s, sign in (("p", 1.0), ("m", -1.0))]))
    points = pd.concat(points).drop_duplicates("id").astype({"id": str})
    gains = pv.gains(run_dir, profile, "mc2")
    return points.merge(gains[gains["weight_converged"] > 1 - 1e-9][["id", "gain"]].astype({"id": str}), on="id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--sections", type=int, default=220, help="sections computed by the chain in all (the budget)")
    parser.add_argument("--hours", type=float, default=1.5)
    parser.add_argument("--profile", default="profile_v2")
    parser.add_argument("--seed", type=int, default=SEED, help="seed of the draws (initial design, candidates) and of the model")
    parser.add_argument("--band", default=",".join(map(str, ALPHA0_BAND)), help="'lo,hi' [deg] or 'none'")
    parser.add_argument("--band_from", default=None, help="run folder of coupled_ascent.py: the band comes from its first gradients "
                        "(band_from_gradients), instead of --band")
    parser.add_argument("--gradients", type=int, default=2, help="gradients of --band_from used")
    parser.add_argument("--loss", type=float, default=0.05, help="loss of gain tolerated at the edges of the band of --band_from [kt]")
    parser.add_argument("--initial", type=int, default=N_INITIAL, help="sections of the initial design, uniform in the domain")
    parser.add_argument("--around", default=None, help="run folders of coupled_ascent.py (comma separated): the search is LOCAL, in a ball "
                        "around the end of the best ascent, and starts with the sections these ascents computed inside the ball")
    parser.add_argument("--radius", type=float, default=0.4, help="radius of the ball of --around [spreads of the characteristics]")
    args = parser.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 3600 * args.hours
    rng = np.random.default_rng(args.seed)

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(run_dir / "search.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    p = setup()
    data, ch, n = p["data"], p["ch"], p["n"]
    band, origin = (None if args.band == "none" else tuple(float(v) for v in args.band.split(","))), "given"
    if args.band_from:
        band, top, kappa, gradient_cost = band_from_gradients(args.band_from, args.gradients, args.loss, ch.spread[0])
        origin = (f"from the first {args.gradients} gradients of {Path(args.band_from).name} ({gradient_cost} sections): top of the gain along "
                  f"alpha0 at {top:.2f} deg, curvature {kappa:.3f} kt/deg^2, loss tolerated {args.loss} kt")
        (run_dir / "combo.json").write_text(json.dumps({"band": band, "top": top, "curvature": kappa, "loss": args.loss, "gradients": args.gradients,
                                                        "gradient_sections": gradient_cost, "ascent": Path(args.band_from).name}, indent=1))
    ball, given = None, pd.DataFrame()
    if args.around:                                                   # local search around the end of the best ascent
        folders = [Path(f) for f in args.around.split(",")]
        end = max((json.loads((f / "best.json").read_text()) for f in folders), key=lambda e: e["gain_vs_mc2_kt"])
        ball = (np.array([end[f"x{j}"] for j in range(n)]), args.radius)
        given = pd.concat([ascent_points(f, args.profile).assign(run=f.name) for f in folders], ignore_index=True)
        given = given[np.linalg.norm(given[[f"x{j}" for j in range(n)]].to_numpy() - ball[0], axis=1) <= ball[1]]
    draw = sampler(p, band, rng, ball)
    weight, _ = pv.profile_weights(args.profile)
    scores_of = lambda x: p["scores_of"](x)[0]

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
        return {**{f"x{j}": v for j, v in enumerate(x)}, **dict(zip(ch.keys, ch.values[0] + x * ch.spread)), **dict(zip(st.SCORE_NAMES, scores_of(x))),
                "alpha0": float(st.alpha0_of(w)[0]), "ixxv": float(p["stiff"](x)), "thickness": float(100 * st.shape_of(w)[3].max())}

    # the box of the Gaussian process: where the admissible sections of the band lie, with a margin
    sample = draw(6000)
    span = sample.max(axis=0) - sample.min(axis=0)
    box = [(float(a), float(b)) for a, b in zip(sample.min(axis=0) - 0.05 * span, sample.max(axis=0) + 0.05 * span)]
    model = MultifidelityModel(l=1, kernel_class=Matern52Kernel, seed=args.seed, use_map=True)
    design = ExperimentData(bounds=box, costs=[1.0])
    ego = PoolEGO(data=design, model=model, simulator=None, seed=args.seed, save_state_path=str(run_dir / "mfego_state.json"),
                  acquisition=ConstrainedAcquisition(model, design, constraints=[]))
    log(f"seed {args.seed}; band of alpha0: {None if band is None else tuple(np.round(band, 2))} deg ({origin}); " + (f"ball of radius {ball[1]} around the end of an ascent (gain {end['gain_vs_mc2_kt']:+.4f} kt), "
                                             f"{len(given)} sections of the ascents inside it; " if ball else "")
        + f"{n} characteristics {ch.keys}; budget {args.sections} sections; cavitation limits {np.round(cp_limit, 2)}")

    workers = pv.start_workers(run_dir, args.profile, "fastest")
    rows = [{"id": f"{r['run']}:{r['id']}", "iteration": -1, "source": "ascent", "cav_margin": np.nan, "gain": r["gain"], "merit": np.nan,
             **describe(r[[f"x{j}" for j in range(n)]].to_numpy(float))} for _, r in given.iterrows()]      # known chain values: no cost
    computed = lambda: sum(r["source"] != "ascent" for r in rows)   # the sections this search paid for

    def evaluate(points, iteration, source, merits=None):
        """Cavitation (XFOIL) then the chain on the admissible ones; adds the rows of every point."""
        margins = cavitation(points)
        first = len(rows)
        for k, (x, margin) in enumerate(zip(points, margins)):
            rows.append({"id": f"s{len(rows):04d}", "iteration": iteration, "source": source, "cav_margin": margin, "gain": np.nan,
                         "merit": np.nan if merits is None else merits[k], **describe(x)})
        jobs = [{"id": r["id"], "z": [float(r[name]) for name in st.SCORE_NAMES]} for r in rows[first:]
                if np.isfinite(r["cav_margin"]) and r["cav_margin"] >= -CAV_SLACK]
        if iteration == 0:
            jobs.append({"id": "mc2", "z": list(map(float, data.scores[0]))})
        for i, error in pv.evaluate(run_dir, jobs, workers).items():
            if error:
                log(f"   {i}: {error}")
        speed, _ = pv.node_speeds(run_dir)
        speed = speed.reindex(columns=weight.index)
        nodes = speed.columns[speed.loc["mc2"].notna()]              # the nodes of the objective: where MC2 has an equilibrium
        w = weight[nodes] / weight[nodes].sum()
        for r in rows[first:]:
            if r["id"] in speed.index and speed.loc[r["id"], nodes].notna().all():
                r["gain"] = float(((speed.loc[r["id"], nodes] - speed.loc["mc2", nodes]) * w).sum())
        pd.DataFrame(rows).to_csv(run_dir / "evaluations.csv", index=False)

    try:
        started = time.time()
        evaluate(draw(args.initial), 0, "initial design")
        known = [r for r in rows if np.isfinite(r["gain"]) and r["source"] == "initial design"]
        log(f"initial design: {len(known)} of {args.initial} sections with a gain, best {max(r['gain'] for r in known):+.4f} kt, median "
            f"{np.median([r['gain'] for r in known]):+.4f} | {time.time() - started:.0f} s")
        iteration = 0
        while computed() < args.sections and time.time() < deadline - 300:
            iteration += 1
            started = time.time()
            known = [r for r in rows if np.isfinite(r["gain"])]
            design = ExperimentData(bounds=box, costs=[1.0])
            for r in known:                                           # mfego minimises: minus the gain
                design.add_observation(1, np.array([r[f"x{j}"] for j in range(n)]), -r["gain"], {})
            ego.data = ego.acquisition.data = design
            top = np.array([[r[name] for name in st.SCORE_NAMES] for r in sorted(known, key=lambda r: -r["gain"])[:N_BEST]])
            ego.pool = np.vstack([draw(POOL_UNIFORM)] + [draw(POOL_LOCAL, top, sigma) for sigma in LOCAL_SIGMAS])
            q = min(BATCH, args.sections - computed())
            ego.plan = [1] * q
            fit_start = time.time()
            picks = ego.ask_batch(q)
            fit_time = time.time() - fit_start
            evaluate([x for x, _, _ in picks], iteration, "ego", [merit for _, _, merit in picks])
            new = rows[-q:]
            # the best ADMISSIBLE section: the neighbours of the gradients of an ascent may break Ixx / v (they are data, not results)
            best = max((r for r in rows if np.isfinite(r["gain"]) and r["ixxv"] >= STIFFNESS_MIN - 1e-6), key=lambda r: r["gain"])
            w_best = p["weights_of"](np.array([best[f"x{j}"] for j in range(n)]))[0]
            (run_dir / "best.json").write_text(json.dumps({"id": best["id"], "gain_vs_mc2_kt": best["gain"], "iteration": best["iteration"],
                                                           **{k: best[k] for k in ("alpha0", "ixxv", "thickness", "cav_margin")},
                                                           "kulfan_upper": w_best[:8].tolist(), "kulfan_lower": w_best[8:].tolist(),
                                                           "te_thickness": st.TE_THICKNESS, "profile": args.profile, "rule": "fastest",
                                                           "alpha0_band": band, "around": args.around, "radius": args.radius if ball else None,
                                                           **{f"x{j}": best[f"x{j}"] for j in range(n)}}, indent=1))
            log(f"iteration {iteration}: {q} sections ({sum(np.isfinite(r['gain']) for r in new)} with a gain, "
                f"{sum(not (r['cav_margin'] >= -CAV_SLACK) for r in new)} refused by cavitation), best of the batch "
                f"{np.nanmax([r['gain'] for r in new]):+.4f} | best so far {best['gain']:+.4f} kt ({best['id']}, alpha0 {best['alpha0']:.2f} deg, "
                f"thickness {best['thickness']:.1f} %) | {computed()} sections computed | {time.time() - started:.0f} s (model and choices: {fit_time:.0f} s)")
        log(f"end: best gain {best['gain']:+.4f} kt after {computed()} sections computed")
    finally:
        pv.stop_workers(run_dir, workers)


if __name__ == "__main__":
    main()
