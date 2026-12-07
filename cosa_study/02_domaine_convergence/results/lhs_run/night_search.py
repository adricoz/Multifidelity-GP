"""Night search of the best section for a COSA operating profile, with the multifidelity EGO of mfego.

Objective (maximised): gain(z) = sum over the nodes c of the profile of w_c (V_c(z) - V_c(MC2)), the weighted mean of
the boat-speed gain over MC2, with the nodes and the weights of cosa/profiles/<profile>.json (COSA's own objective).
Two levels of fidelity:
  1  the two-number model: sum_c w_c F_c(alpha0(z), CD(z; lift_c)), F_c fitted on the profile equilibria already
     computed (results/profile_<profile>_nf_llt.csv), alpha0 exact, CD from NeuralFoil (0.1 s per section);
  2  the VPP at every node (workers night_worker.py, about one minute per section).
Search space: the 10 PCA scores in the box of the section domain. A section is ADMISSIBLE when it respects the rules of
the domain, has Ixx / v >= STIFFNESS_MIN x MC2 (v = half the maximum thickness) and, by XFOIL, a minimum pressure not
worse than MC2's at the lifts CAV_LIFTS (margin >= -CAV_SLACK). The candidates of the merit are drawn among the
sections that respect the domain and the stiffness (and a degree-2 law of the cavitation margin once it is known well
enough); the cavitation of every chosen section is then checked by XFOIL before its VPP is run.
Merit: mfego's (augmented EI x cost ratio x information ratio, per level), maximised over the candidates; several
points per iteration by the kriging believer (ConstrainedBatchEGO.ask_batch).
Everything is written at every iteration in the run folder (evaluations.csv, best.json, search.log, nodes_w*.csv); a
restart reads evaluations.csv and goes on.
Usage, from the folder 02_domaine_convergence:
    python results/lhs_run/night_search.py RUN_FOLDER --hours 12 [--profile profile_v2] [--workers 4] ..."""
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
sys.path.insert(0, str(HERE.parents[1]))                      # the folder of outils_sections.py
sys.path.insert(0, str(HERE))
import outils_sections as st  # noqa: E402
import profile_vpp as pv  # noqa: E402

sys.path.insert(1, str(st.ROOT / "mfego"))
from src.constrained import ConstrainedAcquisition, ConstrainedBatchEGO  # noqa: E402
from src.data_management import ExperimentData  # noqa: E402
from src.kernels import Matern52Kernel  # noqa: E402
from src.surrogate_models import MultifidelityModel  # noqa: E402

LIFTS = np.round(np.arange(0.1, 0.91, 0.05), 2)   # lift coefficients where the drag can be read
CAV_LIFTS = [0.2, 0.45, 0.8]                      # lifts where the minimum pressure is read (XFOIL)
CAV_K = 9.2                                       # cavitation number per unit of lift: sigma(CL) = CAV_K x CL. A constant
#   lift force gives V^2 ~ 1 / CL, hence sigma ~ CL; calibrated at CL 0.45 <-> 14.25 kt (TWA 45 / TWS 14), 1.5 m deep:
#   sigma = (101325 + 1025 x 9.81 x 1.5 - 2300) / (0.5 x 1025 x 7.33^2) = 4.14. Low lift = high speed = small sigma.
CAV_SLACK = 0.02                                  # tolerance on the cavitation margin
# cavitation rule at each lift: Cpmin >= min(Cpmin of MC2, -sigma(CL)) - CAV_SLACK: no cavitation where there is room
# (Cpmin above -sigma), and where MC2 itself is beyond the limit (CL 0.2), not worse than MC2. The three Cpmin are
# written in evaluations.csv, so that another rule can be applied to the results afterwards.
STIFFNESS_MIN = 1.0                               # Ixx / v of an admissible section over MC2's
COSTS = [1.0, 8.0]                                # cost of one evaluation at level 1 (law + XFOIL) and 2 (VPP)
MIN_WEIGHT = 0.9                                  # share of the profile weight that must converge for a VPP result
SEED = 0


class PoolEGO(ConstrainedBatchEGO):
    """mfego's batch EGO whose merit is maximised over a pool of admissible candidates (the admissible set is a
    small share of the box: a search by differential evolution would mostly see points of zero merit)."""
    pool, plan = None, []                                    # plan: the level imposed on each next choice (None: free)

    def _find_next_point(self):
        merits = self.acquisition.evaluate_merits_batch(self.pool)
        forced = self.plan.pop(0) if self.plan else None
        if forced is not None:
            i, level = int(np.argmax(merits[:, forced - 1])), forced
        else:
            i, level = np.unravel_index(int(np.argmax(merits)), merits.shape)
            level = int(level) + 1
        x, merit = self.pool[i].copy(), float(merits[i, level - 1])
        self.pool = np.delete(self.pool, i, axis=0)          # a candidate is chosen once
        return x, level, merit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--hours", type=float, default=12.0)
    parser.add_argument("--profile", default="profile_v2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--free_picks", type=int, default=4, help="points per iteration whose level the merit chooses")
    parser.add_argument("--rounds", type=int, default=3, help="VPP sections per worker and per iteration")
    parser.add_argument("--cap", type=int, default=400, help="largest number of points per level given to the model")
    parser.add_argument("--pool", type=int, default=3000, help="size of the global pool of admissible candidates")
    parser.add_argument("--initial_low", type=int, default=300, help="sections of the pool evaluated at level 1 at the start")
    parser.add_argument("--profile_file", default=None, help="csv of the equilibria of MC2 and of the random sections at the nodes of the profile "
                        "(default: results/profile_<profile>_nf_llt.csv, one VPP start per node; profile_fastest.py writes the 'fastest' one)")
    parser.add_argument("--rule", default=None, help="'single' or 'fastest': the search starts its own VPP workers with this equilibrium rule "
                        "(default: the workers are started by the launcher, rule 'single')")
    parser.add_argument("--sections", type=int, default=None, help="budget: no new iteration once the search has this many sections computed with the VPP")
    args = parser.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    run_dir = Path(args.run_dir).resolve()
    queue = run_dir / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 3600 * args.hours
    rng = np.random.default_rng(SEED)

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(run_dir / "search.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # --- the sections, the profile, the model of each node ---
    data = st.load(45.0)                                      # scores, weights, alpha0 of the hypercube; the section domain
    polars = st.cached_polars(data)
    drag = st.drag_table(polars, LIFTS)
    drag_mc2 = drag[0].copy()
    z_mc2, w_mc2, lower, upper = data.scores[0], data.weights[0], data.family.lower, data.family.upper
    ixxv_mc2 = st.stiffness(w_mc2)[1][0]
    profile = pd.read_csv(args.profile_file or st.OUT / f"profile_{args.profile}_nf_llt.csv")
    profile = profile[profile["converged"] == True]                                    # noqa: E712
    mc2_nodes = profile[profile["section_file"] == data.names[0]].set_index("node")
    nodes = mc2_nodes[["twa", "tws", "weight", "mode"]].sort_index()                   # the nodes where MC2 has an equilibrium
    weight = (nodes["weight"] / nodes["weight"].sum()).to_numpy()
    models = []
    for node in nodes.index:
        d = profile[(profile["node"] == node) & (profile["section_file"] != data.names[0])]
        rows = d["section_file"].map(data.row_of).to_numpy()
        gain = d["speed"].to_numpy() - mc2_nodes.loc[node, "speed"]
        models.append(st.two_number_model(data.alpha0[rows] - data.alpha0[0], drag[rows] - drag_mc2, LIFTS, gain))
    pd.DataFrame([{"node": n, **nodes.loc[n].to_dict(), "lift": m["lift"], "r2": m["r2"], **{f"F{j}": v for j, v in enumerate(m["F"])}}
                  for n, m in zip(nodes.index, models)]).to_csv(run_dir / "node_models.csv", index=False)
    log(f"profile {args.profile}: {len(nodes)} nodes with MC2 converged of {profile['node'].nunique()}, weight kept "
        f"{nodes['weight'].sum():.3f}; two-number models: median R2 {np.median([m['r2'] for m in models]):.3f}, "
        f"worst {min(m['r2'] for m in models):.3f}")

    weights_of = lambda z: w_mc2 + (np.atleast_2d(z) - z_mc2) @ data.B_z

    def low_fidelity(z):
        """Gain of the two-number model [kt], and the NeuralFoil drag used."""
        w = weights_of(z)[0]
        p = st.neuralfoil_polar(w)
        cd = st.at_lift(st.ALPHAS, p["CL"], p["CD"], LIFTS) - drag_mc2
        a = st.alpha0_of(w)[0] - data.alpha0[0]
        return float(sum(wc * (st.law(m["F"], [a, 1e4 * cd[m["i"]]])[0] - m["F"][0]) for wc, m in zip(weight, models)))

    def pressure(z):
        """Minimum pressure coefficients (XFOIL) at CAV_LIFTS, or None when XFOIL fails."""
        polar = st.xfoil_polar(weights_of(z)[0], alpha=(-8.0, 14.0, 0.5))
        if polar is None or len(polar) < 20 or polar["cl"].max() < max(CAV_LIFTS) or polar["cl"].min() > min(CAV_LIFTS):
            return None
        return st.at_lift(polar["alpha"].to_numpy(), polar["cl"].to_numpy(), polar["cpmin"].to_numpy(), CAV_LIFTS)

    def geometry_ok(z):
        """Rules of the section domain and Ixx / v >= STIFFNESS_MIN x MC2, for scores (m, 10)."""
        w = weights_of(z)
        ok = data.family.contains(w)
        if ok.any():
            ok[ok] = st.stiffness(w[ok])[1] >= STIFFNESS_MIN * ixxv_mc2 * (1 - 1e-9)
        return ok

    def draw(centres, sigma, n, tries=40):
        """n admissible sections drawn around the centres (Gaussian of standard deviation sigma, clipped to the box)."""
        found = np.empty((0, len(z_mc2)))
        for _ in range(tries):
            z = np.clip(centres[rng.integers(len(centres), size=4 * n)] + sigma * rng.standard_normal((4 * n, len(z_mc2))), lower, upper)
            found = np.vstack([found, z[geometry_ok(z)]])
            if len(found) >= n:
                break
        return found[:n]

    cp_mc2 = pressure(z_mc2)
    assert cp_mc2 is not None, "XFOIL failed on MC2"
    log(f"MC2: Cpmin at CL {CAV_LIFTS} = {np.round(cp_mc2, 3)}; Ixx/v = {ixxv_mc2:.3e}")

    # --- the evaluations: read (restart) or started from the profile sections ---
    cp_names = [f"cpmin_cl{v:g}" for v in CAV_LIFTS]
    cp_limit = np.minimum(cp_mc2, -CAV_K * np.array(CAV_LIFTS))               # the cavitation rule at each lift
    log(f"cavitation rule: Cpmin at CL {CAV_LIFTS} >= {np.round(cp_limit, 3)} (- {CAV_SLACK})")
    columns = ["id", "level", "source", *st.SCORE_NAMES, "low", "high", *cp_names, "cav_margin", "weight_converged", "admissible", "merit",
               "time"]
    eval_file = run_dir / "evaluations.csv"
    if eval_file.exists():
        evaluations = pd.read_csv(eval_file)
        log(f"restart: {len(evaluations)} evaluations read")
    else:
        evaluations = pd.DataFrame(columns=columns)
    rows = evaluations.to_dict("records")

    def cavitation(zs):
        """Cpmin (XFOIL) of several sections at CAV_LIFTS: (m, 3), NaN when XFOIL fails."""
        with ThreadPoolExecutor(6) as pool:
            found = list(pool.map(pressure, zs))
        return np.array([np.full(len(CAV_LIFTS), np.nan) if cp is None else cp for cp in found]).reshape(-1, len(CAV_LIFTS))

    def record(z, level, source, low, cp, high=np.nan, converged=np.nan, merit=np.nan):
        margin = float(np.min(cp - cp_limit)) if np.all(np.isfinite(cp)) else np.nan       # >= -CAV_SLACK: the rule holds
        ok = bool(geometry_ok(z)[0]) and np.isfinite(margin) and margin >= -CAV_SLACK
        rows.append({"id": f"e{len(rows):05d}", "level": level, "source": source, **dict(zip(st.SCORE_NAMES, z)), "low": low, "high": high,
                     **dict(zip(cp_names, cp)), "cav_margin": margin, "weight_converged": converged, "admissible": ok, "merit": merit,
                     "time": time.strftime("%H:%M:%S")})
        return margin

    if not rows:
        # the sections of the profile file: their VPP gain is known (level 2), their law value and cavitation are computed
        known = [n for n in profile["section_file"].unique()]
        table = profile.pivot_table(index="section_file", columns="node", values="speed")[nodes.index]
        gains = table - mc2_nodes.loc[nodes.index, "speed"].to_numpy()
        z_known = np.array([data.scores[data.row_of[n]] for n in known])
        for n, z, cp in zip(known, z_known, cavitation(z_known)):
            g = gains.loc[n].to_numpy()
            done = np.isfinite(g)
            high = float(np.sum(weight[done] * g[done]) / weight[done].sum()) if weight[done].sum() >= MIN_WEIGHT else np.nan
            record(z, 2, "profile file", low_fidelity(z), cp, high, float(weight[done].sum()))
        log(f"{len(known)} sections of the profile file read (level 2)")
        # seeds: the paths at kept stiffness of the notebook (admissible sections that the law finds faster than MC2)
        seeds = np.empty((0, len(z_mc2)))
        for seed_file in st.OUT.glob("contraintes_requests_*.csv"):
            s = pd.read_csv(seed_file)
            seeds = np.vstack([seeds, s.loc[~s["id"].str.startswith("random"), st.SCORE_NAMES].to_numpy(float)])
        seeds = seeds[geometry_ok(seeds)] if len(seeds) else seeds
        centres = np.vstack([z_mc2, seeds, z_known[geometry_ok(z_known)]])
        first = np.vstack([seeds, draw(centres, 0.5, args.initial_low)])
        for z, cp in zip(first, cavitation(first)):
            record(z, 1, "initial design", low_fidelity(z), cp)
        log(f"{len(first)} admissible sections of the initial design evaluated at level 1 ({len(seeds)} from the paths at kept stiffness)")
        pd.DataFrame(rows, columns=columns).to_csv(eval_file, index=False)

    # --- mfego: data, model, merit ---
    box = [(float(a), float(b)) for a, b in zip(lower, upper)]
    design = ExperimentData(bounds=box, costs=COSTS)
    model = MultifidelityModel(l=2, kernel_class=Matern52Kernel, seed=SEED, use_map=True)
    ego = PoolEGO(data=design, model=model, simulator=None, seed=SEED, save_state_path=str(run_dir / "mfego_state.json"),
                  acquisition=ConstrainedAcquisition(model, design, constraints=[]))
    def tell():
        """Gives mfego the evaluations: minus the gain (mfego minimises), at level 1 and, when the VPP result exists, at
        level 2. At most args.cap points per level, so that the fit of the model keeps the same duration all night:
        the best half by gain and a random half of the others (level 1: the sections of level 2 first, nested design)."""
        nonlocal design
        table = pd.DataFrame(rows)
        table = table[np.isfinite(table["low"].astype(float))]
        high = table[(table["level"] == 2) & table["high"].notna()]
        pick = np.random.default_rng(SEED + len(rows))

        def capped(t, column, cap):
            if len(t) <= cap:
                return t
            top = t.sort_values(column, ascending=False).head(cap // 2)
            return pd.concat([top, t.drop(top.index).sample(cap - len(top), random_state=int(pick.integers(1 << 30)))])

        high = capped(high, "high", args.cap)
        others = table.drop(high.index)
        low = pd.concat([high, capped(others, "low", max(args.cap - len(high), args.cap // 2))])
        design = ExperimentData(bounds=box, costs=COSTS)
        for _, row in low.iterrows():
            design.add_observation(1, row[st.SCORE_NAMES].to_numpy(float), -float(row["low"]), {})
        for _, row in high.iterrows():
            design.add_observation(2, row[st.SCORE_NAMES].to_numpy(float), -float(row["high"]), {})
        ego.data = ego.acquisition.data = design

    def evaluate_high(jobs, timeout=1500.0):
        """Sends sections to the workers and waits for their VPP gains: {id: (gain or NaN, weight converged)}."""
        for job_id, z in jobs:
            (queue / f"tmp_{job_id}.job").write_text(json.dumps({"id": job_id, "z": list(map(float, z))}))
            (queue / f"tmp_{job_id}.job").rename(queue / f"job_{job_id}.json")
        results, start = {}, time.time()
        while len(results) < len(jobs) and time.time() - start < timeout:
            for job_id, _ in jobs:
                done = queue / f"done_{job_id}.json"
                if job_id not in results and done.exists():
                    out = json.loads(done.read_text())
                    done.unlink()
                    if out["speeds"] is None:
                        results[job_id] = (np.nan, 0.0)
                        log(f"   {job_id}: {out['error']}")
                        continue
                    speeds = pd.Series(out["speeds"], dtype=float)           # in the order of the MC2 file: every node
                    g = speeds.to_numpy()[nodes.index.to_numpy()] - mc2_nodes.loc[nodes.index, "speed"].to_numpy()
                    ok = np.isfinite(g)
                    results[job_id] = ((float(np.sum(weight[ok] * g[ok]) / weight[ok].sum()), float(weight[ok].sum()))
                                       if weight[ok].sum() >= MIN_WEIGHT else (np.nan, float(weight[ok].sum())))
            time.sleep(1.0)
        for job_id, _ in jobs:
            results.setdefault(job_id, (np.nan, 0.0))
            for left in queue.glob(f"*_{job_id}.*"):                        # a job nobody finished in time
                try:
                    left.unlink()
                except OSError:
                    pass
        return results

    workers = pv.start_workers(run_dir, args.profile, args.rule) if args.rule else []
    vpp_done = lambda: sum(r["source"] == "ego" and int(r["level"]) == 2 and np.isfinite(float(r["high"])) for r in rows)   # paid by the search
    iteration = 0
    while time.time() < deadline - 300 and (args.sections is None or vpp_done() < args.sections):
        iteration += 1
        started = time.time()
        try:
            tell()
            table = pd.DataFrame(rows)
            high = table[(table["level"] == 2) & table["high"].notna()]
            best = high[high["admissible"] == True].sort_values("high", ascending=False)        # noqa: E712
            # candidates: around the known admissible sections (wide), around the best ones (narrow)
            every = table[st.SCORE_NAMES].to_numpy(float)
            centres = every[geometry_ok(every)]
            centres = np.vstack([z_mc2, centres]) if len(centres) else z_mc2[None]
            top = best[st.SCORE_NAMES].to_numpy(float)[:5] if len(best) else z_mc2[None]
            pool = np.vstack([draw(centres, 0.5, args.pool), draw(top, 0.3, args.pool // 3), draw(top, 0.1, args.pool // 3)])
            margin_known = table[table["cav_margin"].notna()]
            if len(margin_known) >= 150:                     # a degree-2 law of the cavitation margin screens the candidates
                dz = margin_known[st.SCORE_NAMES].to_numpy(float) - z_mc2
                if st.explained(dz, margin_known["cav_margin"].to_numpy()) > 0.5:
                    keep = st.law(st.fit(dz, margin_known["cav_margin"].to_numpy()), pool - z_mc2) >= -3 * CAV_SLACK
                    pool = pool[keep] if keep.sum() >= 200 else pool
            # one fit, then the choices one after the other (kriging believer): free level first, then one VPP per worker
            wanted = args.workers * args.rounds
            ego.pool, ego.plan = pool, [None] * args.free_picks + [2] * wanted
            fit_start = time.time()
            picks = ego.ask_batch(args.free_picks + wanted)
            fit_time = time.time() - fit_start
            jobs, first_row, margins = [], len(rows), []
            for attempt in range(4):                         # the workers are fed: a section refused by XFOIL is replaced
                for (z, level, merit), cp in zip(picks, cavitation(np.array([x for x, _, _ in picks]))):
                    margin = record(z, level, "ego", low_fidelity(z), cp, merit=merit)
                    margins.append(margin)
                    if level == 2 and np.isfinite(margin) and margin >= -CAV_SLACK:
                        jobs.append((rows[-1]["id"], z))
                    else:
                        rows[-1]["level"] = 1                # no VPP for it: a level-1 evaluation
                if len(jobs) >= args.workers or len(ego.pool) < 10:
                    break
                tell()                                       # the model learns the level-1 values just computed
                ego.plan = [2] * (wanted - len(jobs))
                picks = ego.ask_batch(wanted - len(jobs))
            margins = np.array(margins, float)
            for job_id, (gain, converged) in evaluate_high(jobs).items():
                row = next(r for r in rows[first_row:] if r["id"] == job_id)
                row["high"], row["weight_converged"] = gain, converged
            pd.DataFrame(rows, columns=columns).to_csv(run_dir / "evaluations.tmp", index=False)
            (run_dir / "evaluations.tmp").replace(eval_file)
            table = pd.DataFrame(rows)
            best = table[(table["level"] == 2) & table["high"].notna() & (table["admissible"] == True)].sort_values("high", ascending=False)   # noqa: E712
            if len(best):
                b = best.iloc[0]
                w = weights_of(b[st.SCORE_NAMES].to_numpy(float))[0]
                (run_dir / "best.json").write_text(json.dumps({
                    "id": b["id"], "gain_vs_mc2_kt": float(b["high"]), "law_gain_kt": float(b["low"]), "cav_margin": float(b["cav_margin"]),
                    "scores": b[st.SCORE_NAMES].astype(float).tolist(), "kulfan_upper": w[:8].tolist(), "kulfan_lower": w[8:].tolist(),
                    "te_thickness": st.TE_THICKNESS, "alpha0_deg": float(st.alpha0_of(w)[0]),
                    "ixx_v_vs_mc2": float(st.stiffness(w)[1][0] / ixxv_mc2), "thickness_pct": float(100 * st.shape_of(w)[3].max()),
                    "iteration": iteration, "profile": args.profile}, indent=1))
            new = pd.DataFrame(rows[first_row:])
            log(f"iteration {iteration}: {len(jobs)} VPP ({int(new['high'].notna().sum())} ok), {len(new) - len(jobs)} law only, "
                f"{int((margins < -CAV_SLACK).sum())} refused by cavitation, {int(np.isnan(margins).sum())} XFOIL failures | "
                f"best admissible gain {best['high'].iloc[0] if len(best) else float('nan'):+.4f} kt ({len(best)} admissible VPP) | "
                f"{len(design.get_training_data(1)[0])} / {len(design.get_training_data(2)[0])} points at levels 1 / 2 in the model | "
                f"{time.time() - started:.0f} s (model and choices: {fit_time:.0f} s)")
        except Exception as error:                                         # noqa: BLE001
            log(f"iteration {iteration} FAILED: {error!r}")
            time.sleep(30)
    (queue / "STOP").write_text("stop")
    log("deadline or budget reached: workers told to stop")
    for worker in workers:
        worker.wait()
    done = pd.DataFrame(rows)
    done = done[(done["level"] == 2) & done["high"].notna() & (done["admissible"] == True)]                     # noqa: E712
    log(f"end: best admissible gain {done['high'].max():+.4f} kt after {vpp_done()} sections computed with the VPP by the search")


if __name__ == "__main__":
    main()
