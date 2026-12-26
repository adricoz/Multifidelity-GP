"""
Where should the difference between code levels be learned? Offline measurement on a finished run (no code run): can
the top-level (level-2) speed of a section be predicted from level-1 data of that section plus a level difference
learned on OTHER sections, to about 0.01 kt?

Top sections: the run's top-level EGO speeds with a finite value, in order. For each: observed V2 (the run's corrected
speed: level-1 fixed point, ONE level-2 run per condition at its equilibrium, first-order correction), its 9 level-2
rows (b<k>_corr2) and V1 (recomputed, below).
Base model: the run's effort model (same class and settings) on the seed (256 level-1 + 8 level-2 rows) and every
level-1 fixed-point row of every section the EGO asked at the top level (held-out ones included: the algorithm runs
level 1 there before level 2). Hyperparameters fitted once. On it:
  V1 of a top section = weighted speed of the exact VPP on its level-1 mean;
  m(x) at a level-2 row x = its level-1 mean (the m the run used in SpeedOracle.corrections).
Predictors of a held-out section's V2, from training sections T:
  B  difference learned on the EFFORTS: a TorsorCoKriging with level 1 = the base model's level-1 rows + one level-1
     pseudo-observation m(x) at every level-2 row x of T, level 2 = the seed's level-2 rows + the level-2 rows of T;
     hyperparameters fitted; prediction = weighted speed of the exact VPP on its TOP-level mean.
     STATED LIMIT: the co-kriging is nested (a level-2 point needs a level-1 value at the same x) and no level-1 code
     ran exactly at a level-2 row (the final fixed-point round ran within tol_attitude of it): the level-1 value used
     there is the base model's mean m(x), not a code value. ecart_<run>_sections.csv reports, per section, the base
     model's level-1 std at those points and their attitude distance to the nearest level-1 run of the section.
  A  difference learned on the SPEED (what the EGO does): mfego MultifidelityModel (2 levels, squared-exponential
     kernel, MAP, as section_methods.run_ego) on level-1 speeds = every finite level-1 speed of evaluations_ego.csv
     (with the fallback speeds the run's EGO kept there) + V1 of every top section (unless it already has one there),
     level-2 speeds = V2 of T; prediction = its top-level mean.
  C  baseline: V1 of the held-out section + mean of (V2 - V1) over T.
  B_floor  B with the held-out section's own level-2 rows in: should give its observed V2 closely (reported, never used
     to tune anything).
Designs (--design):
  chrono  train on the first k top sections (k = 2 .. n-1), predict section k+1 (what the algorithm would live); the
          floor of section k+1 is the model of the next step (first k+1 sections);
  kfold   K folds (fixed rng seed), floor = the model of all sections;
  curve   n_train in N_TRAIN, REPEATS random draws each (fixed rng seed), test on the rest; floor as kfold.

Outputs (mesures/): ecart_<run>_<design>.csv (one row per held-out section and predictor: observed V2, V1, prediction,
error, n training sections, split, fit seconds, model sizes), ecart_<run>_sections.csv (V1 and the B limit's numbers per
top section), ecart_<run>_<design>_meta.json, ecart_<run>_<design>.log. Rows are written after each split: a relaunch
skips what is done. --smoke: chrono, 2 steps, files *_smoke.*.

Usage (from this folder):
  ..\\..\\.venv-mds\\Scripts\\python -W ignore mesure_ecart.py --smoke
  ..\\..\\.venv-mds\\Scripts\\python -W ignore mesure_ecart.py --run 2026-12-26_0547_r9_L_s2 --design chrono
  ..\\..\\.venv-mds\\Scripts\\python -W ignore mesure_ecart.py --run 2026-12-26_0105_r9_F_s0 --design kfold
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import mesure_commun as mc  # noqa: E402  (sets the thread counts before numpy's first use)
from src.data_management import ExperimentData  # noqa: E402  (mfego)
from src.kernels import SquaredExponentialKernel  # noqa: E402
from src.surrogate_models import MultifidelityModel  # noqa: E402

K_FOLDS = 5                     # hand-set
N_TRAIN = (2, 5, 10, 20)        # hand-set: learning curve
REPEATS = 3                     # hand-set: random draws per n_train
RNG_SEED = 0                    # hand-set: folds and draws
SMOKE_STEPS = 2                 # hand-set: chronological steps of --smoke


class Ecart:
    """The run's top sections, the base model and the three predictors (module docstring)."""

    def __init__(self, run, log):
        self.run, self.log = run, log
        top = run.n_levels
        self.tops = [s for s in run.sections if s["level"] == top and np.isfinite(s["speed"])]
        asked = np.unique(np.array([s["z"] for s in run.sections if s["level"] == top]), axis=0)
        fp = run.ev[run.ev.kind == "fp"]
        self.l1_rows = pd.concat([run.ev[run.ev.kind == "start"]] + [run.rows_of(z, fp) for z in asked])
        self.base = run.build_model(self.l1_rows, log)
        self.base_fit_s = mc.fit(self.base, log)
        self.base_points = [np.asarray(x) for x in self.base.x_lists]    # level 1 and the seed's level 2
        self.base_values = [np.asarray(y) for y in self.base.y_lists]
        self.v1, self.m, self.records = [], [], []
        ok_fp = run.model_rows(fp)
        for s in self.tops:
            x = s["corr"][run.x_cols].to_numpy(dtype=float)
            self.m.append(self.base.predict(x, level=top - 1))
            std = mc.level_std(self.base, x, top - 1)
            att = run.rows_of(s["z"], ok_fp)[run.x_cols[run.k:]].to_numpy(dtype=float)
            dist = np.array([np.abs(att - a).max(axis=1).min() for a in x[:, run.k:]])
            out = run.solve(self.base, s["z"], top - 1)
            self.v1.append(out["speed"])
            self.records.append({"index": s["index"], "batch": s["batch"], "V2_obs": s["speed"], "V1": out["speed"],
                                 "V1_vpp_s": out["seconds"],
                                 "attitude_gap_V1_to_corr_max_deg": float(np.nanmax(np.abs(out["attitude"] - x[:, run.k:]))),
                                 "corr_to_nearest_l1_run_max_deg": float(dist.max()),
                                 **{f"m_std_{e}_max": float(std[:, j].max()) for j, e in enumerate(mc.EFFORTS)},
                                 **{f"F2_minus_m_{e}_rms": float(np.sqrt(np.mean(
                                     (s["corr"][e].to_numpy(dtype=float) - self.m[-1][:, j]) ** 2)))
                                    for j, e in enumerate(mc.EFFORTS)}})
            log(f"top section {s['index']}: V2 {s['speed']:.4f}, V1 {out['speed']:.4f} kt; level-2 rows: "
                f"{self.records[-1]['corr_to_nearest_l1_run_max_deg']:.1e} deg from a level-1 run, V1 equilibrium "
                f"{self.records[-1]['attitude_gap_V1_to_corr_max_deg']:.1e} deg from them")
        self.v1 = np.array(self.v1)
        self.v2 = np.array([s["speed"] for s in self.tops])

    # --- predictors -------------------------------------------------------------------------------------------------
    def model_b(self, train):
        """B's model on training sections `train` (indices into tops), fitted; and its fit seconds."""
        run = self.run
        model = run.new_model()
        model.log = self.log
        for level, (x, y) in enumerate(zip(self.base_points, self.base_values), start=1):
            model.add(level, x, y)
        for i in train:
            x = self.tops[i]["corr"][run.x_cols].to_numpy(dtype=float)
            # stated limit (module docstring): the level-1 value at a level-2 row is the base model's mean there
            model.add(run.n_levels - 1, x, self.m[i])
            model.add(run.n_levels, x, self.tops[i]["corr"][list(mc.OUTPUT_NAMES)].to_numpy(dtype=float))
        return model, mc.fit(model, self.log)

    def predict_b(self, model, held, cache=None) -> list:
        """VPP results on the model's top level at the held-out sections; cache {index: result} of that model."""
        cache = {} if cache is None else cache
        for i in held:
            if i not in cache:
                cache[i] = self.run.solve(model, self.tops[i]["z"], self.run.n_levels)
        return [cache[i] for i in held]

    def predict_a(self, train, held) -> tuple:
        """A's predictions (top-level means) and its fit seconds."""
        run, top = self.run, self.run.n_levels
        bounds = [tuple(b) for b in run.problem.bounds()[:run.k]]
        data = ExperimentData(bounds=bounds, costs=list(run.design["speed_costs"]))
        for level in range(1, top):
            rows = run.ego[(run.ego.level == level) & np.isfinite(run.ego.speed)]
            # the fallback speeds the run's EGO kept at this level (section_methods.run_ego keep_fallback)
            back = run.ego[(run.ego.fallback_level == level) & np.isfinite(run.ego.fallback_speed)]
            x = np.vstack([rows[run.z_cols].to_numpy(dtype=float), back[run.z_cols].to_numpy(dtype=float)])
            y = -np.concatenate([rows["speed"].to_numpy(dtype=float), back["fallback_speed"].to_numpy(dtype=float)])
            if level == top - 1:       # V1 of the top sections that have no level-1 speed yet
                extra = [i for i, s in enumerate(self.tops)
                         if not len(x) or np.linalg.norm(x - s["z"], axis=1).min() >= 1e-6]
                x = np.vstack([x] + [self.tops[i]["z"][None] for i in extra])
                y = np.concatenate([y, -self.v1[extra]])
            data.x_dict[level], data.y_dict[level] = x, y
            data.metrics_dict[level] = [{}] * len(y)
        data.x_dict[top] = np.array([self.tops[i]["z"] for i in train])
        data.y_dict[top] = -self.v2[list(train)]
        data.metrics_dict[top] = [{}] * len(train)
        model = MultifidelityModel(l=top, kernel_class=SquaredExponentialKernel, seed=int(run.config["seed"]),
                                   use_map=True)
        start = time.perf_counter()
        model.fit(data)
        fit_s = time.perf_counter() - start
        mean = model.predict_batch(np.array([self.tops[i]["z"] for i in held]))[0]
        return -np.asarray(mean, dtype=float), fit_s, [len(data.y_dict[level]) for level in range(1, top + 1)]

    def predict_c(self, train, held) -> np.ndarray:
        return self.v1[list(held)] + float(np.mean(self.v2[list(train)] - self.v1[list(train)]))

    # --- one split --------------------------------------------------------------------------------------------------
    def split_rows(self, design, split, train, held, model_b, fit_b, floor=None, floor_cache=None) -> list:
        """Rows of predictors A, B, C (and B_floor from floor = (model, fit_s) if given, its VPP results kept in
        floor_cache when the same floor model serves every split) for one split."""
        a, fit_a, sizes_a = self.predict_a(train, held)
        c = self.predict_c(train, held)
        b = self.predict_b(model_b, held)
        f = self.predict_b(floor[0], held, floor_cache) if floor is not None else None
        rows = []
        for j, i in enumerate(held):
            base = {"design": design, "split": split, "n_train": len(train), "index": self.tops[i]["index"],
                    "V2_obs": self.v2[i], "V1": self.v1[i]}
            rows.append({**base, "predictor": "A", "prediction": a[j], "fit_s": fit_a, "vpp_s": 0.0,
                         "sizes": str(sizes_a)})
            rows.append({**base, "predictor": "B", "prediction": b[j]["speed"], "fit_s": fit_b,
                         "vpp_s": b[j]["seconds"], "sizes": str(list(model_b.sizes))})
            rows.append({**base, "predictor": "C", "prediction": c[j], "fit_s": 0.0, "vpp_s": 0.0, "sizes": ""})
            if f is not None:
                rows.append({**base, "predictor": "B_floor", "prediction": f[j]["speed"], "fit_s": floor[1],
                             "vpp_s": f[j]["seconds"], "sizes": str(list(floor[0].sizes))})
        for r in rows:
            r["error"] = r["prediction"] - r["V2_obs"]
        self.log(f"{split}: " + ", ".join(f"{r['predictor']} {r['error']:+.4f}" for r in rows) + " kt")
        for r in rows:
            if r["predictor"] == "B_floor":
                assert np.isfinite(r["error"]), f"{split}: B_floor without equilibrium"
        return rows


def splits(design, n) -> list:
    """[(split label, train indices, held-out indices)] of a fold or curve design (chrono is built in main)."""
    rng = np.random.default_rng(RNG_SEED)
    if design == "kfold":
        folds = np.array_split(rng.permutation(n), K_FOLDS)
        return [(f"fold{f}", sorted(set(range(n)) - set(h)), sorted(h)) for f, h in enumerate(folds)]
    out = []
    for n_train in N_TRAIN:
        if n_train >= n:
            continue
        for r in range(REPEATS):
            train = sorted(rng.choice(n, size=n_train, replace=False))
            out.append((f"n{n_train}_r{r}", train, sorted(set(range(n)) - set(train))))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default=None, help="finished run (default: L seed 2 for chrono, F seed 0 otherwise)")
    parser.add_argument("--design", choices=("chrono", "kfold", "curve"), default="chrono")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.design = "chrono"
    name = args.run or ("2026-12-26_0547_r9_L_s2" if args.design == "chrono" else "2026-12-26_0105_r9_F_s0")
    run = mc.Run(name)
    stem = f"ecart_{run.name}_{args.design}" + ("_smoke" if args.smoke else "")
    mc.MESURES.mkdir(exist_ok=True)
    path, log = mc.MESURES / f"{stem}.csv", mc.logger(mc.MESURES / f"{stem}.log")
    done = mc.read_done(path)
    done_splits = set(done["split"]) if len(done) else set()
    log(f"{run.name}, design {args.design}: building the base model")
    e = Ecart(run, log)
    n = len(e.tops)
    pd.DataFrame(e.records).to_csv(mc.MESURES / f"ecart_{run.name}_sections"
                                   f"{'_smoke' if args.smoke else ''}.csv", index=False)
    meta = {"run": str(run.root), "design": args.design, "n_top_sections": n,
            "top_indices": [s["index"] for s in e.tops], "base_model_sizes": list(e.base.sizes),
            "base_fit_s": e.base_fit_s, "fixed_point": run.fp_tolerances(), "k_folds": K_FOLDS, "n_train": N_TRAIN,
            "repeats": REPEATS, "rng_seed": RNG_SEED,
            "stated_limit_B": "nested co-kriging: the level-1 value at a level-2 row is the base model's level-1 mean "
                              "there (no level-1 code ran exactly at that point); see ecart_<run>_sections.csv"}
    (mc.MESURES / f"{stem}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"{n} top sections; base model {list(e.base.sizes)} fitted in {e.base_fit_s:.0f} s")

    if args.design == "chrono":
        last = min(n - 1, 2 + SMOKE_STEPS - 1) if args.smoke else n - 1
        previous = None                          # (k, model, fit_s): the last floor model = the next step's model
        for k in range(2, last + 1):
            split = f"step{k}"
            if split in done_splits:
                continue
            model, fit_s = previous[1:] if previous and previous[0] == k else e.model_b(range(k))
            floor = e.model_b(range(k + 1))
            mc.append_rows(path, e.split_rows(args.design, split, list(range(k)), [k], model, fit_s, floor))
            previous = (k + 1, *floor)
    else:
        floor, floor_cache = None, {}
        for split, train, held in splits(args.design, n):
            if split in done_splits:
                continue
            if floor is None:
                log("floor model: every top section")
                floor = e.model_b(range(n))
            model, fit_s = e.model_b(train)
            mc.append_rows(path, e.split_rows(args.design, split, train, held, model, fit_s, floor, floor_cache))
    frame = mc.read_done(path)
    if len(frame):
        table = frame.groupby("predictor")["error"].agg(
            n="count", bias="mean", mae=lambda d: d.abs().mean(), rms=lambda d: np.sqrt((d ** 2).mean()),
            max=lambda d: d.abs().max())
        log("errors [kt] by predictor:\n" + table.to_string())
    log(f"done: {path}, peak memory {mc.peak_memory_gb():.1f} GB")
    return 0


if __name__ == "__main__":
    t0 = time.perf_counter()
    code = main()
    print(f"wall {time.perf_counter() - t0:.0f} s", flush=True)
    sys.exit(code)
