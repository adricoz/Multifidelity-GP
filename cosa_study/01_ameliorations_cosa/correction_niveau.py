"""
Level-bias correction with one level-2 computation per wind condition, measured on the truth map (RIGID foil).

For a section and a condition (S1, S2 = degree-4 surfaces of the efforts at levels 1 and 2, carte_verite/):
  (a1, V1) = VPP equilibrium on S1, g = exact dV/dC there (point_fixe.solve_surface(with_gradient=True));
  d1 = S2(a1) - S1(a1)                      (the "one level-2 computation", read on S2);
  Vc = V1 + g . d1                          (first-order correction);
  second run: VPP on S1 + d1 (constant shift = Chebyshev term T0) -> (a1b, V1b, gb);
  d2 = S2(a1b) - S1(a1b);  Vc2 = V1b + gb . (d2 - d1).
Reference V2 = VPP on S2 (the map's stored state). No code is run: surfaces on disk + VPP solves only.

Usage: python correction_niveau.py [--n-sobol 300] [--n-all 100] [--workers 2]   (--n-sobol 0 = the whole map)
Output: correction_niveau/sections/<id>.pkl (one per section, resumable), correction_niveau/mesure.csv,
correction_niveau/fd_check.csv.
"""
import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"                    # shared machine

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
COSA = HERE.parents[1] / "cosa"
for _path in (COSA.parent / "mfego", COSA, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import point_fixe as pf  # noqa: E402

MAP = HERE / "carte_verite"
OUT = HERE / "correction_niveau"
MAIN_CONDITION = (80.0, 10.5)
_W = {}


def _init():
    import psutil  # noqa: PLC0415
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from src.vpp_exact import ExactVPP  # noqa: PLC0415
    _W["vpp"] = ExactVPP(None, OUT / "vpp", degree=4)


def shifted(c, d):
    """Surface tensor c plus the constant d (6,) on every effort (the T0 coefficient)."""
    c = c.copy()
    c[0, 0, 0, 0, :pf.N_EFFORTS] += d
    return c


def state_fields(prefix, s):
    out = {prefix + "ok": bool(s["success"]), prefix + "V": s["speed"] if s["success"] else np.nan,
           prefix + "class": pf.classify(s), prefix + "dof": s.get("dof"),
           prefix + "active": ";".join(s.get("active_bounds", []) + s.get("active_inequalities", []))}
    out.update({prefix + n: v for n, v in zip(("cant", "rake", "yaw"), s["attitude"])})
    return out


def measure(task):
    """Rows (one per condition) of one section: task = (section id, condition indices, fd_check)."""
    sid, indices, fd = task
    vpp = _W["vpp"]
    rec = pickle.loads((MAP / "sections" / f"{sid}.pkl").read_bytes())
    box, conditions, weights = rec["box"], rec["conditions"], rec["condition_weights"]
    lv1, lv2 = rec["levels"].get(1, {}), rec["levels"].get(2, {})
    c1 = (lv1.get("surface") or {}).get("coefficients")
    c2 = (lv2.get("surface") or {}).get("coefficients")
    base = {"id": sid, "rank": rec["rank"], "kind": rec["kind"], "L1_status": lv1.get("status"),
            "L2_status": lv2.get("status")}
    if c1 is None or c2 is None or "states" not in lv2 or "states" not in lv1:
        return [dict(base, twa=conditions[i][0], tws=conditions[i][1], weight=weights[i], usable=False)
                for i in indices], []
    start = time.perf_counter()
    s1 = pf.solve_surface(vpp, c1, [conditions[i] for i in indices], with_gradient=True)
    rows, fd_rows = [], []
    for s, i in zip(s1, indices):
        twa, tws = conditions[i]
        s2, s1map = lv2["states"][i], lv1["states"][i]
        row = dict(base, twa=twa, tws=tws, weight=weights[i], usable=True,
                   V1_map=s1map["speed"] if s1map["success"] else np.nan)
        row.update(state_fields("L1_", s))
        row.update(state_fields("L2_", s2))
        if s["success"]:
            a1, g = s["attitude"], s["gradient"]
            d1 = (pf.surface_values(c2, box, a1) - pf.surface_values(c1, box, a1))[0, :pf.N_EFFORTS]
            row.update({f"g{k}": g[k] for k in range(6)})
            row.update({f"d1_{k}": d1[k] for k in range(6)})
            row["Vc"] = s["speed"] + g @ d1
            sb = pf.solve_surface(vpp, shifted(c1, d1), [(twa, tws)], with_gradient=True)[0]
            row.update(state_fields("L1b_", sb))
            if sb["success"]:
                d2 = (pf.surface_values(c2, box, sb["attitude"])
                      - pf.surface_values(c1, box, sb["attitude"]))[0, :pf.N_EFFORTS]
                row.update({f"d2_{k}": d2[k] for k in range(6)})
                row["Vc2"] = sb["speed"] + sb["gradient"] @ (d2 - d1)
            if fd:      # check of g along the direction used: centred difference of V(S1 + t d1)
                t = 0.01
                vp, vm = (pf.solve_surface(vpp, shifted(c1, sign * t * d1), [(twa, tws)])[0]
                          for sign in (1, -1))
                fd_rows.append({"id": sid, "twa": twa, "tws": tws, "g_dot_d1": g @ d1,
                                "fd": (vp["speed"] - vm["speed"]) / (2 * t) if vp["success"] and vm["success"]
                                else np.nan})
        rows.append(row)
    for row in rows:
        row["solve_s"] = (time.perf_counter() - start) / len(rows)
    return rows, fd_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-sobol", type=int, default=300, help="Sobol sections at 80/10.5 (0 = all of the map)")
    parser.add_argument("--n-all", type=int, default=100, help="the first sections of the list solved at all 9 conditions")
    parser.add_argument("--n-fd", type=int, default=3, help="sections with the finite-difference check of g")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    table = pd.read_csv(MAP / "carte.csv", usecols=["id", "rank", "kind"]).sort_values("rank")
    named = table[table.kind == "named"].id.tolist()
    sobol = table[table.kind != "named"].id.tolist()
    ids = named + (sobol if args.n_sobol <= 0 else sobol[:args.n_sobol])
    first = pickle.loads((MAP / "sections" / f"{ids[0]}.pkl").read_bytes())
    conditions = [tuple(map(float, c)) for c in first["conditions"]]
    main_index = int(np.argmin([abs(a - MAIN_CONDITION[0]) + abs(s - MAIN_CONDITION[1]) for a, s in conditions]))
    assert np.allclose(conditions[main_index], MAIN_CONDITION, atol=0.01), conditions
    (OUT / "sections").mkdir(parents=True, exist_ok=True)
    tasks = [(sid, list(range(len(conditions))) if n < args.n_all else [main_index], n < args.n_fd)
             for n, sid in enumerate(ids) if not (OUT / "sections" / f"{sid}.pkl").exists()]
    print(f"{len(ids)} sections, {len(tasks)} to do, {args.workers} workers", flush=True)
    start = time.time()
    if args.workers > 1:
        pool = Pool(args.workers, initializer=_init)
        results = pool.imap_unordered(measure, tasks)
    else:
        _init()
        pool, results = None, map(measure, tasks)
    for n, (task, result) in enumerate(zip(tasks, results), 1):
        sid = result[0][0]["id"]
        (OUT / "sections" / f"{sid}.pkl").write_bytes(pickle.dumps(result))
        if n % 10 == 0 or n == len(tasks):
            print(f"{n}/{len(tasks)} done, {(time.time() - start) / 60:.1f} min", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    rows, fd_rows = [], []
    for sid in ids:
        r, f = pickle.loads((OUT / "sections" / f"{sid}.pkl").read_bytes())
        rows += r
        fd_rows += f
    pd.DataFrame(rows).to_csv(OUT / "mesure.csv", index=False)
    pd.DataFrame(fd_rows).to_csv(OUT / "fd_check.csv", index=False)
    print(f"written {len(rows)} rows, {len(fd_rows)} finite-difference checks", flush=True)


if __name__ == "__main__":
    main()
