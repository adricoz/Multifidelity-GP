"""FSI part of fsi_direction.py: bdfoil_v1's Session.fsi_sensitivity at the states of OUT/states.json (MC2, its rigid
equilibria), every PARTS-th state from PART. Session set-up as the lot C1 probe of the FSI derivative plan (case
cfoil_r9800_npllt_fsi.json, section written from its 16 Kulfan weights, transition 3 %, the study's).
Runs in bdToolbox's venv (bdfoil_v1 with its sensitivity package):
  python results/lhs_run/fsi_direction_probe.py OUT PART PARTS   -> OUT/probe_<PART>.jsonl"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np
import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

import bdfoil_v1  # noqa: E402
from bdfoil_v1 import study as st  # noqa: E402
from bdfoil_v1.session import Session  # noqa: E402

REPO = Path(bdfoil_v1.__file__).resolve().parents[2]
TE, KNOT, XTR = 0.00197, 0.514444, [0.03, 0.03]


def kulfan_points(upper, lower, n_side=121):
    """Selig points of a 16-weight Kulfan section (as the lot C1 probe: within 1e-6 chord of its curve)."""
    x = 0.5 + 0.5 * np.cos(np.linspace(np.pi, 0.0, n_side))
    x[0], x[-1] = 0.0, 1.0
    n = len(upper)
    j = np.arange(n)
    basis = (np.sqrt(x) * (1.0 - x))[:, None] * np.array([math.comb(n - 1, k) for k in j]) * x[:, None] ** j * (1.0 - x[:, None]) ** (n - 1 - j)
    yu = basis @ np.array(upper) + x * TE / 2.0
    yl = basis @ np.array(lower) - x * TE / 2.0
    return np.column_stack((np.concatenate((x[::-1], x[1:])), np.concatenate((yu[::-1], yl[1:]))))


def session_of(folder, weights, attitudes):
    folder.mkdir(parents=True, exist_ok=True)
    src = REPO / "tests" / "data" / "cfoil_r9800_kulfan16"
    (folder / "planform.csv").write_bytes((src / "CFoil_R9800_kulfan16.csv").read_bytes().replace(b"MC2_kulfan16.xf", b"section.xf"))
    (folder / "section.xf").write_text("section\n" + "\n".join(f"{x:.14f} {y:.14f}" for x, y in kulfan_points(weights[:8], weights[8:])) + "\n",
                                       encoding="utf-8")
    data = json.loads((REPO / "cases" / "cfoil_r9800_npllt_fsi.json").read_text(encoding="utf-8"))
    data["appendage"]["planform"].update(csv=str(folder / "planform.csv"), sha256=None)
    data["polars"]["xtr"] = XTR
    data["attitudes"] = {"grid": None, "list": attitudes}
    return Session(st.from_dict(data, base_dir=folder))


if __name__ == "__main__":
    out, part, parts = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3])
    d = json.loads((out / "states.json").read_text())
    mine = list(range(part, len(d["states"]), parts))
    attitudes = [{"cant": d["states"][k]["cant"], "rake": d["states"][k]["rake"], "yaw": d["states"][k]["yaw"], "sink": 0.0,
                  "speed": d["states"][k]["speed_kt"] * KNOT} for k in mine]
    session = session_of(out / f"work_{part}", np.array(d["weights"]), attitudes)
    with (out / f"probe_{part}.jsonl").open("w", encoding="utf-8") as fh:
        for k, att in zip(mine, session.attitudes):
            row, t0 = {"state": k}, time.perf_counter()
            try:
                s = session.fsi_sensitivity(att)
                row.update(ok=True, names=list(s.names), values=s.values.tolist(), total=s.total.tolist(), polar_part=s.polar_part.tolist(),
                           structure_part=s.structure_part.tolist(), n_iter=s.n_iter, residuals=s.residuals,
                           weights_gap=float(np.abs(np.asarray(s.weights) - np.array(d["weights"])).max()))
            except Exception as exc:                                                         # noqa: BLE001
                row.update(ok=False, error=f"{type(exc).__name__}: {str(exc)[:300]}")
            row["seconds"] = time.perf_counter() - t0
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(k, "ok" if row["ok"] else row["error"][:150], f"{row['seconds']:.0f} s", flush=True)
