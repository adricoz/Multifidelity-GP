"""Lot C1 of the plan of 2026-12-08: does the derivative with respect to the section scale? 40 states drawn in the box of the
study (cant, rake, yaw, speed) for each of three sections written from 16 Kulfan weights (MC2, the thin and the thick
arrivals of the study's searches), by bdfoil_v1's Session.fsi_sensitivity. For each: treated or not (and why), time, the
signature of the frozen decisions.

    python c1_probe.py <work folder> <section: mc2 | mince | epaisse | pas>

"pas": MC2 moved 1 % then 10 % of the way to the thin arrival, on the first 10 states, to see whether a small step of the
section keeps the frozen decisions (the signature) of MC2.
Only bdfoil_v1 is needed. Writes <work folder>/c1_<section>.jsonl, one line per state.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np
import psutil

proc = psutil.Process()
proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

import bdfoil_v1
from bdfoil_v1 import study as st
from bdfoil_v1.session import Session

REPO = Path(bdfoil_v1.__file__).resolve().parents[2]
WORK, WHICH = Path(sys.argv[1]).resolve(), sys.argv[2]
N_STATES, SEED, KNOT = 40, 20261210, 0.514444
#: the box of the 36 states of the study (fsi_npllt_check/results.jsonl): cant, rake, yaw [deg], speed [kn]
BOX = {"cant": (0.1427, 3.6878), "rake": (-0.2035, 1.0410), "yaw": (-3.1051, 2.7812), "speed_kt": (7.3350, 21.8654)}
TE = 0.00197
SECTIONS = {
    "mc2": ((0.274243, 0.28368614, 0.27462886, 0.25452283, 0.23081974, 0.21097129, 0.20242914, 0.212645),
            (-0.057965, -0.06740814, -0.05835086, -0.03824483, -0.01454174, 0.00530671, 0.01384886, 0.003633)),
    # coupled_ascent_2026-12-03_1100/best.json (i09_c0, thickness 12.1 %)
    "mince": ((0.1993727403313776, 0.2635846391868379, 0.16052252924740748, 0.15646832445325654, 0.19610128166617202,
               0.1635863162159134, 0.09880044432373661, 0.16597475240673992),
              (-0.13829499726796848, -0.16756751927067315, -0.06445128734122328, -0.12360158017783149, -0.18161311316232323,
               -0.07826667675815716, 0.036820240617742306, 0.011809898292062275)),
    # night_search_2026-12-03_fastest/best.json (e00635)
    "epaisse": ((0.4827046354834026, 0.38412447794294036, 0.03503780777008361, 0.03820632976068333, 0.09396273354241946,
                 0.07476276645677388, 0.041424841219220576, 0.15870418763878116),
                (-0.11894124109570327, -0.17553521702512104, -0.06294184022967254, -0.11472964469083738, -0.16911344413063129,
                 -0.03008164404517285, 0.07581883126950685, 0.020588085799643198)),
}


def kulfan_points(upper, lower, n_side: int = 121) -> np.ndarray:
    x = 0.5 + 0.5 * np.cos(np.linspace(np.pi, 0.0, n_side))
    x[0], x[-1] = 0.0, 1.0
    n = len(upper)
    j = np.arange(n)
    basis = (np.sqrt(x) * (1.0 - x))[:, None] * np.array([math.comb(n - 1, k) for k in j]) * x[:, None] ** j * (1.0 - x[:, None]) ** (n - 1 - j)
    yu = basis @ np.array(upper) + x * TE / 2.0
    yl = basis @ np.array(lower) - x * TE / 2.0
    return np.column_stack((np.concatenate((x[::-1], x[1:])), np.concatenate((yu[::-1], yl[1:]))))


def states() -> list[dict]:
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(N_STATES):
        d = {k: float(rng.uniform(*BOX[k])) for k in ("cant", "rake", "yaw")}
        out.append({**d, "sink": 0.0, "speed": float(rng.uniform(*BOX["speed_kt"])) * KNOT})
    return out


def session_of(name: str, upper, lower, attitudes) -> Session:
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    src = REPO / "tests" / "data" / "cfoil_r9800_kulfan16"
    (folder / "planform.csv").write_bytes((src / "CFoil_R9800_kulfan16.csv").read_bytes().replace(b"MC2_kulfan16.xf", b"section.xf"))
    (folder / "section.xf").write_text(name + "\n" + "\n".join(f"{x:.14f} {y:.14f}" for x, y in kulfan_points(upper, lower)) + "\n",
                                       encoding="utf-8")
    data = json.loads((REPO / "cases" / "cfoil_r9800_npllt_fsi.json").read_text(encoding="utf-8"))
    data["appendage"]["planform"].update(csv=str(folder / "planform.csv"), sha256=None)
    data["polars"]["xtr"] = [0.03, 0.03]                               # the transition of the study's chain
    data["attitudes"] = {"grid": None, "list": attitudes}
    return Session(st.from_dict(data, base_dir=folder))


def run(name: str, upper, lower, attitudes, out_path: Path, extra: dict) -> None:
    session = session_of(name, upper, lower, attitudes)
    with out_path.open("a", encoding="utf-8") as fh:
        for k, att in enumerate(session.attitudes):
            row = {"section": name, "state": k, "attitude": attitudes[k], **extra}
            t0 = time.perf_counter()
            try:
                out = session.fsi_sensitivity(att)
                row.update(ok=True, n_iter=out.n_iter, signature=out.signature, residuals=out.residuals,
                           values=dict(zip(out.names, out.values.tolist())),
                           polar_max=float(np.abs(out.polar_part).max()), structure_max=float(np.abs(out.structure_part).max()),
                           dcy_dw=out.total[1].tolist())
            except Exception as exc:                                                         # noqa: BLE001
                row.update(ok=False, error=type(exc).__name__, message=str(exc)[:300])
            row.update(seconds=time.perf_counter() - t0, peak_GB=proc.memory_info().peak_wset / 2 ** 30)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(name, k, "ok" if row["ok"] else f"{row['error']}: {row['message'][:120]}", f"{row['seconds']:.0f} s", flush=True)


WORK.mkdir(parents=True, exist_ok=True)
target = WORK / f"c1_{WHICH}.jsonl"
if target.exists():
    target.unlink()
if WHICH == "pas":
    mc2, thin = (np.r_[SECTIONS[k][0], SECTIONS[k][1]] for k in ("mc2", "mince"))
    for fraction in (0.0, 0.01, 0.1):
        w = mc2 + fraction * (thin - mc2)
        run(f"pas_{fraction:g}", w[:8], w[8:], states()[:10], target, {"fraction": fraction, "weights_step_max": float(np.abs(w - mc2).max())})
else:
    run(WHICH, *SECTIONS[WHICH], states(), target, {})
