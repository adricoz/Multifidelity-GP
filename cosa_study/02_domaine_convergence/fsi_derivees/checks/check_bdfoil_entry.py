"""Lot B4 acceptance: bdfoil_v1's Session.fsi_sensitivity at the states of lot A6, against the numbers of this study's own
chain (checks/results/coupled.json).

The case is the study's own (its Session of the leg "npllt_nf", dumped by study.to_dict) made an NP-LLT FSI case of bdfoil_v1:
structure block of the FSI case, polars.min_confidence 0, one attitude per state.

    python checks/check_bdfoil_entry.py [state indices]      default: every state of reference.STATES

Environment: MFEGO_BDTOOLBOX_ROOT (the bdToolbox whose venv runs this, with bdfoil_v1 and bdStructure). Writes
checks/results/bdfoil_entry.json.
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["MFEGO_BDTOOLBOX_ROOT"])
os.environ.setdefault("MFEGO_BDFOIL_V1_ROOT", str(ROOT / "bdfoil_v1"))
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
for p in (HERE.parents[2] / "cosa", ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

import reference
from bdfoil_v1 import study as st
from bdfoil_v1.session import Session

chk = reference.chk
if "codes" not in chk._W:
    chk._init()
a6 = json.loads((HERE / "checks" / "results" / "coupled.json").read_text(encoding="utf-8"))
target = HERE / "checks" / "results" / "bdfoil_entry.json"
results = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
for index in [int(a) for a in sys.argv[1:]] or range(len(reference.STATES)):
    twa, tws = reference.STATES[index]
    row = reference._state_row(twa, tws)
    speed = float(row["speed_kt"]) * 0.514444
    theirs = chk._session(reference.LEG, speed)
    data = st.to_dict(theirs.study)
    data["structure"] = json.loads(json.dumps(chk._W["structure"]))
    data["polars"]["min_confidence"] = 0.0
    att = {"cant": float(row["cant_eff"]), "rake": float(row["rake_eff"]), "yaw": float(row["yaw_eff"]), "sink": 0.0, "speed": speed}
    data["attitudes"] = {"grid": None, "list": [att]}
    session = Session(st.from_dict(data, base_dir=theirs.study.base_dir))
    t0 = time.perf_counter()
    out = session.fsi_sensitivity(session.attitudes[0])
    seconds = time.perf_counter() - t0
    key = f"{twa:g}_{tws:g}"
    pa, sa = np.array(a6[key]["dY_dw_polar"]), np.array(a6[key]["dY_dw_structure"])
    gaps = {"polar_abs": float(np.abs(out.polar_part - pa).max()), "polar_rel": float(np.abs(out.polar_part - pa).max() / np.abs(pa).max()),
            "structure_abs": float(np.abs(out.structure_part - sa).max()),
            "structure_rel": float(np.abs(out.structure_part - sa).max() / np.abs(sa).max())}
    results[key] = {"attitude": att, "values": dict(zip(out.names, out.values.tolist())), "residuals": out.residuals,
                    "n_iter": out.n_iter, "signature": out.signature, "seconds": seconds, "gaps_to_a6": gaps,
                    "peak_GB": psutil.Process().memory_info().peak_wset / 2 ** 30,
                    "norms": {"polar": float(np.abs(out.polar_part).max()), "structure": float(np.abs(out.structure_part).max())},
                    "polar_part": out.polar_part.tolist(), "structure_part": out.structure_part.tolist()}
    print(f"== {key}: {out.n_iter} it, {seconds:.0f} s, peak {results[key]['peak_GB']:.1f} GB, Cy {out.values[1]:.6f}, "
          f"residuals {json.dumps(out.residuals)}", flush=True)
    print(f"   gaps to A6: {json.dumps(gaps)}", flush=True)
    target.write_text(json.dumps(results, indent=1), encoding="utf-8")
