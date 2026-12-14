"""Central finite differences of the REFERENCE full NP-LLT x NeuralFoil FSI chain (bdfoil_v1 + bdStructure, unchanged) with
respect to the 16 Kulfan weights w of the section, at the reference states: the independent check of the exact dY/dw of bdfoil_v1.sensitivity (ex fsiad).

For a direction d and a step h, the section w0 +- h d is written as a .xf at full precision (17 digits, same file name as
the reference section, in its own folder) and the chain is re-run with tight tolerances (reference.FSI_TOL, NPLLT_TOL):
  variant "P": new NeuralFoil polars (bdfoil_v1 refits the .xf), the reference structure  -> the aerodynamic part;
  variant "S": the reference polars, new composite section stiffness (bdStructure on the .xf) -> the structural part;
  variant "PS": both (the full chain) - its derivative is the sum of the two others.
Output: fd/results.jsonl, one row per (direction, sign, variant, state): the 6 coefficients, FSI status and iterations.
Run: python fd_chain.py [n_directions=3] [step=1e-4] [workers=3] [variants=P,S]
"""
from __future__ import annotations

import copy
import dataclasses
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import reference as R

OUT = R.HERE / "fd"
NAMES = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]"]


def directions(n: int) -> np.ndarray:
    """n unit directions in w space (seeded, reproducible)."""
    d = np.random.default_rng(20261207).normal(size=(n, 16))
    return d / np.linalg.norm(d, axis=1)[:, None]


def section_folder(w: np.ndarray, tag: str) -> Path:
    """Folder with the section of weights w as a full-precision .xf (reference file name) and the reference planform."""
    from src.foil_codes import FoilCodes  # noqa: PLC0415
    ref_dir = R.chk.OUT / "section"
    folder = OUT / tag
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ref_dir / "planform.csv", folder / "planform.csv")
    xf = next(ref_dir.glob("*.xf"))
    coords = np.asarray(FoilCodes.section(w).coordinates, float)
    (folder / xf.name).write_text(xf.stem + "\n" + "\n".join(f"{x:.17g} {y:.17g}" for x, y in coords) + "\n",
                                  encoding="ascii")
    return folder


def session(leg: str, speed: float, folder: Path):
    """chk._session with the section folder as a parameter."""
    backend = R.chk._W["codes"].simulator.backends[list(R.chk.LEGS).index(leg)]       # noqa: SLF001
    import os  # noqa: PLC0415
    if backend.cache_dir is not None:
        os.environ["BDFOIL_V1_CACHE"] = str(backend.cache_dir.resolve())
    if leg == "npllt_nf":
        backend._set_neuralfoil_confidence()                                               # noqa: SLF001
    case = copy.deepcopy(backend.case)
    if leg == "avl_xfoil":
        case["structure"] = copy.deepcopy(R.chk._W["structure"])                            # noqa: SLF001
        case["solver"]["avl"]["coupling_speed"] = float(speed)
    case["polars"]["xtr"] = list(R.chk._W["codes"].flow["xtr"])                             # noqa: SLF001
    case["attitudes"] = {"list": [{"cant": 0.0, "rake": 0.0, "yaw": 0.0, "sink": 0.0, "speed": float(speed)}]}
    case["appendage"]["planform"].update({"csv": str(folder / "planform.csv"), "section_dirs": [str(folder)]})
    return backend.package.session.Session(backend.package.study.from_dict(case, base_dir=folder))


def fsi_values(ref: dict, tables, setup) -> dict:
    """Tight FSI of the reference attitude with these polars and this structure (reference.build_state's loop)."""
    from bdfoil_v1.fsi import coupling  # noqa: PLC0415
    sess = session("npllt_nf", ref["speed"], R.chk.OUT / "section")
    tight = dataclasses.replace(setup, params=dataclasses.replace(setup.params, **R.FSI_TOL))
    npllt = dataclasses.replace(sess.npllt, tolerance=R.NPLLT_TOL)
    keep: dict = {}
    fsi = coupling.evaluate(tight, ref["attitude"], aero=R.aero_factory(sess, setup, ref["attitude"], tables, keep,
                                                                        npllt=npllt))
    return {"status": fsi.status, "n_iter": fsi.n_iter,
            "Y": None if fsi.case is None else [float(fsi.case.values[n]) for n in NAMES]}


def task(args) -> list[dict]:
    k, sign, variant, h = args
    import ctypes  # noqa: PLC0415
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    if "codes" not in R.chk._W:                                                             # noqa: SLF001
        R.chk._init()                                                                       # noqa: SLF001
    from bdfoil_v1 import campaign  # noqa: PLC0415
    d = directions(k + 1)[k]
    w = R.MC2_WEIGHTS + sign * h * d
    folder = section_folder(w, f"d{k}_{'p' if sign > 0 else 'm'}_{h:g}")
    rows = []
    for twa, tws in R.STATES:
        t0 = time.perf_counter()
        ref = R.load_state(twa, tws)
        tables, setup = ref["tables"], ref["setup"]
        if "P" in variant:
            s = session("npllt_nf", ref["speed"], folder)
            tables, _ = campaign.polar_tables_for(
                s.planform, s.polar_spec, s._polar_attitudes([ref["attitude"]]), s.settings, s.fluid,   # noqa: SLF001
                per_decade=s.study.polars.re_per_decade, timeout=s.study.polars.timeout, provider=s.study.polars.provider)
            assert [t.re.tolist() for t in tables] == [t.re.tolist() for t in ref["tables"]], "same Re nodes"
        if "S" in variant:
            setup = session("avl_xfoil", ref["speed"], folder).fsi_setup()
        rows.append({"direction": k, "sign": sign, "variant": variant, "h": h, "twa": twa, "tws": tws,
                     **fsi_values(ref, tables, setup), "seconds": time.perf_counter() - t0})
    return rows


def main():
    n_dir = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 else ["P", "S"]
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "directions.npy", directions(n_dir))
    tasks = [(k, s, v, h) for k in range(n_dir) for v in variants for s in (1, -1)]
    import os  # noqa: PLC0415
    # FSIAD_FD_FILE: another output file in fd/ (results of another Python environment kept apart), default unchanged
    out_file = OUT / os.environ.get("FSIAD_FD_FILE", "results.jsonl")
    with ProcessPoolExecutor(workers) as pool, out_file.open("a", encoding="utf-8") as f:
        for fut in as_completed([pool.submit(task, t) for t in tasks]):
            for row in fut.result():
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(row["direction"], row["sign"], row["variant"], row["twa"], row["tws"], row["status"],
                      row["n_iter"], f"{row['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
