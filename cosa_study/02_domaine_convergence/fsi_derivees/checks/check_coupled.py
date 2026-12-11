"""Checks of fsiad/coupled.py (module 5): the coupled residual at the reference states and the exact derivative dY/dw
against the central finite differences of the full reference chain (fd_chain.py), the polar part and the structure part
separately.

    python checks/check_coupled.py [state indices]      default: every state of reference.STATES

Reads fd/<FSIAD_FD_FILE> (default results.jsonl) and fd/directions.npy; writes checks/results/coupled.json.
For each state:
  residual    max |Rf| and max |Rs| at the reference, then after Newton steps on z; the change of Y they bring;
  values      Y of the composed function vs the coefficients of the reference case; P and s vs the reference;
  derivative  (dY/dP P_w) d and (dY/ds s_w) d along the directions d of the finite differences, vs (Y(+h) - Y(-h))/2h
              of the variants "P" and "S", on the components above 1e-3 of the largest.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import reference  # noqa: E402
from fsiad import polars, section  # noqa: E402
from fsiad.coupled import CoupledModel  # noqa: E402

NAMES = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]"]
FLOOR = 1e-3


def fd_derivatives(path: Path, twa: float, tws: float) -> dict:
    """{(direction, variant, h): central difference of Y} of the converged rows of one state."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    y = {(r["direction"], r["variant"], r["h"], r["sign"]): np.array(r["Y"], float) for r in rows
         if abs(r["twa"] - twa) < 1e-3 and abs(r["tws"] - tws) < 1e-3 and r["status"] == "converged"}
    return {(k, v, h): (y[(k, v, h, 1)] - y[(k, v, h, -1)]) / (2.0 * h)
            for (k, v, h, sign) in y if sign == 1 and (k, v, h, -1) in y}


def gap(ad: np.ndarray, fd: np.ndarray) -> float:
    keep = np.abs(fd) > FLOOR * np.abs(fd).max()
    return float((np.abs(ad - fd) / np.abs(fd))[keep].max())


def check_state(twa: float, tws: float, fd_file: Path, directions: np.ndarray) -> dict:
    t0 = time.perf_counter()
    ref = reference.load_state(twa, tws)
    model = CoupledModel(ref)
    point = model.reference()
    e0 = model.evaluate(point)
    t_build = time.perf_counter() - t0
    n_p = model.n_p
    y_ref = np.array([float(ref["case"].values[n]) for n in NAMES])
    polished, history = model.polish(point, steps=2)
    e = model.evaluate(polished)
    out = {"sizes": {"n_p": n_p, "n_free": model.n_free, "n_pol": model.n_pol, "n_st": model.n_st},
           "residual": {"Rf_max": float(np.abs(e0["R"][:n_p]).max()), "Rs_max_N": float(np.abs(e0["R"][n_p:]).max()),
                        "constrained_max": point["constrained_max"], "newton_history_max_R": history,
                        "Rf_max_polished": float(np.abs(e["R"][:n_p]).max()),
                        "Rs_max_N_polished": float(np.abs(e["R"][n_p:]).max()),
                        "dY_polish_rel": float(np.abs(e["Y"] - e0["Y"]).max() / np.abs(y_ref).max()),
                        "du_polish_max": float(np.abs(polished["uf"] - point["uf"]).max())},
           "values": {"Y_rel": float(np.abs(e0["Y"] - y_ref).max() / np.abs(y_ref).max())}}

    sha = polars._tables(ref["tables"])[0].section.sha256                   # noqa: SLF001
    p_nf, p_w = polars.dP_dw(ref["tables"], sha)
    props, dprops = section.station_jacobians(ref)
    s_w = dprops.transpose(1, 0, 2).reshape(-1, dprops.shape[2])             # rows as vec(s): column-major
    out["values"]["P_abs"] = float(np.abs(p_nf - point["P"].ravel()).max())
    out["values"]["s_rel"] = float(np.abs((props - point["s"]) / np.where(point["s"] != 0, point["s"], 1.0)).max())
    d = model.derivative(e, p_w, s_w)
    out["cond_R_z_scaled"] = d["cond_R_z_scaled"]
    out["norms"] = {"polar_part": float(np.abs(d["polar_part"]).max()), "structure_part": float(np.abs(d["structure_part"]).max())}

    fd = fd_derivatives(fd_file, twa, tws)
    comp = {"P": {}, "S": {}}
    for (k, variant, h), g in sorted(fd.items()):
        if variant not in comp or k >= len(directions):
            continue
        ad = d["polar_part" if variant == "P" else "structure_part"] @ directions[k]
        comp[variant][f"d{k}_h{h:g}"] = gap(ad, g)
    out["derivative_vs_fd"] = comp
    out["worst"] = {v: (max(c.values()) if c else None) for v, c in comp.items()}
    out["best_step"] = {v: (max(min(val for key, val in c.items() if key.startswith(f"d{k}_")) for k in range(len(directions))
                                 if any(key.startswith(f"d{k}_") for key in c)) if c else None) for v, c in comp.items()}
    out["seconds"] = {"build_and_first_eval": t_build, "total": time.perf_counter() - t0}
    out["dY_dw_polar"] = d["polar_part"].tolist()
    out["dY_dw_structure"] = d["structure_part"].tolist()
    return out


def main() -> None:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)     # below normal, shared machine
    pick = [int(a) for a in sys.argv[1:]] or list(range(len(reference.STATES)))
    fd_file = HERE / "fd" / os.environ.get("FSIAD_FD_FILE", "results.jsonl")
    directions = np.load(HERE / "fd" / "directions.npy")
    target = HERE / "checks" / "results" / "coupled.json"
    results = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    for i in pick:
        twa, tws = reference.STATES[i]
        r = check_state(twa, tws, fd_file, directions)
        results[f"{twa:g}_{tws:g}"] = r
        res = r["residual"]
        print(f"== state {twa:g}/{tws:g}: Rf {res['Rf_max']:.1e}, Rs {res['Rs_max_N']:.1e} N, Newton {['%.1e' % v for v in res['newton_history_max_R']]}, "
              f"dY by the polish {res['dY_polish_rel']:.1e}, Y vs case {r['values']['Y_rel']:.1e}, P {r['values']['P_abs']:.1e}, "
              f"s {r['values']['s_rel']:.1e}, cond {r['cond_R_z_scaled']:.1e}", flush=True)
        for v in ("P", "S"):
            print(f"   part {v}: " + "  ".join(f"{k} {val:.1e}" for k, val in r["derivative_vs_fd"][v].items()), flush=True)
        print(f"   worst P {r['worst']['P']}, worst S {r['worst']['S']} ; with the best step of each direction: P {r['best_step']['P']}, "
              f"S {r['best_step']['S']} ; {r['seconds']['total']:.0f} s", flush=True)
        target.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
