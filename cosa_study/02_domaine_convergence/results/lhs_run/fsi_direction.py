"""Does the FSI turn the direction of the ascent at MC2? (test of 11/12, before coding the 4-D surface with speed)

At each of the 36 single-equilibrium nodes, the speed gradient is dV_i/dw = dV_i/dq . dY/dw (envelope theorem, the
multipliers of the VPP), dY/dw = the derivative of the 6 foil coefficients at the node's equilibrium (attitude, speed).
  rigid: dY/dw of the study's chain (NPLLT x NeuralFoil, through its Chebyshev surface), as exact_ascent.Evaluator;
  FSI:   dY/dw of bdfoil_v1's Session.fsi_sensitivity at the same equilibria (NPLLT x NeuralFoil + bdStructure, iterative
         FSI at the node's speed), total and polar part only; computed by fsi_direction_probe.py in bdToolbox's venv.
Shortcut of the test: the equilibria and multipliers are those of the RIGID VPP (the FSI ones need the 4-D surface).
Transition from VPP_FOIL_XTR (0.03 for the studies since 11/12).
Usage, from the folder 02_domaine_convergence (.venv-mds):
  python results/lhs_run/fsi_direction.py OUT prepare    -> OUT/states.json (states, MC2 weights, dV/dq, rigid dY/dw)
  python results/lhs_run/fsi_direction.py OUT assemble   -> OUT/direction.json (reads OUT/probe_*.jsonl)"""
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
from exact_ascent import COLS, Evaluator  # noqa: E402
from kkt_certificate import problem  # noqa: E402
from mds.solve.polar import SPEED_GRAD, kkt_multipliers  # noqa: E402

KNOT = 0.514444


def prepare(out):
    P = problem()
    ev = Evaluator(P.nodes, P.grid)
    res = ev(P.w0, ev.first)                                               # rigid equilibria, gradient (36, 16)
    assert res["ok"], "MC2 does not converge at every node"
    # the same pass, keeping dV/dq and the surface derivative at each equilibrium (exact_ascent.Evaluator.__call__)
    chain = ev.chain
    _, sha = chain.run(P.w0, ev.grid[0])
    polars = [chain.nfp._MEMO[k][0] for k in chain.tables(sha)]                                  # noqa: SLF001
    fit = next(f for f in chain.nfp._FITS.values() if f.sha256 == sha)                           # noqa: SLF001
    dP_dw = cd.neuralfoil_jacobian(fit.parameters, polars)[1]
    n = len(ev.grid)
    Y, dY = np.zeros((n, 6)), np.zeros((n, 6, 16))
    for a, att in enumerate(ev.grid):
        o, _ = chain.run(P.w0, att)
        Y[a] = [o[k] for k in cd.OUTPUTS]
        for k in range(16):
            dY[a, :, k] = cd.efforts(dict(zip(COLS, dP_dw[..., k])))[1][:6]
    C = np.linalg.solve(ev.vander, Y)
    dC = np.linalg.solve(ev.vander, dY.reshape(n, -1)).reshape(n, 6, 16)
    states = []
    for i, (_, node) in enumerate(P.nodes.iterrows()):
        x = res["X"][i]
        p = np.r_[node["twa"], node["tws"], np.zeros(6), C.ravel()]
        lam = kkt_multipliers(np.asarray(ev.fx(x, p)), SPEED_GRAD, x, ev.vpp.lower, ev.vpp.upper)["lam"]
        dVdq = -np.asarray(ev.fq(x, p)).T @ lam
        att = ev.attitude(x)
        dS = np.einsum("m,mck->ck", ev.basis(att), dC)
        assert np.allclose(dVdq @ dS, res["dV"][i], rtol=1e-8, atol=1e-12)              # same as the Evaluator's gradient
        states.append({"node": int(node["node"]), "twa": float(node["twa"]), "tws": float(node["tws"]), "weight": float(node["weight"]),
                       "cant": float(att[0]), "rake": float(att[1]), "yaw": float(att[2]), "speed_kt": float(x[0]),
                       "rigid_values": (ev.basis(att) @ C).tolist(), "dV_dq": dVdq.ravel().tolist(), "rigid_dY_dw": dS.tolist()})
    out.mkdir(parents=True, exist_ok=True)
    (out / "states.json").write_text(json.dumps({"xtr": os.environ.get("VPP_FOIL_XTR", "default 0.1"), "weights": P.w0.tolist(),
                                                 "W": P.W.tolist(), "states": states}, indent=1))
    print(f"{len(states)} states written, rigid |grad| {np.linalg.norm(P.weight @ res['dV'] @ P.W):.4f} kt/mm", flush=True)


def assemble(out):
    d = json.loads((out / "states.json").read_text())
    W, S = np.array(d["W"]), d["states"]
    rows = {}
    for f in sorted(out.glob("probe_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows[r["state"]] = r
    failed = [k for k in range(len(S)) if not rows.get(k, {}).get("ok")]
    ok = [k for k in range(len(S)) if k not in failed]
    weight = np.array([S[k]["weight"] for k in ok])
    dVdq = np.array([S[k]["dV_dq"] for k in ok])
    grads = {name: np.einsum("i,ic,ick->k", weight, dVdq, np.array([rows[k][key] if key else S[k]["rigid_dY_dw"] for k in ok])) @ W
             for name, key in (("rigid", None), ("fsi_total", "total"), ("fsi_polar_part", "polar_part"))}
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    names = rows[ok[0]]["names"]
    result = {"xtr": d["xtr"], "states_ok": len(ok), "states_failed": failed,
              "seconds_per_state": float(np.median([rows[k]["seconds"] for k in ok])),
              "grad_norm_kt_per_mm": {k: float(np.linalg.norm(v)) for k, v in grads.items()},
              "cos_fsi_total_vs_rigid": cos(grads["fsi_total"], grads["rigid"]),
              "cos_fsi_polar_part_vs_rigid": cos(grads["fsi_polar_part"], grads["rigid"]),
              "cos_fsi_total_vs_polar_part": cos(grads["fsi_total"], grads["fsi_polar_part"]),
              "slope_of_fsi_gain_along_rigid_direction": float(grads["fsi_total"] @ grads["rigid"] / np.linalg.norm(grads["rigid"])),
              "fsi_minus_rigid_values_median_abs": dict(zip(names, np.median(np.abs(np.array([rows[k]["values"] for k in ok])
                                                                                     - np.array([S[k]["rigid_values"] for k in ok])), axis=0).tolist())),
              "per_node_cos_total_vs_rigid": [cos(np.array(S[k]["dV_dq"]) @ np.array(rows[k]["total"]) @ W,
                                                  np.array(S[k]["dV_dq"]) @ np.array(S[k]["rigid_dY_dw"]) @ W) for k in ok],
              "gradients_kt_per_mm": {k: v.tolist() for k, v in grads.items()}}
    (out / "direction.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("gradients_kt_per_mm", "per_node_cos_total_vs_rigid")}, indent=1))
    print("per-node cos total vs rigid:", np.round(result["per_node_cos_total_vs_rigid"], 3).tolist())


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    target = Path(sys.argv[1]).resolve()
    prepare(target) if sys.argv[2] == "prepare" else assemble(target)
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
