"""First-order KKT certificate of a section with the chain NPLLT x XFOIL (cosa level xfoil_llt) instead of NPLLT x
NeuralFoil: is the slope of the XFOIL chain also zero along every feasible direction at the optimum NeuralFoil found?

Same problem, constraints, variables u [mm rms] and active set as kkt_certificate.py. The XFOIL chain has no exact
gradient: centred finite differences along the 16 axes of u at two steps H (XFOIL prints CD with 5 decimals, so the step
cannot be small). Control of the step: the NeuralFoil chain is differenced the same way and compared with its exact
gradient; its certificate with the finite-difference gradient gives the level of |r| that the step alone produces.
The perturbed equilibria start from the section's NeuralFoil equilibria; a heel change above exact_ascent.FLIP is counted.
Usage, from the folder 02_domaine_convergence:
  python results/lhs_run/xfoil_kkt.py RUN PART PARTS   -> RUN/xfoil_kkt/part<PART>.csv (speeds of the perturbed sections)
  python results/lhs_run/xfoil_kkt.py RUN assemble     -> RUN/xfoil_kkt/certificate.json (+ slope check along r)"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
from exact_ascent import FLIP, Evaluator, st  # noqa: E402
from kkt_certificate import feasible, problem  # noqa: E402

H_MM = (0.5, 1.0)                                   # finite-difference steps [mm rms]
TASKS = [(chain, h, k, s) for chain in ("xfoil", "nf") for h in H_MM for k in range(16) for s in (1, -1)]


def xfoil_chain(part):
    """FoilCodes at the level NPLLT x XFOIL, with its own cache folder (one per process)."""
    sys.path[:0] = [str(st.ROOT), str(st.ROOT / "cosa")]
    cwd = os.getcwd()
    os.chdir(st.ROOT / "cosa")
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    codes = FoilCodes(str(st.OUT / f"work_xfoil_kkt{part}"), levels=[CODE_LEVELS["xfoil_llt"][0]])
    os.chdir(cwd)
    return codes


def xfoil_speeds(codes, ev, w, starts):
    """Speeds and VPP unknowns at the nodes with the XFOIL chain: same surface and VPP as ev (the NeuralFoil Evaluator)."""
    out = [codes.evaluate(w, a, 1) for a in ev.grid]
    Y = np.array([np.asarray(v, float)[:6] for v, _ in out])
    failed = sum(bool(info.get("error")) for _, info in out)
    V, X = np.full(len(ev.nodes), np.nan), np.full((len(ev.nodes), len(starts[0])), np.nan)
    if failed or not np.isfinite(Y).all():
        return V, X, failed
    C = np.linalg.solve(ev.vander, Y)
    for i, (_, node) in enumerate(ev.nodes.iterrows()):
        p = np.r_[node["twa"], node["tws"], np.zeros(6), C.ravel()]
        x, ok = ev.solve_node(p, starts[i])
        if not ok:
            x, ok = ev.solve_node(p, ev.first[i])
        X[i] = x
        V[i] = x[0] if ok else np.nan
    return V, X, 0


def setup(run):
    P = problem()
    w = np.array(json.loads((run / "best.json").read_text())["weights"])
    ev = Evaluator(P.nodes, P.grid)
    base = ev(w, ev.first)
    assert base["ok"], "the section does not converge at every node with NeuralFoil"
    return P, w, ev, base


def row(chain, h, k, s, V, X, failed, t):
    return {"chain": chain, "h_mm": h, "axis": k, "sign": s, "failed_runs": failed, "seconds": t,
            **{f"V{i}": v for i, v in enumerate(V)}, **{f"heel{i}": x for i, x in enumerate(X[:, 2])}}


def run_part(run, part, parts):
    P, w, ev, base = setup(run)
    codes = xfoil_chain(part)
    mine = ([(-1,), (-2,)] if part == 0 else []) + TASKS[part::parts]        # -1: the section, -2: MC2, both with XFOIL
    rows, file = [], run / "xfoil_kkt" / f"part{part}.csv"
    for task in mine:
        t = time.perf_counter()
        if task in ((-1,), (-2,)):
            V, X, failed = xfoil_speeds(codes, ev, w, base["X"]) if task == (-1,) else xfoil_speeds(codes, ev, P.w0, ev.first)
            rows.append(row("xfoil", 0.0, task[0], 0, V, X, failed, time.perf_counter() - t))
        else:
            chain, h, k, s = task
            wk = w + s * h * P.W[:, k]
            if chain == "xfoil":
                V, X, failed = xfoil_speeds(codes, ev, wk, base["X"])
            else:
                res = ev(wk, base["X"], gradient=False)
                V, X, failed = res["V"], res["X"], 0
            rows.append(row(chain, h, k, s, V, X, failed, time.perf_counter() - t))
        pd.DataFrame(rows).to_csv(file, index=False)
        print(f"{rows[-1]['chain']} h {rows[-1]['h_mm']} axis {rows[-1]['axis']} sign {rows[-1]['sign']}: "
              f"{rows[-1]['seconds']:.0f} s, failed {rows[-1]['failed_runs']}", flush=True)


def assemble(run):
    P, w, ev, base = setup(run)
    df = pd.concat([pd.read_csv(f) for f in sorted((run / "xfoil_kkt").glob("part*.csv"))])
    n = len(P.nodes)
    speeds = lambda d: d[[f"V{i}" for i in range(n)]].to_numpy(float)
    heels = lambda d: d[[f"heel{i}" for i in range(n)]].to_numpy(float)
    x0 = df[df["axis"] == -1].iloc[0]
    V_x0, heel_x0 = speeds(df[df["axis"] == -1])[0], heels(df[df["axis"] == -1])[0]
    V_nf0, heel_nf0 = base["V"], base["X"][:, 2]
    assert len(df) == len(TASKS) + 2, f"{len(df)} rows for {len(TASKS) + 2} tasks"
    assert int(x0["failed_runs"]) == 0 and np.isfinite(V_x0).all(), "the section itself fails with XFOIL"

    def gradient(chain, h, heel0):
        g, flips, bad = np.zeros(16), 0, 0
        for k in range(16):
            d = df[(df["chain"] == chain) & (df["h_mm"] == h) & (df["axis"] == k)].set_index("sign")
            Vp, Vm = speeds(d.loc[[1]])[0], speeds(d.loc[[-1]])[0]
            flips += int((np.abs(heels(d) - heel0) > FLIP).sum())
            bad += int(d["failed_runs"].sum() + (~np.isfinite(Vp)).sum() + (~np.isfinite(Vm)).sum())
            g[k] = P.weight @ (Vp - Vm) / (2 * h)
        return g, flips, bad

    g_nf = P.weight @ base["dV"] @ P.W                                     # exact, kt per mm
    out = {"section": str(run / "best.json"), "steps_mm": list(H_MM),
           "gain_xfoil_vs_mc2_kt": float(P.weight @ (V_x0 - speeds(df[df["axis"] == -2])[0])),
           "speed_change_xfoil_vs_nf_at_section_kt": float(P.weight @ (V_x0 - V_nf0)),
           "grad_nf_exact_norm": float(np.linalg.norm(g_nf))}
    lin, _, on_stiff, _, N, lam_nf, r_nf = feasible(P, w, g_nf)
    out["active"] = {"linear_rows": [int(i) for i in lin], "stiffness": on_stiff}
    out["nf_exact"] = {"residual": float(np.linalg.norm(r_nf)), "residual_over_gradient": float(np.linalg.norm(r_nf) / np.linalg.norm(g_nf)),
                       "lambda": lam_nf.tolist()}
    grads = {}
    for chain, heel0 in (("nf", heel_nf0), ("xfoil", heel_x0)):
        for h in H_MM:
            g, flips, bad = gradient(chain, h, heel0)
            grads[(chain, h)] = g
            _, _, _, _, _, lam, r = feasible(P, w, g)
            out[f"{chain}_fd_{h}"] = {"grad_norm": float(np.linalg.norm(g)), "residual": float(np.linalg.norm(r)),
                                      "residual_over_gradient": float(np.linalg.norm(r) / np.linalg.norm(g)),
                                      "error_vs_nf_exact": float(np.linalg.norm(g - g_nf) / np.linalg.norm(g_nf)),
                                      "cos_with_nf_exact": float(g @ g_nf / np.linalg.norm(g) / np.linalg.norm(g_nf)),
                                      "heel_flips": flips, "failed": bad, "lambda": lam.tolist(), "gradient": g.tolist()}
            print(chain, h, {k: v for k, v in out[f"{chain}_fd_{h}"].items() if k not in ("lambda", "gradient")}, flush=True)
    a, b = grads[("xfoil", H_MM[0])], grads[("xfoil", H_MM[1])]
    out["xfoil_step_agreement"] = float(np.linalg.norm(a - b) / np.linalg.norm(b))

    # slope of the XFOIL chain along its own remaining feasible direction, at the two steps
    codes = xfoil_chain("A")
    r = np.array(out[f"xfoil_fd_{H_MM[1]}"]["gradient"])
    r = feasible(P, w, r)[-1]
    e = r / np.linalg.norm(r)
    out["slope_along_r"] = {}
    for h in H_MM:
        Vp = xfoil_speeds(codes, ev, w + h * P.W @ e, base["X"])[0]
        Vm = xfoil_speeds(codes, ev, w - h * P.W @ e, base["X"])[0]
        out["slope_along_r"][str(h)] = {"central": float(P.weight @ (Vp - Vm) / (2 * h)), "plus": float(P.weight @ (Vp - V_x0) / h),
                                        "minus": float(P.weight @ (V_x0 - Vm) / h), "predicted": float(r @ e)}
        print("along r", h, out["slope_along_r"][str(h)], flush=True)
    (run / "xfoil_kkt" / "certificate.json").write_text(json.dumps(out, indent=1))
    print(run / "xfoil_kkt" / "certificate.json", flush=True)


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    cd.start_memory_guard()
    run = Path(sys.argv[1]).resolve()
    (run / "xfoil_kkt").mkdir(exist_ok=True)
    if sys.argv[2] == "assemble":
        assemble(run)
    else:
        run_part(run, int(sys.argv[2]), int(sys.argv[3]))
    sys.stdout.flush()
    os._exit(0)                                       # CasADi / aerosandbox can keep the process alive at exit
