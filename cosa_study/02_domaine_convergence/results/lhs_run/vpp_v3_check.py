"""Checks of vpp_v3.py on MC2 (chain NPLLT x NeuralFoil at the transition VPP_FOIL_XTR, "0.03,0.03" for the studies).

(a) same boat, same foil: with hull split_v1 and no cap, the residuals of MDS's exact function (foil = the RS file of the
    section surface) equal those of the chain's own CasADi residuals (vpp_multipliers.residual_functions) at the chain's
    MC2 equilibria;
(b) the 49 nodes of profile_v2 on the new VPP: converged, step of the method, time; the same point again from another
    start (the state of another node);
(c) dV/dq of vpp_v3 against centred finite differences of the whole VPP (constant term of output j moved by +-h in the
    RS file: exactly q_j += h), at a free node, a node held by the cap (step 2) and a node posed at lift-off (step 1).
Writes OUT/check.json and OUT/nodes_mc2.csv.
Usage, from the folder 02_domaine_convergence (.venv-mds):  python results/lhs_run/vpp_v3_check.py OUT"""
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vpp_multipliers as vm  # noqa: E402
import vpp_v3  # noqa: E402
from exact_ascent import Evaluator  # noqa: E402
from kkt_certificate import problem  # noqa: E402

H = (1e-4, 1e-5)                                   # steps of the finite differences on the coefficients [-]


def mc2_surface():
    """The chain's surface of MC2 (125, 6) and the chain's MC2 equilibria at its 36 single-equilibrium nodes."""
    P = problem()
    ev = Evaluator(P.nodes, P.grid)
    Y = np.array([[ev.chain.run(P.w0, att)[0][k] for k in vm_outputs()] for att in ev.grid])
    res = ev(P.w0, ev.first, gradient=False)
    return np.linalg.solve(ev.vander, Y), ev, P, res


def vm_outputs():
    import chain_derivatives as cd  # noqa: PLC0415
    return cd.OUTPUTS


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    C, ev, P, res = mc2_surface()
    template = ev.vpp.original_rs.json_path
    rs = vpp_v3.section_rs_file(template, C, out / "mc2_rs.json")

    # (a) the same boat and foil as the chain (hull split_v1, no cap): residuals at the chain's equilibria
    old = vpp_v3.SectionVPP(rs, hull="split_v1", heel_cap="none", stationarity="off")
    gaps = []
    for i, (_, node) in enumerate(P.nodes.iterrows()):
        x = res["X"][i]
        p = np.r_[node["twa"], node["tws"], np.zeros(6), C.ravel()]
        mine = np.asarray(ev.f(x, p)).ravel()
        theirs = np.asarray(old.sv.sym.res(x, node["twa"], node["tws"])).ravel()
        gaps.append(float(np.abs(mine - theirs).max()))
    report["a_residual_gap_max"] = max(gaps)
    print(f"(a) residuals chain vs MDS exact (split_v1, no cap), 36 equilibria: max gap {max(gaps):.2e} (scaled)", flush=True)

    # (b) the 49 nodes on the new VPP
    nodes = pd.read_csv(vm.MC2_FILE).sort_values(["twa", "tws"]).reset_index(drop=True)
    new = vpp_v3.SectionVPP(rs)
    rows = []
    for _, node in nodes.iterrows():
        t0 = time.perf_counter()
        r = new.solve(node["twa"], node["tws"])
        seconds = time.perf_counter() - t0
        rows.append({"node": int(node["node"]), "twa": node["twa"], "tws": node["tws"], "weight": node["weight"],
                     "converged": bool(r["converged"]), "speed": r["speed_kts"], "step": r.get("heel_cap_step"),
                     "clearance_mm": 1e3 * r.get("clearance_m", np.nan), "kkt": r.get("kkt_residual"),
                     "n_restart": r.get("n_restart"), "seconds": seconds, "state": list(map(float, r["state"]))})
    table = pd.DataFrame(rows)
    again = []
    for i, row in table.iterrows():                              # another start: the state of the next node
        warm = table["state"].iloc[(i + 1) % len(table)]
        r = new.sv.solve(row["twa"], row["tws"], warm=list(warm), retry=True)
        again.append(abs(r["speed_kts"] - row["speed"]) if r["converged"] else np.inf)
    table["speed_gap_other_start"] = again
    table.drop(columns="state").to_csv(out / "nodes_mc2.csv", index=False)
    report["b"] = {"converged": int(table["converged"].sum()), "nodes": len(table),
                   "steps": table["step"].value_counts().to_dict(), "seconds_total": float(table["seconds"].sum()),
                   "other_start_gap_max_kt": float(np.max(again)), "weighted_speed": float(table["weight"] @ table["speed"])}
    print(f"(b) {report['b']}", flush=True)

    # (c) dV/dq against finite differences at three nodes
    picks = {}
    free = table[(table["step"] == 2) & (table["clearance_mm"] < -2.5)]
    capped = table[(table["step"] == 2) & (table["clearance_mm"].between(-2.0001, -1.9999))]
    liftoff = table[table["step"] == 1]
    for name, sub in (("free", free), ("capped", capped), ("liftoff", liftoff)):
        if len(sub):
            picks[name] = sub.sort_values("weight").iloc[-1]
    report["c"] = {}
    for name, row in picks.items():
        r = new.solve(row["twa"], row["tws"])
        g, s = new.gradient(r, row["twa"], row["tws"])
        fd = {}
        for h in H:
            col = []
            for j in range(6):
                v = []
                for sign in (1, -1):
                    Cp = C.copy()
                    Cp[0, j] += sign * h                             # T0 T0 T0 = 1: output j + h everywhere
                    other = vpp_v3.SectionVPP(vpp_v3.section_rs_file(template, Cp, out / "fd_rs.json"))
                    v.append(other.solve(row["twa"], row["tws"])["speed_kts"])
                col.append((v[0] - v[1]) / (2 * h))
            fd[f"{h:g}"] = col
        rel = {h: float(np.abs(np.array(c) - g).max() / np.abs(g).max()) for h, c in fd.items()}
        report["c"][name] = {"twa": row["twa"], "tws": row["tws"], "step": int(row["step"]),
                             "clearance_mm": float(row["clearance_mm"]), "mu_ineq": s.get("mu_ineq"),
                             "dV_dq": g.tolist(), "fd": fd, "relative_gap": rel}
        print(f"(c) {name} TWA {row['twa']:g} TWS {row['tws']:g} step {int(row['step'])}: dV/dq {np.round(g, 4).tolist()}"
              f" | FD gap (max over the 6, relative) {rel}", flush=True)
    (out / "check.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
