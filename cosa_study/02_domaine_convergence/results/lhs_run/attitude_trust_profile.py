"""The trust band with the REAL aero code (NPLLT x NeuralFoil, rigid foil) on the whole COSA profile profile_v2 (48
nodes where MC2 has an equilibrium), against the reference of the study: the whole response surface, equilibrium rule
"fastest" (results/profile_profile_v2_nf_llt_fastest.csv).

Per node, the predicted attitude is the law attitude = a + b alpha0 fitted on the random sections of the profile file
(the test sections left out), and the band is its largest leave-one-out error over them. Per section, the nodes are
solved by rising TWA then TWS; a linear model (4 code runs) is shared by every node whose start falls inside its band.
At the nodes where the VPP has several equilibria (profile_profile_v2_starts.csv), the method also starts from the
extra starts of the rule "fastest" and keeps the fastest. Then the check of attitude_trust_code.py at every node: the
code AT the equilibrium found (1 run), and one pass recentred there.
Writes results/attitude_trust_profile.csv (one row per section and node).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/attitude_trust_profile.py [N_SECTIONS]"""
import ctypes
import os
import sys
import time

import numpy as np
import pandas as pd

import attitude_trust_test as tt
from attitude_trust_code import Code
from attitude_trust_test import st

PROFILE = "profile_v2"
REFERENCE = st.OUT / f"profile_{PROFILE}_nf_llt_fastest.csv"
MC2_FILE = tt.HERE / f"profile_{PROFILE}_mc2.csv"
STARTS_FILE = tt.HERE / f"profile_{PROFILE}_starts.csv"
OUT_FILE = st.OUT / "attitude_trust_profile.csv"


def node_laws(reference, alpha0, excluded):
    """Per node: (a, b) of attitude = a + b alpha0 on the random sections (not the excluded ones), and the band."""
    laws = {}
    for node, d in reference[reference["converged"] == True].groupby("node"):                       # noqa: E712
        d = d[~d["section_file"].isin(excluded)]
        A, y = st.polynomial(alpha0[d["section_file"]].to_numpy()[:, None], 1), d[st.ANGLES].to_numpy()
        leverage = np.einsum("ij,ji->i", A, np.linalg.pinv(A))
        loo = (y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) / (1 - leverage)[:, None]
        laws[node] = (np.linalg.lstsq(A, y, rcond=None)[0], np.abs(loo).max(axis=0), len(d))
    return laws


def run_section(vpp, codes, name, alpha0, laws, nodes, extra):
    code, scores = Code(codes, name), np.load(st.EFFORTS / f"{name}.npz")["scores"]
    centres, rows = [], []
    for _, node in nodes.iterrows():
        vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = float(node["twa"]), float(node["tws"])
        coef, band, n_fit = laws[node["node"]]
        predicted = coef[0] + coef[1] * alpha0[name]
        first = tt.with_attitude(node[tt.SOLVE_VARS].to_numpy(float), predicted)       # MC2's equilibrium, predicted attitude
        runs_before, t0, best = len(code.log), time.perf_counter(), None
        for start in [first, *extra.get(node["node"], [])]:
            try:
                u, ok, _ = tt.trust_band(vpp, scores, code, centres, start, tt.attitude(start), band)
            except RuntimeError as error:                                              # the code failed at an attitude
                print(f"  node {node['node']}: {error}", flush=True)
                continue
            if ok and (best is None or u[0] > best[0]):
                best = u
        runs_d = len(code.log) - runs_before
        row = {"section_file": name, "alpha0": alpha0[name], "node": node["node"], "twa": node["twa"], "tws": node["tws"],
               "weight": node["weight"], "mode": node["mode"], "several_starts": node["node"] in extra, "law_sections": n_fit,
               **{f"band_{a}": v for a, v in zip(st.ANGLES, band)}, "converged": best is not None, "code_runs_d": runs_d}
        if best is not None:
            reached = tt.attitude(best)
            exact = code(reached)                                                       # the check: the code AT the equilibrium
            vpp.set_foil(lambda x, f=exact: np.repeat(f[None, :], len(x), axis=0), scores)
            residual = float(np.linalg.norm(vpp._scaled_residuals(best)))
            centre, f0, jac = min(centres, key=lambda c: np.max(np.abs(reached - c[0])))
            vpp.set_foil(lambda x, f=exact, j=jac, c=reached: f + (x[:, -3:] - c) @ j.T, scores)
            u2, ok2 = tt.solve(vpp, best)
            row.update({"speed": best[0], **dict(zip(st.ANGLES, reached)), "residual_with_exact_efforts": residual,
                        "recentred_converged": ok2, "recentred_speed": u2[0] if ok2 else np.nan,
                        "recentred_move_deg": float(np.abs(tt.attitude(u2) - reached).max()) if ok2 else np.nan})
        row.update({"code_runs_total": len(code.log) - runs_before, "centres_of_section": len(centres), "seconds": time.perf_counter() - t0})
        rows.append(row)
    return rows


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    n_sections = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    reference = pd.read_csv(REFERENCE)
    mc2_name = pd.read_csv(MC2_FILE)["section_file"].iloc[0]
    names = list(reference["section_file"].unique())
    alpha0 = pd.Series(st.alpha0_of(np.array([np.load(st.EFFORTS / f"{n}.npz")["weights"] for n in names])), index=names)
    randoms = alpha0.drop(mc2_name).sort_values()
    quantiles = (np.linspace(0.1, 0.9, n_sections) * (len(randoms) - 1)).round().astype(int)
    chosen = [mc2_name] + list(randoms.iloc[quantiles].index)
    laws = node_laws(reference, alpha0, chosen)
    nodes = pd.read_csv(MC2_FILE)
    nodes = nodes[(nodes["converged"] == True) & nodes["node"].isin(list(laws))].sort_values(["twa", "tws"])          # noqa: E712
    extra = {node: d[[f"u{j}" for j in range(len(tt.SOLVE_VARS))]].to_numpy(float) for node, d in pd.read_csv(STARTS_FILE).groupby("node")}
    cwd = os.getcwd()
    sys.path.insert(0, str(st.ROOT))                                     # the package pipelines of the aero codes
    os.chdir(st.ROOT / "cosa")                                           # the cosa modules are run from their folder
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    codes = FoilCodes(str(st.OUT / "work"), levels=[CODE_LEVELS["nf_llt"][0]])
    vpp = tt.IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(cwd)
    rows = []
    for name in chosen:
        t0 = time.perf_counter()
        rows += run_section(vpp, codes, name, alpha0, laws, nodes, extra)
        done = pd.DataFrame(rows)
        done.to_csv(OUT_FILE, index=False)
        mine = done[done["section_file"] == name]
        print(f"{name} (alpha0 {alpha0[name]:.2f}): {int(mine['converged'].sum())}/{len(mine)} nodes, {int(mine['code_runs_total'].sum())} code runs "
              f"({int(mine['code_runs_d'].sum())} for the linear models, {int(mine['centres_of_section'].max())} centres), "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    print("done", flush=True)
