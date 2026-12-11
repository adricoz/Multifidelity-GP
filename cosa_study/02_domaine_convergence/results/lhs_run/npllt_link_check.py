"""Two checks of chain_derivatives.py that the finite differences of the WHOLE chain cannot separate:

1. the NP-LLT link alone: the cells of the polar tables are moved IN MEMORY along the true direction dP/dz_k (no .xf
   file, no VPP), the code solves again, and centred finite differences with three steps are compared with the
   derivative of the implicit function theorem. If the link is exact, the gap falls as h^2.
2. the noise of the .xf file: the section is written with 8 decimals and bdfoil_v1 refits its Kulfan weights; along
   z0 + s e_k, the refitted weights minus the true ones show what NeuralFoil really sees (a rounding, not smooth in z).
Writes results/npllt_link_check.csv and results/xf_rounding_noise.csv.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/npllt_link_check.py"""
import ctypes
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_derivatives as cd  # noqa: E402
from chain_structure import Chain, kulfan_refit, st  # noqa: E402

STEPS = (1e-2, 1e-3, 1e-4)                      # along dP/dz_k, in score units
SCORES = (0, 3, 6)                              # directions checked
N_NOISE = 21

if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    chain = Chain()
    cd.spy_on_npllt()
    data = st.load(45.0)
    mc2 = pd.read_csv(HERE / "profile_profile_v2_mc2.csv")
    name = mc2["section_file"].iloc[0]
    w0 = np.load(st.EFFORTS / f"{name}.npz")["weights"]
    attitudes = {"node 32 equilibrium": mc2.loc[mc2["node"] == 32, ["cant", "rake", "yaw"]].to_numpy(float)[0],
                 "grid attitude 62 (centre of the box)": np.load(st.EFFORTS / f"{name}.npz")["attitudes"][62]}
    out, sha = chain.run(w0, attitudes["node 32 equilibrium"])
    keys = list(chain.tables(sha))
    polars = [chain.nfp._MEMO[k][0] for k in keys]                                            # noqa: SLF001
    fit = next(f for f in chain.nfp._FITS.values() if f.sha256 == sha)                         # noqa: SLF001
    _, dP_dw = cd.neuralfoil_jacobian(fit.parameters, polars)
    dP_dz = np.einsum("cjak,zk->zcja", dP_dw, data.B_z)

    rows = []
    for label, attitude in attitudes.items():
        for k in SCORES:
            dP = dict(zip(("cl", "cd", "cm"), dP_dz[k]))
            chain.run(w0, attitude)
            base, exact = cd.efforts(dP)
            for h in STEPS:
                sides = []
                for sign in (1, -1):
                    originals = {key: chain.nfp._MEMO[key] for key in keys}                    # noqa: SLF001
                    for j, key in enumerate(keys):
                        polar = originals[key][0]
                        moved = {c: np.asarray(getattr(polar, c), float) + sign * h * dP[c][j] for c in ("cl", "cd", "cm")}
                        chain.nfp._MEMO[key] = (dataclasses.replace(polar, **moved), *originals[key][1:])   # noqa: SLF001
                    try:
                        moved_out, _ = chain.run(w0, attitude)
                    finally:
                        chain.nfp._MEMO.update(originals)                                     # noqa: SLF001
                    sides.append(np.array([moved_out[n] for n in cd.OUTPUTS + ["Cdvisc [-]"]]))
                fd = (sides[0] - sides[1]) / (2 * h)
                for i, n in enumerate(cd.OUTPUTS + ["Cdvisc [-]"]):
                    rows.append({"attitude": label, "score": k, "step": h, "output": n, "exact": exact[i], "fd": fd[i],
                                 "gap": fd[i] - exact[i], "relative_gap": (fd[i] - exact[i]) / max(abs(exact[i]), 1e-300)})
            print(f"{label}, score {k}: largest relative gap by step "
                  + ", ".join(f"{h:g}: {max(abs(r['relative_gap']) for r in rows if r['attitude'] == label and r['score'] == k and r['step'] == h):.1e}"
                              for h in STEPS), flush=True)
    pd.DataFrame(rows).to_csv(st.OUT / "npllt_link_check.csv", index=False)

    # the rounding of the .xf file along z0 + s e_0
    noise = []
    for s in np.linspace(0.0, 1e-2, N_NOISE):
        z = data.scores[0].copy()
        z[0] += s
        w = data.weights[0] + (z - data.scores[0]) @ data.B_z
        refit = kulfan_refit(chain, w)
        noise.append({"s": s, **{f"refit_minus_w{j}": v for j, v in enumerate(refit[0] - w)}, "le_weight": refit[1],
                      "te_thickness_gap": refit[2] - st.TE_THICKNESS})
    noise = pd.DataFrame(noise)
    noise.to_csv(st.OUT / "xf_rounding_noise.csv", index=False)
    gaps = noise[[c for c in noise if c.startswith("refit_minus")]].to_numpy()
    print(f".xf rounding: what NeuralFoil sees minus our weights, along z0 + s e_0: largest {np.abs(gaps).max():.1e}, "
          f"jump between neighbouring s {np.abs(np.diff(gaps, axis=0)).max():.1e}", flush=True)
    sys.stdout.flush()
    os._exit(0)
