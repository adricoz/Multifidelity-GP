"""Tables of fsi_npllt_check/results.jsonl: each NP-LLT leg against AVL x XFOIL, and AVL against the 25/11 records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LHS = Path(r"C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence\results\lhs_run")
RUN = Path(r"C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa\runs\2026-11-25_1957_ixxv095_rigidcodes_fsi_k10")
rows = [json.loads(l) for l in (LHS / "fsi_npllt_check" / "results.jsonl").open(encoding="utf-8")]
print("rows", len(rows), "errors", sum("error" in r for r in rows), "not converged",
      sum(r.get("fsi_status") != "converged" for r in rows))
C = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]"]
flat = []
for r in rows:
    if "error" in r:
        continue
    d = {k: r[k] for k in ("leg", "twa", "tws", "speed_kt", "n_iter", "tip_deflection_m", "tip_twist_deg", "seconds")}
    for c in C + ["Cpmin [-]"]:
        d["rig " + c[:-4]] = r["rigid"][c]
        d["d " + c[:-4]] = r["fsi"][c] - r["rigid"][c]
    d["clamped"] = max(v["n alpha clamped"] for v in r["clamped"].values())
    flat.append(d)
t = pd.DataFrame(flat)
ref = t[t.leg == "avl_xfoil"].set_index(["twa", "tws"])
pd.set_option("display.width", 250)

# 1. AVL leg against the stored 25/11 values
old = pd.DataFrame([json.loads(l) for l in (RUN / "cpmin_eval" / "results.jsonl").open()]).query(
    "section=='current_section'").set_index(["twa", "tws"])
j = ref.join(old[["tip_deflection_m", "tip_twist_deg"]], rsuffix="_old", how="inner")
print("\nAVL now vs 25/11: max |d defl| %.2e m, max |d twist| %.2e deg" % (
    (j.tip_deflection_m - j.tip_deflection_m_old).abs().max(), (j.tip_twist_deg - j.tip_twist_deg_old).abs().max()))

# 2. each NP-LLT leg against AVL
for leg in ("npllt_xfoil", "npllt_nf"):
    x = t[t.leg == leg].set_index(["twa", "tws"]).loc[ref.index]
    print(f"\n=== {leg} vs avl_xfoil ({len(x)} states), clamped panels max {x.clamped.max():.0f}, iters {x.n_iter.min()}-{x.n_iter.max()}, "
          f"time {x.seconds.median():.1f} s (AVL {ref.seconds.median():.1f} s)")
    for k in ("tip_deflection_m", "tip_twist_deg"):
        ratio = x[k] / ref[k]
        print(f"  {k:18s} ratio NPLLT/AVL: median {ratio.median():.3f}, range [{ratio.min():.3f}, {ratio.max():.3f}]")
    for c in ("Cy", "Cz", "Cmx", "Cx", "Cmz", "Cpmin"):
        if leg == "npllt_nf" and c == "Cpmin":
            continue
        a, b = x["d " + c], ref["d " + c]
        print(f"  FSI-rigid d{c:5s}: NPLLT median {a.median():+.4f}, AVL median {b.median():+.4f}, "
              f"ratio median {(a / b).median():.2f}; rigid {c} NPLLT-AVL median {(x['rig ' + c] - ref['rig ' + c]).median():+.4f} "
              f"(AVL rigid median {ref['rig ' + c].median():+.4f})")
# 3. FSI loss of side force and lift in % of the rigid value, per leg, and its gap to AVL in points
t["loss Cy %"] = 100 * t["d Cy"] / -t["rig Cy"]
t["loss Cz %"] = -100 * t["d Cz"] / t["rig Cz"]
for c in ("loss Cy %", "loss Cz %"):
    p = t.pivot_table(index=["twa", "tws"], columns="leg", values=c)
    for leg in ("npllt_xfoil", "npllt_nf"):
        g = p[leg] - p["avl_xfoil"]
        print(f"{c} {leg}: median {p[leg].median():.2f} (AVL {p['avl_xfoil'].median():.2f}); gap to AVL in points: "
              f"median {g.median():+.2f}, |gap| max {g.abs().max():.2f} at {g.abs().idxmax()}")
# 4. per state, the main numbers
x = t.pivot_table(index=["twa", "tws"], columns="leg", values=["tip_twist_deg", "tip_deflection_m", "loss Cy %"])
print("\n", x.round(3).to_string())
