"""
Cross-validation of the sections of a finished run, each with ITS OWN iterative FSI of bdfoil_v1 (Adrian 26/11,
plan B: "programme le"). The profile analysis of a run solves every section with the FSI model of the run's best
section scaled by the Ixx ratio (src/bdfoil_fsi.BdfoilFSI); here, per section of the run (best, start, compared):
  1. its VPP states on the profile (results/profile_<profile>.csv of the run);
  2. bdfoil_v1 rigid + iterative FSI at those states, true speed (BdfoilRunner): its own FSI model, and its cavitation
     margins (sigma + Cpmin p20, XFOIL, FSI);
  3. the VPP again on every node of the profile with the run's final surrogate and that FSI model (robust_solve);
  4. E[V] per mode over the nodes solved for every section, and the cavitation margins per mode.
Output: results/crossval_<profile>.json and CROSSVAL_<profile>.md (French) in the run folder.

Run (.venv-mds): python scripts/crossval_own_fsi.py <run> [profile json, default profiles/profile_v2_nomanual.json]
                 [workers, default 6]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VPP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPP_DIR / "scripts"))
from profile_analysis import (_ScratchFolder, load_surrogate, robust_solve, run_sections,  # noqa: E402
                              stiffness_ratios)
from src.bdfoil_fsi import BdfoilFSI, BdfoilRunner, cavitation  # noqa: E402
from src.operating_profile import OperatingProfile  # noqa: E402
from src.section_pca import SectionPCA  # noqa: E402
from src.vpp_optimize import VPPPool  # noqa: E402

GROUP = {"upwind": "près", "downwind": "portant", "downwind_tail": "portant"}


def main():
    root = Path(sys.argv[1]).resolve()
    profile_path = sys.argv[2] if len(sys.argv) > 2 else "profiles/profile_v2_nomanual.json"
    profile = OperatingProfile.from_json(VPP_DIR / profile_path)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    pca = SectionPCA.load(root / "data" / "pca.json")
    surrogate = load_surrogate(root)
    sections = run_sections(root, config, pca)
    names = list(sections)
    scores = np.array([sections[n] for n in names])
    ratios = stiffness_ratios(config, pca, scores)
    nodes = profile.nodes()
    conditions = [(n["twa"], n["tws"]) for n in nodes]
    table = pd.read_csv(root / "results" / f"profile_{profile.name}.csv")
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    if config.get("xtr"):                      # the transition of the run, in the worker processes
        os.environ["VPP_FOIL_XTR"] = ",".join(str(v) for v in config["xtr"])
    if config.get("no_xtr_fallback"):
        os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"
    runner = BdfoilRunner(root / "data" / "bdfoil_crossval", n_workers=workers)
    pool = VPPPool(_ScratchFolder(), workers, {"foil": "CFoilFSI", "with_hvol": False, "fsi": True,
                                         "solver": config.get("vpp_solver", "engine")})
    out = {}
    for name, sc, ratio in zip(names, scores, ratios):
        rows = table[table["section"] == name]
        states = [{"success": bool(r.success), "speed": r.speed_kt, "Cant_Eff": r.cant_eff, "Rake_Eff": r.rake_eff,
                   "Yaw_Eff": r.yaw_eff} for r in rows.itertuples()]
        results = runner.evaluate(pca.decode(sc[None])[0], states)
        try:
            fsi = BdfoilFSI(results, anchor_ratio=float(ratio), anchor_scores=sc)
        except ValueError as error:
            out[name] = {"error": str(error)}
            continue
        pool.publish(surrogate, fsi)
        solved = robust_solve(pool, [sc], [ratio], conditions)[0]
        cav = {}
        for mode in ("près", "portant"):
            sel = [res for res, r in zip(results, rows.itertuples()) if GROUP.get(r.mode) == mode]
            cav[mode] = cavitation(sel, 0.0)
        out[name] = {"speeds": [s["speed"] if s["success"] else None for s in solved],
                     "modes": [n["mode"] for n in nodes], "weights": [n["weight"] for n in nodes],
                     "cavitation": cav, "fsi_states": fsi.n_states}
        print(name, "done", flush=True)
    runner.close()
    pool.close()
    ok = [n for n in names if "speeds" in out[n]]
    common = np.array([all(out[n]["speeds"][j] is not None for n in ok) for j in range(len(nodes))])
    lines = [f"# Validation croisée, FSI propre de chaque section ({profile.name})", "",
             f"Run `{root.name}`. Chaque section : bdfoil_v1 rigide + FSI itérative à ses états VPP (vraie vitesse), "
             "son propre modèle FSI, puis le VPP de nouveau sur tous les nœuds avec le surrogate final du run. "
             f"Moyennes sur les {int(common.sum())} nœuds résolus pour toutes les sections.", "",
             "| section | E[V] près | E[V] portant | E[V] tout | marge cavitation p20 près / portant |", "|---|---|---|---|---|"]
    for n in ok:
        v = np.array([s if s is not None else np.nan for s in out[n]["speeds"]])
        w = np.array(out[n]["weights"])
        g = np.array([GROUP.get(m, "") for m in out[n]["modes"]])
        mean = {}
        for label, sel in (("près", g == "près"), ("portant", g == "portant"), ("tout", np.ones(len(g), bool))):
            m = sel & common
            mean[label] = float(np.sum(w[m] * v[m]) / np.sum(w[m])) if m.any() else np.nan
        out[n]["mean"] = mean
        c = out[n]["cavitation"]
        lines.append(f"| {n} | {mean['près']:.3f} | {mean['portant']:.3f} | {mean['tout']:.3f} | "
                     f"{c['près']['worst_margin_p20']:+.2f} / {c['portant']['worst_margin_p20']:+.2f} |")
    (root / "results" / f"crossval_{profile.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (root / f"CROSSVAL_{profile.name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", root / f"CROSSVAL_{profile.name}.md")


if __name__ == "__main__":
    main()
