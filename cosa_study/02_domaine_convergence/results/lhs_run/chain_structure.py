"""Structure of the chain NPLLT x NeuralFoil (rigid foil), for chaine_invariance_derivees.ipynb, parts 1 and 2.

Part 1, the links: the alpha grid and the Reynolds nodes of the polar tables, their monotone CL branch, the panels of
the lifting line, and the Kulfan refit bdfoil_v1 makes of our section (it reads a .xf file, not our weights): its gap
to our weights and whether it is linear.
Part 2, the invariance: the section enters the efforts ONLY through its polar tables (bdfoil_v1 THEORY.md §4.6-4.7,
§5.3, §7.6). At MC2's equilibrium attitude of each node of profile_v2 (the nodes with one equilibrium), the cells of
the tables that the computation reads: CL at (alpha, Re) of every panel (NP-LLT, at_alpha), CD and CM at (cl, Re) of
every strip (post-processing, lookup). Then, at one node, a cell is changed in the tables in memory and the efforts
recomputed: a cell that is not read must leave them unchanged to the bit; a cell that is read must change them.
Writes results/chain_tables.json (part 1), results/chain_used_cells.csv and results/chain_invariance_tests.csv.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/chain_structure.py"""
import ctypes
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402

PROFILE = "profile_v2"
MC2_FILE = HERE / f"profile_{PROFILE}_mc2.csv"
STARTS_FILE = HERE / f"profile_{PROFILE}_starts.csv"          # the nodes with several equilibria: left out (VPP aberration)
TEST_NODE_RANK = 0.5                                           # the perturbation tests at the median node (by TWA, TWS)
OUTPUT_KEYS = ["Cx [-]", "Cy [-]", "Cz [-]", "Cmx [-]", "Cmy [-]", "Cmz [-]", "Cdvisc [-]"]   # cosa's BDFOIL_NAMES + viscous drag


class Chain:
    """The chain of the study (cosa FoilCodes, level 1 = NPLLT x NeuralFoil), one call = one attitude, with the strips."""

    def __init__(self):
        sys.path[:0] = [str(st.ROOT), str(st.ROOT / "cosa")]
        cwd = os.getcwd()
        os.chdir(st.ROOT / "cosa")
        from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
        self.codes = FoilCodes(str(st.OUT / "work"), levels=[CODE_LEVELS["nf_llt"][0]])
        os.chdir(cwd)
        self.backend = self.codes.simulator.backends[0]
        from bdfoil_v1 import neuralfoil_polars, polartable  # noqa: PLC0415
        self.nfp, self.pt = neuralfoil_polars, polartable

    def run(self, weights, attitude):
        """Raw bdfoil_v1 coefficients and the strips (s, cl, Re, alpha of the panels) at one attitude (cant, rake, yaw)."""
        from pipelines.bdtoolbox_foil.geometry import write_xf  # noqa: PLC0415
        from pipelines.bdtoolbox_foil.planform import write_planform_csv  # noqa: PLC0415
        section = self.codes.section(weights)
        with tempfile.TemporaryDirectory(prefix="chain_") as tmp:
            xf = write_xf(section, Path(tmp))
            csv = write_planform_csv(self.codes.simulator.stations, xf.name, Path(tmp) / "planform.csv")
            out = self.backend.evaluate_planform(csv, Path(tmp), with_strips=True,
                                                 attitude=dict(zip(("cant", "rake", "yaw"), map(float, attitude)), sink=0.0))
            sha = hashlib.sha256(xf.read_bytes()).hexdigest()
        return out, sha

    def tables(self, sha):
        """{memo key: Polar} of the section in bdfoil_v1's NeuralFoil memo, by increasing Re node."""
        keys = sorted((k for k in self.nfp._MEMO if k[0] == sha), key=lambda k: k[2])          # noqa: SLF001
        return {k: self.nfp._MEMO[k][0] for k in keys}                                          # noqa: SLF001


def used_cells(polars, strips):
    """The table cells read at one attitude: (Re node index, alpha index, column) -> number of panels reading it."""
    nodes = np.array([p.spec.re for p in polars])
    re, alpha, cl = (np.asarray(strips[k], float) for k in ("Re", "alpha_deg", "cl"))
    k, w, _ = _ln_re(nodes, re)
    cells = {}
    for j, polar in enumerate(polars):
        weight = np.where(k == j, 1 - w, 0.0) + np.where(k + 1 == j, w, 0.0) if len(nodes) > 1 else np.ones(re.size)
        used = weight > 0
        if not used.any():
            continue
        branch = _branch(polar)
        lo = branch.start
        ap, cp = np.asarray(polar.alpha)[branch], np.asarray(polar.cl)[branch]
        for a in alpha[used]:                                   # NP-LLT: CL at alpha (at_alpha), the two ends of the segment
            if a < ap[0] or a > ap[-1]:
                continue                                        # frozen: the branch end only
            m = int(np.clip(np.searchsorted(ap, a, side="right") - 1, 0, ap.size - 2))
            for i in (lo + m, lo + m + 1):
                cells[(j, i, "cl")] = cells.get((j, i, "cl"), 0) + 1
        for c in cl[used]:                                      # post-processing: CD and CM at cl (lookup)
            m = int(np.clip(np.searchsorted(cp, c, side="right") - 1, 0, cp.size - 2))
            for i in (lo + m, lo + m + 1):
                for column in ("cl", "cd", "cm"):               # the CL column positions the read too
                    cells[(j, i, column)] = cells.get((j, i, column), 0) + 1
    return cells


def _ln_re(nodes, re):
    from bdfoil_v1.polartable import _ln_re_weights  # noqa: PLC0415
    return _ln_re_weights(nodes, re)


def _branch(polar):
    from bdfoil_v1.polartable import _branch as branch  # noqa: PLC0415
    return branch(polar)


def kulfan_refit(chain, weights):
    """The Kulfan parameters bdfoil_v1 refits from the .xf of our section (what NeuralFoil sees)."""
    from bdfoil_v1.model import SectionRef  # noqa: PLC0415
    from pipelines.bdtoolbox_foil.geometry import write_xf  # noqa: PLC0415
    with tempfile.TemporaryDirectory(prefix="refit_") as tmp:
        xf = write_xf(chain.codes.section(weights), Path(tmp))
        fit = chain.nfp.kulfan_fit(SectionRef(path=xf.resolve(), sha256=hashlib.sha256(xf.read_bytes()).hexdigest()))
    p = fit.parameters
    return np.r_[p["upper_weights"], p["lower_weights"]], float(p["leading_edge_weight"]), float(p["TE_thickness"]), fit.shape_gap


def perturbed(chain, weights, attitude, sha, key, index, column, delta):
    """The raw coefficients with one table cell changed by delta (then restored)."""
    original = chain.nfp._MEMO[key]                                                            # noqa: SLF001
    values = np.array(getattr(original[0], column), dtype=float)
    values[index] += delta
    chain.nfp._MEMO[key] = (dataclasses.replace(original[0], **{column: values}), *original[1:])   # noqa: SLF001
    try:
        out, _ = chain.run(weights, attitude)
    finally:
        chain.nfp._MEMO[key] = original                                                        # noqa: SLF001
    return out


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    chain = Chain()
    mc2 = pd.read_csv(MC2_FILE)
    name = mc2["section_file"].iloc[0]
    weights = np.load(st.EFFORTS / f"{name}.npz")["weights"]
    several = set(pd.read_csv(STARTS_FILE)["node"])
    nodes = mc2[(mc2["converged"] == True) & ~mc2["node"].isin(several)].sort_values(["twa", "tws"]).reset_index(drop=True)  # noqa: E712

    # --- part 2: the cells read at every node
    rows, sha = [], None
    for _, node in nodes.iterrows():
        out, sha = chain.run(weights, node[["cant", "rake", "yaw"]].to_numpy(float))
        polars = list(chain.tables(sha).values())
        for (j, i, column), n in used_cells(polars, out["strips"]).items():
            rows.append({"node": node["node"], "twa": node["twa"], "tws": node["tws"], "re_node": j, "re": polars[j].spec.re,
                         "alpha_index": i, "alpha": float(polars[j].alpha[i]), "column": column, "panels": n})
    cells = pd.DataFrame(rows)
    cells.to_csv(st.OUT / "chain_used_cells.csv", index=False)

    # --- part 1: the tables and the refit
    tables = chain.tables(sha)
    polars = list(tables.values())
    w1, w2 = weights, np.load(st.EFFORTS / f"{pd.read_csv(st.OUT / 'profile_profile_v2_nf_llt_fastest.csv')['section_file'].iloc[-1]}.npz")["weights"]
    fits = {label: kulfan_refit(chain, w) for label, w in (("MC2", w1), ("other", w2), ("mean", (w1 + w2) / 2))}
    linear_gap = np.abs(fits["mean"][0] - (fits["MC2"][0] + fits["other"][0]) / 2).max()
    info = {"alpha_grid": [float(polars[0].spec.alpha[0]), float(polars[0].spec.alpha[1]), float(polars[0].spec.alpha[2])],
            "re_nodes": [float(p.spec.re) for p in polars],
            "branch": [[float(p.alpha[_branch(p)][0]), float(p.alpha[_branch(p)][-1])] for p in polars],
            "n_alpha": [int(len(p.alpha)) for p in polars], "n_panels": int(len(out["strips"]["alpha_deg"])),
            "panel_re": [float(np.min(out["strips"]["Re"])), float(np.max(out["strips"]["Re"]))],
            "min_confidence_of_the_chain": float(chain.backend.case["polars"].get("min_confidence", chain.nfp.MIN_CONFIDENCE)),
            "refit": {label: {"gap_to_our_weights": float(np.abs(f[0] - w).max()), "leading_edge_weight": f[1],
                              "te_thickness": f[2], "shape_gap_chords": f[3]}
                      for (label, f), w in zip(fits.items(), (w1, w2, (w1 + w2) / 2))},
            "refit_linearity_gap": float(linear_gap)}
    (st.OUT / "chain_tables.json").write_text(json.dumps(info, indent=1))

    # --- part 2: the perturbation tests at one node
    node = nodes.iloc[int(TEST_NODE_RANK * (len(nodes) - 1))]
    attitude = node[["cant", "rake", "yaw"]].to_numpy(float)
    base, _ = chain.run(weights, attitude)
    here = cells[cells["node"] == node["node"]]
    j = int(here["re_node"].mode()[0])                                          # the Re node most read
    key = list(tables)[j]
    polar = tables[key]
    branch = _branch(polar)
    read = {c: set(here[(here["re_node"] == j) & (here["column"] == c)]["alpha_index"]) for c in ("cl", "cd", "cm")}
    inside = [i for i in range(branch.start + 1, branch.stop - 1)]
    unread = {c: [i for i in inside if i not in read[c] and i not in read["cl"]] for c in ("cl", "cd", "cm")}
    gaps = np.diff(np.asarray(polar.cl))
    tests = []

    def test(label, index, column, delta, expect):
        out = perturbed(chain, weights, attitude, sha, key, index, column, delta)
        change = np.array([out[k] - base[k] for k in OUTPUT_KEYS])
        tests.append({"test": label, "column": column, "alpha": float(polar.alpha[index]), "delta": delta, "expected": expect,
                      "bit_identical": bool(all(out[k] == base[k] for k in OUTPUT_KEYS)),
                      **{f"change {k}": v for k, v in zip(OUTPUT_KEYS, change)}})

    far = lambda c: min(unread[c], key=lambda i: -min(abs(i - r) for r in read["cl"]))  # the unread cell farthest from the read ones
    small = 0.1 * float(np.min(gaps[branch.start:branch.stop - 1]))                 # keeps CL increasing on the branch
    test("cell NOT read: CL", far("cl"), "cl", small, "unchanged")
    test("cell NOT read: CD", far("cd"), "cd", 1e-4, "unchanged")
    test("cell NOT read: CM", far("cm"), "cm", 1e-3, "unchanged")
    i_cl = max(read["cl"], key=lambda i: here[(here["re_node"] == j) & (here["alpha_index"] == i) & (here["column"] == "cl")]["panels"].sum())
    test("cell read: CL", i_cl, "cl", small, "changed")
    i_cd = sorted(read["cd"])[len(read["cd"]) // 2]
    test("cell read: CD, step h", i_cd, "cd", 1e-4, "changed")
    test("cell read: CD, step 2h", i_cd, "cd", 2e-4, "changed, twice the change of h (CD enters linearly)")
    pd.DataFrame(tests).assign(node=node["node"], twa=node["twa"], tws=node["tws"], re_node=float(polar.spec.re)).to_csv(
        st.OUT / "chain_invariance_tests.csv", index=False)
    print(f"{len(nodes)} nodes, {len(cells)} (node, cell) rows; tests at node {node['node']}:", flush=True)
    print(pd.DataFrame(tests)[["test", "alpha", "bit_identical", "change Cx [-]", "change Cy [-]", "change Cz [-]"]].to_string(), flush=True)
