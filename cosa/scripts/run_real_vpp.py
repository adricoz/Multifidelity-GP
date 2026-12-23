"""
First real run (2026-10-22): search of the C-foil section that maximizes the mean boat speed of
the Intens SY (MDS VPP, branch new_master), with the VPP-targeted sequential co-kriging of the
torsor, levels NPLLT x NeuralFoil (1) and AVL x XFOIL (2) (src/vpp_optimize.py).

Stages (everything goes to runs/<date>_<name>/, see src/run_dir.py):
  1. family and PCA: KulfanBoxFamily of Dim-Reduction/experiments.ipynb (no crossing, NeuralFoil
     confident), PCA on 4000 sections, k modes (search space: the decoded sections are exact,
     the truncation only restricts the search, README of the run);
  2. start design: nested, n_low LF and n_high HF, codes in parallel worker processes;
  3. the loop (VPPSectionOptimizer) until the wall-clock limit;
  4. validation: AVL x XFOIL and NPLLT at the VPP states of the final incumbent and of the mean
     section (start point of the search);
  5. results/*.csv|json (and results/surrogate.pkl, the final surrogate), figures
     (scripts/real_run_figures.py);
  6. with --profile: behaviour of the validated sections on each operating profile
     (scripts/profile_analysis.py).

Run (MDS environment), check the load of the machine first:
    ..\\.venv-mds\\Scripts\\python scripts\\run_real_vpp.py --name real_1h --time-limit-min 42
    ..\\.venv-mds\\Scripts\\python scripts\\run_real_vpp.py --name smoke --smoke     # ~6 min check
Third run (HF = NPLLT x XFOIL, flexible foil, parallel batches on 32 logical cores):
    ... run_real_vpp.py --name real_npllt_xfoil_fsi --box current --box-scale 0.5
        --hf npllt_xfoil --hf-cost 2 --fsi --batch 16 --workers 28 --vpp-workers 30
        --compare runs/2026-10-22_1131_real_1h30_current_box/results/best_section.json
Since 2026-10-27 (CHANGEMENTS_2026-10-27.md): convergence of a region and restarts, robust
sensitivities, a minimum gain for the trust-region rule:
    ... --converge 10 0.01 --restarts 2 --min-gain 0.002 --sensitivity-median 3
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np  # noqa: E402

VPP_DIR = Path(__file__).resolve().parents[1]
for path in (VPP_DIR, VPP_DIR.parent / "mfego"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
# pylint: disable=wrong-import-position
from src.meta_foil import confident  # noqa: E402
from src.run_dir import RunDir  # noqa: E402
from src.section_pca import (CFoilFamily, KulfanBoxFamily, SectionPCA,  # noqa: E402
                             notebook_bounds, section_ixx)
from src.section_domain import load_search_space  # noqa: E402
from src import foil_codes  # noqa: E402
from src.foil_codes import CODE_LEVELS  # noqa: E402
from src.operating_profile import OperatingProfile  # noqa: E402
from src.vpp_coupling import FSICorrection, IntensSYVPP  # noqa: E402
from src.vpp_optimize import (OUTPUT_NAMES, CodeRunner, RealFoilProblem,  # noqa: E402
                              VPPPool, VPPSectionOptimizer, start_design, validate)

CONDITIONS = [(45.0, 12.0), (45.0, 16.0), (60.0, 16.0), (75.0, 16.0), (90.0, 14.0)]


def make_parser() -> argparse.ArgumentParser:
    """The options of a run (tests/test_loop_v2.py reads the defaults)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="real_1h")
    parser.add_argument("--k", type=int, default=10, help="number of PCA modes of the section")
    parser.add_argument("--n-low", type=int, default=120,
                        help="2 levels: points of the start design at level 1 (see --n-design)")
    parser.add_argument("--n-high", type=int, default=30,
                        help="2 levels: points of the start design at level 2 (see --n-design)")
    # 2026-10-27: any number of fidelity levels
    parser.add_argument("--levels", nargs="+", choices=sorted(CODE_LEVELS), default=None,
                        help="fidelity levels, cheapest first, the last one being the reference "
                             "the VPP uses (src/foil_codes.CODE_LEVELS), e.g. nf_llt xfoil_llt "
                             "avl; default: nf_llt and the --hf code")
    parser.add_argument("--n-design", type=int, nargs="+", default=None,
                        help="points of the nested start design at each level (default: --n-low "
                             "--n-high with 2 levels)")
    parser.add_argument("--costs", type=float, nargs="+", default=None,
                        help="cost of a run at each level for the criterion (default: 1 and "
                             "--hf-cost with 2 levels)")
    parser.add_argument("--validate-with", nargs="*", choices=sorted(CODE_LEVELS), default=None,
                        help="codes run at the validation only, outside the surrogate (default: "
                             "avl when it is not a level)")
    parser.add_argument("--time-limit-min", type=float, default=42.0,
                        help="the loop stops at this time since the start of the run")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the chain")
    parser.add_argument("--box", choices=("dimred", "current"), default="dimred",
                        help="dimred: the box of the notebook; current: a box of the notebook "
                             "widths x box-scale centred on the current C-foil section, with "
                             "Ixx >= Ixx of the current section (second run, 2026-10-22)")
    parser.add_argument("--box-scale", type=float, default=1.0)
    # third run (2026-10-22): HF = NPLLT x XFOIL, flexible foil, parallel batches
    parser.add_argument("--hf", choices=("avl", "npllt_xfoil"), default="avl",
                        help="high fidelity: AVL x XFOIL (runs 1-2) or NPLLT x XFOIL (AVL is then "
                             "a validation level)")
    parser.add_argument("--hf-cost", type=float, default=6.0,
                        help="cost of an HF run for the criterion, LF = 1 (module docstring of "
                             "src/vpp_optimize.py)")
    parser.add_argument("--fsi", action="store_true",
                        help="flexible foil: deformation correction of the production FSI RS "
                             "(vpp_coupling.FSICorrection), scaled by Ixx(current) / Ixx")
    # 2026-11-26 (plan B): the FSI of bdfoil_v1 and the XFOIL cavitation check (src/bdfoil_fsi.py)
    parser.add_argument("--fsi-model", choices=("rs", "bdfoil"), default="rs",
                        help="with --fsi: the production FSI RS (rs) or the iterative FSI of bdfoil_v1 "
                             "at the states of the incumbent, refreshed at every new incumbent (bdfoil)")
    parser.add_argument("--fsi-workers", type=int, default=4,
                        help="processes of the bdfoil_v1 FSI runs (--fsi-model bdfoil)")
    parser.add_argument("--cavitation-margin", type=float, default=None,
                        help="with --fsi-model bdfoil: a new incumbent needs sigma + Cpmin (XFOIL, FSI, "
                             "true speed, 20th percentile over the strips) >= this at every state")
    parser.add_argument("--batch", type=int, default=1, help="choices per batch (1 = sequential)")
    parser.add_argument("--vpp-solver", choices=("engine", "casadi"), default="engine",
                        help="who evaluates the boat in a VPP solve: the MDS engine, or the CasADi "
                             "function of mds.sym (same equilibria, faster; MDS with coef_offset)")
    # 2026-12-17: the new VPP of MDS (SymSolver, exact sensitivities) on a surface per section
    parser.add_argument("--vpp", choices=("old", "exact"), default="old",
                        help="old: IntensSYVPP (SLSQP, finite-difference sensitivities); exact: MDS "
                             "SymSolver on a Chebyshev surface of the model per section (src/vpp_exact.py; "
                             "without --fsi: RIGID foil, speed degree 0; --vpp-solver and the guesses "
                             "are then unused)")
    parser.add_argument("--vpp-degree", type=int, nargs=2, default=[10, 2], metavar=("ANGLES", "SPEED"),
                        help="with --vpp exact: degree of the section surface on cant, rake, yaw and in speed")
    parser.add_argument("--vpp-workers", type=int, default=0,
                        help="processes for the VPP solves (0 = in the main process)")
    parser.add_argument("--compare", nargs="*", default=[],
                        help="best_section.json of earlier runs, validated at the end as well")
    parser.add_argument("--profile", nargs="*", default=[],
                        help="operating profiles (JSON, src/operating_profile.py): behaviour of the "
                             "validated sections on each distribution, at the end of the run "
                             "(scripts/profile_analysis.py)")
    # 2026-10-23: the search on an operating profile, a screening seed per run, a local search
    parser.add_argument("--search-profile", default=None,
                        help="operating profile (JSON) whose nodes and probabilities replace the 5 "
                             "conditions of equal weight IN THE SEARCH")
    parser.add_argument("--screen-seed", type=int, default=None,
                        help="seed of the screened sections (default: drawn at random, written "
                             "in config.json)")
    parser.add_argument("--local-fraction", type=float, default=0.0,
                        help="share of the screened sections drawn around the incumbent (trust "
                             "region); 0 = no local search")
    parser.add_argument("--radius", type=float, default=1.0,
                        help="initial trust-region radius, whitened PCA scores")
    parser.add_argument("--max-refit-size", type=int, default=None,
                        help="hyperparameters frozen above this design size (long runs)")
    # 2026-10-27: convergence of a region of the search, restarts, robust sensitivities
    parser.add_argument("--converge", type=float, nargs=2, default=None,
                        metavar=("WINDOW", "TOL_KT"),
                        help="a region has converged when its last WINDOW updates gained less "
                             "than TOL_KT in all (e.g. 10 0.01); default: no test")
    parser.add_argument("--restarts", type=int, default=0,
                        help="new regions after a converged one (needs --converge); the loop "
                             "stops when the last one has converged")
    parser.add_argument("--restart-distance", type=float, default=2.0,
                        help="a new region starts at least this far from every optimum found "
                             "(whitened PCA scores)")
    parser.add_argument("--min-gain", type=float, default=0.0,
                        help="a change of incumbent gaining less [kt] counts as kept for the "
                             "trust-region radius")
    parser.add_argument("--sensitivity-median", type=int, default=1,
                        help="sensitivities = median of this many last evaluations")
    # 2026-10-30: start of the search chosen by the user (site cosa/site)
    parser.add_argument("--start-section", default=None, metavar="BEST_SECTION_JSON",
                        help="best_section.json of an earlier run: its section is the start of the "
                             "search, encoded on the PCA of this run (when it is not admissible in "
                             "this family, the admissible sample closest to it is used). Default: "
                             "the current C-foil section with --box current, the mean section "
                             "with --box dimred")
    # 2026-11-05: convex section domain (src/section_domain.py), k modes through the current
    # section, a box of the scores, the constraints (Ixx / v included) checked at screening
    parser.add_argument("--search-box", default=None, metavar="PCA_RUN",
                        help="run folder of scripts/build_section_pca.py + build_search_box.py: "
                             "PCA, domain and box of the search (replaces --box)")
    parser.add_argument("--search-box-name", default="C_envelope",
                        help="box of data/search_box_k<k>.json (C_envelope, A_scaled, ...)")
    # 2026-12-18: definition of v and factor of the Ixx / v constraint, overriding the folder's
    parser.add_argument("--ixx-v-rule", choices=("half_thickness", "neutral_fibre"), default=None,
                        help="with --search-box: v of Ixx / v, t_max / 2 or the farthest fibre from "
                             "the neutral axis (default: the folder's domain.json, half_thickness)")
    parser.add_argument("--ixx-v-factor", type=float, default=None,
                        help="with --search-box: Ixx / v >= this factor x that of the current section, "
                             "with the rule used (default: the folder's domain.json)")
    # 2026-11-11: 3D CFD as an asynchronous top level (src/cfd_queue.py, served by
    # scripts/cfd_level.py serve on the GPU)
    parser.add_argument("--cfd-queue", action="store_true",
                        help="one more level above --levels, the 3D CFD points of <run>/cfd (requests "
                             "written by the loop, results by scripts/cfd_level.py serve)")
    parser.add_argument("--cfd-cost", type=float, default=240.0,
                        help="cost of a CFD point in the units of --costs")
    parser.add_argument("--cfd-start-yaw", type=float, default=-1.0,
                        help="yaw [deg] of the first CFD point (the start section; MC2: median yaw of "
                             "its VPP states in the xtr 3 %% run of 2026-11-09)")
    # 2026-11-09: forced transition of the XFOIL and NeuralFoil polars (default 0.1 = 10 % chord)
    parser.add_argument("--xtr", type=float, nargs="+", default=None, metavar="XTR",
                        help="forced transition, fraction of the chord: one value (both sides) or "
                             "upper lower; default: src/foil_codes.FLOW (0.1 0.1)")
    parser.add_argument("--polar-timeout", type=float, default=None,
                        help="timeout of one XFOIL polar [s] (default 120, src/foil_codes.LEVELS); "
                             "with xtr 0.01 XFOIL hangs on some sweeps, the rows done are kept, a "
                             "shorter timeout gives the same polar sooner (test of 2026-11-09)")
    parser.add_argument("--no-xtr-fallback", action="store_true",
                        help="no rerun at xtr 5 %% of the XFOIL runs that fail at a forward transition "
                             "(src/foil_codes.XTR_FALLBACK, on by default since 2026-11-12)")
    # 2026-12-18 (cosa_study/01_ameliorations_cosa/note_classement_exploration.md), all off by default
    parser.add_argument("--reevaluate-every", type=int, default=0, metavar="N",
                        help="every N updates, the best archived sections by the screening score are solved "
                             "again with the trio and compete (0 = off)")
    parser.add_argument("--n-reevaluated", type=int, default=3, metavar="M",
                        help="archived sections re-solved at each re-evaluation")
    parser.add_argument("--n-gradient", type=int, default=0, metavar="G",
                        help="sections along the gradient of the predicted gain added to each screening "
                             "(0 = off)")
    parser.add_argument("--recheck-last", action="store_true",
                        help="record only: each update solves again the sections of the previous update with "
                             "its model, gains then and now in updates.json")
    # 2026-12-18, lot C of cosa_study/01_ameliorations_cosa/plan_boucle_v2.md, off by default
    parser.add_argument("--hf-by-section", action="store_true",
                        help="high-level failures handled per section: one probe per new section first, the "
                             "other high-level runs of a section only if it succeeded, a failed section never "
                             "asked again at the high level (src/vpp_optimize.VPPSectionOptimizer.run_by_section)")
    # 2026-12-19, lot E of cosa_study/01_ameliorations_cosa/plan_boucle_v2.md: the loop v2 (src/loop_v2.py), opt-in
    parser.add_argument("--loop", choices=("v1", "v2"), default="v1",
                        help="v1: the loop of src/vpp_optimize.VPPSectionOptimizer; v2: an EGO over the sections "
                             "(src/loop_v2.LoopV2; needs --vpp exact, rigid foil; --reevaluate-every and "
                             "--n-reevaluated are then its archive settings, default 5 and 3)")
    parser.add_argument("--n-near-pool", type=int, default=128, help="v2: near candidates (Sobol in the ball)")
    parser.add_argument("--n-far-pool", type=int, default=64, help="v2: far candidates per iteration")
    parser.add_argument("--n-near-eval", type=int, default=6, help="v2: near sections evaluated per iteration")
    parser.add_argument("--n-far-eval", type=int, default=3, help="v2: far sections evaluated per iteration")
    parser.add_argument("--max-iterations", type=int, default=None, help="v2: iterations at most (with the time)")
    parser.add_argument("--far-source", choices=("correction", "prior"), default="correction",
                        help="v2: correlation lengths of 'far' (src/section_speed.effort_lengthscales)")
    parser.add_argument("--far-method", choices=("min", "geomean"), default="min",
                        help="v2: one length per score from the 6 efforts (src/section_speed.section_lengthscales)")
    parser.add_argument("--far-scan", type=int, default=4096,
                        help="v2: admissible Sobol sections scanned per iteration for the far candidates")
    parser.add_argument("--fp-max-iter", type=int, default=10, help="v2: rounds of codes of a fixed point at most")
    # 2026-12-23: a code-time budget, so that runs side by side are compared on their codes, not on the wall clock
    parser.add_argument("--budget-s", type=float, default=None,
                        help="v2: the loop stops once the cumulated CODE time (every level, start design included) "
                             "reaches this [s]; --time-limit-min stays as a safety")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.no_xtr_fallback:
        foil_codes.XTR_FALLBACK = None                   # this process
        os.environ[foil_codes.XTR_FALLBACK_ENV] = "off"  # the worker processes
    if args.xtr is not None:
        if len(args.xtr) not in (1, 2):
            parser.error("--xtr needs 1 or 2 values")
        xtr = [args.xtr[0], args.xtr[-1]]
        foil_codes.FLOW["xtr"] = xtr                     # this process (FoilCodes default flow)
        os.environ[foil_codes.XTR_ENV] = ",".join(str(v) for v in xtr)   # the worker processes
    args.xtr = list(foil_codes.FLOW["xtr"])
    if args.restarts and args.converge is None:
        parser.error("--restarts needs --converge")
    if args.loop == "v2":
        if args.vpp != "exact" or args.fsi or args.cfd_queue:
            parser.error("--loop v2 needs --vpp exact, a rigid foil (no --fsi) and no --cfd-queue")
        if args.converge is not None or args.restarts:
            parser.error("--loop v2 has no convergence test and no restart (only the budget stops it)")
    elif args.budget_s is not None:
        parser.error("--budget-s needs --loop v2")
        if args.reevaluate_every == 0:
            args.reevaluate_every = 5                    # its archive is on by default (plan_boucle_v2.md)
    if (args.ixx_v_rule or args.ixx_v_factor is not None) and not args.search_box:
        parser.error("--ixx-v-rule and --ixx-v-factor need --search-box")
    search_space = None
    if args.search_box:                  # loaded here: config.json records the rule and factor used
        search_space = load_search_space(Path(args.search_box), args.k, args.search_box_name,
                                         args.ixx_v_rule, args.ixx_v_factor)
        args.ixx_v_rule = search_space[0].domain.ixx_v_rule
        args.ixx_v_factor = search_space[0].domain.ixx_v_factor
    if args.fsi_model == "bdfoil" and not args.fsi:
        parser.error("--fsi-model bdfoil needs --fsi")
    if args.cavitation_margin is not None and args.fsi_model != "bdfoil":
        parser.error("--cavitation-margin needs --fsi-model bdfoil")
    if args.levels is None:
        args.levels = ["nf_llt", "xfoil_llt" if args.hf == "npllt_xfoil" else "avl"]
    n_levels = len(args.levels)
    if n_levels < 2 or len(set(args.levels)) != n_levels:
        parser.error("--levels needs at least 2 different codes")
    if args.smoke:
        args.n_low, args.n_high, args.time_limit_min = 30, 8, 4.0
        if args.n_design is None and n_levels > 2:
            args.n_design = [30, 8, 4, 2, 2][:n_levels]
    if args.n_design is None:
        if n_levels != 2:
            parser.error("--n-design needs one size per level with more than 2 levels")
        args.n_design = [args.n_low, args.n_high]
    if args.costs is None:
        if n_levels != 2:
            parser.error("--costs needs one cost per level with more than 2 levels")
        args.costs = [1.0, args.hf_cost]
    if len(args.n_design) != n_levels or len(args.costs) != n_levels:
        parser.error(f"--n-design and --costs need {n_levels} values (one per level)")
    if args.validate_with is None:
        args.validate_with = [] if "avl" in args.levels else ["avl"]
    if args.screen_seed is None:
        args.screen_seed = int.from_bytes(os.urandom(4), "little") % 2 ** 31
    if args.search_profile:
        nodes = OperatingProfile.from_json(args.search_profile).nodes()
        conditions = [(node["twa"], node["tws"]) for node in nodes]
        condition_weights = [node["weight"] for node in nodes]
    else:
        conditions = CONDITIONS[:2] if args.smoke else CONDITIONS
        condition_weights = [1.0 / len(conditions)] * len(conditions)
    # sensitivities every 3 updates: they move little, and the updates took 42 % of the time
    # of the first run. In batches (third run), refit / update every so many BATCHES.
    settings = {"n_per_state": 16, "n_local": 512, "refit_every": 10, "update_every": 10,
                "sensitivities_every": 3, "n_screen": 256, "n_top": 3, "kappa": 1.0,
                "local_fraction": args.local_fraction, "radius": args.radius,
                "max_refit_size": args.max_refit_size, "min_gain": args.min_gain,
                "convergence": None if args.converge is None
                else (int(args.converge[0]), args.converge[1]),
                "max_restarts": args.restarts, "restart_distance": args.restart_distance,
                "sensitivity_memory": args.sensitivity_median,
                "reevaluate_every": args.reevaluate_every, "n_reevaluated": args.n_reevaluated,
                "n_gradient": args.n_gradient, "recheck_last": args.recheck_last,
                "hf_by_section": args.hf_by_section}
    if args.batch > 1 or args.loop == "v2":         # v2: the schedule of the batch runs (one comparison per step)
        settings.update({"update_every": 1, "refit_growth": 1.25})
    # the codes of the runner: the levels of the surrogate (1..L), then the validation codes
    codes = list(args.levels) + [c for c in args.validate_with if c not in args.levels]
    levels = [CODE_LEVELS[name][0] for name in codes]
    if args.polar_timeout is not None:          # copies: the module levels stay as they are
        levels = [{**level, "options": {**level["options"], "polar_timeout": args.polar_timeout}}
                  if "polar_timeout" in level["options"] else level for level in levels]
    extra_levels = {name: n_levels + i + 1 for i, name in enumerate(codes[n_levels:])}
    level_names = ", ".join(f"{i} = {CODE_LEVELS[name][1]}"
                            + (" (validation only)" if i > n_levels else "")
                            for i, name in enumerate(codes, start=1)) + " (src/foil_codes.py)"
    config = {**vars(args), "conditions": conditions, "condition_weights": condition_weights,
              "optimizer": settings,
              "levels_description": level_names, "criterion_costs": list(args.costs),
              "family": (f"convex domain of {args.search_box} (src/section_domain.py), "
                         f"{args.k} modes through the current section, box "
                         f"{args.search_box_name}, constraints incl. Ixx/v >= {args.ixx_v_factor:g} x "
                         f"current (v rule {args.ixx_v_rule}) checked on the decoded sections at "
                         "screening") if args.search_box else
              "Dim-Reduction box, no crossing, NF confident" if args.box == "dimred" else
              f"Dim-Reduction widths x {args.box_scale} centred on the current C-foil section, "
              "no crossing, Ixx >= Ixx(current), NF confident (checked on the decoded sections)",
              "inputs": f"{args.k} PCA scores + Cant_Eff, Rake_Eff, Yaw_Eff (no Hvol)",
              "foil_variant_mds": "CFoilFSI (R 9.8 m), dyn RS replaced by the rigid surrogate"
              + ((" + the FSI correction (Speed_kts input)" if args.fsi_model == "rs" else
                  " + the FSI of bdfoil_v1 at the incumbent's states x Ixx ratio (src/bdfoil_fsi.py)")
                 if args.fsi else ""),
              # FSI is a primary effect: a rigid-foil result is always flagged (2026-12-17)
              "vpp_foil": "flexible (FSI correction)" if args.fsi else "RIGID (no FSI correction; "
              "--vpp exact: speed degree 0, whatever --vpp-degree says)"}
    run = RunDir.create(args.name, config)

    # 1. family and PCA
    current = CFoilFamily.from_study_config(
        VPP_DIR.parent / "studies" / "cfoil_intens_kulfan_trim_2" / "config_cfoil_trim.json"
    ).reference_weights()                                # the current C-foil section (cambered)
    ixx_current = float(section_ixx(current, 0.00197)[0])
    if args.search_box:
        family, pca, _ = search_space
        run.log(f"search space: {args.search_box}, box {args.search_box_name}, k = {args.k} "
                f"through the current section, Ixx/v >= {family.domain.ixx_v_min:.4e} = "
                f"{family.domain.ixx_v_factor:g} x {family.domain.ixx_v_reference:.4e} "
                f"(v rule {family.domain.ixx_v_rule}), "
                f"Ixx >= {family.domain.ixx_min:.4e} (0 = no Ixx limit)")
    elif args.box == "dimred":
        family = KulfanBoxFamily.from_notebook(extra_check=confident)
    else:
        lower, upper = notebook_bounds()

        def stiff_and_confident(weights):
            return (section_ixx(weights, 0.00197) >= ixx_current) & confident(weights)
        family = KulfanBoxFamily.centered(current, args.box_scale * (upper - lower), 0.00197,
                                          extra_check=stiff_and_confident)
        run.log(f"family: box centred on the current section, scale {args.box_scale}, "
                f"Ixx >= {ixx_current:.4e}")
    if not args.search_box:
        pca = SectionPCA(family.te_thickness).fit(family.sample(4000, seed=args.seed))
        pca.n_modes = args.k
    pca.save(run.path("data", "pca.json"))
    run.log(f"PCA: rank {pca.rank}, k = {args.k} modes carry "
            f"{100 * pca.variance_ratio[:args.k].sum():.2f} % of the geometric variance")
    problem = RealFoilProblem(pca, family, ixx_reference=ixx_current if args.fsi else None)
    # start of the search: the current section (projected on the k modes) when it is admissible
    # once decoded, otherwise the admissible sample closest to it; the mean section for "dimred"
    # (--start-section: the best section of an earlier run instead, same rule)
    start_name, start_scores = "mean_section", np.zeros(args.k)
    if args.box == "current" or args.start_section or args.search_box:
        if args.start_section:
            earlier = json.loads(Path(args.start_section).read_text(encoding="utf-8"))
            wanted = np.asarray(earlier["kulfan_upper"] + earlier["kulfan_lower"], dtype=float)
            label = "start_" + Path(args.start_section).resolve().parents[1].name
        else:
            wanted, label = current, "current"
        projected = pca.encode(wanted)[0]
        if family.contains(pca.decode(projected))[0]:
            start_name, start_scores = (label if args.start_section else "current_section"), projected
        else:
            pool = problem.sample_sections(2000, seed=args.seed + 5)
            start_name = "closest_to_" + label
            start_scores = pool[np.argmin(np.linalg.norm(pool - projected, axis=1))]
        run.log(f"start of the search: {start_name}")

    # 2. start design
    runner = CodeRunner(problem, run, n_workers=args.workers, levels=levels)
    surrogate = start_design(problem, runner, args.n_design, args.seed, costs=args.costs,
                             n_threads=7)

    # 3. the loop
    vpp_options = {"foil": "CFoilFSI", "with_hvol": False, "fsi": args.fsi, "solver": args.vpp_solver}
    if args.vpp == "exact":
        from src.vpp_exact import ExactVPP  # noqa: PLC0415
        vpp_options.update(vpp="exact", work_dir=str(run.path("data", "vpp_exact")), degree=args.vpp_degree)
        vpp = ExactVPP(FSICorrection() if args.fsi else None, vpp_options["work_dir"], *args.vpp_degree)
    else:
        vpp = IntensSYVPP(foil="CFoilFSI", with_hvol=False,
                          fsi=FSICorrection() if args.fsi else None, solver=args.vpp_solver)
    if not args.fsi:
        run.log(f"VPP of this run ({args.vpp}): RIGID foil, no FSI correction (rigid-foil speeds)")
    vpp_pool = VPPPool(run, args.vpp_workers, vpp_options) if args.vpp_workers > 1 else None
    fsi_runner = None
    if args.fsi_model == "bdfoil":
        from src.bdfoil_fsi import BdfoilRunner  # noqa: PLC0415
        # the first FSI model is the production RS, until bdfoil_v1 has run at the start section
        fsi_runner = BdfoilRunner(Path(run.root) / "data" / "bdfoil_fsi", n_workers=args.fsi_workers)
    if args.loop == "v2":
        from src.loop_v2 import LoopV2  # noqa: PLC0415
        # the v1 settings v2 reads (refit schedule, trust-region rule, kappa of the archive score, archive)
        used = ("refit_every", "refit_growth", "max_refit_size", "radius", "min_gain", "kappa", "reevaluate_every",
                "n_reevaluated")
        optimizer = LoopV2(problem, surrogate, runner, vpp, conditions, run, time_limit_s=60.0 * args.time_limit_min,
                           seed=args.seed, start_scores=start_scores, vpp_pool=vpp_pool,
                           condition_weights=condition_weights, n_near_pool=args.n_near_pool,
                           n_far_pool=args.n_far_pool, n_near_eval=args.n_near_eval, n_far_eval=args.n_far_eval,
                           max_iterations=args.max_iterations, far_source=args.far_source,
                           far_method=args.far_method, far_scan=args.far_scan, sobol_seed=args.screen_seed,
                           fp_max_iter=args.fp_max_iter, code_budget_s=args.budget_s,
                           **{key: settings[key] for key in used if key in settings})
    else:
        optimizer = VPPSectionOptimizer(problem, surrogate, runner, vpp, conditions, run,
                                        time_limit_s=60.0 * args.time_limit_min, seed=args.seed,
                                        start_scores=start_scores, batch_size=args.batch,
                                        vpp_pool=vpp_pool, condition_weights=condition_weights,
                                        screen_seed=args.screen_seed, fsi_runner=fsi_runner,
                                        cavitation_margin=args.cavitation_margin, **settings)
    queue = None
    if args.cfd_queue:
        from src.cfd_queue import CFDQueue  # noqa: PLC0415
        x0 = np.concatenate([start_scores, [0.0, 0.0, args.cfd_start_yaw]])
        queue = CFDQueue(Path(run.root) / "cfd", problem, cost=args.cfd_cost,
                         start_points=[(x0, f"{start_name} at yaw {args.cfd_start_yaw:g} deg "
                                            "(validation point)")])
        optimizer.hooks.append(queue)
        optimizer.max_sync_level = len(args.levels)
        run.log(f"CFD level: queue {Path(run.root) / 'cfd'}, cost {args.cfd_cost:g}, used from "
                f"{queue.n_activate} points on")
    optimizer.run_loop()
    surrogate = optimizer.surrogate                    # rebuilt with one more level by the CFD queue
    if queue is not None:                              # final CFD check of the best section
        queue.ingest(optimizer)
        k = problem.n_scores
        yaw = float(np.median(optimizer.state_points(optimizer.incumbent,
                                                     optimizer.incumbent_states)[:, k + 2]))
        queue.request(np.concatenate([optimizer.incumbent, [0.0, 0.0, yaw]]),
                      "final best section at the median yaw of its VPP states", run.log)
    run.log(f"loop done: {optimizer.iteration} choices in {optimizer.n_batches} batches, design "
            f"per level {surrogate.sizes}, runs {runner.n_runs}, code time {runner.time}")

    # 4. validation: the best section, the start section, the other local optima (restarts) and
    # the best sections of earlier runs
    sections = {"best": optimizer.incumbent, start_name: start_scores}
    for entry in optimizer.compared:
        if not entry["best"]:
            sections[f"region_{entry['region']}"] = np.array(entry["scores"])
    for path in args.compare:
        earlier = json.loads(Path(path).read_text(encoding="utf-8"))
        weights = np.array(earlier["kulfan_upper"] + earlier["kulfan_lower"])
        sections[f"best_{Path(path).parents[1].name}"] = pca.encode(weights)[0]
    rows = validate(optimizer, sections, extra_levels=extra_levels or None)
    run.log("validation done")
    runner.close()
    # the final surrogate (means only, ~60 MB; its variances come back by conditioning it again):
    # later analyses of the run, e.g. scripts/profile_analysis.py with another distribution
    with open(run.path("results", "surrogate.pkl"), "wb") as file:
        pickle.dump(surrogate.mean_only_copy(), file, protocol=pickle.HIGHEST_PROTOCOL)

    # 5. results
    import pandas as pd  # noqa: PLC0415
    pd.DataFrame(optimizer.history).to_csv(run.path("results", "history.csv"), index=False)
    run.write_json("results/updates.json", optimizer.updates)
    if fsi_runner is not None:
        run.write_json("results/cavitation_checks.json", optimizer.checks)
        with open(run.path("results", "fsi_model.pkl"), "wb") as file:     # the FSI of the best section
            pickle.dump(optimizer.vpp.fsi, file, protocol=pickle.HIGHEST_PROTOCOL)
        fsi_runner.close()
    if optimizer.compared:
        run.write_json("results/optima.json", optimizer.compared)
    validation = pd.DataFrame(rows)
    validation.to_csv(run.path("results", "validation.csv"), index=False)
    best_weights = problem.weights(optimizer.incumbent)[0]
    run.write_json("results/best_section.json", {
        "scores": optimizer.incumbent.tolist(), "start": start_name,
        "start_scores": np.asarray(start_scores).tolist(),
        "kulfan_upper": best_weights[:8].tolist(),
        "kulfan_lower": best_weights[8:].tolist(), "te_thickness": family.te_thickness,
        "speeds_by_condition": dict(zip([f"{a:.0f}/{s:.0f}" for a, s in conditions],
                                        optimizer.updates[-1]["incumbent_speeds"])),
        "mean_speed": optimizer.updates[-1]["incumbent_speed"]})
    summary = summarize(run, optimizer, runner, validation, conditions,
                        [CODE_LEVELS[name][1] for name in codes])
    (run.path("results", "summary.txt")).write_text(summary + "\n", encoding="utf-8")
    print(summary)
    from real_run_figures import make_figures  # noqa: PLC0415
    make_figures(run.root)
    # 6. behaviour of the validated sections on the operating profiles of the run
    if args.profile:
        from profile_analysis import analyse, print_summary  # noqa: PLC0415
        for path in args.profile:
            profile = OperatingProfile.from_json(path)
            print_summary(analyse(run.root, profile, n_workers=max(args.vpp_workers, 16),
                                  vpp_pool=vpp_pool, surrogate=surrogate))
            run.log(f"operating profile {profile.name}: results/profile_{profile.name}.json")
    if vpp_pool is not None:
        vpp_pool.close()
    run.log("done")


def weighted_speed(v, w) -> tuple:
    """(mean, covered_share): the w-weighted mean of the speeds v over the conditions where v is finite
    (NaN where the HF code failed; NaN mean if none) and the share of sum(w) those conditions carry."""
    v, w = np.asarray(v, dtype=float), np.asarray(w, dtype=float)
    ok = np.isfinite(v)
    covered = w[ok].sum()
    return (float(np.sum(v[ok] * w[ok]) / covered) if covered > 0 else np.nan), float(covered / w.sum())


def summarize(run, optimizer, runner, validation, conditions, code_labels) -> str:
    """The summary of a run; code_labels: the label of every code of the runner, level 1 first."""
    last = optimizer.updates[-1]
    # the sections compared on the SAME conditions, those solved for all of them, with their
    # probabilities, and the speed corrected to first order against the HF code (the first update
    # and the last one have different models and solved conditions: not comparable, 2026-10-26)
    weights = dict(zip([f"{a:.0f}/{s:.0f}" for a, s in conditions], optimizer.condition_weights))
    solved = validation.pivot(index="condition", columns="section", values="success").all(axis=1)
    common = [c for c in solved.index if solved[c]]
    corrected = validation[validation.condition.isin(common)].assign(
        v=lambda t: t.speed_kt - t.speed_error_kt, w=lambda t: t.condition.map(weights))
    speeds = {name: weighted_speed(g.v, g.w) for name, g in corrected.groupby("section")}
    lines = [f"run {run.root.name}: {optimizer.iteration} steps in {run.elapsed() / 60:.1f} min"
             + (" -- VPP: RIGID foil (no FSI correction)" if optimizer.vpp.fsi is None else ""),
             "code runs: " + ", ".join(f"level {l} {runner.n_runs[l]} ({runner.time[l]:.0f} s)"
                                       for l in sorted(runner.n_runs))
             + f"; final design per level {optimizer.surrogate.sizes}",
             f"speed of the validated sections (final surrogate corrected against HF, weighted mean "
             f"over the {len(common)} conditions solved for all, "
             f"{100 * sum(weights[c] for c in common):.0f} % of the probability): "
             + ", ".join(f"{name} no HF value" if share == 0 else f"{name} {v:.4f} kt"
                         + (f" (HF on {100 * share:.1f} % of that probability)" if share < 1 else "")
                         for name, (v, share) in speeds.items()),
             "speeds of the incumbent: " + ", ".join(
                 f"{a:.0f}/{s:.0f}: {v:.3f}" for (a, s), v in zip(conditions,
                                                                   last["incumbent_speeds"]))]
    final = optimizer.updates[-1]
    if final.get("stopped_by"):                                     # loop v2
        lines.insert(1, f"loop stopped by: {final['stopped_by']} (code {final['code_s']:.0f} s"
                        + (f" of the {final['code_budget_s']:.0f} s budget" if final.get("code_budget_s") else "")
                        + ")" + (f"; INCUMBENT FAILURE: {final['incumbent_failure']}"
                                 if final.get("incumbent_failure") else ""))
    domain = getattr(optimizer.problem.family, "domain", None)      # --search-box runs only
    if domain is not None:
        lines.insert(1, f"section constraint: Ixx/v >= {domain.ixx_v_min:.4e} = "
                        f"{domain.ixx_v_factor:g} x the current section's (v rule {domain.ixx_v_rule})")
    updates = optimizer.updates
    if optimizer.reevaluate_every:
        lines.append(f"re-evaluation every {optimizer.reevaluate_every} updates: "
                     f"{sum(len(u.get('reevaluated', [])) for u in updates)} archived sections re-solved, "
                     f"{sum(u.get('reevaluated_became_incumbent', False) for u in updates)} became the "
                     "incumbent, "
                     f"{sum(u.get('reevaluation_s', 0.0) for u in updates):.0f} s, final archive "
                     f"{len(optimizer.archive)} sections")
    if optimizer.n_gradient:
        lines.append(f"gradient step ({optimizer.n_gradient} candidates): "
                     f"{sum(u['gradient']['in_family'] for u in updates if 'gradient' in u)} in the family, "
                     f"{sum(u['gradient']['in_top'] for u in updates if 'gradient' in u)} in the top "
                     f"{optimizer.n_top}, {sum(u.get('gradient_became_incumbent', False) for u in updates)} "
                     "became the incumbent")
    if optimizer.hf_by_section:
        lines.append(optimizer.hf_summary())
    if optimizer.compared:
        lines.append("local optima of the regions, final surrogate (results/optima.json): "
                     + ", ".join(f"region {e['region']} {e['final_speed']:.4f} kt"
                                 + (" (best)" if e["best"] else "") for e in optimizer.compared))
    hf = code_labels[(optimizer.max_sync_level or optimizer.surrogate.n_levels) - 1]
    others = [c[len("speed_error_"):-len("_kt")] for c in validation.columns
              if c.startswith("speed_error_") and c != "speed_error_kt"]
    for name, group in validation.groupby("section"):
        err = group["speed_error_kt"].to_numpy()
        sig = group["speed_sigma_kt"].to_numpy()
        lines.append(f"validation {name}: first-order speed error of the surrogate against {hf} "
                     f"RMS {np.sqrt(np.mean(err ** 2)):.4f} kt, max {np.max(np.abs(err)):.4f} kt;"
                     f" predicted sigma RMS {np.sqrt(np.mean(sig ** 2)):.4f} kt; |z| <= 2 on "
                     f"{np.mean(np.abs(err) <= 2 * sig) * 100:.0f} %")
        for key in others:
            err_k = group[f"speed_error_{key}_kt"].to_numpy()
            lines.append(f"   against the {key} code: speed error mean {np.mean(err_k):+.4f} kt, "
                         f"RMS {np.sqrt(np.mean(err_k ** 2)):.4f} kt")
        for name_k in OUTPUT_NAMES:
            rel = np.abs(group[f"{name_k}_sur"] - group[f"{name_k}_hf"]) \
                / np.maximum(np.abs(group[f"{name_k}_hf"]), 1e-6)
            lines.append(f"   {name_k:6s} |surrogate - HF| / |HF| median {np.median(rel) * 100:.2f} %")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
