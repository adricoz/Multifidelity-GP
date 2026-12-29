"""
The other methods of the 2026-12-23 campaign (cosa/runs/job_2026-12-23_campaign.ps1) on the Kulfan space of
espace_kulfan.py, the campaign's command line unchanged after the first word:
  ego    scripts/run_real_ego.py   (--method ego_corrige / ego_classique / ego1): run_real_ego's load_search_space ->
         espace_kulfan's (family, pca, z0 = 0); --reference-run -> run_kulfan's reference_view (run_kulfan.py's
         docstring: the PCA start-score assert of run_real_ego line 220 has no meaning here);
  v2     scripts/run_real_vpp.py --loop v2 (COSA v2): run_real_vpp's load_search_space (line 275) -> espace_kulfan's,
         with the domain attributes it logs and summarises (ixx_v_min, ixx_v_reference, ixx_min); --search-box stays
         on the command line (it selects the search-space branch of run_real_vpp; its folder is no longer read);
  montee scripts/run_real_ascent.py: section_domain.load_search_space (imported in its main) -> AscentFamily: the z box,
         no crossing and Ixx/v, WITHOUT the NeuralFoil-confidence condition (user decision 2026-12-29: it has no
         derivative), its linear rule (no crossing) given as the domain rows g w >= h the ascent linearises, as the
         campaign's SectionDomain did (rows of unit norm, margin tolerance 1e-10). After the run: confidence.json
         (meta_foil.confident at 0.9 and the minimum NeuralFoil confidence over 0, 2, 4, 6 deg of the returned
         section). A failed code run is taken as a failed speed (failed_code_as_failed_speed), the ascent's own rule
         for a VPP failure: NOT in the campaign's ascent, whose domain never made a code fail.
Box half-width: environment variable KULFAN_HALF_WIDTH (default espace_kulfan.HALF_WIDTH). After every run:
<run>/kulfan_space.json (as run_kulfan.py, plus the method and, for montee, the conditions actually used).
Usage (any folder): ..\\..\\.venv-mds\\Scripts\\python run_kulfan_methode.py ego --method ego1
    --search-profile profiles/profile_v5.json --seed 0 --workers 3 --vpp-workers 0 --time-limit-min 1440
    --name kf03_ego1_s0 --budget-s 6181.614
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
import espace_kulfan as ek  # noqa: E402
COSA = ek.COSA
for _path in (COSA.parent / "mfego", COSA / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
from src.run_dir import RUNS  # noqa: E402

REFERENCE = "runs/2026-12-23_1853_c9_v2_s0"           # the campaign's --reference-run
TOLERANCE = 1e-10                                     # SectionDomain's margin tolerance (linear rows, Ixx/v)


class FullFamily(ek.KulfanFamily):
    """KulfanFamily (the three conditions) with the attributes run_real_vpp and run_real_ascent read."""

    def __init__(self, half_width):
        super().__init__(half_width)
        self.lower, self.upper = np.full(2 * ek.N_LOW, -half_width), np.full(2 * ek.N_LOW, half_width)
        norm = np.linalg.norm(ek.A_T, axis=1)
        keep = norm > 0                                                 # x = 1: t = te > 0, no row (as SectionDomain)
        self.domain = SimpleNamespace(
            ixx_v_rule=ek.IXX_V_RULE, ixx_v_factor=ek.IXX_V_FACTOR, ixx_v_reference=ek.IXX_V_INTENS,
            ixx_v_min=ek.IXX_V_FACTOR * ek.IXX_V_INTENS, ixx_min=0.0,
            g=ek.A_T[keep] / norm[keep, None], h=-ek.B_T[keep] / norm[keep])   # no crossing: g w >= h, unit rows


class AscentFamily(FullFamily):
    """The ascent's space: z box, no crossing, Ixx/v (no NeuralFoil confidence), SectionDomain's tolerances."""

    def contains(self, weights) -> np.ndarray:
        from src.section_pca import section_stiffness  # noqa: PLC0415
        weights = np.atleast_2d(np.asarray(weights, dtype=float))
        ok = np.all(np.abs(ek.encode(weights)) <= self.half_width + 1e-9, axis=1)
        ok &= np.all(weights @ self.domain.g.T - self.domain.h >= -TOLERANCE, axis=1)
        if ok.any():
            ok[ok] = section_stiffness(weights[ok], ek.TE, ek.IXX_V_RULE)[1] >= self.domain.ixx_v_min * (1 - TOLERANCE)
        return ok


def confidence(weights) -> dict:
    """meta_foil.confident(w, 0.9) and the minimum confidence over its 4 incidences (same NeuralFoil call)."""
    import neuralfoil as nf  # noqa: PLC0415
    from src.meta_foil import FLOW, confident  # noqa: PLC0415
    from src.section_pca import kulfan_dict  # noqa: PLC0415
    alphas = np.array([0.0, 2.0, 4.0, 6.0])
    w = np.atleast_2d(weights)
    aero = nf.get_aero_from_kulfan_parameters(kulfan_dict(np.repeat(w, 4, axis=0), 0.00197), alpha=alphas,
                                              model_size="xxxlarge", **FLOW)
    values = np.asarray(aero["analysis_confidence"], dtype=float).reshape(-1)
    return {"confident_0.9": bool(confident(w, ek.CONFIDENCE)[0]), "min_confidence": float(values.min()),
            "confidence_by_alpha": dict(zip(map(str, alphas), values.tolist()))}


def solver_failure():
    """The pipeline's failure class (the code's own errors arrive as it); its folder is on sys.path once the chain exists."""
    from pipelines.bdtoolbox_foil.solvers import SolverFailure  # noqa: PLC0415
    return SolverFailure


def failed_code_as_failed_speed(call, failures):
    """The ascent's evaluator with a failed code run (stall of a strip, polar without a usable branch) returned as a
    failed evaluation (ok False, speeds NaN) instead of an exception: run_real_ascent then applies its own rule for a
    failed speed (start skipped, candidate refused and radius / 4). Without this the run stops at the first failure,
    which the campaign's domain never produced."""
    def wrapped(self, w, starts, gradient=True):
        try:
            return call(self, w, starts, gradient)
        except Exception as error:  # noqa: BLE001  (the class is importable only once the chain exists)
            if not isinstance(error, failures()):
                raise
            print(f"code failure taken as a failed speed: {type(error).__name__}: {error}", flush=True)
            n = len(self.nodes)
            return dict(V=np.full(n, np.nan), dV=np.zeros((n, 16)), X=np.full((n, 7), np.nan),
                        attitudes=np.full((n, 3), np.nan), ok=False, out_of_box=0, rebuild=np.nan, kkt=np.nan)
    return wrapped


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    kind, rest = argv[0], argv[1:]
    if kind not in ("ego", "v2", "montee") or "--reference-run" in rest:
        raise SystemExit("first argument: ego, v2 or montee; --reference-run is set here")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--name")
    name = parser.parse_known_args(rest)[0].name
    if not name:
        raise SystemExit("--name is required")
    half_width = float(os.environ.get("KULFAN_HALF_WIDTH", ek.HALF_WIDTH))
    family = (AscentFamily if kind == "montee" else FullFamily)(half_width)
    space = lambda *_a, **_k: (family, ek.KulfanSpace(), np.zeros(2 * ek.N_LOW))   # noqa: E731
    os.chdir(COSA)
    before = set(RUNS.glob(f"*_{name}"))
    try:
        # shortcut: replaces each script's load_search_space from outside (as run_kulfan.py); options if kept
        if kind == "ego":
            import run_kulfan  # noqa: PLC0415  (reference_view, and run_real_ego through run_reprise)
            run_kulfan.reference_view()
            run_kulfan.rr.rre.load_search_space = space
            run_kulfan.rr.rre.main(rest + ["--reference-run", run_kulfan.VIEW_ARG])
        elif kind == "v2":
            import run_real_vpp  # noqa: PLC0415
            run_real_vpp.load_search_space = space
            sys.argv = ["run_real_vpp.py"] + rest                       # its main parses sys.argv
            run_real_vpp.main()
        else:
            import src.section_domain  # noqa: PLC0415
            import run_real_ascent  # noqa: PLC0415
            src.section_domain.load_search_space = space                # imported by name inside its main
            # exact_ascent imports src.foil_codes, which reads the reference's codes from the environment: set here
            # exactly as run_real_ascent.main does (its lines 95-103; its assert on FLOW["xtr"] checks the result)
            ref = json.loads((run_real_ascent.VPP_DIR / REFERENCE / "config.json").read_text(encoding="utf-8"))
            os.environ["VPP_FOIL_XTR"] = ",".join(str(v) for v in ref["xtr"])
            if ref.get("no_xtr_fallback"):
                os.environ["VPP_FOIL_XTR_FALLBACK"] = "off"
            for path in (run_real_ascent.LHS, run_real_ascent.LHS.parents[1]):
                if str(path) not in sys.path:
                    sys.path.insert(0, str(path))
            cwd = os.getcwd()
            import exact_ascent as ea  # noqa: PLC0415
            os.chdir(cwd)
            ea.Evaluator.__call__ = failed_code_as_failed_speed(ea.Evaluator.__call__, solver_failure)
            run_real_ascent.main(rest + ["--reference-run", REFERENCE])
        return 0
    finally:
        new = sorted(set(RUNS.glob(f"*_{name}")) - before)
        if len(new) == 1:
            run = new[0]
            record = {**ek.description(half_width), "method_wrapper": kind, "argv": argv,
                      "acceptability": family.stats}
            if kind == "montee":
                record["conditions"] = ["box", "(1) no crossing (SectionDomain rows, tolerance 1e-10)",
                                        "(2) Ixx/v as in espace_kulfan", "NO NeuralFoil confidence (user decision)"]
            best = run / "results" / "best_section.json"
            if best.exists():
                b = json.loads(best.read_text(encoding="utf-8"))
                w = np.array(b["kulfan_upper"] + b["kulfan_lower"], dtype=float)
                record["best_weights_equal_E_c"] = bool(np.allclose(ek.decode(b["scores"])[0], w, rtol=0, atol=1e-12))
                if kind == "montee":
                    (run / "confidence.json").write_text(json.dumps(confidence(w), indent=1), encoding="utf-8")
            (run / "kulfan_space.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            print(f"kulfan space record: {run / 'kulfan_space.json'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
