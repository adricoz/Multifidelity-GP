"""
The flexible foil by the iterative FSI of bdfoil_v1, and the cavitation check by XFOIL, for the section optimisation
(plan B of 2026-11-26, Adrian: "on pourra utiliser la fsi de bdfoil v1 pour cet intens", "utilise xfoil en contrainte
pour le cpmin ... on ne peut pas faire confiance au surrogate").

1. BdfoilRunner.evaluate(weights, states): at every VPP state of a section (its own attitude and speed), AVL x XFOIL of
   bdfoil_v1 at the TRUE speed, rigid and with the iterative FSI (structure block of Antoine's case
   cfoil_r9800_fsi.json: composite section, stiffness of THIS section by bdStructure). Per state:
     delta (9,) = FSI - rigid, in the outputs of FSICorrection: Fx..Mz, Cpmin (coefficients, the codes' conversion),
                  Bending = tip deflection [m], Twisting = tip twist [deg] (rigid value 0);
     margin = 20th percentile over the strips of sigma + Cpmin (FSI case; < 0: cavitation; the p20 convention of the
              production RS, decided with Adrian on 26/11), and its minimum.
   Transition of the codes (VPP_FOIL_XTR), and the fallback of Adrian's rule: a state whose XFOIL polars fail at 3 %
   is run again at 5 %.
2. BdfoilFSI: the interface of vpp_coupling.FSICorrection (output_names, speed_name, __call__(attitude, speed,
   stiffness_ratio)), learned at the states of ONE section, the anchor A:
       b(attitude) = delta / V^2 (the deformation follows the load: V^2 at a fixed attitude, as FSICorrection),
       thin-plate RBF in the attitude (linear trend; a few states give a plane);
       delta(section s) = Ixx(A) / Ixx(s) x b(attitude) V^2.
   The optimizer passes stiffness_ratio = Ixx(current) / Ixx(s) (RealFoilProblem.stiffness_ratios), so the anchor
   keeps anchor_ratio = Ixx(current) / Ixx(A) and the delta is scaled by stiffness_ratio / anchor_ratio.
   shortcut: the FSI of another section than the anchor is the anchor's scaled by the Ixx ratio (its cm, loads and
   real composite stiffness differ); the anchor is refreshed at every new incumbent, so the error is that of the
   candidates of one update, around the incumbent.

Import: cosa on sys.path (from src.bdfoil_fsi import BdfoilRunner, BdfoilFSI).
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VPP_DIR = Path(__file__).resolve().parents[1]
CODE_ADRI = VPP_DIR.parents[1]
FSI_CASE = CODE_ADRI / "bdfoil_v1" / "cases" / "cfoil_r9800_fsi.json"
XTR_FALLBACK = [0.05, 0.05]
OUTPUT_NAMES = ["Fx", "Fy", "Fz", "Mx", "My", "Mz", "Cpmin", "Bending", "Twisting"]
KT = 0.514444
_W = {}


# --- 1. the runs, in worker processes ----------------------------------------------------------
def _init(work_dir):
    if str(CODE_ADRI / "bdToolbox") not in sys.path:       # bdStructure (cloned there on 18/11)
        sys.path.insert(0, str(CODE_ADRI / "bdToolbox"))
    if str(VPP_DIR) not in sys.path:
        sys.path.insert(0, str(VPP_DIR))
    try:
        import psutil  # noqa: PLC0415
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except (ImportError, AttributeError, OSError):
        pass
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    _W["codes"] = FoilCodes(work_dir, levels=[CODE_LEVELS["nf_llt"][0], CODE_LEVELS["avl"][0]])
    _W["work"] = Path(work_dir)
    _W["structure"] = json.loads(FSI_CASE.read_text(encoding="utf-8"))["structure"]


def _session(folder: Path, speed: float, xtr):
    """bdfoil_v1 Session of the AVL x XFOIL level with the FSI structure, coupling at this speed, polars at xtr."""
    backend = _W["codes"].simulator.backends[1]
    if backend.cache_dir is not None:
        os.environ["BDFOIL_V1_CACHE"] = str(backend.cache_dir.resolve())
    case = copy.deepcopy(backend.case)
    case["structure"] = copy.deepcopy(_W["structure"])
    case["solver"]["avl"]["coupling_speed"] = float(speed)
    case["polars"]["xtr"] = [float(v) for v in xtr]
    case["attitudes"] = {"list": [{"cant": 0.0, "rake": 0.0, "yaw": 0.0, "sink": 0.0, "speed": float(speed)}]}
    case["appendage"]["planform"].update({"csv": str(folder / "planform.csv"), "section_dirs": [str(folder)]})
    return backend.package.session.Session(backend.package.study.from_dict(case, base_dir=folder))


def _coefficients(values) -> np.ndarray:
    """The 7 outputs of the codes (FoilCodes.evaluate's conversion) from a bdfoil_v1 case row."""
    from src.foil_codes import BDFOIL_NAMES  # noqa: PLC0415
    conv = _W["codes"].conversion
    y = np.full(7, np.nan)
    y[:6] = np.asarray(conv["sign"]) * np.asarray(conv["factor"]) * np.array([values[n] for n in BDFOIL_NAMES], float)
    y[6] = float(values["Cpmin [-]"])
    return y


def _margins(result) -> tuple:
    t = result.strips
    m = t["sigma [-]"].to_numpy(dtype=float) + t["Cpmin [-]"].to_numpy(dtype=float)
    return float(np.percentile(m, 20)), float(m.min())


def _one(task):
    weights, state = task
    from pipelines.bdtoolbox_foil.geometry import write_xf  # noqa: PLC0415
    from pipelines.bdtoolbox_foil.planform import write_planform_csv  # noqa: PLC0415
    from src.foil_codes import section_name  # noqa: PLC0415
    codes = _W["codes"]
    folder = _W["work"] / "sections" / section_name(np.asarray(weights))
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "planform.csv").exists():
        xf = write_xf(codes.section(np.asarray(weights)), folder)
        write_planform_csv(codes.simulator.stations, xf.name, folder / "planform.csv")
    speed = float(state["speed"]) * KT
    out = {"ok": False, "errors": [], "speed_kt": float(state["speed"]),
           "attitude": [float(state[k]) for k in ("Cant_Eff", "Rake_Eff", "Yaw_Eff")]}
    t0 = time.perf_counter()
    for xtr in (codes.flow["xtr"], XTR_FALLBACK):
        try:
            session = _session(folder, speed, xtr)
            att = session.attitudes[0].__class__(cant=out["attitude"][0], rake=out["attitude"][1],
                                                 yaw=out["attitude"][2], sink=0.0, speed=speed)
            rigid = session.evaluate(att)
            if not rigid.ok:
                raise RuntimeError(f"rigid: {rigid.error}")
            fsi = session.evaluate_fsi(att)
            if fsi.status != "converged" or fsi.case is None:
                raise RuntimeError(f"FSI {fsi.status}: {fsi.error}")
            delta = np.zeros(9)
            delta[:7] = _coefficients(fsi.case.values) - _coefficients(rigid.values)
            delta[7] = float(fsi.indicators["tip deflection [m]"])
            delta[8] = float(fsi.indicators["tip twist [deg]"])
            p20, low = _margins(fsi.case)
            p20_rigid, _ = _margins(rigid)
            out.update({"ok": True, "xtr": list(xtr), "delta": delta.tolist(), "margin_p20": p20, "margin_min": low,
                        "margin_p20_rigid": p20_rigid, "cpmin_p20_fsi": float(fsi.case.values["Cpmin [-]"])})
            break
        except Exception as error:  # noqa: BLE001
            msg = f"{type(error).__name__}: {error}"[:300]
            out["errors"].append({"xtr": list(xtr), "error": msg})
            if XTR_FALLBACK is None or not ("XFOIL" in msg or "Polar" in msg):
                break
    out["seconds"] = time.perf_counter() - t0
    return out


class BdfoilRunner:
    """bdfoil_v1 rigid + iterative FSI at the VPP states of a section, in worker processes (module docstring, 1)."""

    def __init__(self, work_dir, n_workers: int = 4):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.pool = ProcessPoolExecutor(n_workers, initializer=_init, initargs=(str(self.work_dir),))

    def evaluate(self, weights, states) -> list:
        """One dict per state (None for a state the VPP did not solve). The slowest and fastest states go first,
        alone: they compute the XFOIL polars at the Reynolds nodes of the others (as opt3d's run_fsi)."""
        solved = [j for j, s in enumerate(states) if s and s.get("success")]
        out = [None] * len(states)
        if not solved:
            return out
        speeds = np.array([states[j]["speed"] for j in solved])
        first = sorted({solved[int(np.argmin(speeds))], solved[int(np.argmax(speeds))]})
        rest = [j for j in solved if j not in first]
        w = [float(v) for v in weights]
        for group in (first, rest):
            for j, r in zip(group, self.pool.map(_one, [(w, states[j]) for j in group])):
                out[j] = r
        return out

    def close(self):
        self.pool.shutdown(cancel_futures=True)


def cavitation(results, margin: float = 0.0) -> dict:
    """Feasibility of a section from BdfoilRunner.evaluate: every computed state has margin_p20 >= margin. A state
    that failed in bdfoil_v1 does not decide (it is counted)."""
    done = [r for r in results if r is not None]
    ok = [r for r in done if r["ok"]]
    worst = min((r["margin_p20"] for r in ok), default=np.nan)
    return {"feasible": bool(ok) and worst >= margin, "worst_margin_p20": float(worst),
            "worst_margin_min": float(min((r["margin_min"] for r in ok), default=np.nan)),
            "n_states": len(done), "n_failed": len(done) - len(ok),
            "n_fallback": sum(1 for r in ok if r["xtr"][0] > 0.04)}


# --- 2. the FSI model of the VPP -----------------------------------------------------------------
class BdfoilFSI:
    """FSICorrection interface from bdfoil_v1 FSI runs at the states of one section (module docstring, 2)."""

    output_names = OUTPUT_NAMES
    speed_name = "Speed_kts"

    def __init__(self, results, anchor_ratio: float = 1.0, anchor_scores=None):
        ok = [r for r in results if r is not None and r["ok"]]
        if not ok:
            raise ValueError("BdfoilFSI: no converged FSI state")
        self.attitudes = np.array([r["attitude"] for r in ok], float)
        self.slopes_data = np.array([np.asarray(r["delta"]) / r["speed_kt"] ** 2 for r in ok], float)
        self.anchor_ratio = float(anchor_ratio)
        self.anchor_scores = None if anchor_scores is None else np.asarray(anchor_scores, float).tolist()
        self.n_states = len(ok)
        self._rbf = None
        if len(ok) >= 5:
            from scipy.interpolate import RBFInterpolator  # noqa: PLC0415
            scale = np.maximum(self.attitudes.std(axis=0), 1e-6)
            self._scale = scale
            self._rbf = RBFInterpolator(self.attitudes / scale, self.slopes_data, kernel="thin_plate_spline",
                                        degree=1, smoothing=1e-3)

    def slopes(self, attitude) -> np.ndarray:
        attitude = np.atleast_2d(np.asarray(attitude, dtype=float))
        if self._rbf is None:
            return np.repeat(self.slopes_data.mean(axis=0)[None], len(attitude), axis=0)
        lo, hi = self.attitudes.min(axis=0), self.attitudes.max(axis=0)
        return self._rbf(np.clip(attitude, lo, hi) / self._scale)         # no extrapolation of the RBF

    def __call__(self, attitude, speed, stiffness_ratio=1.0) -> np.ndarray:
        slopes = self.slopes(attitude)
        speed = np.broadcast_to(np.asarray(speed, dtype=float), (len(slopes),))
        ratio = np.broadcast_to(np.asarray(stiffness_ratio, dtype=float), (len(slopes),)) / self.anchor_ratio
        return ratio[:, None] * slopes * speed[:, None] ** 2
