"""The trust band of attitude_trust_test.py with the REAL aero code (NPLLT x NeuralFoil, the chain of the study) instead
of the response surface, at one condition with a single equilibrium.
  1. noise: the code at the predicted attitude (twice), and one step on each angle of 0.01, 0.1 and 0.3 deg; the
     slopes of the code against the slopes of the response surface of the section (its 125 code runs);
  2. method D (trust band) with the code: linear efforts around the centre (step 0.1 deg), new centre when the
     equilibrium falls outside the band;
  3. check: the code run AT the equilibrium found, and the 6 equations of the VPP with these exact efforts.
Writes results/attitude_trust_code_runs.csv (every code run) and results/attitude_trust_code.csv (one row per section).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/attitude_trust_code.py [N_SECTIONS]"""
import ctypes
import os
import sys
import time

import numpy as np
import pandas as pd

import attitude_trust_test as tt
from attitude_trust_test import st

TWA, TWS = 45.0, 14.0                              # one equilibrium (README point 1: two above 15 kt at TWA 45)
STEPS = (0.01, 0.1, 0.3)                           # [deg] steps of the noise check
RUNS_FILE, OUT_FILE = st.OUT / "attitude_trust_code_runs.csv", st.OUT / "attitude_trust_code.csv"


class Code:
    """NPLLT x NeuralFoil on one section, every run kept (attitude -> 7 outputs, time)."""

    def __init__(self, codes, name):
        self.codes, self.name, self.cache, self.log = codes, name, {}, []
        self.weights = np.load(st.EFFORTS / f"{name}.npz")["weights"]

    def __call__(self, attitude, again=False):
        key = tuple(np.round(attitude, 9))
        if again or key not in self.cache:
            t0 = time.perf_counter()
            y, info = self.codes.evaluate(self.weights, tuple(attitude), 1)
            self.log.append({"section_file": self.name, **dict(zip(st.ANGLES, attitude)), "seconds": time.perf_counter() - t0,
                             "error": info.get("error", ""), **{f"y{k}": v for k, v in enumerate(y)}})
            if np.isnan(y).any():
                raise RuntimeError(f"code failed at {attitude}: {info.get('error')}")
            self.cache.setdefault(key, y)
            return y
        return self.cache[key]


def noise(code, surface, centre):
    """Slopes of the code and of the surface [output per deg] for each step and angle; repeatability of the code."""
    f0 = code(centre)
    rows = [{"check": "repeat", "difference": float(np.abs(code(centre, again=True) - f0).max())}]
    exact = np.column_stack([(surface(centre + 1e-4 * e) - surface(centre - 1e-4 * e))[0] / 2e-4 for e in np.eye(3)])   # (7, 3)
    for h in STEPS:
        for k, e in enumerate(np.eye(3)):
            slope = (code(centre + h * e) - f0) / h
            rows.append({"check": "slope", "step": h, "angle": st.ANGLES[k],
                         **{f"code_y{j}": v for j, v in enumerate(slope)}, **{f"surface_y{j}": v for j, v in enumerate(exact[:, k])}})
    return rows


def run_section(vpp, codes, name, laws, data, mc2_speed):
    code, surface = Code(codes, name), tt.surface_of(name)
    scores = np.load(st.EFFORTS / f"{name}.npz")["scores"]
    coef, band = laws[TWS]
    predicted = coef[0] + coef[1] * data.alpha0[data.row_of[name]]
    start = tt.with_attitude(vpp.initial_guess, predicted)
    start[0] = mc2_speed[TWS]
    checks = noise(code, surface, predicted)
    # the reference: the whole response surface, from the predicted start
    vpp.set_foil(lambda x: surface(x[:, -3:]), scores)
    reference, ok_ref = tt.solve(vpp, start, step=1.49e-8)
    # method D with the code
    runs_before, centres = len(code.log), []
    u, ok, built = tt.trust_band(vpp, scores, code, centres, start, predicted, band)
    runs_d = len(code.log) - runs_before
    reached = tt.attitude(u)
    # check: the code AT the equilibrium found, then the 6 equations with these exact efforts
    exact = code(reached)
    vpp.set_foil(lambda x, f=exact: np.repeat(f[None, :], len(x), axis=0), scores)
    residual = float(np.linalg.norm(vpp._scaled_residuals(u)))
    # one more round of D centred at the equilibrium (exact value there, slopes of its centre): how much it moves
    centre, f0, jac = min(centres, key=lambda c: np.max(np.abs(reached - c[0])))
    vpp.set_foil(lambda x, f=exact, j=jac, c=reached: f + (x[:, -3:] - c) @ j.T, scores)
    u2, ok2 = tt.solve(vpp, u)
    return checks, {"section_file": name, "twa": TWA, "tws": TWS, "alpha0": data.alpha0[data.row_of[name]],
                    **{f"predicted_{a}": v for a, v in zip(st.ANGLES, predicted)}, **{f"band_{a}": v for a, v in zip(st.ANGLES, band)},
                    "ref_converged": ok_ref, "ref_speed": reference[0], **{f"ref_{a}": v for a, v in zip(st.ANGLES, tt.attitude(reference))},
                    "converged": ok, "speed": u[0], **dict(zip(st.ANGLES, reached)), "centres_built": built, "code_runs_d": runs_d,
                    "residual_with_exact_efforts": residual, "recentred_converged": ok2, "recentred_speed": u2[0],
                    "recentred_move_deg": float(np.abs(tt.attitude(u2) - reached).max()),
                    "code_seconds_mean": float(np.mean([r["seconds"] for r in code.log]))}, code.log


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    n_sections = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    data = st.load(TWA)
    hypercube = pd.Series(data.alpha0[1:], index=data.names[1:]).sort_values()
    quartiles = (np.linspace(0.25, 0.75, n_sections) * (len(hypercube) - 1)).round().astype(int)   # away from the alpha0 ends
    chosen = [data.names[0]] + list(hypercube.iloc[quartiles].index)
    laws = tt.prediction_laws(data, chosen, tws_list=(TWS,))
    cwd = os.getcwd()
    sys.path.insert(0, str(st.ROOT))                                     # the package pipelines of the aero codes
    os.chdir(st.ROOT / "cosa")                                           # the cosa modules are run from their folder
    from src.foil_codes import CODE_LEVELS, FoilCodes  # noqa: PLC0415
    codes = FoilCodes(str(st.OUT / "work"), levels=[CODE_LEVELS["nf_llt"][0]])
    vpp = tt.IntensSYVPP("CFoilFSI", with_hvol=False)
    vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = TWA, TWS
    os.chdir(cwd)
    summary, checks, log = [], [], []
    for name in chosen:
        t0 = time.perf_counter()
        section_checks, row, section_log = run_section(vpp, codes, name, laws, data, data.mc2_runs["speed"])
        summary.append(row)
        checks += [{"section_file": name, **c} for c in section_checks]
        log += section_log
        pd.DataFrame(summary).to_csv(OUT_FILE, index=False)
        pd.DataFrame(log).to_csv(RUNS_FILE, index=False)
        pd.DataFrame(checks).to_csv(st.OUT / "attitude_trust_code_noise.csv", index=False)
        print(f"{name}: {len(section_log)} code runs in {time.perf_counter() - t0:.0f} s; speed D {row['speed']:.4f} / surface "
              f"{row['ref_speed']:.4f} kt; residual with exact efforts {row['residual_with_exact_efforts']:.1e}", flush=True)
    print("done", flush=True)
