"""How many efforts of the foil does the VPP really need to find an equilibrium, when it is given good starting
attitudes? Four ways of solving, against the reference of the study (the whole response surface, fixed start):

  A  direct, fixed start       the VPP asks the "code" for every attitude it needs, from its usual start
  B  direct, predicted start   the same, from the attitude predicted by alpha0 (attitudes_cibles.ipynb, part 3)
  C  direct, continuation      the same, from the equilibrium of the section at the previous wind speed; the
                               attitudes already computed for the section are reused (one cache per section)
  D  trust band                the efforts are taken LINEAR around a centre attitude (4 code runs: the centre and a
                               step on each angle); the equilibrium of this linear foil is kept if it falls inside the
                               band of the centre (the largest error of the prediction by alpha0 at that condition);
                               otherwise a new centre is put where it fell. A centre serves every condition of the
                               section whose predicted attitude falls inside its band.

The "code" is the response surface of the section (exact at its 125 attitudes): no aero run here, the counts and
the errors are those the scheme would have with a code as smooth as the surface. The direct solves use a finite-
difference step of 1e-3 (a real code is noisy at the default 1.5e-8).
Writes results/attitude_trust_test.csv (one row per section, condition and method).
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/attitude_trust_test.py [N_SECTIONS]"""
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import outils_sections as st  # noqa: E402

sys.path.insert(0, str(st.ROOT / "cosa"))
from src.vpp_coupling import SOLVE_VARS, IntensSYVPP  # noqa: E402

TWAS = (45.0, 90.0)
TWS_LIST = np.arange(6.0, 15.01, 1.5)              # 7 wind speeds, all with one equilibrium (README point 1)
BOX = np.array([(0.0, 8.0), (-1.5, 1.5), (-6.0, 6.0)])   # cant, rake, yaw [deg]: the box of the response surface
FD_STEP = 1e-3                                     # finite-difference step of the direct solves
LINEAR_STEP = 0.1                                  # [deg] step of the linear model of the trust band, on each angle
MAX_CENTRES = 6                                    # new centres allowed for one condition (method D)
ATTITUDE_OF = {"cant": 2, "rake": 3, "yaw": 1}     # index of each angle in SOLVE_VARS (Heel, Trim, Leeway)
OUT_FILE = st.OUT / "attitude_trust_test.csv"


def surface_of(name):
    """The response surface of one section, from its 125 code results: attitude (m, 3) -> outputs (m, 7)."""
    efforts = np.load(st.EFFORTS / f"{name}.npz")
    unit = lambda a: 2 * (np.atleast_2d(a) - BOX[:, 0]) / (BOX[:, 1] - BOX[:, 0]) - 1
    coefficients = np.linalg.solve(cheb.chebvander3d(*unit(efforts["attitudes"]).T, [4, 4, 4]), efforts["y"])
    return lambda a: cheb.chebvander3d(*unit(a).T, [4, 4, 4]) @ coefficients


class CountingCode:
    """The "code": the surface of the section, with a cache of the attitudes already computed."""

    def __init__(self, surface):
        self.surface, self.cache = surface, {}

    def __call__(self, attitude):
        key = tuple(np.round(attitude, 9))
        if key not in self.cache:
            self.cache[key] = self.surface(np.asarray(attitude)[None, :])[0]
        return self.cache[key]


def solve(vpp, start, step=FD_STEP):
    """One SLSQP run of the VPP (the solver of cosa, with this finite-difference step): (unknowns, converged)."""
    result = minimize(lambda x: -x[0], np.asarray(start, float), method="SLSQP", bounds=list(zip(vpp.lower, vpp.upper)),
                      constraints={"type": "eq", "fun": vpp._scaled_residuals}, options={"ftol": 1e-9, "maxiter": 400, "eps": step})
    return result.x, bool(result.success) and np.linalg.norm(vpp._scaled_residuals(result.x)) < 1e-4


def attitude(u):
    return np.array([u[ATTITUDE_OF[a]] for a in st.ANGLES])


def with_attitude(u, a):
    u = np.array(u, float)
    for k, name in enumerate(st.ANGLES):
        u[ATTITUDE_OF[name]] = a[k]
    return u


def prediction_laws(data, excluded, tws_list=TWS_LIST):
    """Per wind speed: the law attitude = a + b alpha0 (fitted WITHOUT the test sections) and its band = the largest
    leave-one-out error over the hypercube (attitudes_cibles.ipynb, part 3)."""
    laws = {}
    for tws in tws_list:
        rows, _, d = st.speeds_at(data, tws)
        A, keep = st.polynomial(data.alpha0[rows][:, None], 1), ~np.isin(d["section_file"].to_numpy(), excluded)
        y = d[st.ANGLES].to_numpy()
        leverage = np.einsum("ij,ji->i", A, np.linalg.pinv(A))
        loo = (y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) / (1 - leverage)[:, None]
        laws[tws] = (np.linalg.lstsq(A[keep], y[keep], rcond=None)[0], np.abs(loo).max(axis=0))
    return laws


def trust_band(vpp, scores, code, centres, start, predicted, band):
    """Method D at one condition. centres: the linear models already built for this section [(centre, F, J)]."""
    built, a_try = 0, predicted
    for _ in range(MAX_CENTRES + 1):
        inside = [c for c in centres if np.all(np.abs(a_try - c[0]) <= band)]
        if inside:
            centre, f0, jac = min(inside, key=lambda c: np.max(np.abs(a_try - c[0]) / band))
        else:
            if built == MAX_CENTRES:
                break
            centre = np.clip(a_try, BOX[:, 0], BOX[:, 1])
            f0 = code(centre)
            jac = np.column_stack([(code(centre + LINEAR_STEP * e) - f0) / LINEAR_STEP for e in np.eye(3)])
            centres.append((centre, f0, jac))
            built += 1
        vpp.set_foil(lambda x, c=centre, f=f0, j=jac: (f + (x[:, -3:] - c) @ j.T), scores)
        u, ok = solve(vpp, with_attitude(start, a_try))
        if not ok:
            return u, False, built
        reached = attitude(u)
        if np.all(np.abs(reached - centre) <= band):
            return u, True, built
        a_try = reached                                                  # outside the band: a new centre there
    return u, False, built


def run_section(vpp, name, data_of, laws_of, mc2_speed):
    surface, rows = surface_of(name), []
    scores = np.load(st.EFFORTS / f"{name}.npz")["scores"]
    direct_c, centres = CountingCode(surface), []                       # the efforts depend on the attitude only: shared by both TWA
    for twa in TWAS:
        data, laws = data_of[twa], laws_of[twa]
        alpha0 = data.alpha0[data.row_of[name]]
        previous = None
        for tws in TWS_LIST:
            vpp.system.global_variables["TWA [°]"], vpp.system.global_variables["TWS [kts]"] = twa, float(tws)
            coef, band = laws[tws]
            predicted = coef[0] + coef[1] * alpha0
            start = with_attitude(vpp.initial_guess, predicted)
            start[0] = mc2_speed[twa][tws]
            vpp.set_foil(lambda x: surface(x[:, -3:]), scores)
            # reference: whole surface, the fastest converged of the fixed start (the study) and the predicted start
            solutions = {first: solve(vpp, guess, step=1.49e-8) for first, guess in (("fixed", vpp.initial_guess), ("predicted", start))}
            converged = {first: u for first, (u, ok) in solutions.items() if ok}
            ref_from = max(converged, key=lambda first: converged[first][0]) if converged else "fixed"
            reference, ok_ref = solutions[ref_from]
            base = {"section_file": name, "twa": twa, "tws": tws, "alpha0": alpha0, "ref_converged": ok_ref, "ref_speed": reference[0],
                    "ref_from": ref_from, "fixed_start_speed": solutions["fixed"][0][0] if solutions["fixed"][1] else np.nan,
                    **{f"ref_{a}": v for a, v in zip(st.ANGLES, attitude(reference))},
                    **{f"predicted_{a}": v for a, v in zip(st.ANGLES, predicted)}, **{f"band_{a}": v for a, v in zip(st.ANGLES, band)}}

            def record(method, u, ok, new_runs, seconds, **extra):
                rows.append({**base, "method": method, "converged": ok, "speed": u[0], "new_code_runs": new_runs, "seconds": seconds,
                             **{a: v for a, v in zip(st.ANGLES, attitude(u))}, **extra})

            for method, first, code in (("A direct, fixed start", vpp.initial_guess, CountingCode(surface)),
                                        ("B direct, predicted start", start, CountingCode(surface)),
                                        ("C direct, continuation", start if previous is None else previous, direct_c)):
                before, t0 = len(code.cache), time.perf_counter()
                vpp.set_foil(lambda x, code=code: np.array([code(a) for a in x[:, -3:]]), scores)
                u, ok = solve(vpp, first)
                record(method, u, ok, len(code.cache) - before, time.perf_counter() - t0)
                if method.startswith("C") and ok:
                    previous = u
            code, t0 = CountingCode(surface), time.perf_counter()
            u, ok, built = trust_band(vpp, scores, code, centres, start, predicted, band)
            record("D trust band", u, ok, len(code.cache), time.perf_counter() - t0, centres_built=built, centres_of_section=len(centres))
    return rows


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal, shared machine
    n_sections = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    data_of = {twa: st.load(twa) for twa in TWAS}
    hypercube = pd.Series(data_of[45.0].alpha0[1:], index=data_of[45.0].names[1:])
    common = hypercube.index.intersection(data_of[90.0].names)
    hypercube = hypercube[common].sort_values()
    chosen = [data_of[45.0].names[0]] + list(hypercube.iloc[np.linspace(0, len(hypercube) - 1, n_sections).round().astype(int)].index)
    laws_of = {twa: prediction_laws(data_of[twa], chosen) for twa in TWAS}
    mc2_speed = {twa: data_of[twa].mc2_runs["speed"] for twa in TWAS}
    cwd = os.getcwd()
    os.chdir(st.ROOT / "cosa")                                           # the cosa modules are run from their folder
    vpp = IntensSYVPP("CFoilFSI", with_hvol=False)
    os.chdir(cwd)
    rows = []
    for k, name in enumerate(chosen):
        t0 = time.perf_counter()
        rows += run_section(vpp, name, data_of, laws_of, mc2_speed)
        pd.DataFrame(rows).to_csv(OUT_FILE, index=False)                 # resumable reading: written after every section
        print(f"section {k + 1} of {len(chosen)} ({name}) in {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"written {OUT_FILE}", flush=True)
