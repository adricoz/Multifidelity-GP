"""Checks of fsiad/beam.py (module 3, BeamModel) against bdStructure (LinearSystem3D), no value derived by hand.

pytest-compatible (also the hidden acceptance tests of the Qwen delegation, which sets QWEN_AGENT_WORKDIR to the folder
holding the delivered fsiad/beam.py) and runnable as a script: ``python checks/check_beam.py`` writes
checks/results/beam.json.

  values      K, lam, Kr, free set of the port vs the LinearSystem3D of the reference state (two states + a synthetic
              frame of other sizes with a support without axes)
  solve       u = lam^T E Kr^-1 E^T lam F of the reference load vector vs results.u. The reduced matrix has condition
              number 1.3e9, so ANY independent solve (LU vs Cholesky, 1e-16 noise in K) moves u by ~2e-9 relative:
              the full solve is checked at 2e-8, and the conditioning-free parts (expand of bdStructure's own u_free,
              backward error of Kr and reduce) at 1e-13.
  derivatives forward-mode derivative of K, lam, Kr of the CasADi function along random directions of X, ref, props,
              axes vs central finite differences of the assembly of bdStructure rebuilt by
              bdfoil_v1.fsi.bdstructure.build_system (the port is never differentiated by finite differences).
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import scipy.linalg as sl

try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)       # below normal: shared machine
except Exception:                                                              # noqa: BLE001
    pass
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import reference  # noqa: E402  (puts bdToolbox and cosa on sys.path)

sys.path.insert(0, str(HERE.parents[3] / "bdfoil_v1" / "src"))

if os.environ.get("QWEN_AGENT_WORKDIR"):                                       # hidden acceptance: delivered copy
    sys.path.insert(0, os.environ["QWEN_AGENT_WORKDIR"])

import casadi as ca  # noqa: E402
import pytest  # noqa: E402
from bdfoil_v1.fsi import bdstructure as bds  # noqa: E402

from fsiad.beam import BeamModel  # noqa: E402

STATES = reference.STATES[:2]
TOL_VALUE, TOL_FREE_PARTS, TOL_SOLVE, TOL_DERIV = 1e-12, 1e-13, 2e-8, 1e-6
PROP_COLS = ["EA [N]", "EI1 [N.m^2]", "EI2 [N.m^2]", "GJ [N.m^2]"]
DOFS = ("ux", "uy", "uz", "rx", "ry", "rz")


# ------------------------------------------------------------------ reference objects
def numeric_inputs(setup) -> dict:
    """The four inputs of BeamModel's function from a setup (FsiSetup or a synthetic namespace)."""
    axes = np.vstack([np.eye(3) if s.axes is None else np.asarray(s.axes, float) for s in setup.supports])
    return dict(X=np.asarray(setup.fibre.X, float), ref=np.asarray(setup.fibre.ref, float),
                props=setup.elements[PROP_COLS].to_numpy(float), axes=axes)


def bds_system(setup, X, ref, props, axes):
    """bdStructure's LinearSystem3D rebuilt for perturbed inputs (build_system of bdfoil_v1, the production path)."""
    fibre = types.SimpleNamespace(node_ids=setup.fibre.node_ids, member_ids=setup.fibre.member_ids, X=X, ref=ref)
    import dataclasses  # noqa: PLC0415
    sups = [dataclasses.replace(s, axes=tuple(map(tuple, axes[3 * i:3 * i + 3]))) for i, s in enumerate(setup.supports)]
    return bds.build_system(fibre, EA=props[:, 0], EI1=props[:, 1], EI2=props[:, 2], GJ=props[:, 3], supports=sups,
                            name="check_beam")[1]


def rotation(w) -> np.ndarray:
    return sl.expm(np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float))


def synthetic_setup(n_nodes=11, seed=3, prescribed=0.0):
    """A random curved frame of other sizes than the foil: 3 supports (one without axes), one optionally prescribed."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_nodes)
    X = np.column_stack([0.3 * np.sin(0.4 * t), 0.2 * t, -0.15 * t + 0.05 * np.cos(t)]) + 0.01 * rng.standard_normal((n_nodes, 3))
    ref = rng.standard_normal((n_nodes - 1, 3))
    ref /= np.linalg.norm(ref, axis=1)[:, None]
    ref[:, 0] += 3.0                                                            # members run mostly along y and z: never parallel
    props = np.column_stack([5e9 * (1 + rng.random(n_nodes - 1)), 2e6 * (1 + rng.random(n_nodes - 1)),
                             1e8 * (1 + rng.random(n_nodes - 1)), 4e5 * (1 + rng.random(n_nodes - 1))])
    import pandas as pd  # noqa: PLC0415
    elements = pd.DataFrame(props, columns=PROP_COLS)
    fixed = {d: "fixed" for d in DOFS}
    specs = [(0, rotation([0.3, -0.5, 0.2]) @ np.eye(3), fixed),
             (6, None, {"ux": "free", "uy": "fixed", "uz": "fixed", "rx": "fixed", "ry": "free", "rz": "free"}),
             (9, rotation([-0.2, 0.4, 0.1]) @ np.eye(3), {"ux": "fixed", "uy": "free", "uz": "free", "rx": "free",
                                                          "ry": "free", "rz": "free"})]
    if prescribed:
        specs[2][2]["uz"] = prescribed
    ids = tuple(f"n{k}" for k in range(n_nodes))
    fibre = types.SimpleNamespace(X=X, ref=ref, node_ids=ids, member_ids=tuple(f"m{k}" for k in range(n_nodes - 1)))
    sups = tuple(bds.SupportPlacement(name=f"s{i}", node=k, S=float(k), residual=0.0,
                                      axes=None if a is None else tuple(map(tuple, a)), conditions=c)
                 for i, (k, a, c) in enumerate(specs))
    sy = bds.build_system(fibre, EA=props[:, 0], EI1=props[:, 1], EI2=props[:, 2], GJ=props[:, 3], supports=sups,
                          name="synthetic")[1]
    setup = types.SimpleNamespace(fibre=fibre, supports=sups, elements=elements, system=sy)
    return setup, {"setup": setup}


# ------------------------------------------------------------------ comparisons
def _rel(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(b).max(), 1e-300))


def check_values(ref, F=None, u_ref=None) -> dict:
    setup = ref["setup"]
    sy, inp = setup.system, numeric_inputs(setup)
    bm = BeamModel(ref)
    f = bm.function()
    out = f(**inp)
    K, lam, Kr = (np.asarray(out[k].full()) for k in ("K", "lam", "Kr"))
    free = sy.free
    res = {"n_nodes": int(inp["X"].shape[0]), "n_free": int(free.size), "free_equal": bool(np.array_equal(np.asarray(bm.free), free)),
           "K": _rel(K, sy.K), "lam": _rel(lam, sy.lam), "Kr": _rel(Kr, sy.K_r[np.ix_(free, free)]),
           "is_sx_function": bool(f.is_a("SXFunction")), "names_in": list(f.name_in()), "names_out": list(f.name_out())}
    if F is not None:
        rhs_ref = (sy.lam @ F)[free]
        res["reduce"] = _rel(bm.reduce(out["lam"], F).full().ravel(), rhs_ref)
        u_r = sy.lam @ u_ref                                                  # bdStructure's own solution, support axes
        u_free = u_r[free]
        res["expand"] = _rel(bm.expand(out["lam"], u_free).full().ravel(), u_ref)
        res["backward_error"] = float(np.abs(Kr @ u_free - bm.reduce(out["lam"], F).full().ravel()).max()
                                      / (np.abs(Kr).max() * np.abs(u_free).max()))
        u_free_port = sl.cho_solve(sl.cho_factor(Kr), bm.reduce(out["lam"], F).full().ravel())
        res["solve"] = _rel(bm.expand(out["lam"], u_free_port).full().ravel(), u_ref)
    return res


def check_derivatives(ref, seed=0, h_x=1e-6, h_p=1e-5, h_a=1e-6) -> dict:
    """Forward derivative of K, lam, Kr along one random direction per input family vs central FD of bdStructure."""
    setup = ref["setup"]
    inp = numeric_inputs(setup)
    free = setup.system.free
    f = BeamModel(ref).function()
    fwd = f.forward(1)
    rng = np.random.default_rng(seed)
    n_sup = inp["axes"].shape[0] // 3
    W = rng.standard_normal((n_sup, 3))
    dirs = {"X": rng.standard_normal(inp["X"].shape), "ref": rng.standard_normal(inp["ref"].shape),
            "props": inp["props"] * rng.standard_normal(inp["props"].shape),
            "axes": np.vstack([np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) @ inp["axes"][3 * i:3 * i + 3]
                               for i, w in enumerate(W)])}
    steps = {"X": h_x, "ref": h_x, "props": h_p, "axes": h_a}
    nominal = f(**inp)
    res = {}
    for name, d in dirs.items():
        seeds = {k: (d if k == name else np.zeros_like(v)) for k, v in inp.items()}
        out = fwd(*[inp[k] for k in ("X", "ref", "props", "axes")], *[nominal[k] for k in ("K", "lam", "Kr")],
                  *[seeds[k] for k in ("X", "ref", "props", "axes")])
        dK, dlam, dKr = (np.asarray(o.full()) for o in out)

        def at(s):
            x = dict(inp)
            if name == "axes":
                x["axes"] = np.vstack([sl.expm(s * np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]))
                                       @ inp["axes"][3 * i:3 * i + 3] for i, w in enumerate(W)])
            else:
                x[name] = inp[name] + s * d
            sy = bds_system(setup, **x)
            return sy.K, sy.lam, sy.K_r[np.ix_(free, free)]

        h = steps[name]
        p, m = at(h), at(-h)
        fd = [(a - b) / (2 * h) for a, b in zip(p, m)]
        res[name] = {"K": _rel(dK, fd[0]), "lam": _rel(dlam, fd[1]) if np.abs(fd[1]).max() > 0 else float(np.abs(dlam).max()),
                     "Kr": _rel(dKr, fd[2]), "scale_K": float(np.abs(fd[0]).max()), "step": h}
    return res


# ------------------------------------------------------------------ pytest
@pytest.fixture(scope="module", params=STATES, ids=[f"{a:g}_{b:g}" for a, b in STATES])
def state(request):
    return reference.load_state(*request.param)


def test_values_and_interface(state):
    r = check_values(state, state["results"].F, np.asarray(state["results"].u, float))
    assert r["free_equal"]
    assert r["is_sx_function"], "the function must be an SXFunction"
    assert r["names_in"] == ["X", "ref", "props", "axes"] and r["names_out"][:1] == ["K"] and "Kr" in r["names_out"]
    assert r["K"] < TOL_VALUE and r["lam"] < TOL_VALUE and r["Kr"] < TOL_VALUE, r


def test_solve_parts(state):
    r = check_values(state, state["results"].F, np.asarray(state["results"].u, float))
    assert r["reduce"] < TOL_FREE_PARTS and r["expand"] < TOL_FREE_PARTS and r["backward_error"] < TOL_FREE_PARTS, r
    assert r["solve"] < TOL_SOLVE, r


def test_derivatives_real(state):
    r = check_derivatives(state)
    for name, v in r.items():
        assert v["K"] < TOL_DERIV and v["Kr"] < TOL_DERIV and v["lam"] < TOL_DERIV, (name, v)


def test_other_sizes_and_support_without_axes():
    setup, ref = synthetic_setup(n_nodes=11)
    r = check_values(ref)
    assert r["n_nodes"] == 11 and r["free_equal"]
    assert r["K"] < TOL_VALUE and r["lam"] < TOL_VALUE and r["Kr"] < TOL_VALUE, r
    d = check_derivatives(ref, seed=1)
    for name, v in d.items():
        assert v["K"] < TOL_DERIV and v["Kr"] < TOL_DERIV and v["lam"] < TOL_DERIV, (name, v)
    setup2, ref2 = synthetic_setup(n_nodes=7, seed=5)                        # another size again
    assert check_values(ref2)["K"] < TOL_VALUE


def test_nonzero_prescribed_displacement_is_refused():
    _, ok = synthetic_setup()
    BeamModel(ok).function()                                                  # the valid model builds
    _, bad = synthetic_setup(prescribed=1e-3)
    with pytest.raises(NotImplementedError):
        BeamModel(bad)


# ------------------------------------------------------------------ script
def main():
    out = {}
    for st in STATES:
        ref = reference.load_state(*st)
        out[f"{st[0]:g}_{st[1]:g}"] = {"values": check_values(ref, ref["results"].F, np.asarray(ref["results"].u, float)),
                                       "derivatives": check_derivatives(ref)}
    _, syn = synthetic_setup(11)
    out["synthetic_11"] = {"values": check_values(syn), "derivatives": check_derivatives(syn, seed=1)}
    path = Path(__file__).resolve().parent / "results" / "beam.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
