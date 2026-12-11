"""Tests of fsiad.beam.BeamModel against bdStructure (K, lam, Kr, expand/reduce, exact derivatives)."""
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, r"C:/Users/SIM/Desktop/Code-Adri/bdToolbox")
from bdStructure.Code.model3d import Model3D, Support3D  # noqa: E402
from bdStructure.Code.solver3d import LinearSystem3D  # noqa: E402

from fsiad.beam import BeamModel  # noqa: E402

rng = np.random.default_rng(7)


def _model(n=9, seed=1):
    r = np.random.default_rng(seed)
    X = np.column_stack([0.2 * np.sin(0.5 * np.arange(n)), 0.25 * np.arange(n), -0.1 * np.arange(n)])
    ref = r.standard_normal((n - 1, 3))
    ref[:, 0] += 3.0
    props = np.array([5.0, 2.0, 1.0, 0.4]) * (1.0 + r.random((n - 1, 1)))
    c, s = np.cos(0.4), np.sin(0.4)
    axes = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    m = Model3D("t")
    for k, x in enumerate(X):
        m.add_node(f"n{k}", *map(float, x))
    for k in range(n - 1):
        m.add_member(f"m{k}", f"n{k}", f"n{k + 1}", EA=props[k, 0], EIy=props[k, 1], EIz=props[k, 2],
                     GJ=props[k, 3], ref_vector=tuple(ref[k]))
    m.add_support(Support3D.fixed("n0"))
    m.add_support(Support3D("n5", uy="fixed", uz="fixed", rx="fixed", axes=axes))
    sy = LinearSystem3D(m)
    setup = types.SimpleNamespace(
        fibre=types.SimpleNamespace(X=X),
        supports=[types.SimpleNamespace(node=0), types.SimpleNamespace(node=5)],
        system=sy,
    )
    return BeamModel({"setup": setup}), sy, dict(X=X, ref=ref, props=props, axes=np.vstack([np.eye(3), axes]))


def relerr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.abs(a - b).max() / np.abs(b).max()


def test_sizes_and_free():
    bm, sy, _ = _model()
    assert bm.n_nodes == 9 and bm.n_el == 8 and bm.ndof == 54
    assert bm.n_sup == 2
    assert np.array_equal(bm.free, sy.free)
    assert bm.n_free == bm.free.size


def test_matrices():
    bm, sy, ins = _model()
    out = bm.function()(**ins)
    assert relerr(out["K"], sy.K) < 1e-13
    assert relerr(out["lam"], sy.lam) < 1e-13
    assert relerr(out["Kr"], sy.K_r[np.ix_(sy.free, sy.free)]) < 1e-13


def test_expand_reduce_dm():
    bm, sy, ins = _model()
    out = bm.function()(**ins)
    lam, K = np.asarray(out["lam"]), np.asarray(out["K"])
    u_free = rng.standard_normal(bm.n_free)
    F = rng.standard_normal(bm.ndof)
    u = np.asarray(bm.expand(lam, u_free))
    assert u.shape == (bm.ndof, 1)
    # reference: u_global = lam^T u_r with u_r[free] = u_free, u_r[constrained] = 0
    u_r = np.zeros(bm.ndof)
    u_r[bm.free] = u_free
    assert relerr(u, (lam.T @ u_r).reshape(-1, 1)) < 1e-13
    r = np.asarray(bm.reduce(lam, F))
    F_r = lam @ F
    assert relerr(r, F_r[bm.free].reshape(-1, 1)) < 1e-13


def test_expand_reduce_sx():
    import casadi as ca

    bm, sy, ins = _model()
    out = bm.function()(**ins)
    lam = ca.DM(np.asarray(out["lam"]))
    u_free = ca.SX.sym("uf", bm.n_free, 1)
    F = ca.SX.sym("F", bm.ndof, 1)
    u = bm.expand(lam, u_free)
    r = bm.reduce(lam, F)
    assert isinstance(u, (ca.SX, ca.MX)) and isinstance(r, (ca.SX, ca.MX))
    gu = ca.Function("gu", [u_free, F], [u, r])
    uf = rng.standard_normal(bm.n_free)
    Fv = rng.standard_normal(bm.ndof)
    u_r = np.zeros(bm.ndof)
    u_r[bm.free] = uf
    assert relerr(gu(uf, Fv)[0], (np.asarray(out["lam"]).T @ u_r).reshape(-1, 1)) < 1e-13
    assert relerr(gu(uf, Fv)[1], (np.asarray(out["lam"]) @ Fv)[bm.free].reshape(-1, 1)) < 1e-13


def test_derivatives():
    bm, sy, ins = _model()
    f = bm.function()
    out = f(**ins)
    fwd = f.forward(1)
    for name, base in (("X", ins["X"]), ("ref", ins["ref"]), ("props", ins["props"]), ("axes", ins["axes"])):
        d = rng.standard_normal(base.shape)
        if name == "axes":  # keep rows orthonormal: FD along R(s) = expm(sW) @ R with W skew-symmetric
            d[:3] = 0.0
            w = rng.standard_normal(3)
            W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
            K = W @ W
            d[3:] = base[3:] @ W  # dR/ds at s = 0
            R0 = base[3:].copy()

            def rot(A, a):
                c, s = np.cos(a), np.sin(a)
                return (c * np.eye(3) + s * W + (np.cosh(a) - 1) * K) @ A
        seeds = {k: (d if k == name else np.zeros_like(v)) for k, v in ins.items()}
        dKr = np.asarray(fwd(*ins.values(), out["K"], out["lam"], out["Kr"], *seeds.values())[2])
        h = 1e-5 if name in ("props", "axes") else 1e-6

        def kr(s):
            a = dict(ins)
            a[name] = base + s * d
            if name == "axes":
                a["axes"][3:] = rot(R0, s)
            m = Model3D("t")
            for k, x in enumerate(a["X"]):
                m.add_node(f"n{k}", *map(float, x))
            for k in range(len(a["X"]) - 1):
                m.add_member(f"m{k}", f"n{k}", f"n{k + 1}", EA=a["props"][k, 0], EIy=a["props"][k, 1],
                             EIz=a["props"][k, 2], GJ=a["props"][k, 3], ref_vector=tuple(a["ref"][k]))
            m.add_support(Support3D.fixed("n0"))
            c, s2 = np.cos(0.4), np.sin(0.4)
            ax = a["axes"][3:]
            m.add_support(Support3D("n5", uy="fixed", uz="fixed", rx="fixed", axes=ax))
            y = LinearSystem3D(m)
            return y.K_r[np.ix_(y.free, y.free)]

        assert relerr(dKr, (kr(h) - kr(-h)) / (2 * h)) < 1e-9


def test_prescribed_raises():
    bm, sy, _ = _model()
    sy2 = types.SimpleNamespace(free=sy.free, prescribed=np.array([0.0, 1.0]))
    setup = types.SimpleNamespace(fibre=types.SimpleNamespace(X=np.zeros((9, 3))),
                                 supports=[types.SimpleNamespace(node=0)], system=sy2)
    with pytest.raises(NotImplementedError):
        BeamModel({"setup": setup})
