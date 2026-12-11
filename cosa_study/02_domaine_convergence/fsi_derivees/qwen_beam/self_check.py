"""Visible self-check of fsiad/beam.py (run: python self_check.py). A random 3D frame of 9 nodes, 2 supports (one with
rotated axes), bdStructure as the independent reference: K, lam, Kr, free set, and the derivative of Kr along a random
direction of X, ref and props against central finite differences of bdStructure's assembly."""
import sys
import types

import numpy as np

sys.path.insert(0, r"C:/Users/SIM/Desktop/Code-Adri/bdToolbox")
sys.path.insert(0, ".")
from bdStructure.Code.model3d import Model3D, Support3D  # noqa: E402
from bdStructure.Code.solver3d import LinearSystem3D  # noqa: E402

from fsiad.beam import BeamModel  # noqa: E402


def make(X, ref, props, axes):
    m = Model3D("t")
    for k, x in enumerate(X):
        m.add_node(f"n{k}", *map(float, x))
    for k in range(len(X) - 1):
        m.add_member(f"m{k}", f"n{k}", f"n{k + 1}", EA=props[k, 0], EIy=props[k, 1], EIz=props[k, 2], GJ=props[k, 3],
                     ref_vector=tuple(ref[k]))
    m.add_support(Support3D.fixed("n0"))
    m.add_support(Support3D("n5", uy="fixed", uz="fixed", rx="fixed", axes=axes))
    return LinearSystem3D(m)


rng = np.random.default_rng(1)
n = 9
X = np.column_stack([0.2 * np.sin(0.5 * np.arange(n)), 0.25 * np.arange(n), -0.1 * np.arange(n)])
ref = rng.standard_normal((n - 1, 3))
ref[:, 0] += 3.0
props = np.array([5e9, 2e6, 1e8, 4e5]) * (1.0 + rng.random((n - 1, 1)))
c, s = np.cos(0.4), np.sin(0.4)
axes = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
sy = make(X, ref, props, axes)
setup = types.SimpleNamespace(fibre=types.SimpleNamespace(X=X), supports=[types.SimpleNamespace(node=0), types.SimpleNamespace(node=5)],
                              system=sy)
bm = BeamModel({"setup": setup})
f = bm.function()
ax = np.vstack([np.eye(3), axes])
out = f(X=X, ref=ref, props=props, axes=ax)
err = lambda a, b: float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())
print("K", err(out["K"], sy.K), "lam", err(out["lam"], sy.lam), "Kr", err(out["Kr"], sy.K_r[np.ix_(sy.free, sy.free)]))
print("free equal:", np.array_equal(bm.free, sy.free))
fwd = f.forward(1)
for name, base in (("X", X), ("ref", ref), ("props", props)):
    d = rng.standard_normal(base.shape) * (props if name == "props" else 1.0)
    ins = dict(X=X, ref=ref, props=props, axes=ax)
    seeds = {k: (d if k == name else np.zeros_like(v)) for k, v in ins.items()}
    dKr = fwd(*ins.values(), out["K"], out["lam"], out["Kr"], *seeds.values())[2].full()
    h = 1e-6 if name != "props" else 1e-5
    def kr(s):
        a = dict(X=X, ref=ref, props=props); a[name] = base + s * d
        y = make(a["X"], a["ref"], a["props"], axes)
        return y.K_r[np.ix_(y.free, y.free)]
    print("dKr /", name, err(dKr, (kr(h) - kr(-h)) / (2 * h)))
