"""fsiad.cas against scipy PchipInterpolator / np.interp (values, derivatives vs finite differences)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import casadi as ca
import numpy as np
from scipy.interpolate import PchipInterpolator
from fsiad import cas

rng = np.random.default_rng(0)
worst = 0.0
for trial in range(200):
    n = int(rng.integers(2, 9))
    x = np.sort(rng.uniform(-1, 3, n)); x = np.unique(x)
    n = x.size
    if n < 2:
        continue
    y = rng.normal(size=(n, 2)) if trial % 3 else np.cumsum(rng.uniform(-0.2, 1, (n, 2)), axis=0)
    t = rng.uniform(x[0] - 0.5, x[-1] + 0.5, 7)
    p = cas.Pchip(x, y, t)
    X, Y = ca.SX.sym("x", n), ca.SX.sym("y", n, 2)
    f = ca.Function("f", [X, Y], [p(X, Y, t), p(X, Y, t, nu=1)])
    v, dv = (np.asarray(a) for a in f(x, y))
    ref = PchipInterpolator(x, y, axis=0)
    sc = 1 + np.abs(ref(t)).max() + np.abs(ref.derivative()(t)).max()
    worst = max(worst, np.abs(v - ref(t)).max() / sc, np.abs(dv - ref.derivative()(t)).max() / sc)
print(f"pchip values/derivatives vs scipy: max error (relative to the magnitudes) {worst:.1e}")
xp = np.array([0.0, 1.0, 2.5, 4.0]); fp = np.array([1.0, -2.0, 0.5, 3.0]); q = np.array([-1, 0, 0.3, 1.0, 3.9, 4.0, 5])
v = np.asarray(ca.evalf(cas.interp_eval(q, xp, fp, cas.interp_freeze(q, xp)))).ravel()
print(f"interp vs numpy: {np.abs(v - np.interp(q, xp, fp)).max():.1e}")
th = ca.SX.sym("th", 2, 3); r = np.array([[0.1, 0.2, 0.3], [1, 0, 0]])
g = ca.Function("g", [th], [cas.rodrigues_increment(th, r, np.array([[0.1, -0.2, 0.05], [0, 0, 0]]))])
from scipy.spatial.transform import Rotation
t0 = np.array([[0.1, -0.2, 0.05], [0, 0, 0]])
print("rodrigues", np.abs(np.asarray(g(t0))[0] - (Rotation.from_rotvec(t0[0]).as_matrix() - np.eye(3)) @ r[0]).max())
