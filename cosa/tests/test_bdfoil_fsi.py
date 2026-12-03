"""BdfoilFSI (the FSI model learned from bdfoil_v1) and the cavitation check, without running bdfoil_v1."""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bdfoil_fsi import BdfoilFSI, cavitation  # noqa: E402


def _results(n=8, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        att = rng.uniform([0, -1, 0], [5, 1, 4])
        v = rng.uniform(8, 24)
        b = np.array([0.001 * att[2], -0.002, 0.0, 0.0, 0.0, 0.0, 0.0005, 0.0003, -0.0001])
        out.append({"ok": True, "attitude": att.tolist(), "speed_kt": v, "delta": (b * v ** 2).tolist(),
                    "margin_p20": 1.0 - v / 30, "margin_min": 0.8 - v / 30, "xtr": [0.03, 0.03]})
    return out


def test_slopes_follow_v2_and_stiffness():
    res = _results()
    fsi = BdfoilFSI(res, anchor_ratio=0.8)
    att = np.array(res[0]["attitude"])
    d1 = fsi(att[None], 10.0, 0.8)[0]                      # the anchor itself: ratio / anchor_ratio = 1
    d2 = fsi(att[None], 20.0, 0.8)[0]
    assert np.allclose(d2, 4 * d1)                          # V^2
    assert np.allclose(fsi(att[None], 10.0, 1.6)[0], 2 * d1)    # twice softer section: twice the delta
    assert np.allclose(d1[1], -0.002 * 100, rtol=1e-2)      # the data back (smoothing 1e-3)


def test_pickle_and_few_states():
    fsi = BdfoilFSI(_results(3))                            # < 5 states: mean slope
    again = pickle.loads(pickle.dumps(BdfoilFSI(_results())))
    assert fsi([[1, 0, 1]], 12.0).shape == (1, 9)
    assert again([[1, 0, 1]], 12.0).shape == (1, 9)


def test_cavitation():
    res = _results() + [None, {"ok": False, "errors": []}]
    cav = cavitation(res, 0.0)
    assert cav["n_failed"] == 1 and cav["feasible"] == (min(r["margin_p20"] for r in res[:8]) >= 0)
    assert not cavitation(res, 0.9)["feasible"]
    assert not cavitation([None], 0.0)["feasible"]
