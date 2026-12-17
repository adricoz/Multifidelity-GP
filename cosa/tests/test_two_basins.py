"""
Two-basin stress test of COSA (audit 2026-12-17, defect 1.1). tests/two_basins.py runs the REAL
RealFoilProblem, start_design and VPPSectionOptimizer (settings of the real runs) on an analytic problem
whose optimum is known exactly; only the codes, the VPP and the section family are stand-ins.

Truth: 2 section scores z in [-3, 3]^2; profile drag cd0(z) with a local basin at z = (-1, 0) (0.2 kt)
and a better global one at z = (2, 1) (0.3 kt); the VPP balances the side force in yaw, and the
equilibrium yaw moves by c_shift degrees per unit of z1. True speed V(z) = V0 - G [cd0(z) + KI T^2], so
the optimum is z = (2, 1) whatever c_shift. loss = V(true optimum) - V(COSA's incumbent) [kt].

Measured on 2026-12-17 (40 batches, mode pool; loss, code runs in the global basin / all, time):
    c_shift 0.5, seeds 0 / 1 / 2: loss 0.0000 kt; 136 / 405, 133 / 421, 131 / 420; 314, 330, 200 s
    c_shift 1.0, seeds 0 / 1 / 2: loss 0.1000 kt (incumbent in the local basin); 3 / 291, 3 / 257, 4 / 259;
                                  144, 180, 103 s
(3 runs in parallel; the audit: c_shift 0 to 0.75 found 7 times out of 7, c_shift 1 found 0 times out of 3.)
Today c_shift 0.5 finds the global optimum and c_shift 1.0 does not (the test is xfail strict): COSA has
no global-exploration guarantee; the day it passes, the suite says so (XPASS -> failure) and the xfail
must go. Each run takes minutes: marked slow.
"""
import pytest

from two_basins import run

pytestmark = pytest.mark.slow


def test_small_shift_finds_global_optimum():
    assert run(0.5, seed=0)["loss"] <= 1e-3


@pytest.mark.xfail(strict=True, reason="audit 2026-12-17 defect 1.1: no global-exploration guarantee, "
                                       "COSA stays in the local basin when the equilibrium yaw shifts "
                                       "1 deg per score (target of a later lot)")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_large_shift_finds_global_optimum(seed):
    assert run(1.0, seed)["loss"] <= 1e-3
