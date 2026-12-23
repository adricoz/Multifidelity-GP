"""
Arm v2_seq on the attitude bench: ../benchmark/seq.py's SeqLoop (loop v2, ONE section per iteration = the maximiser
of v2's far EI over the whole domain, maxei.MaxEILoop's reference maximiser), unchanged except where it is tied to the
one-unknown bench:
  - solve_batch (maxei: yaw bisection on the modelled Fy, cant and rake fixed) is replaced by the loop's own VPP on the
    model (LoopV2.solve_states = AttExactVpp: all n_att unknowns, exact sensitivities): the same definition of the EI
    (speed at the section's own equilibrium on the mean force model), solved for n_att unknowns, one section at a time;
  - n_ref = N_REF sections in the fixed Sobol set (the k5 task uses 4096: a sequential solve per section here makes
    that too slow for the 1 h wall cap; shortcut: N_REF, raise it if the wall cap allows);
  - the bench's wall cap (banc.py WALL) replaces SeqLoop's; no log pickle (out = None).
usage: python banc.py v2_seq <case> <seed> --base-arm v2 --loop seq_att:SeqAttLoop
       --option n_near_eval=0 --option n_far_eval=1 --option n_far_pool=1 --option far_scale=0.0   (= seq.OPTIONS)
"""
import numpy as np

import problem_att  # noqa: F401  (../benchmark on sys.path)
import seq

N_REF = 512
OPTIONS = seq.OPTIONS


class SeqAttLoop(seq.SeqLoop):
    n_ref = N_REF

    def solve_batch(self, z):
        _, speed, att, grad = self.arrays(self.solve_states(list(np.atleast_2d(z))))
        return speed, att, grad
