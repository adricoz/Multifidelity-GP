"""
Two exploration variants of the loop v2 (src/loop_v2.LoopV2 untouched), measured by the benchmark:
  AnyLevelFar  "far" = far from the sections with code data at ANY level (LoopV2: at the top level only);
  Mix          epsilon-greedy mixing (Bull 2011, JMLR 12, "Convergence rates of efficient global optimization"): each
               iteration ONE of the n_far_eval far picks is not chosen by expected improvement but is the next point of
               one fixed Sobol sequence over the whole admissible domain (seed FILL_SEED, the same for every run); the
               other picks are unchanged. Done by putting that point first in the far window, keeping it in the far
               set and giving it an infinite sigma (so its EI is the largest); its level and fixed point follow the
               loop's own rules.
  MixAnyLevel  both.
Use: python harness.py v2_mix <case> <seed> --loop variants:Mix   (or variants:AnyLevelFar, variants:MixAnyLevel)
"""
import numpy as np

import src.loop_v2 as lv2
from src.loop_v2 import LoopV2
from src.section_speed import sobol_sections

FILL_SEED = 777


class AnyLevelFar(LoopV2):
    def data_sections(self, level):
        if level != self.far_level:
            return super().data_sections(level)
        every = [LoopV2.data_sections(self, lv) for lv in range(1, self.surrogate.n_levels + 1)]
        return np.unique(np.vstack(every), axis=0)


class Mix(LoopV2):
    fill_index, fill_points, _fill = 0, None, None

    def iterate(self):
        pts, idx, nxt = sobol_sections(self.admissible, self.lower, self.upper, 1, start=self.fill_index,
                                       seed=FILL_SEED)
        self._fill, self.fill_index = pts[0], int(nxt)
        self.fill_points = (self.fill_points or []) + [pts[0].copy()]
        orig_sobol, orig_far = lv2.sobol_sections, lv2.far_sections

        def window(admissible, lower, upper, n, start=0, seed=0, center=None, radius=None, chunk=4096):
            w, i, nx = orig_sobol(admissible, lower, upper, n, start, seed, center, radius, chunk)
            if center is None and n == self.far_scan:          # the far window: the fill point first
                w, i = np.vstack([self._fill[None], w]), np.r_[i[0] if len(i) else start, i]
            return w, i, nx

        def far(distance, scale):
            mask, new_scale = orig_far(distance[1:], scale)       # the far rule on the real window only
            return np.r_[True, mask], new_scale

        lv2.sobol_sections, lv2.far_sections = window, far
        try:
            return super().iterate()
        finally:
            lv2.sobol_sections, lv2.far_sections = orig_sobol, orig_far

    def gain_sigmas(self, sections, att, grad, both, inc):
        sigma = super().gain_sigmas(sections, att, grad, both, inc)
        if self._fill is not None and len(sections) and np.allclose(sections[0], self._fill):
            sigma = np.array(sigma, dtype=float)
            sigma[0] = 1e6                                       # EI of the fill point = the largest
        return sigma


class MixAnyLevel(Mix, AnyLevelFar):
    pass
