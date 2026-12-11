"""The polar cells P of bdfoil_v1 PolarTables as one vector (the parameters through which the section's
aerodynamics enters the FSI), and dP/dw by CasADi through NeuralFoil.

Layout: for each table (index k of ``tables``, as the NP-LLT reads them by section_idx), each Reynolds node j, each
column c in COLUMNS, every alpha of that polar (all of them, branch or not): P[offset(k, j, c) + i].
The alpha grids are not parameters (fixed inputs of NeuralFoil / XFOIL).
"""
from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

COLUMNS = ("cl", "cd", "cm")


@dataclass(frozen=True)
class Layout:
    keys: tuple          # (k, j, column) in order
    offsets: tuple       # start of each key
    sizes: tuple         # n_alpha of each key
    alphas: tuple        # numeric alpha grid of each (k, j) polar, per key
    size: int

    def slice(self, k: int, j: int, column: str) -> slice:
        i = self.keys.index((k, j, column))
        return slice(self.offsets[i], self.offsets[i] + self.sizes[i])


def _tables(tables):
    return list(tables.values()) if isinstance(tables, dict) else list(tables)


def layout(tables) -> Layout:
    keys, offsets, sizes, alphas, off = [], [], [], [], 0
    for k, table in enumerate(_tables(tables)):
        for j, polar in enumerate(table.polars):
            n = len(polar.alpha)
            for c in COLUMNS:
                keys.append((k, j, c))
                offsets.append(off)
                sizes.append(n)
                alphas.append(np.asarray(polar.alpha, float))
                off += n
    return Layout(tuple(keys), tuple(offsets), tuple(sizes), tuple(alphas), off)


def vector(tables) -> np.ndarray:
    """Numeric P of ``tables`` in the layout order."""
    return np.concatenate([np.asarray(getattr(polar, c), float)
                           for table in _tables(tables) for polar in table.polars for c in COLUMNS])


def view(P, lay: Layout, k: int, j: int, column: str):
    """The cells (n_alpha, 1) of polar (table k, node j) column ``column`` in an SX/DM/numpy P."""
    return P[lay.slice(k, j, column)]


def replaced(tables, P: np.ndarray):
    """Copies of ``tables`` whose cl/cd/cm are those of the numeric vector P (for finite-difference checks of code that
    reads PolarTables)."""
    import dataclasses  # noqa: PLC0415
    lay = layout(tables)
    out = []
    for k, table in enumerate(_tables(tables)):
        polars = [dataclasses.replace(polar, **{c: np.array(P[lay.slice(k, j, c)], float) for c in COLUMNS})
                  for j, polar in enumerate(table.polars)]
        out.append(dataclasses.replace(table, polars=tuple(polars)))
    return {k: t for k, t in zip(tables.keys(), out)} if isinstance(tables, dict) else out


def dP_dw(tables, section_sha256: str) -> tuple[np.ndarray, np.ndarray]:
    """(P_nf, J): the cells recomputed by NeuralFoil in CasADi at the Kulfan parameters bdfoil_v1 refitted from the .xf
    (neuralfoil_polars.kulfan_fit, what it fed NeuralFoil), and J = dP/dw (layout size, 16) with respect to the 16 Kulfan
    weights (upper 8, lower 8) of the section ``section_sha256``; cells of other sections get 0.
    The refit is a linear least squares on coordinates that normalize() leaves unchanged (LE at (0, 0), TE mid-point at
    (1, 0) for every w), so d(refit)/dw = identity on the 16 weights and 0 on the LE weight and TE thickness: exact
    (checks/check_polars.py verifies it). Requires polars without NeuralFoil confidence cut (no filled point)."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "lhs_run"))
    from chain_derivatives import neuralfoil_jacobian  # noqa: PLC0415
    from bdfoil_v1 import neuralfoil_polars as nfp  # noqa: PLC0415
    lay = layout(tables)
    P_nf = np.full(lay.size, np.nan)
    J = np.zeros((lay.size, 16))
    for k, table in enumerate(_tables(tables)):
        if table.section.sha256 != section_sha256:
            P_nf[[i for key, off, n in zip(lay.keys, lay.offsets, lay.sizes) if key[0] == k
                  for i in range(off, off + n)]] = vector([table])
            continue
        for polar in table.polars:
            if np.any(np.asarray(polar.filled, bool)) or len(polar.alpha) != len(table.polars[0].alpha):
                raise NotImplementedError("NeuralFoil polar cut or filled by the confidence rule: not differentiable")
        value, jac = neuralfoil_jacobian(nfp.kulfan_fit(table.section).parameters, list(table.polars))
        for j in range(len(table.polars)):
            for ci, c in enumerate(COLUMNS):
                s = lay.slice(k, j, c)
                P_nf[s] = value[ci, j]
                J[s] = jac[ci, j]
    return P_nf, J
