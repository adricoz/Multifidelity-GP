# Task: `fsiad/beam.py`, a CasADi (SX) port of the bdStructure 3D frame stiffness

Write `fsiad/beam.py` in the working directory. `fsiad/cas.py` (CasADi helpers) and `fsiad/__init__.py` are already there:
read `fsiad/cas.py` first (`dm`, `cross`, `dot`, `norm`, `fn`...). It is the 3rd module of a CasADi re-implementation of
the bdfoil_v1/bdStructure numpy code; the goal is the EXACT derivative of the stiffness with respect to the geometry and
the section properties. So the port must reproduce bdStructure's numbers to round-off (~1e-13 relative) and must be built
with symbolic CasADi SX expressions.

## Hard rules
- NO finite differences, NO numeric (numpy) copy of the matrices inside the function: K, lam and Kr must be SX expressions
  of the four SX inputs, so that CasADi can differentiate them exactly.
- NO hard-coded sizes (no 49, 48, 294, 287...): read every size from the reference object `ref` given to `BeamModel`.
- Never modify bdStructure or anything outside the working directory (read-only there).
- Constants (numpy) go through `cas.dm(...)` before being combined with SX; never write `numpy_array * SX` (numpy would
  take the operator). CasADi 3.6.5, `import casadi as ca`. Python and packages are already set up.
- Code and docstrings in English, short and clear.

## Interface
```python
class BeamModel:
    def __init__(self, ref: dict): ...
    # attributes set in __init__: n_nodes, n_el (= n_nodes - 1), ndof (= 6 n_nodes), n_free, n_sup (ints);
    #   free: numpy int array (n_free,) = ref['setup'].system.free (frozen); E: ca.DM sparse (ndof, n_free), E[free[j], j] = 1
    def function(self) -> ca.Function: ...     # SXFunction named 'beam'
    def expand(self, lam, u_free): ...         # lam^T E u_free   -> (ndof, 1)   (u in global axes from the free DOFs)
    def reduce(self, lam, F): ...              # E^T lam F        -> (n_free, 1) (free part of the rotated load vector)
```
`ref` is a dict; `__init__` reads ONLY these (all of them are plain objects, numpy arrays or ints):
- `ref['setup'].fibre.X` (n_nodes, 3) numpy, node coordinates (element k joins node k and node k+1);
- `ref['setup'].supports`: a sequence, support i has `.node` (int node index) (and `.axes`, ignored here);
- `ref['setup'].system.free` numpy int array of the free DOFs, and `ref['setup'].system.prescribed` (numpy; all zeros here).
`__init__` raises `NotImplementedError` if any prescribed value is nonzero (not supported).

`function()` has named inputs, in this order, all SX:
- `X` (n_nodes, 3) node coordinates; `ref` (n_el, 3) reference vector of each element; `props` (n_el, 4) per element
  [EA, EI1, EI2, GJ] with EIy = EI1 and EIz = EI2; `axes` (3 n_sup, 3): the support axes rows e1, e2, e3 of support i are
  `axes[3i:3i+3, :]` (identity rows when the support has no axes), support i sits at node `supports[i].node`.
and named outputs, in this order:
- `K` (ndof, ndof) global stiffness; `lam` (ndof, ndof) support rotation; `Kr` (n_free, n_free) the reduced matrix of the
  free DOFs of the rotated system.
Build it with `cas.fn("beam", {...inputs}, {...outputs})`. `K` should be assembled sparse (start from `ca.SX(ndof, ndof)`).

## Formulas to port (bdStructure, in `C:/Users/SIM/Desktop/Code-Adri/bdToolbox/bdStructure/Code/`; read these lines)
Element k (nodes xi = X[k], xj = X[k+1]); see `element3d.py` lines 38-73 and 143-156, `model3d.py` lines 453-469:
- `d = xj - xi`, `L = |d|`, `ex = d / L`; `yv = v - (v.ex) ex` with `v = ref[k]`; `ey = yv / |yv|`; `ez = ex x ey`;
  the rotation `R` (3x3) has the ROWS ex, ey, ez (`local_axes`). `T = blockdiag(R, R, R, R)` (12x12, `transformation_3d`).
- Local stiffness `k_loc` (12x12) = `local_stiffness_3d(EA, EIy, EIz, GJ, L)`, local DOF order [u v w tx ty tz] at node i then j:
  index sets `_AX=[0,6]`, `_TOR=[3,9]`, `_BZ=[1,5,7,11]`, `_BY=[2,4,8,10]`; axial `EA/L [[1,-1],[-1,1]]`, torsion `GJ/L [[1,-1],[-1,1]]`,
  bending `kb` (4x4, in the file) times `EIz` on `_BZ`, and `EIy * D kb D` on `_BY` with the sign matrix `D = diag(1,-1,1,-1)`
  (`_BY_SIGN`). All other entries are zero.
- Element matrix in global axes `K_e = T^T k_loc T` (12x12), added into K at the DOFs
  `[6k..6k+5, 6(k+1)..6(k+1)+5]` (see `solver3d.py` lines 99-112).
Support rotation, see `solver3d.py` lines 114-136: `lam = I (ndof)`; for each support i at node n with rows `Rs = axes[3i:3i+3, :]`:
  `lam[6n:6n+3, 6n:6n+3] = Rs` and `lam[6n+3:6n+6, 6n+3:6n+6] = Rs`. Then `K_r = lam K lam^T` and
  `Kr = K_r[free][:, free]` (rows and columns of the frozen free DOFs; the DOF indices are numeric, only the values are symbolic).
The solve of bdStructure (for your understanding, `solver3d.py` lines 179-188): `u_r[free] = solve(Kr, (lam F)[free])`,
`u_r[constrained] = 0`, `u = lam^T u_r`. `expand` and `reduce` are exactly `lam^T E` and `E^T lam` (use `ca.mtimes`; they must
work when `lam`, `u_free`, `F` are DM (numbers) as well as SX).

## Deliverables and checks
- `fsiad/beam.py` only (plus an optional short `tests/test_beam.py` of your own).
- Visible self-check: run `python self_check.py` in the working directory. It builds a random 9-node frame with bdStructure and compares K, lam,
  Kr, the free set and the forward derivative of Kr along random directions of X, ref and props with finite differences of
  bdStructure. Expected: all errors below 1e-9 (K, lam, Kr about 1e-15). A hidden acceptance suite (real foil structure of
  49 nodes with other sizes also tested, axes derivative, load-vector solve) runs when you call `finish`.
- Tip: in CasADi SX a block assignment such as `lam[a:b, a:b] = Rs` and `K[dofs, dofs] = K[dofs, dofs] + Ke` (`dofs` a python list of
  ints) both work; or build the global matrix as a sum of `P^T Ke P` with a numeric selection matrix. Print shapes when in doubt.
