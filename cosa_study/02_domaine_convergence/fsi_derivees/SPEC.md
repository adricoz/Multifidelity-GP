# fsiad: exact derivatives of the NP-LLT FSI of bdfoil_v1 (specification for the modules)

> Historical (2026-12-14): these modules now live in bdfoil_v1 as `bdfoil_v1.sensitivity`, entry point
> `Session.fsi_sensitivity`, tests in `bdfoil_v1/tests/sensitivity/`; `fsiad/` and its checks were removed from
> this folder (git history keeps them). `qwen_beam/` still imports `fsiad` and no longer runs.

Goal: d(6 foil coefficients)/d(16 Kulfan weights w) at a converged FSI state (attitude, speed fixed), EXACT:
CasADi re-implementation ("port") of the numpy code of bdfoil_v1 and bdStructure with every discrete decision
FROZEN at the reference state (segment/interval indices, branch of a limiter, clip side, nearest element, crossing
segment, grid allocation...). Frozen = exact on the active piece. Then the coupled implicit-function theorem.

## Hard rules
- NO approximation, no simplification of the physics, no "nearly equal" formula: the port must reproduce bdfoil_v1's
  numbers to ~1e-12 relative (round-off only). Finite differences are ONLY used as checks, never in fsiad.
- Never modify bdfoil_v1, bdStructure, MDS or cosa files. Monkeypatching inside a check process is allowed.
- Shared machine: run python at BelowNormal priority (`ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)`),
  at most 4 threads (`NUMBA_NUM_THREADS=4`, `OMP_NUM_THREADS=4`), no job longer than ~15 min, never several heavy jobs.
- Code in English, general and parametrisable (no hard-coded 41/103/294: read sizes from the reference objects).
  Refuse unsupported cases explicitly (raise NotImplementedError: e.g. flaps, calage, several crossings).
- No new dependency. CasADi 3.6.5 (SX for everything; MX only where a large sparse linear solve is needed).

## Environment
- Python: `<root>/Multifidelity-GP-Clean/.venv-mds/Scripts/python.exe` (Python 3.10.14, packages in requirements.txt)
- Folder: `cosa_study/02_domaine_convergence/fsi_derivees/` (this file). Package `fsiad/`, checks in `checks/`.
- `import reference` (from this folder) puts bdfoil_v1, bdToolbox (bdStructure) and cosa on sys.path.
  `ref = reference.load_state(32.0, 14.0)` returns the reference dict (see reference.py docstring: setup, tables,
  attitude, u, planform, extended, stations, geom, raw, case, loads, body, def_frames, def_q, p_jig, tr, results,
  weights, xf, structure...). Cached pickle in `reference/`. States: `reference.STATES`.
- bdfoil_v1's code: `<root>/bdfoil_v1/src/bdfoil_v1/` (geometry.py, solvers/npllt/{line,kernels,
  solver,backend}.py, polartable.py, post.py, forces.py, campaign.py (postprocess, _npllt_mesh), fsi/{interface,
  transfer,coupling,bdstructure}.py) and `<root>/bdToolbox/bdStructure/Code/` (element3d.py,
  solver3d.py, model3d.py, section_composite.py). Step-1 driver: `../results/lhs_run/fsi_npllt_check.py` (through_wall,
  npllt_aero). The NP-LLT aero of a deformed planform = reference.aero_factory (copy of npllt_aero).

## Conventions (fsiad/cas.py, already written and checked against scipy/numpy at 1e-15)
- (n, 3) arrays = SX (n, 3); 1-D = SX (n, 1). Numeric constants through `cas.dm()` before mixing with SX.
- `cas.Pchip(x_ref, y_ref, t_ref)`: scipy PchipInterpolator with frozen branches; `cas.interp_freeze/interp_eval`:
  np.interp with frozen segments; `cas.cross/dot/norm/scale_rows`; `cas.rodrigues_increment`; `cas.newton_root`
  (replaces brentq/bisection: Newton steps from the reference root = exact root and exact implicit derivative);
  `cas.rot_axis`. `fsiad/polars.py`: the polar cells P as one vector (layout, vector, view, replaced).
- Freeze decisions FROM THE REFERENCE NUMBERS (recompute them with numpy exactly as bdfoil_v1's code does, or read them
  from his objects), never from symbols.

## Modules and interfaces (each a class built from `ref`, exposing `function()` -> ca.Function with named I/O)
1. `fsiad/aero.py` `AeroModel(ref)`: deformed planform -> NP-LLT residual, coefficients, strip loads.
   inputs  le (n_st,3) deformed station leading edges (planform x,y,z, body frame), twist (n_st,1) [deg],
           G (n_p,1) circulation (circ.G), P (polars.layout(ref['tables']).size,1)
   outputs R (n_p,1) = 2|w|G - Cl (the solver's residual, Phillips form), Y (6,1) = Cx,Cy,Cz,Cmx,Cmy,Cmz of
           case.values, Ps/F/M (n_strip,3) = trf.strip_loads(...).P/.F/.M (BD frame).
   Chain: through_wall -> geometry.position (rotate, free-surface trim, resample, incidence, streamwise chord factor,
   snaps) -> line.build_line (_Curve, _end, spacing) -> kernels.velocity_matrix (images) -> residual (polar read
   at_alpha, Re weights) -> backend.solve forces/couples -> campaign.postprocess (post.strip_post, forces.coefficients;
   wave drag per the session's PostOptions) -> transfer.strip_loads. Chord c, section_idx, ms, flaps: constants.
2. `fsiad/interface.py` `StructureModel(ref)`: section properties -> beam geometry; displacement -> deformed
   planform; strip loads -> global nodal loads.
   inputs  sprops (n_st,7) per planform station [EA, EI1, EI2, GJ, beta, xs, ys] (setup.stiffness: sc = (xs, ys)),
           u (6*n_nodes,1) global DOFs, Ps/F/M (n_strip,3) BD frame (aero outputs)
   outputs le (n_st,3), twist (n_st,1) (fsi.interface.deform_planform), Fg (6*n_nodes,1) the global load vector
           bdStructure assembles from bds.load_set(fibre, transfer(...)) (to_body, section_frames of the deformed
           planform, c4_line, pull_back, transfer/locate, consistent loads), X (n_nodes,3), ref (n_el,3),
           props (n_el,4) [EA, EI1, EI2, GJ] of the elements, axes (3*n_sup,3) support axes rows (identity rows when a
           support has axes None).
   Everything of coupling.build_setup that depends on the stiffness (sc, X, mid-element properties, beta -> axis1 ->
   ref, support axes from smooth_tangent of the fibre, sc_loc) must follow sprops.
3. `fsiad/beam.py` `BeamModel(ref)`: bdStructure 3D frame.
   inputs  X, ref, props, axes (as above)
   outputs K (6n,6n) global stiffness, Kr (n_free,n_free) the reduced stiffness of the free DOFs of the rotated
           system, and the frozen numpy index array `free` + a function to map: u = lam^T E u_free, F_free = E^T lam F.
   Must match solver3d.LinearSystem3D(setup.model) (K, lam, constrained set, solve).
4. `fsiad/section.py` `SectionModel(profile_xy, chord, structure)`: profile y/c (n_pts,1) -> props (7,1)
   [EA, EI1, EI2, GJ, beta, xs, ys] = bdfoil_v1 fsi.bdstructure.composite_stiffness (bdStructure foil_section:
   airfoil_mesh + section_properties + Saint-Venant + Trefftz shear centre); and `kulfan_matrix(...)`: the exact
   linear map w -> profile y of the cosa section (cosa/src/foil_codes.FoilCodes.section, x fixed).
5. `fsiad/polars.py` dP/dw (NeuralFoil in CasADi) and `fsiad/coupled.py` (IFT) - written by the coordinator.

## Checks (one script per module in checks/, writes checks/results/<module>.json with the numbers)
- Values at the reference state(s): port vs the reference, max abs error / scale <= 1e-12 (report it; if larger, find why).
- Derivatives: CasADi jacobian vs central finite differences of the REFERENCE code (not of the port) along a few random
  directions, relative error ~1e-6 or better (state the step and the FD noise). Through the solved G for aero:
  total dY = Y_x - Y_G R_G^-1 R_x.
- Run the checks on at least 2 of reference.STATES.
- Report: a short French summary (what matches, at what level, what is frozen, any limit) at the end of your answer.
