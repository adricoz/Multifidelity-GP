"""Build the reference states not yet cached (reference.STATES)."""
import ctypes
import reference
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
for twa, tws in reference.STATES:
    s = reference.load_state(twa, tws)
    print(f"{twa}/{tws}: FSI {s['fsi'].status} in {s['fsi'].n_iter} it, fixed-point gap {s['fixed_point_gap']:.2e} m, "
          f"NPLLT residual {s['raw'].circulation.residual_max:.1e}, Cy {s['case'].values['Cy [-]']:.6f}", flush=True)
