"""dP/dw: NeuralFoil in CasADi vs bdfoil_v1's tables (values), and the Kulfan refit of bdfoil_v1 vs identity (exact)."""
import ctypes
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
import reference
from fsiad import polars
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
out = {}
ref = reference.load_state(32.0, 14.0)
tables = ref["tables"]
sha = polars._tables(tables)[0].section.sha256
P0 = polars.vector(tables)
P_nf, J = polars.dP_dw(tables, sha)
out["nf_vs_tables_max_abs"] = float(np.abs(P_nf - P0).max())
out["J_norm"] = float(np.abs(J).max())
# the refit of bdfoil_v1 on exact Kulfan coordinates: linear in w, identity derivative
from src.foil_codes import FoilCodes  # noqa: E402
from bdfoil_v1.neuralfoil_polars import _api  # noqa: E402
_, Airfoil, get_kulfan_parameters, _ = _api()
def refit(w):
    xy = np.asarray(FoilCodes.section(w).coordinates, float)
    p = get_kulfan_parameters(np.asarray(Airfoil(name="t", coordinates=xy).normalize().coordinates, float),
                              n_weights_per_side=8, normalize_coordinates=False)
    return np.r_[p["upper_weights"], p["lower_weights"], p["leading_edge_weight"], p["TE_thickness"]]
w0 = reference.MC2_WEIGHTS
r0 = refit(w0)
out["refit_minus_w_max"] = float(np.abs(r0[:16] - w0).max())
D = np.array([(refit(w0 + 1e-3 * e) - refit(w0 - 1e-3 * e)) / 2e-3 for e in np.eye(16)]).T
out["refit_jacobian_minus_identity_max"] = float(np.abs(D[:16] - np.eye(16)).max())
out["refit_jacobian_LE_TE_max"] = float(np.abs(D[16:]).max())
(HERE / "checks" / "results").mkdir(exist_ok=True)
(HERE / "checks" / "results" / "polars.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
