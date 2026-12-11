"""Tools shared by the notebooks of this folder (section study of the Intens C-foil): reading the computed sections,
their geometry (zero-lift angle, stiffness), their 2-D polars (NeuralFoil, XFOIL), least-squares laws, steepest-slope
paths with constraints, and the slider figure of a path. No VPP here: the equilibria are read from results/.

Conventions: a section is its 16 Kulfan weights w (8 upper, 8 lower) or its 10 PCA scores z; "shift" = z - z_MC2;
MC2 (the current section of the boat) is always the first section. Angles in degrees, lengths in chords."""
import subprocess
import sys
import tempfile
from itertools import combinations_with_replacement
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.integrate import trapezoid

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "cosa" / "src").exists())      # Multifidelity-GP-Clean
OUT = Path(__file__).resolve().parent / "results"
CODE, N_NODES = "nf_llt", 5                       # aero code and nodes per angle of the files read
EFFORTS = OUT / f"efforts_{CODE}_n{N_NODES}"
TE_THICKNESS = 0.00197                            # trailing-edge thickness of the section family [chord]
PCA_RUN = "2026-11-26_1221_section_pca_free_ixxv095"   # the section domain of the hypercube
REYNOLDS, N_CRIT, XTR, NF_MODEL = 5e6, 1.0, 0.1, "xxxlarge"   # the flow of the chain (cosa/src/foil_codes.py, FLOW)
ALPHAS = np.arange(-10.0, 10.01, 0.5)             # incidences of the cached NeuralFoil polars [deg]
POLAR_FILE = OUT / f"polars_neuralfoil_re{REYNOLDS:.0e}_xtr{XTR:g}.npz"
XFOIL_EXE = Path(r"C:\Users\SIM\Outils - banulsdesign\bdToolbox\soft\xfoil.exe")
BDFOIL_SRC = Path(r"C:\Users\SIM\Desktop\Code-Adri\bdfoil_v1\src")
ANGLES = ["cant", "rake", "yaw"]
SCORE_NAMES = [f"z{j}" for j in range(10)]

sys.path.insert(0, str(ROOT / "cosa"))
from src.section_domain import load_search_space  # noqa: E402
from src.section_pca import section_coordinates, section_stiffness  # noqa: E402

THETA = np.linspace(0.0, np.pi, 2001)             # x / c = (1 - cos theta) / 2: fine near both edges
X = 0.5 * (1.0 - np.cos(THETA))


# --- small numerical tools ------------------------------------------------------------------------------------------
def unit(v):
    """v / |v|."""
    return np.asarray(v, float) / np.linalg.norm(v)


def angle(u, v):
    """Angle [deg] between two directions."""
    return float(np.degrees(np.arccos(np.clip(unit(u) @ unit(v), -1.0, 1.0))))


def remove(g, *others):
    """g without its part in the span of the other directions (orthogonal projection)."""
    q, _ = np.linalg.qr(np.column_stack(others))
    return g - q @ (q.T @ g)


def polynomial(v, degree=2):
    """Columns of the polynomial of degree 1 or 2 in the variables v (m, n): 1, v_i, and v_i v_j (i <= j)."""
    v = np.atleast_2d(np.asarray(v, float))
    pairs = np.array(list(combinations_with_replacement(range(v.shape[1]), 2)))
    return np.hstack([np.ones((len(v), 1)), v] + ([v[:, pairs[:, 0]] * v[:, pairs[:, 1]]] if degree == 2 else []))


def fit(v, y):
    """Coefficients of the degree-2 law of y in the variables v (least squares); y (m,) or (m, k)."""
    return np.linalg.lstsq(polynomial(v), y, rcond=None)[0]


def law(coef, v):
    """Value of a degree-2 law at the points v (m, n) or (n,)."""
    return polynomial(v) @ coef


def law_gradient(coef, v):
    """Gradient of a degree-2 law (coefficients for n variables) at one point v (n,)."""
    n = len(v)
    pairs = np.array(list(combinations_with_replacement(range(n), 2)))
    q = np.zeros((n, n))
    q[pairs[:, 0], pairs[:, 1]] = coef[1 + n:1 + n + len(pairs)]
    return coef[1:1 + n] + (q + q.T) @ np.asarray(v, float)


def leave_one_out(A, y):
    """Rms error when each point is predicted by the least-squares formula fitted WITHOUT it (exact formula)."""
    leverage = np.einsum("ij,ji->i", A, np.linalg.pinv(A))
    return np.sqrt(np.mean(((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) / (1 - leverage)) ** 2))


def explained(v, y, degree=2):
    """Share of the spread of y explained by a polynomial of v on points it has not seen (R2 leave-one-out)."""
    return 1 - leave_one_out(polynomial(v, degree), y) ** 2 / np.var(y)


# --- geometry of a section ------------------------------------------------------------------------------------------
def shape_of(w):
    """Upper side, lower side, camber line and thickness on the grid X, for Kulfan weights (m, 16) or (16,)."""
    xy = section_coordinates(np.atleast_2d(w), X, TE_THICKNESS)
    up, lo = xy[:, :len(X)], xy[:, len(X):]
    return up, lo, (up + lo) / 2, up - lo


def alpha0_of(w):
    """Zero-lift angle of thin-airfoil theory [deg]: -(1/pi) int y_c'(x) (cos theta - 1) d theta. Linear in w."""
    camber = shape_of(w)[2]
    slope = np.gradient(camber, X, axis=1)
    slope[:, 0], slope[:, -1] = slope[:, 1], slope[:, -2]
    return -np.degrees(trapezoid(slope * (np.cos(THETA) - 1.0), THETA, axis=1) / np.pi)


def stiffness(w):
    """(Ixx, Ixx / v) of sections (m, 16), with v = half the maximum thickness: the definition of the section domain."""
    return section_stiffness(np.atleast_2d(w), TE_THICKNESS)


# --- the 10 geometric characteristics (caracteristiques_et_polaire.ipynb) ------------------------------------------
def modes_of(w, n_modes=8):
    """Modes of the camber line, K_n = -(1/pi) int y_c'(x) (cos n theta - 1) d theta [deg] (K_1 = alpha0), and of the
    thickness, B_n = sine series of t(theta) [% chord], for Kulfan weights (m, 16): DataFrame (m, 2 n_modes)."""
    _, _, camber, thickness = shape_of(w)
    slope = np.gradient(camber, X, axis=1)
    slope[:, 0], slope[:, -1] = slope[:, 1], slope[:, -2]
    K = {f"K{n}": -np.degrees(trapezoid(slope * (np.cos(n * THETA) - 1.0), THETA, axis=1) / np.pi) for n in range(1, n_modes + 1)}
    B = {f"B{n}": 100 * 2 / np.pi * trapezoid((thickness - TE_THICKNESS * X) * np.sin(n * THETA), THETA, axis=1)
         for n in range(1, n_modes + 1)}
    return pd.DataFrame({**K, **B})


def characteristics(data, n_modes=8, min_new=0.05):
    """As many independent geometric characteristics as there are scores, chosen in the order K1, B1, K2, B2, ... (a
    mode is kept if a share > min_new of its variation is not given by the modes already kept); K2 is replaced by the
    moment Cm0 = pi/2 (K1 - K2). Every one is LINEAR in the scores: f = f_MC2 + M (z - z_MC2), M invertible, so the
    characteristics rebuild the section exactly. Returns a namespace: keys, names, values (m, n) of the sections of
    `data`, M (n, n), spread (n,) = standard deviation over `data`, to_scores (n, n): column j = change of the scores
    for +1 spread of characteristic j, of(w) = the characteristics of any Kulfan weights."""
    def named(w):
        m = modes_of(w, n_modes)
        return m.assign(K2=np.pi / 2 * np.radians(m["K1"] - m["K2"]))
    labels = {"K1": "alpha0 [deg]", "K2": "Cm0 [-]", **{f"K{n}": f"camber mode {n} [deg]" for n in range(3, n_modes + 1)},
              "B1": "thickness mode 1 (overall) [% chord]", "B2": "thickness mode 2 (forward) [% chord]",
              **{f"B{n}": f"thickness mode {n} [% chord]" for n in range(3, n_modes + 1)}}
    order = [name for n in range(1, n_modes + 1) for name in (f"K{n}", f"B{n}")]
    modes = named(data.weights)
    slopes = np.linalg.lstsq(np.column_stack([np.ones(len(data.dz)), data.dz]), modes[order].to_numpy(), rcond=None)[0][1:].T
    kept, basis = [], []
    for name, m in zip(order, slopes):
        v = m / modes[name].std()
        new = v - sum((v @ b) * b for b in basis)
        if np.linalg.norm(new) / np.linalg.norm(v) > min_new and len(kept) < data.dz.shape[1]:
            kept.append(name)
            basis.append(new / np.linalg.norm(new))
    assert len(kept) == data.dz.shape[1], "fewer independent modes than scores: raise n_modes or lower min_new"
    M, spread = slopes[[order.index(name) for name in kept]], modes[kept].std().to_numpy()
    return SimpleNamespace(keys=kept, names=[labels[name] for name in kept], values=modes[kept].to_numpy(), M=M, spread=spread,
                           to_scores=np.linalg.inv(M) * spread, of=lambda w: named(np.atleast_2d(w))[kept].to_numpy())


# --- the computed sections ------------------------------------------------------------------------------------------
def load(twa=45.0):
    """The hypercube and MC2 at one wind angle. Returns a namespace: runs (one row per section and wind speed, with
    'speed vs MC2 [kt]'), mc2_runs, names (MC2 first), scores, weights, dz = scores - scores of MC2, row_of (name ->
    row), alpha0 [deg] of every section, c (alpha0 = alpha0_MC2 + c . dz), B_z (weights = weights_MC2 + dz @ B_z),
    family (the section domain: family.contains(weights))."""
    runs = pd.read_csv(OUT / f"lhs_twa{twa:.0f}_{CODE}_n{N_NODES}.csv")
    runs = runs[runs["converged"] == True].astype({"tws": float})                       # noqa: E712
    mc2_runs = pd.read_csv(OUT / f"mc2_twa{twa:.0f}_{CODE}.csv").astype({"tws": float})
    mc2 = mc2_runs["section_file"].iloc[0]
    runs["speed vs MC2 [kt]"] = runs["speed"] - runs["tws"].map(mc2_runs.set_index("tws")["speed"])
    names = [mc2, *[n for n in runs["section_file"].unique() if n != mc2]]
    scores = np.array([np.load(EFFORTS / f"{n}.npz")["scores"] for n in names])
    weights = np.array([np.load(EFFORTS / f"{n}.npz")["weights"] for n in names])
    dz, alpha0 = scores - scores[0], alpha0_of(weights)
    ones = np.column_stack([np.ones(len(dz)), dz])
    family, _, _ = load_search_space(ROOT / "cosa" / "runs" / PCA_RUN, k=10)
    return SimpleNamespace(twa=twa, runs=runs, mc2_runs=mc2_runs.set_index("tws"), names=names, scores=scores, weights=weights,
                           dz=dz, row_of={n: k for k, n in enumerate(names)}, alpha0=alpha0, family=family,
                           c=np.linalg.lstsq(ones, alpha0, rcond=None)[0][1:], B_z=np.linalg.lstsq(ones, weights, rcond=None)[0][1:])


def speeds_at(data, tws):
    """Rows (in data.names) and speed vs MC2 [kt] of the hypercube sections with an equilibrium at this wind speed."""
    d = data.runs[data.runs["tws"] == tws].drop_duplicates("section_file")
    return d["section_file"].map(data.row_of).to_numpy(), d["speed vs MC2 [kt]"].to_numpy(), d


# --- the 2-D polars -------------------------------------------------------------------------------------------------
def neuralfoil_polar(w, alphas=ALPHAS):
    """NeuralFoil polar of one section (flow of the chain): dict with CL, CD, CM on `alphas`."""
    import neuralfoil as nf  # noqa: PLC0415
    return nf.get_aero_from_kulfan_parameters(dict(upper_weights=w[:8], lower_weights=w[8:], leading_edge_weight=0.0,
                                                   TE_thickness=TE_THICKNESS), alphas, REYNOLDS, n_crit=N_CRIT,
                                              xtr_upper=XTR, xtr_lower=XTR, model_size=NF_MODEL)


def cached_polars(data):
    """NeuralFoil polars of every section of `data` (computed once, kept in POLAR_FILE): dict with CL, CD, CM (m, n)."""
    if POLAR_FILE.exists() and list(np.load(POLAR_FILE, allow_pickle=True)["names"]) == data.names:
        return dict(np.load(POLAR_FILE, allow_pickle=True))
    found = [neuralfoil_polar(w) for w in data.weights]
    polars = {"names": np.array(data.names), "alpha": ALPHAS, **{k: np.array([f[k] for f in found]) for k in ("CL", "CD", "CM")}}
    np.savez(POLAR_FILE, **polars)
    return polars


def at_lift(alphas, cl, curve, lifts):
    """Value of a polar curve at given lift coefficients, read on the rising part of the lift curve."""
    rising = slice(0, int(np.argmax(cl)) + 1)
    return np.interp(np.interp(lifts, cl[rising], alphas[rising]), alphas, curve)


def drag_table(polars, lifts):
    """CD of every section at every lift coefficient of `lifts`: (m, len(lifts))."""
    return np.array([at_lift(polars["alpha"], cl, cd, lifts) for cl, cd in zip(polars["CL"], polars["CD"])])


def xfoil_polar(w, alpha=(-8.0, 20.0, 0.5)):
    """XFOIL polar of one section with the set-up of bdfoil_v1 (flow of the chain): DataFrame alpha, cl, cd, cm,
    cpmin (sorted by incidence), or None when XFOIL fails."""
    if str(BDFOIL_SRC) not in sys.path:
        sys.path.insert(0, str(BDFOIL_SRC))
    from bdfoil_v1.xfoil import PolarSpec, parse_polar, xfoil_script  # noqa: PLC0415
    spec = PolarSpec(re=REYNOLDS, ncrit=N_CRIT, xtr=(XTR, XTR), alpha=alpha)
    up, lo, _, _ = shape_of(w)
    pick = slice(None, None, 20)
    xs, ys = np.r_[X[pick][::-1], X[pick][1:]], np.r_[up[0][pick][::-1], lo[0][pick][1:]]      # Selig order
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "s.dat").write_text("section\n" + "\n".join(f"{a:.6f} {b:.6f}" for a, b in zip(xs, ys)) + "\n")
        try:
            subprocess.run([str(XFOIL_EXE)], input=xfoil_script("s.dat", "p.txt", spec, npane=spec.npane), cwd=folder, text=True,
                           capture_output=True, timeout=180)
            return parse_polar((Path(folder) / "p.txt").read_text()).rename(columns=str.lower).sort_values("alpha")
        except Exception:                                                               # noqa: BLE001
            return None


# --- the two-number model of the boat speed: speed = F(alpha0, CD at the working lift) --------------------------------
def two_number_model(alpha0_shift, drag, lifts, y):
    """Fits speed = F(alpha0 - alpha0_MC2, 1e4 (CD - CD_MC2)) with F of degree 2, for the lift coefficient of `lifts`
    that explains the speed best (leave-one-out). alpha0_shift (m,), drag (m, len(lifts)) with MC2's drag in
    drag_mc2 = drag[0] of the CALLER's table (pass drag - drag_MC2 already shifted), y (m,).
    Returns dict: i (index of the working lift), lift, F (6 coefficients), r2."""
    scores = [explained(np.column_stack([alpha0_shift, 1e4 * drag[:, i]]), y) for i in range(len(lifts))]
    i = int(np.argmax(scores))
    return dict(i=i, lift=float(lifts[i]), r2=float(scores[i]), F=fit(np.column_stack([alpha0_shift, 1e4 * drag[:, i]]), y))


def model_gradient(model, c, drag_law, shift):
    """Slope of the two-number model with respect to the 10 scores at z_MC2 + shift (chain rule): c = slope of alpha0,
    drag_law = degree-2 law of (CD - CD_MC2) in the shift of scores, at the working lift."""
    v = np.array([c @ shift, 1e4 * (law(drag_law, shift)[0] - drag_law[0])])
    dF = law_gradient(model["F"], v)
    return dF[0] * c + dF[1] * 1e4 * law_gradient(drag_law, shift)


# --- steepest-slope paths ---------------------------------------------------------------------------------------------
def walk(gradient, length, step=0.1, substep=0.01, kept=(), start=None):
    """Positions every `step` along the steepest slope `gradient(shift)`, over `length` [units of score], from `start`
    (default MC2). `kept`: functions h(shift) whose value must stay what it is at the start (e.g. the stiffness): the
    direction is projected on the surface h = constant (finite-difference gradient of h), and each small step is
    followed by a correction back onto it. Returns the shifts (n, 10)."""
    z = np.zeros(10) if start is None else np.asarray(start, float).copy()
    targets = [h(z) for h in kept]
    grad_h = lambda h, p: np.array([(h(p + e) - h(p - e)) / 2e-4 for e in 1e-4 * np.eye(len(p))])
    positions = [z.copy()]
    for _ in range(int(round(length / step))):
        for _ in range(int(round(step / substep))):
            normals = [grad_h(h, z) for h in kept]
            d = gradient(z)
            z = z + substep * unit(remove(d, *normals) if normals else d)
            for h, target, n in zip(kept, targets, normals):                # back onto each surface, along its normal
                z = z - (h(z) - target) / (n @ n) * n
        positions.append(z.copy())
    return np.array(positions)


# --- the slider figure of a path --------------------------------------------------------------------------------------
def path_figure(cloud, mc2_point, path, real=None, height=820):
    """Slider figure of a path. cloud: DataFrame of the hypercube at the condition (cant, rake, yaw, alpha0, gain);
    mc2_point: Series (cant, rake, yaw); path: dict with distance (n,), weights (n, 16), attitude (n, 3), alpha0 (n,),
    gain (n,), titles (n strings); real: DataFrame of the path points computed with the VPP (cant, rake, yaw, alpha0,
    gain). Left: 3-D attitudes; right: gain against alpha0, contour, camber line and thickness. Fixed axes."""
    real = pd.DataFrame(columns=[*ANGLES, "alpha0", "gain"]) if real is None else real
    up, lo, cam, th = shape_of(path["weights"])
    pick = slice(None, None, 10)
    xc = X[pick]
    span = lambda v, m=0.08: [float(np.min(v)) - m * float(np.ptp(v)), float(np.max(v)) + m * float(np.ptp(v))]
    fig = make_subplots(rows=3, cols=2, column_widths=[0.56, 0.44], vertical_spacing=0.08, horizontal_spacing=0.06,
                        specs=[[{"type": "scene", "rowspan": 3}, {"type": "xy"}], [None, {"type": "xy"}], [None, {"type": "xy"}]],
                        subplot_titles=("Equilibrium attitude (cant, rake, yaw)", "Speed vs MC2 [kt] against alpha0 [deg]",
                                        "Contour (true proportions; black dashed: MC2)", "Camber line (solid) and thickness (dotted)"))
    fig.add_scatter3d(x=cloud["cant"], y=cloud["rake"], z=cloud["yaw"], mode="markers", marker=dict(size=1.8, color="grey", opacity=0.3),
                      name="hypercube", hoverinfo="skip", row=1, col=1)
    fig.add_scatter3d(x=[mc2_point["cant"]], y=[mc2_point["rake"]], z=[mc2_point["yaw"]], mode="markers",
                      marker=dict(size=6, color="black", symbol="diamond-open"), name="MC2 (VPP)", row=1, col=1)
    fig.add_scatter3d(x=path["attitude"][:, 0], y=path["attitude"][:, 1], z=path["attitude"][:, 2], mode="lines",
                      line=dict(color="crimson", width=5), name="path (laws of the angles)", row=1, col=1)
    fig.add_scatter3d(x=real["cant"], y=real["rake"], z=real["yaw"], mode="markers", marker=dict(size=4, color="black", symbol="diamond"),
                      name="path, VPP", row=1, col=1)
    fig.add_scatter(x=cloud["alpha0"], y=cloud["gain"], mode="markers", marker=dict(size=4, color="grey", opacity=0.35), showlegend=False,
                    hoverinfo="skip", row=1, col=2)
    fig.add_scatter(x=path["alpha0"], y=path["gain"], mode="lines", line=dict(color="crimson", width=3), showlegend=False, row=1, col=2)
    fig.add_scatter(x=real["alpha0"], y=real["gain"], mode="markers", marker=dict(size=8, color="black", symbol="diamond"), showlegend=False,
                    row=1, col=2)
    fig.add_scatter(x=np.r_[xc, xc[::-1]], y=np.r_[up[0][pick], lo[0][pick][::-1]], mode="lines", line=dict(color="black", dash="dash"),
                    showlegend=False, row=2, col=2)
    fig.add_scatter(x=xc, y=cam[0][pick], mode="lines", line=dict(color="black", dash="dash"), showlegend=False, row=3, col=2)
    fig.add_scatter(x=xc, y=th[0][pick], mode="lines", line=dict(color="black", dash="dot"), showlegend=False, row=3, col=2)

    def moving(i):
        return [go.Scatter3d(x=[path["attitude"][i, 0]], y=[path["attitude"][i, 1]], z=[path["attitude"][i, 2]]),
                go.Scatter(x=[path["alpha0"][i]], y=[path["gain"][i]]),
                go.Scatter(x=np.r_[xc, xc[::-1]], y=np.r_[up[i][pick], lo[i][pick][::-1]]),
                go.Scatter(x=xc, y=cam[i][pick]), go.Scatter(x=xc, y=th[i][pick])]

    first = len(fig.data)
    fig.add_scatter3d(mode="markers", marker=dict(size=9, color="crimson"), name="section of the slider", row=1, col=1)
    fig.add_scatter(mode="markers", marker=dict(size=13, color="crimson"), showlegend=False, row=1, col=2)
    fig.add_scatter(mode="lines", line_color="crimson", showlegend=False, row=2, col=2)
    fig.add_scatter(mode="lines", line_color="crimson", showlegend=False, row=3, col=2)
    fig.add_scatter(mode="lines", line=dict(color="crimson", dash="dot"), showlegend=False, row=3, col=2)
    for trace, values in zip(fig.data[first:], moving(0)):
        trace.update(x=values.x, y=values.y, **({"z": values.z} if isinstance(values, go.Scatter3d) else {}))
    n = len(path["distance"])
    fig.frames = [go.Frame(name=str(i), data=moving(i), traces=list(range(first, first + 5)), layout=dict(title_text=path["titles"][i]))
                  for i in range(n)]
    fig.update_layout(height=height, title_text=path["titles"][0], title_font_size=13, legend=dict(orientation="h", y=-0.02),
                      scene=dict(aspectmode="cube", xaxis_title="cant [deg]", yaxis_title="rake [deg]", zaxis_title="yaw [deg]",
                                 **{f"{axis}axis": dict(range=span(np.r_[cloud[a].to_numpy(), path["attitude"][:, j]]))
                                    for j, (axis, a) in enumerate(zip("xyz", ANGLES))}),
                      sliders=[dict(active=0, currentvalue=dict(prefix="distance along the path [units of score]: "), pad=dict(t=40),
                                    steps=[dict(label=f"{path['distance'][i]:.1f}", method="animate",
                                                args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                     transition=dict(duration=0))]) for i in range(n)])])
    fig.update_xaxes(range=span(np.r_[cloud["alpha0"].to_numpy(), path["alpha0"]]), row=1, col=2)
    fig.update_yaxes(range=span(np.r_[cloud["gain"].to_numpy(), path["gain"]]), row=1, col=2)
    fig.update_xaxes(range=[-0.02, 1.02], constrain="domain", row=2, col=2)
    fig.update_yaxes(range=span(np.r_[up.ravel(), lo.ravel()]), scaleanchor="x2", scaleratio=1, constrain="domain", row=2, col=2)
    fig.update_xaxes(range=[-0.02, 1.02], row=3, col=2)
    fig.update_yaxes(range=[min(cam.min(), 0) - 0.005, th.max() + 0.01], row=3, col=2)
    return fig
