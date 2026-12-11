"""Figures (French) of the XFOIL KKT certificate (xfoil_kkt.py): does the optimum found with NPLLT x NeuralFoil stay an
optimum with NPLLT x XFOIL?
  1. gain along each of the 16 axes of u (mm rms), XFOIL and NeuralFoil, at -1, -0.5, 0, +0.5, +1 mm
  2. the 16 gradient components: NeuralFoil exact, NeuralFoil and XFOIL by finite differences (two steps)
  3. the KKT test: |g|, residual |r| and |r|/|g| for each gradient (the NeuralFoil finite-difference rows = what the step alone does)
  4. the multipliers of the active constraints
  5. the XFOIL gain along its remaining feasible direction r
  6. node by node: XFOIL - NeuralFoil at the section, XFOIL gain over MC2
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/xfoil_kkt_figures.py RUN  -> RUN/xfoil_kkt/figures/*.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kkt_certificate import feasible  # noqa: E402
from xfoil_kkt import H_MM, setup  # noqa: E402

BLUE, BLUE_L, ORANGE, ORANGE_L, INK, GREY = "#257de0", "#84b9f3", "#f47230", "#f9b48f", "#191919", "#b9b9b9"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def main():
    run = Path(sys.argv[1]).resolve()
    kkt = run / "xfoil_kkt"
    out = kkt / "figures"
    out.mkdir(exist_ok=True)
    cert = json.loads((kkt / "certificate.json").read_text())
    P, w, ev, base = setup(run)
    df = pd.concat([pd.read_csv(f) for f in sorted(kkt.glob("part*.csv"))])
    n = len(P.nodes)
    V = lambda d: d[[f"V{i}" for i in range(n)]].to_numpy(float)                       # noqa: E731
    G = lambda v: float(P.weight @ v)                                                  # noqa: E731
    V_x0, V_mc2_x, V_nf0 = V(df[df["axis"] == -1])[0], V(df[df["axis"] == -2])[0], base["V"]
    g_nf = P.weight @ base["dV"] @ P.W
    lin, _, on_stiff, _, _, lam_nf, r_nf = feasible(P, w, g_nf)
    names = [f"{P.domain.row_names[i]} (#{i})" for i in lin] + (["Ixx/v ≥ MC2"] if on_stiff else [])
    grads = {"NeuralFoil exact": g_nf, **{f"{'XFOIL' if c == 'xfoil' else 'NeuralFoil'} diff. finies h={h:g}": np.array(cert[f"{c}_fd_{h}"]["gradient"])
                                         for c in ("nf", "xfoil") for h in H_MM}}
    colours = {"NeuralFoil exact": INK, "NeuralFoil diff. finies h=0.5": BLUE_L, "NeuralFoil diff. finies h=1": BLUE,
               "XFOIL diff. finies h=0.5": ORANGE_L, "XFOIL diff. finies h=1": ORANGE}

    # 1. gain along each axis ------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True)
    for k, ax in enumerate(axes.ravel()):
        for chain, G0, col, lab in (("xfoil", G(V_x0), ORANGE, "XFOIL"), ("nf", G(V_nf0), BLUE, "NeuralFoil")):
            d = df[(df["chain"] == chain) & (df["axis"] == k)]
            xs = np.r_[0.0, d["sign"] * d["h_mm"]]
            ys = np.r_[0.0, [G(v) - G0 for v in V(d)]]
            o = np.argsort(xs)
            ax.plot(xs[o], 1000 * ys[o], "-o", color=col, ms=4, lw=1.5, label=lab)
        ax.plot([-1, 1], [-1000 * g_nf[k], 1000 * g_nf[k]], ":", color=INK, lw=1, label="pente exacte NeuralFoil")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_title(f"axe u{k}", fontsize=10)
        if k % 4 == 0:
            ax.set_ylabel("ΔG [millinœud]")
        if k >= 12:
            ax.set_xlabel("pas [mm rms]")
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Gain le long de chacun des 16 axes de u, autour de l'optimum NeuralFoil (centré sur le gain de chaque chaîne à l'optimum)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "1_gain_par_axe.png", dpi=130)
    plt.close(fig)

    # 2. gradient components -------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 4.8))
    width = 0.16
    for j, (lab, g) in enumerate(grads.items()):
        ax.bar(np.arange(16) + (j - 2) * width, 1000 * g, width, color=colours[lab], label=f"{lab} (|g| = {1000 * np.linalg.norm(g):.1f})")
    ax.set_xticks(range(16), [f"u{k}" for k in range(16)])
    ax.set_ylabel("dG/du [millinœud par mm]")
    ax.axhline(0, color=INK, lw=0.8)
    ax.legend(fontsize=8.5, ncol=2)
    ax.set_title("Composantes du gradient à l'optimum NeuralFoil", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "2_gradients.png", dpi=130)
    plt.close(fig)

    # 3. the KKT test -------------------------------------------------------------------------------------------------
    rows = [("NeuralFoil exact", np.linalg.norm(g_nf), np.linalg.norm(r_nf), 1.0)]
    for c in ("nf", "xfoil"):
        for h in H_MM:
            e = cert[f"{c}_fd_{h}"]
            rows.append((f"{'XFOIL' if c == 'xfoil' else 'NeuralFoil'} diff. finies h={h:g}", e["grad_norm"], e["residual"], e["cos_with_nf_exact"]))
    t = pd.DataFrame(rows, columns=["gradient", "g", "r", "cos"])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.6))
    y = np.arange(len(t))[::-1]
    a1.barh(y + 0.2, 1000 * t["g"], 0.4, color=GREY, label="|g| : pente sans contrainte")
    a1.barh(y - 0.2, 1000 * t["r"], 0.4, color=[colours[s] for s in t["gradient"]], label="|r| : pente qui reste, contraintes actives retirées")
    a1.set_yticks(y, t["gradient"])
    a1.set_xlabel("millinœud par mm")
    a1.legend(fontsize=8, loc="lower right")
    a1.set_title("Pente brute et pente admissible restante")
    a2.barh(y, t["r"] / t["g"], color=[colours[s] for s in t["gradient"]])
    nf_floor = max(cert[f"nf_fd_{h}"]["residual_over_gradient"] for h in H_MM)
    a2.axvline(nf_floor, color=BLUE, ls="--", lw=1)
    a2.text(nf_floor, y[0] + 0.45, " niveau dû au pas seul\n (NeuralFoil en diff. finies)", color=BLUE, fontsize=8, va="top")
    a2.set_yticks(y, [""] * len(t))
    a2.set_xlim(0, 1)
    a2.set_xlabel("|r| / |g|  (0 = KKT exact, 1 = aucune contrainte ne retient)")
    a2.set_title("Test KKT")
    a3.barh(y, t["cos"], color=[colours[s] for s in t["gradient"]])
    a3.set_yticks(y, [""] * len(t))
    a3.set_xlim(-0.1, 1.05)
    a3.set_xlabel("cosinus avec le gradient exact NeuralFoil")
    a3.set_title("Direction du gradient")
    fig.suptitle(f"Certificat KKT à l'optimum NeuralFoil ({run.name}) : XFOIL donne {cert['gain_xfoil_vs_mc2_kt']:+.4f} nœud sur MC2, "
                 f"accord XFOIL h=0,5 / h=1 : {100 * cert['xfoil_step_agreement']:.0f} % d'écart", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "3_test_kkt.png", dpi=130)
    plt.close(fig)

    # 4. multipliers ----------------------------------------------------------------------------------------------------
    lams = {"NeuralFoil exact": np.array(cert["nf_exact"]["lambda"]),
            **{f"{'XFOIL' if c == 'xfoil' else 'NeuralFoil'} diff. finies h={h:g}": np.array(cert[f"{c}_fd_{h}"]["lambda"]) for c in ("nf", "xfoil") for h in H_MM}}
    fig, ax = plt.subplots(figsize=(13, 4.6))
    m = len(names)
    for j, (lab, lam) in enumerate(lams.items()):
        ax.bar(np.arange(m) + (j - 2) * width, 1000 * lam[:m], width, color=colours[lab], label=lab)
    ax.set_xticks(range(m), names, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("λ [millinœud par mm]")
    ax.legend(fontsize=8.5)
    ax.set_title("Multiplicateurs des contraintes actives (λ ≥ 0 : la contrainte retient la montée ; λ = 0 : elle ne sert plus)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "4_multiplicateurs.png", dpi=130)
    plt.close(fig)

    # 5. XFOIL along its remaining feasible direction -------------------------------------------------------------------
    sr = cert["slope_along_r"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    hs = sorted(float(h) for h in sr)
    xs = np.r_[[-h for h in hs[::-1]], 0.0, hs]
    ys = np.r_[[-sr[str(h)]["minus"] * h for h in hs[::-1]], 0.0, [sr[str(h)]["plus"] * h for h in hs]]
    ax.plot(xs, 1000 * ys, "-o", color=ORANGE, lw=2, label="XFOIL, calculé")
    pred = sr[str(hs[-1])]["predicted"]
    ax.plot([xs[0], xs[-1]], [1000 * pred * xs[0], 1000 * pred * xs[-1]], ":", color=INK, label=f"pente prédite par les diff. finies ({1000 * pred:.1f} mn/mm)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("pas le long de r [mm rms]")
    ax.set_ylabel("ΔG XFOIL [millinœud]")
    ax.legend(fontsize=8.5)
    ax.set_title("XFOIL le long de la direction admissible qui reste :\nles deux côtés sont plus lents (sommet en pointe, pas une pente)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "5_pente_le_long_de_r.png", dpi=130)
    plt.close(fig)

    # 6. node by node ---------------------------------------------------------------------------------------------------
    nodes = P.nodes.reset_index(drop=True)
    lab = [f"{a:.0f}°/{s:.1f}" for a, s in zip(nodes["twa"], nodes["tws"])]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    a1.bar(range(n), V_x0 - V_nf0, color=[ORANGE if d > 0 else BLUE for d in V_x0 - V_nf0])
    a1.set_ylabel("XFOIL − NeuralFoil [nœud]")
    a1.set_title(f"À l'optimum : vitesse XFOIL − NeuralFoil (somme pondérée {cert['speed_change_xfoil_vs_nf_at_section_kt']:+.4f} nœud)", fontsize=11)
    a2.bar(range(n), V_x0 - V_mc2_x, color=BLUE, alpha=0.4, label="écart de vitesse avec MC2 (XFOIL)")
    a2.bar(range(n), P.weight * (V_x0 - V_mc2_x) / P.weight.max(), color=BLUE, label="même chose × poids / poids max")
    a2.set_ylabel("gain sur MC2 [nœud]")
    a2.set_title(f"Gain sur MC2 avec XFOIL, condition par condition (gain pondéré {cert['gain_xfoil_vs_mc2_kt']:+.4f} nœud)", fontsize=11)
    a2.legend(fontsize=8.5)
    a2.set_xticks(range(n), lab, rotation=70, fontsize=7.5)
    a2.set_xlabel("condition (TWA / vent en nœuds)")
    fig.tight_layout()
    fig.savefig(out / "6_par_condition.png", dpi=130)
    plt.close(fig)
    print(f"written {len(list(out.glob('*.png')))} figures in {out}")


if __name__ == "__main__":
    main()
