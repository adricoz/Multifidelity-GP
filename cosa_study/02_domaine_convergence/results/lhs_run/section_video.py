"""Animated GIF of the section along an exact ascent: one frame per accepted section (no interpolation: every frame is a
section the chain computed). Top: the section in true proportions with MC2 in red; bottom left: the difference with
MC2 in mm (same scale on every frame); bottom right: gain against alpha0, the path so far.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/section_video.py RUN [fr]
-> RUN/section_evolution.gif, or RUN/section_evolution_fr.gif with French labels (for the reports)."""
import glob
import io
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import outils_sections as st  # noqa: E402

CHORD_MM = 700.0
MS, MS_FIRST, MS_LAST = 350, 1500, 3000           # frame durations [ms]
TEXT = {
    "en": dict(iteration="iteration", camber="its camber line", section="Section in true proportions (chord 700 mm)",
               faces="Displacement of the faces vs MC2 [mm]", gap="difference with MC2 [mm]", upper="upper surface", lower="lower surface",
               path="Path: gain against alpha0", alpha0="alpha0, thin-airfoil theory [deg]", gain="gain vs MC2 [kt]",
               head="Exact ascent from MC2 (NPLLT x NeuralFoil, rigid, 36 single-equilibrium nodes of profile_v2)", kt="kt", deg="deg",
               rms="mm rms from MC2", blocking="blocking", box="Kulfan-box bound", boxes="Kulfan-box bounds", none="none"),
    "fr": dict(iteration="itération", camber="sa ligne de cambrure", section="Section en vraies proportions (corde 700 mm)",
               faces="Déplacement des faces par rapport à MC2 [mm]", gap="écart à MC2 [mm]", upper="extrados", lower="intrados",
               path="Chemin : gain en fonction de alpha0", alpha0="alpha0, profils minces [°]", gain="gain par rapport à MC2 [nœud]",
               head="Montée à gradient exact depuis MC2 (NPLLT x NeuralFoil, foil rigide, 36 conditions de profile_v2)", kt="nœud", deg="°",
               rms="mm rms de MC2", blocking="contraintes qui bloquent", box="borne de la boîte de Kulfan",
               boxes="bornes de la boîte de Kulfan", none="aucune"),
}


def blocking(active, T):
    """'kulfan_box #3 (0.0053); ...; Ixx/v (0.06)' -> 'Ixx/v + 6 Kulfan-box bounds' (lambda > 0 only)."""
    names = [a.split(" #")[0].split(" (")[0] for a in str(active).split("; ") if a and not a.endswith("(0)")]
    n_box = sum(n == "kulfan_box" for n in names)
    parts = (["Ixx/v"] if "Ixx/v" in names else []) + ([f"{n_box} {T['boxes'] if n_box > 1 else T['box']}"] if n_box else []) \
        + [n for n in sorted(set(names)) if n not in ("Ixx/v", "kulfan_box")]
    return " + ".join(parts) or T["none"]


def main():
    run, lang = Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "en"
    T = TEXT[lang]
    ev = pd.read_csv(run / "evaluations.csv")
    path = ev[ev["kind"].isin(["start", "candidate"]) & (ev["accepted"] == True)].sort_values("iteration").reset_index(drop=True)  # noqa: E712
    if "rms_mm" in path:                               # runs with --metric weights: distance_mm is not in mm
        path["distance_mm"] = path["rms_mm"]
    found = {int(i): a for f in glob.glob(str(run / "gradients_*.npz")) for i, a in zip(np.load(f)["ids"], np.load(f)["active"])}
    up, lo, cam, th = st.shape_of(path[[f"w{j}" for j in range(16)]].to_numpy(float))
    d_up, d_lo = (up - up[0]) * CHORD_MM, (lo - lo[0]) * CHORD_MM
    scale = 1.08 * max(np.abs(d_up).max(), np.abs(d_lo).max())
    x = st.X
    frames = []
    for k in range(len(path)):
        fig = plt.figure(figsize=(12, 7.6), dpi=80)
        grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.22)
        ax = fig.add_subplot(grid[0, :])
        ax.fill(np.r_[x, x[::-1]], np.r_[up[k], lo[k][::-1]], color="#cfe3f7", zorder=1)
        ax.plot(np.r_[x, x[::-1]], np.r_[up[k], lo[k][::-1]], color="black", lw=1.2, label=f"{T['iteration']} {path['iteration'][k]}")
        ax.plot(x, cam[k], color="black", lw=0.8, ls="--", label=T["camber"])
        ax.plot(np.r_[x, x[::-1]], np.r_[up[0], lo[0][::-1]], color="red", lw=1.0, ls="--", label="MC2")
        ax.set_aspect("equal")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(min(lo.min(), 0) - 0.01, up.max() + 0.01)
        ax.set_xlabel("x / c")
        ax.legend(loc="upper right", fontsize=9, ncol=3)
        ax.set_title(T["section"], fontsize=11)
        ax2 = fig.add_subplot(grid[1, 0])
        ax2.axhline(0, color="grey", lw=0.8, ls=":")
        ax2.plot(x, d_up[k], color="#1f77b4", lw=1.8, label=T["upper"])
        ax2.plot(x, d_lo[k], color="#ff7f0e", lw=1.8, label=T["lower"])
        ax2.set_ylim(-scale, scale)
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("x / c")
        ax2.set_ylabel(T["gap"])
        ax2.legend(loc="upper left", fontsize=9)
        ax2.grid(alpha=0.3)
        ax2.set_title(T["faces"], fontsize=11)
        ax3 = fig.add_subplot(grid[1, 1])
        ax3.plot(path["alpha0"], path["gain"], color="#dddddd", lw=1, marker="o", ms=3)
        ax3.plot(path["alpha0"][:k + 1], path["gain"][:k + 1], color="#257de0", lw=1.5, marker="o", ms=3)
        ax3.plot(path["alpha0"][k], path["gain"][k], "o", color="crimson", ms=9)
        ax3.set_xlabel(T["alpha0"])
        ax3.set_ylabel(T["gain"])
        ax3.grid(alpha=0.3)
        ax3.set_title(T["path"], fontsize=11)
        fig.suptitle(f"{T['head']}  -  {T['iteration']} {path['iteration'][k]} / {path['iteration'].iloc[-1]}\n"
                     f"gain {path['gain'][k]:+.4f} {T['kt']},  alpha0 {path['alpha0'][k]:.2f} {T['deg']},  {path['distance_mm'][k]:.1f} {T['rms']},  "
                     f"t/c {100 * th[k].max():.2f} %,  Ixx/v {path['ixxv_ratio'][k]:.4f} x MC2,  "
                     f"{T['blocking']}: {blocking(found.get(int(path['id'][k]), ''), T)}", fontsize=11)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        plt.close(fig)
        frames.append(Image.open(buffer).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    durations = [MS_FIRST] + [MS] * (len(frames) - 2) + [MS_LAST]
    out = run / ("section_evolution.gif" if lang == "en" else f"section_evolution_{lang}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"written {out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {out.stat().st_size / 1e6:.1f} MB, "
          f"difference scale +-{scale:.1f} mm")


if __name__ == "__main__":
    main()
