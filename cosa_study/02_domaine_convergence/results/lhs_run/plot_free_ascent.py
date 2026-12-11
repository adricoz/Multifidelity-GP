"""Profiles of a free_ascent.py run: MC2, the accepted iterates and the best one, from evaluations.csv.
Usage, from the folder 02_domaine_convergence:  python results/lhs_run/plot_free_ascent.py RUN_FOLDER [RUN_FOLDER ...]
(several folders = one ascent continued in another folder: the iterates are drawn in sequence)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_ascent as ea  # noqa: E402

st = ea.st


def main():
    runs = [Path(r).resolve() for r in sys.argv[1:]]
    frames = []
    for run in runs:
        df = pd.read_csv(run / "evaluations.csv")
        df["run"] = run.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    wcols = [f"w{j}" for j in range(16)]
    kept = df[(df["kind"] == "start") | (df["accepted"] == True)].reset_index(drop=True)  # noqa: E712
    best = kept.loc[kept["gain"].idxmax()]
    w_mc2 = st.load(45.0).weights[0]
    x, c = st.X, ea.CHORD_MM

    def geom(w):
        up, lo = [v[0] for v in st.shape_of(np.asarray(w, float))[:2]]
        return c * up, c * lo, c * (up - lo), c * (up + lo) / 2

    fig, axes = plt.subplots(3, 1, figsize=(12, 11), gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
    cmap = plt.get_cmap("viridis")
    n = len(kept)
    for i, row in kept.iterrows():
        if row.name == best.name:
            continue
        up, lo, t, cm = geom(row[wcols])
        col = cmap(i / max(n - 1, 1))
        axes[0].plot(c * x, up, color=col, lw=0.6, alpha=0.5)
        axes[0].plot(c * x, lo, color=col, lw=0.6, alpha=0.5)
        axes[1].plot(c * x, t, color=col, lw=0.6, alpha=0.5)
        axes[2].plot(c * x, cm, color=col, lw=0.6, alpha=0.5)
    for w, lab, sty in [(w_mc2, "MC2", dict(color="k", lw=1.6, ls="--")),
                        (best[wcols], f"best: {best['run']} it. {int(best['iteration'])}, gain {best['gain']:+.4f} kt", dict(color="crimson", lw=2.0))]:
        up, lo, t, cm = geom(w)
        axes[0].plot(c * x, up, label=lab, **sty)
        axes[0].plot(c * x, lo, **sty)
        axes[1].plot(c * x, t, label=lab, **sty)
        axes[2].plot(c * x, cm, label=lab, **sty)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"free ascent: {n - 1} accepted steps (colour = order), Ixx/v held at MC2's value")
    axes[0].set_ylabel("y [mm]")
    axes[1].set_ylabel("thickness [mm]")
    axes[2].set_ylabel("camber line [mm]")
    axes[2].set_xlabel("x [mm]")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, n - 1))
    fig.colorbar(sm, ax=axes, label="accepted step", shrink=0.6)
    out = runs[-1] / "profiles.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"{out}  ({n - 1} accepted steps, best gain {best['gain']:+.5f} kt, "
          f"thickness max {best['thickness_max_mm']:.1f} mm, alpha0 {best['alpha0']:.3f} deg)")


if __name__ == "__main__":
    main()
