"""
Report of scripts/cpmin_eval.py: CPMIN.md (French) and figures/cpmin.html in the run folder.
Margin of a strip = sigma + Cpmin (< 0: cavitation); per state: the minimum over the span (the true minimum) and the
20th percentile of the margins (the p20 convention of the production RS). FSI (bdfoil_v1 iterative) first, rigid next.
Modes: downwind_tail joins downwind; the hand-placed "manual" states are shown apart (Adrian, 26/11).

Run (.venv-mds): python scripts/cpmin_report.py <run folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

LABELS = {"best": "meilleure FSI 25/11", "current_section": "section actuelle"}
GROUP = {"upwind": "près", "downwind": "portant", "downwind_tail": "portant", "manual": "manuels"}


def label(name):
    return LABELS.get(name, "meilleure rigide 12/11" if "2026-11-12" in name else name)


def margins(row, kind):
    d = row.get(kind)
    if not d:
        return None
    m = np.asarray(d["sigma"]) + np.asarray(d["cpmin"])
    return m


def table(rows):
    out = []
    for r in rows:
        rec = {"section": r["section"], "groupe": GROUP[r["mode"]], "twa": r["twa"], "tws": r["tws"],
               "v_kt": r["speed_kt"], "poids": r["weight"], "xtr": (r.get("xtr") or [np.nan])[0],
               "fsi_status": r.get("fsi_status", "échec"), "fleche_mm": 1e3 * r.get("tip_deflection_m", np.nan),
               "torsion_deg": r.get("tip_twist_deg", np.nan)}
        for kind in ("fsi", "rigid"):
            m = margins(r, kind)
            if m is None:
                rec.update({f"{kind}_min": np.nan, f"{kind}_p20": np.nan, f"{kind}_s": np.nan, f"{kind}_cpmin": np.nan,
                            f"{kind}_sigma_min": np.nan})
                continue
            i = int(np.argmin(m))
            rec.update({f"{kind}_min": m[i], f"{kind}_p20": float(np.percentile(m, 20)), f"{kind}_s": r[kind]["s"][i],
                        f"{kind}_cpmin": r[kind]["cpmin"][i], f"{kind}_sigma_min": min(r[kind]["sigma"]),
                        f"{kind}_cpmin_p20": r[kind]["cpmin_p20"]})
        out.append(rec)
    return pd.DataFrame(out)


def main():
    run = Path(sys.argv[1]).resolve()
    rows = [json.loads(line) for line in (run / "cpmin_eval" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    df = table(rows)
    df.to_csv(run / "cpmin_eval" / "marges.csv", index=False)
    names = list(dict.fromkeys(df["section"]))
    lines = ["# Cpmin et marge de cavitation aux états VPP", "",
             f"Run `{run.name}`. Pour chaque section, ses propres équilibres VPP du profil (attitude et vitesse, "
             "FSI de la RS de production dans le VPP), recalculés en AVL × XFOIL bdfoil_v1 **à la vraie vitesse**, "
             "en rigide et en **FSI itérative bdfoil_v1** (structure du cas d'Antoine cfoil_r9800_fsi, raideur "
             "de chaque section par bdStructure). xtr 3 %, repli à 5 % si XFOIL échoue.", "",
             "Marge d'une bande = σ + Cpmin, σ = (p_atm + ρgh − p_v)/q, h = profondeur du quart de corde sous la "
             "surface libre. **Marge < 0 = cavitation.** « min » = la pire bande de l'envergure, « p20 » = "
             "20ᵉ percentile des bandes (convention de la RS de production).", ""]
    stiff = {r["section"]: r["stiffness_mid_station"] for r in rows if r.get("stiffness_mid_station")}
    if stiff:
        lines += ["## Raideur de section (station du milieu, bdStructure)", "",
                  "| section | EI1 [N·m²] | GJ [N·m²] |", "|---|---|---|"]
        lines += [f"| {label(n)} | {s.get('EI1', np.nan):.3g} | {s.get('GJ', np.nan):.3g} |" for n, s in stiff.items()]
        lines += [""]
    for kind, title in (("fsi", "FSI bdfoil_v1 itérative"), ("rigid", "Rigide (pour comparaison)")):
        lines += [f"## {title}", "", "| section | groupe | marge min (pire état) | état (TWA/TWS, V) | s bande [m] | "
                  "Cpmin bande | marge p20 (pire état) | états < 0 (min) |", "|---|---|---|---|---|---|---|---|"]
        for n in names:
            for g in ("près", "portant", "manuels"):
                d = df[(df.section == n) & (df.groupe == g)].dropna(subset=[f"{kind}_min"])
                if d.empty:
                    continue
                w = d.loc[d[f"{kind}_min"].idxmin()]
                lines.append(f"| {label(n)} | {g} | {w[f'{kind}_min']:+.3f} | {w.twa:.0f}/{w.tws:.1f}, "
                             f"{w.v_kt:.1f} kt | {w[f'{kind}_s']:.2f} | {w[f'{kind}_cpmin']:.3f} | "
                             f"{d[f'{kind}_p20'].min():+.3f} | {int((d[f'{kind}_min'] < 0).sum())}/{len(d)} |")
        lines += [""]
    fails = df[df[["fsi_min", "rigid_min"]].isna().any(axis=1) | (df.fsi_status != "converged")]
    lines += ["## États sans résultat complet", ""]
    lines += [f"- {label(r.section)} {r.twa:.0f}/{r.tws:.1f}: FSI {r.fsi_status}" for r in fails.itertuples()] or ["- aucun"]
    n_fb = int((df.xtr > 0.04).sum())
    lines += ["", f"Repli xtr 5 % utilisé sur {n_fb} états sur {len(df)}.", "",
              "Limites : équilibres VPP issus de la FSI de la RS (pas recalculés avec la FSI bdfoil_v1) ; Cpmin XFOIL 2D "
              "à la cl et au Re de chaque bande, sans effet 3D (jonction, tip) ; la bande de pied contre le mur est "
              "singulière (bdfoil_v1 la signale).", "", "Figure : figures/cpmin.html. Données : cpmin_eval/marges.csv, "
              "cpmin_eval/results.jsonl."]
    (run / "CPMIN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.14,
                        subplot_titles=("Marge minimale σ + Cpmin par état (FSI bdfoil_v1 ; < 0 = cavitation)",
                                        "Envergure à l'état le plus critique de chaque section (FSI)"))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for c, n in zip(colors, names):
        d = df[df.section == n].sort_values("v_kt")
        fig.add_trace(go.Scatter(x=d.v_kt, y=d.fsi_min, mode="markers", name=label(n), marker={"color": c},
                                 text=[f"{g} {a:.0f}/{b:.1f}" for g, a, b in zip(d.groupe, d.twa, d.tws)],
                                 hovertemplate="%{text}<br>V %{x:.1f} kt<br>marge %{y:.3f}"), row=1, col=1)
        worst = d.dropna(subset=["fsi_min"])
        if worst.empty:
            continue
        w = worst.loc[worst.fsi_min.idxmin()]
        r = next(r for r in rows if r["section"] == n and r["twa"] == w.twa and r["tws"] == w.tws)
        fig.add_trace(go.Scatter(x=r["fsi"]["s"], y=-np.asarray(r["fsi"]["cpmin"]), name=f"−Cpmin {label(n)}",
                                 line={"color": c}), row=2, col=1)
        fig.add_trace(go.Scatter(x=r["fsi"]["s"], y=r["fsi"]["sigma"], name=f"σ {label(n)}",
                                 line={"color": c, "dash": "dot"}), row=2, col=1)
    fig.add_hline(y=0, line={"color": "black", "width": 1}, row=1, col=1)
    fig.update_xaxes(title_text="vitesse VPP [kt]", row=1, col=1)
    fig.update_xaxes(title_text="s le long de l'envergure [m]", row=2, col=1)
    fig.update_yaxes(title_text="σ + Cpmin", row=1, col=1)
    fig.update_yaxes(title_text="−Cpmin et σ", row=2, col=1)
    fig.update_layout(height=900, template="plotly_white")
    fig.write_html(run / "figures" / "cpmin.html", include_plotlyjs="cdn")
    index = run / "figures" / "index.html"
    text = index.read_text(encoding="utf-8")
    if "cpmin.html" not in text:
        text = text.replace("</ul>", "<li><a href='cpmin.html'>Cpmin et cavitation</a><br><span>marge σ + Cpmin aux "
                            "états VPP, FSI bdfoil_v1 et rigide (CPMIN.md)</span></li></ul>", 1)
        index.write_text(text, encoding="utf-8")
    print(f"written {run / 'CPMIN.md'} and figures/cpmin.html")


if __name__ == "__main__":
    main()
