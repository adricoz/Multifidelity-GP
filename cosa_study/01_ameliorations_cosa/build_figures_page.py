"""One HTML page with the key figures of the study, copied from the executed notebooks (nothing is recomputed).

usage: python build_figures_page.py   ->  html/figures_cles.html
Each entry: (notebook, cell index, rank of the figure in that cell, one-line caption).
"""
import html
import json
from pathlib import Path

from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
MIME = "application/vnd.plotly.v1+json"
NB = {"boucle": "verifications_boucle_cosa.ipynb", "bench": "benchmark/benchmark_cosa.ipynb",
      "diag": "benchmark/diagnostic_k5.ipynb", "niveau": "mesure_correction_niveau.ipynb",
      "maxei": "benchmark/mesure_maxei.ipynb", "incert": "benchmark/mesure_incertitude.ipynb",
      "r2": "benchmark/mesure_R2.ipynb", "camp": "banc_attitudes/campagne_attitudes.ipynb"}
ARMS = "v1 = ancienne boucle, v2 = nouvelle boucle, ego = EGO sur la vitesse, ascent = montée de gradient."
PAGE = [
    ("1. Le point fixe VPP ↔ codes", "Foil rigide. Vitesses en nœuds ; 1 mkt = 0,001 nœud.", [
        ("boucle", 30, 0, "L'attitude d'équilibre bouge de moins en moins à chaque tour : convergence en 2 à 6 tours."),
        ("boucle", 165, 0, "Sur 99 conditions : écart de vitesse à une vraie surface des codes, avec le modèle seul puis "
                           "après le point fixe (au plus 1,8 mkt au niveau 2)."),
        ("boucle", 209, 0, "Nombre de calculs d'un point fixe selon le nombre de conditions, contre une surface complète."),
    ]),
    ("2. Enlever le biais entre niveaux de code", "", [
        ("niveau", 7, 0, "Un seul calcul du niveau haut par condition, plus une correction au premier ordre : l'erreur "
                         "médiane passe de 22,5 à 0,21 mkt (302 sections de la carte de vérité)."),
    ]),
    ("3. Comparaison à temps de codes égal (banc analytique)", ARMS, [
        ("bench", 8, 0, "Les paysages de test en dimension 2 : plusieurs bassins, l'étoile est l'optimum."),
        ("bench", 19, 0, "Dimension 2, deux bassins : la nouvelle boucle sort du mauvais bassin (9 graines sur 10), "
                         "l'ancienne non (1 sur 10)."),
        ("bench", 31, 0, "Dimension 5 : la nouvelle boucle échoue (3 graines sur 10), l'EGO et la montée réussissent."),
    ]),
    ("4. Pourquoi l'échec en dimension 5, et ce qui le répare ou non", "", [
        ("diag", 6, 0, "Les 64 candidates lointaines tirées à chaque itération ne tombent presque jamais dans la zone utile."),
        ("diag", 8, 0, "Au sommet du bon bassin, l'erreur du modèle vaut 3 à 11 fois l'incertitude qu'il annonce."),
        ("maxei", 6, 0, "Chercher le vrai maximum du critère ne suffit pas : 4 graines sur 10."),
        ("incert", 5, 0, "Ce que rapporte une section de plus : les sections les plus éloignées réduisent l'incertitude et "
                         "l'erreur vraie ; celles choisies par le critère augmentent l'erreur en début de run."),
        ("r2", 4, 0, "Remettre les sections du plan de départ dans l'archive (R2) : 3 → 4 graines sur 10."),
    ]),
    ("5. Niveau haut de type CFD (coût par attitude)", "ego_corr = EGO corrigé par un seul calcul du niveau haut.", [
        ("camp", 6, 0, "Dimension 2 : la boucle non réparée ne passe pas devant l'EGO quand le coût par attitude augmente ; "
                       "l'EGO corrigé reste à 10 graines sur 10."),
    ]),
]


def figure(key, cell, rank):
    with open(HERE / NB[key], encoding="utf-8") as f:
        outputs = json.load(f)["cells"][cell]["outputs"]
    figs = [o["data"][MIME] for o in outputs if MIME in o.get("data", {})]
    return figs[rank]


def main():
    parts, n = [], 0
    for title, note, entries in PAGE:
        parts.append(f"<h2>{html.escape(title)}</h2>" + (f"<p class='note'>{html.escape(note)}</p>" if note else ""))
        for key, cell, rank, caption in entries:
            fig = figure(key, cell, rank)
            assert fig.get("data"), (key, cell, rank)
            payload = json.dumps(fig).replace("</", "<\\/").replace(" scores", " dimensions")
            parts.append(f"<p class='cap'>{html.escape(caption)}</p><div id='f{n}' class='fig'></div>"
                         f"<script>(function(){{var f={payload};Plotly.newPlot('f{n}',f.data,f.layout,"
                         f"{{responsive:true}});}})();</script>")
            n += 1
    page = ("<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>COSA : figures clés</title>"
            "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;"
            "color:#222}h1{font-size:24px}h2{font-size:19px;margin-top:38px;border-bottom:1px solid #ccc;"
            "padding-bottom:4px}.cap{font-weight:600;margin:22px 0 2px}.note{color:#555;margin:4px 0}"
            ".fig{min-height:420px}</style>"
            f"<script>{get_plotlyjs()}</script></head><body><h1>COSA : figures clés, 15 au 22/12</h1>"
            "<p class='note'>Figures reprises telles quelles des notebooks de l'étude ; une phrase par figure.</p>"
            + "".join(parts) + "</body></html>")
    out = HERE / "html" / "figures_cles.html"
    out.write_text(page, encoding="utf-8")
    print(f"{n} figures -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
