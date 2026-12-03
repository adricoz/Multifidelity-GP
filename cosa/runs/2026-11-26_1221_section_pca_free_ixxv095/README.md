# PCA sur le domaine convexe des sections (2026-11-04)

100000 sections tirées uniformément dans le domaine (hit-and-run depuis la section actuelle), src/section_domain.py. Résumé complet : results/summary.json.

| mode | variance % | borne − | borne + | contrainte − | contrainte + |
|---|---|---|---|---|---|
| 1 | 39.60 | -4.05 | +2.23 | kulfan_box | leading_edge |
| 2 | 23.00 | -5.59 | +3.75 | kulfan_box | kulfan_box |
| 3 | 15.84 | -2.99 | +2.12 | kulfan_box | leading_edge |
| 4 | 11.32 | -2.72 | +1.32 | kulfan_box | leading_edge |
| 5 | 4.42 | -1.86 | +2.77 | leading_edge | leading_edge |
| 6 | 2.96 | -2.56 | +1.49 | kulfan_box | leading_edge |
| 7 | 1.34 | -1.95 | +2.96 | leading_edge | kulfan_box |
| 8 | 0.78 | -2.87 | +1.43 | kulfan_box | leading_edge |
| 9 | 0.37 | -2.63 | +3.28 | leading_edge | kulfan_box |
| 10 | 0.21 | -2.75 | +1.27 | kulfan_box | leading_edge |
| 11 | 0.08 | -3.00 | +2.54 | kulfan_box | kulfan_box |
| 12 | 0.04 | -2.85 | +1.57 | kulfan_box | leading_edge |
| 13 | 0.01 | -3.42 | +3.28 | kulfan_box | kulfan_box |
| 14 | 0.01 | -2.57 | +2.81 | kulfan_box | kulfan_box |
| 15 | 0.00 | -3.22 | +3.26 | kulfan_box | kulfan_box |
| 16 | 0.00 | -3.60 | +3.48 | kulfan_box | kulfan_box |

Segments entre sections admissibles de la boîte qui sortent du domaine : 0.3 % ({'kulfan_box': 0.0, 'crossing': 0.0, 'leading_edge': 0.0, 'ixx_v': 0.3, 'ixx': 0.0}).

## Validation (scripts/validate_section_pca.py)

Domaine : Ixx >= 0 x actuelle (0.0000e+00) et Ixx/v >= 0.95 x actuelle (1.0419e-03), plus les contraintes linéaires du 04/11. Résultat global : **tous les contrôles OK**.

| | contrôle | valeur | seuil |
|---|---|---|---|
| OK | section actuelle dans le domaine | True | vrai |
| OK | decode(encode(actuelle)) exact (écart max des poids) | 1.6653345369377348e-16 | < 1e-10 |
| OK | 4000 sections de la box : contraintes violées | {'kulfan_box': 0, 'crossing': 0, 'leading_edge': 0, 'ixx_v': 0, 'ixx': 0} | 0 partout |
| OK | variance gardée par k = 10 | 99.85633515247703 | >= 99.8 % |
| OK | fraction admissible de la box (uniforme) | 2.511 | >= 0.3 % (ancienne : 1.67 %) |

Sections de la box : Ixx / actuelle p5/p50/p95 [0.972, 1.758, 3.682], Ixx/v / actuelle [1.001, 1.458, 2.366]; à moins de 1 % de la limite : Ixx 0.0 %, Ixx/v 0.9 %.
Contre la PCA 2026-11-11_1054_section_pca_convex_ixxv095 : angles principaux entre les sous-espaces à 10 modes [0.0, 0.0, 0.0, 0.0, 2.9, 7.5, 19.1, 24.3, 38.0, 41.3] deg ; erreur de reconstruction des sections de la nouvelle box dans l'ancienne base p50/p95/max [0.00107, 0.0025, 0.00364] (corde 1 ; nouvelle base : 1.4e-16) ; 0 % des sections de l'ancienne box violent Ixx >= 0.

| meilleure section | Ixx / actuelle | Ixx/v / actuelle | dans le nouvel espace |
|---|---|---|---|
| convexe 05/11 (FSI) (2026-11-05_1259_convex_envelope_k10_long) | 0.833 | 0.901 | False |
| xtr 5 % (2026-11-09_1057_xtr005_rigid_convex_k10) | 0.856 | 0.902 | False |
| xtr 3 % (2026-11-09_1411_xtr003_rigid_convex_k10) | 0.862 | 0.903 | False |
| xtr 10 % depuis 5 % (2026-11-09_1325_xtr010_from5_rigid_convex_k10) | 0.899 | 0.900 | False |
| run 8 (2026-10-29_1002_profile_v2_box3_3h) | 1.004 | 0.982 | False |

Figures : figures/validation.html (variance, Ixx et Ixx/v, box par mode, sections), figures/pca_explorer.html (explorateur interactif).
