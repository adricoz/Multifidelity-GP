# Optim de section Intens avec FSI, nuit du 25 au 26/11

Mêmes réglages que le run sans CFD du 12/11 (Ixx/v >= 0,95, PCA k = 10, nf_llt + AVL, xtr 3 %, profile_v2, 3 relances), avec `--fsi` en plus : correction de déformation de la RS FSI de production, mise à l'échelle par Ixx. Lancé par `runs/launch_2026-11-25_ixxv095_fsi.ps1`. Le test de fumée est passé, puis le run long a tourné 627 min (1104 étapes) et s'est terminé avec le code 0.

## Résultat (FSI, profil profile_v2)

| section | E[V] | gain vs section actuelle |
|---|---|---|
| section actuelle | 13,049 kt | — |
| meilleure de cette nuit (FSI) | 13,322 kt | **+0,272 kt (+1,60 %)** |
| meilleure du 12/11 (optimisée en rigide), réévaluée en FSI | 13,319 kt | +0,269 kt |

Par allure, pour la meilleure de cette nuit : près du vent −0,077 kt, portant +0,546 kt, grand largue +0,56 kt, manuel +0,311 kt.

## À retenir

- La FSI ne change presque rien à l'optimum : la section optimisée en rigide le 12/11 garde son gain en FSI, à 0,003 kt près, ce qui est de l'ordre du sigma. Avec ce modèle de FSI (déformation de la RS de production), l'optim rigide suffisait pour la section.
- Ce modèle de FSI est une correction empirique. Il n'est pas couplé à la raideur de la section au-delà du rapport des Ixx, alors que la contrainte Ixx/v est active. Une FSI qui dépendrait vraiment de la forme de la section pourrait donner une autre réponse.
- La relance 3 (region_3) a échoué : vitesse 0 et validation en nan. Les régions 0 et 1 ont convergé vers 13,313 et 13,315 kt, juste sous le meilleur point.
- Le surrogate est précis : erreur de vitesse au premier ordre, RMS 0,0007 kt, sur la meilleure section du 12/11.
