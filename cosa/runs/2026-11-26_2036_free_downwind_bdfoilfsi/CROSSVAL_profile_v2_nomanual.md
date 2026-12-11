# Validation croisée, FSI propre de chaque section (profile_v2_nomanual)

Run `2026-11-26_2036_free_downwind_bdfoilfsi`. Chaque section : bdfoil_v1 rigide + FSI itérative à ses états VPP (vraie vitesse), son propre modèle FSI, puis le VPP de nouveau sur tous les nœuds avec le surrogate final du run. Moyennes sur les 36 nœuds résolus pour toutes les sections.

| section | E[V] près | E[V] portant | E[V] tout | marge cavitation p20 près / portant |
|---|---|---|---|---|
| best | 11.072 | 14.963 | 13.212 | +1.25 / +0.60 |
| current_section | 11.212 | 14.613 | 13.083 | -1.14 / -3.27 |
| best_2026-11-25_1957_ixxv095_rigidcodes_fsi_k10 | 11.112 | 14.948 | 13.222 | +1.59 / +0.68 |
| best_2026-11-12_1118_ixxv095_rigid_xtr003_k10_nocfd | 11.120 | 14.937 | 13.220 | +1.61 / +0.95 |
| best_2026-11-26_1349_free_upwind_bdfoilfsi | 11.221 | 14.718 | 13.144 | -0.17 / -2.53 |
