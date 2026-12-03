# Validation croisée, FSI propre de chaque section (profile_v2_nomanual)

Run `2026-11-26_1349_free_upwind_bdfoilfsi`. Chaque section : bdfoil_v1 rigide + FSI itérative à ses états VPP (vraie vitesse), son propre modèle FSI, puis le VPP de nouveau sur tous les nœuds avec le surrogate final du run. Moyennes sur les 36 nœuds résolus pour toutes les sections.

| section | E[V] près | E[V] portant | E[V] tout | marge cavitation p20 près / portant |
|---|---|---|---|---|
| best | 11.242 | 14.740 | 13.166 | +0.08 / -1.85 |
| current_section | 11.221 | 14.608 | 13.084 | -0.94 / -2.87 |
| best_2026-11-25_1957_ixxv095_rigidcodes_fsi_k10 | 11.089 | 14.910 | 13.190 | +1.40 / +0.82 |
| best_2026-11-12_1118_ixxv095_rigid_xtr003_k10_nocfd | 11.111 | 14.937 | 13.215 | +1.47 / +0.88 |
