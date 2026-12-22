# Fonction test standard en dimension 10 (multi-fidélité) : candidats

Recherche bibliographique du 22/12/2026. Le choix revient au porteur du projet ; cette note ne tranche pas.
**Constat principal :** aucune fonction publiée en dimension 10 ne remplit à la fois les quatre critères (lisse, quelques bassins seulement, basse fidélité publiée, optimum connu). Les fonctions publiées en dimension 10 sont soit à une seule vallée (Rosenbrock, Trid), soit massivement multimodales (Rastrigin, Ackley).

## 1. Tableau des candidats

| Candidat | Dim. dans la source | Niveaux publiés | Paysage | Optimum (haute fidélité) | Limite |
|---|---|---|---|---|---|
| **Rosenbrock MF2.3** (Mainini 2026) | 2, 5, **10** | 3 | une vallée courbe, quasi unimodale | x* = (1,…,1), f* = 0 | ne teste pas la recherche du bon bassin |
| **Trid réglable** (Toal 2015, via MF2) | **10** | 2, corrélation réglée par a | quadratique convexe : un seul minimum | x*_i = i(11−i), f* = −210 (calculé par nous) | unimodale |
| **Rastrigin décalée-tournée MF3.3** (Mainini 2026, erreur de Wang et al. 2018) | 2, 5, **10** | 3 | massivement multimodale, minima de profondeur presque égale | x* = (0.1,…,0.1), f* = 0 | ~10³ minima locaux en dim 10 (notre estimation) : ne fait que mesurer la chance |
| **Fonction « hétérogène » MF4** (Mainini 2026) | 1, 2, 3 seulement | 2 | locale et multimodale | dim 2-3 : x* = 0, f* = −0.5627 ; **dim 10 : non vérifié** | formule écrite pour tout D, mais jamais publiée en dim 10 |

## 2. Formules (minimisation, niveau 1 = haute fidélité)

**Rosenbrock (Mainini, éq. 9-11)**, domaine x_i ∈ [−2, 2] :
- f₁ = Σ_{i=1}^{D−1} [100(x_{i+1} − x_i²)² + (1 − x_i)²]
- f₂ = Σ_{i=1}^{D−1} [50(x_{i+1} − x_i²)² + (−2 − x_i)²] − Σ_i 0.5 x_i (son optimum est déplacé)
- f₃ = [f₁ − 4 − Σ_i 0.5 x_i] / [10 + Σ 0.25 x₁] (le x₁ du dénominateur est tel qu'imprimé : à confronter au code publié)
- La source signale un minimum local en (−1, 1, …, 1) pour 4 ≤ D ≤ 7. En D = 10 : non vérifié. Corrélation entre niveaux : non trouvée dans la partie lue.

**Trid réglable (Toal, recopié par la doc MF2)**, D = 10, a ∈ [0, 1] :
- f_h = Σ_{i=1}^{10} (x_i − 1)² − Σ_{i=2}^{10} x_i x_{i−1}
- f_l = Σ_{i=1}^{10} (x_i − a)² − (a − 0.65) Σ_{i=2}^{10} x_i x_{i−1}
- Domaine : la doc MF2 ne le donne pas. Domaine usuel du Trid [−d², d²] = [−100, 100] (page SFU). Domaine retenu par Toal : non vérifié.
- Optimum : nous l'avons calculé (gradient nul, avec Σx* = 220). L'expression générale −d(d+4)(d−1)/6 donne aussi −210. La page SFU : « no local minimum except the global one ».
- Plage de corrélation obtenue avec a : d'après une source secondaire, de ≈1 jusqu'à ≈−1. Non vérifié dans Toal.

**Rastrigin décalée-tournée (Mainini, éq. 12-15)**, x_i ∈ [−0.1, 0.2], θ = 0.2 :
- z = R(θ)(x − x*), avec R étendue à D dimensions par l'algorithme d'Aguilera-Perez
- f₁(z) = Σ_i [z_i² + 1 − cos(10π z_i)]
- e_r(z, φ) = Σ_i a(φ) cos²(w(φ) z_i + b(φ) + π), avec a = Θ, w = 10πΘ, b = 0.5πΘ et Θ = 1 − 0.0001 φ
- f_i = f₁ + e_r(z, φ_i), avec φ = 10000 / 5000 / 2500 (haute / moyenne / basse fidélité)
- Le terme z² vaut au plus ≈0.04 sur le domaine, contre une amplitude de 2 pour le cosinus : les minima ont presque tous la même profondeur.

**Hétérogène (Mainini, éq. 17)**, x_i ∈ [0, 1] :
- f₁ = sin[21(x₁ − 0.9)⁴] cos[2(x₁ − 0.9)] + (x₁ − 0.7)/2 + Σ_{i=2}^{D} i x_i^i sin(Π_{j≤i} x_j)
- f₂ = (f₁ − 2 + Σ x_i) / (5 + Σ_{i=1}^{2} 0.25 i x_i − Σ_{i=3}^{D} 0.25 i x_i)

## 3. Écartés (raison)

- **Borehole** (Xiong 2013) : dimension 8. Fonction physique quasi monotone, donc optimum sur un coin du domaine (notre analyse, non sourcée).
- **Park91 a/b** (dim 4), **Currin** (dim 2), **Paciorek MF6** (dim 2, avec bruit), **Branin et Hartmann3 réglables** (Toal) : mauvaise dimension.
- **Hartmann augmentée** (BoTorch) : 6 variables + 1 de fidélité continue, aucune référence citée.
- **Rosenbrock augmentée** (BoTorch) : extensible à toute dimension, mais vient d'un code, pas d'un article. Même vallée unique que Rosenbrock MF2.3.
- **Ackley / Levy multi-fidélité** (Sutter et al. 2026, prépublication) : décalage δ(m) = 0.1(1−m) inventé par les auteurs, pas un standard. Ackley sur [−32.768, 32.768]^10 est massivement multimodale.
- **« LiuAckley10 »** : listée dans un dépôt de benchmarks (Andrés-Thió). Formule basse fidélité non vérifiée.
- **Styblinski-Tang** : 2¹⁰ = 1024 minima locaux en dim 10 (fonction séparable, 2 minima par axe). Je n'ai pas trouvé de version multi-fidélité publiée en dim 10.
- **Michalewicz, Griewank** : je n'ai pas trouvé de version multi-fidélité publiée. Ces fonctions sont très multimodales (nombre de minima non vérifié).

## 4. Références (ce qui a été lu)

1. L. Mainini, A. Serani, M. P. Rumpfkeil, …, P. Beran, « Analytical benchmark problems and methodological framework for the assessment and comparison of multifidelity optimization methods », *Arch. Comput. Methods Eng.* 33 (2026) 2969-3000, DOI 10.1007/s11831-025-10392-8, arXiv:2204.07867. **Lu :** page arXiv et HTML v2, sections 2.1 à 2.6 (formules, domaines, optima).
2. D. J. J. Toal, « Some considerations regarding the use of multi-fidelity Kriging in the construction of surrogate models », *Struct. Multidisc. Optim.* 51 (2015) 1223-1245, DOI 10.1007/s00158-014-1209-5. **Non lu** (accès refusé, erreur 403). Formules prises dans la doc du paquet MF2 (S. van Rijn, mf2.readthedocs.io, page « adjustable/trid »).
3. H. Wang, Y. Jin, J. Doherty, « A generic test suite for evolutionary multifidelity optimization », *IEEE Trans. Evol. Comput.* 22(6) (2018) 836-850, DOI 10.1109/TEVC.2017.2758360. **Seule la notice bibliographique a été lue**. Origine du terme d'erreur e_r : non vérifié dans le texte.
4. S. Xiong, P. Z. G. Qian, C. F. J. Wu, *Technometrics* 55(1) (2013) 37-46, DOI 10.1080/00401706.2012.723572. **Lu :** la doc MF2 (Borehole, formules et bornes).
5. BoTorch, `botorch/test_functions/multi_fidelity.py` (code source, docstrings lues). Trid : page SFU de Surjanovic & Bingham (texte lu, formule en image non lue).
6. G. Sutter et al., « Out-Of-The-Loop Multi-Fidelity Bayesian Optimization », arXiv:2608.04113 (2026). **Lu :** annexe B. Liste des paires en dim 10 : dépôt GitHub nandresthio/bifiEBBbenchmarks (fichier literatureBiSourceDim10.txt).
