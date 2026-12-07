# Étape 2 : dérivées exactes de la FSI NPLLT par rapport à la section (plan à valider, 07/12 au soir)

## But

Calculer, pour un état FSI convergé (attitude et vitesse fixées), les dérivées exactes des 6 coefficients du foil
(Cx, Cy, Cz, Cmx, Cmy, Cmz) par rapport aux 16 poids de Kulfan w de la section. La chaîne est NPLLT × NeuralFoil côté
fluide et poutre bdStructure à section composite côté structure.

Les dérivées doivent être exactes, sans approximation. La méthode :

1. On réécrit en CasADi le code d'Antoine (bdfoil_v1 et bdStructure), sans le modifier. Chaque choix discret est figé au
   point évalué : segment, branche, élément le plus proche, découpe à la surface... La fonction portée est donc exacte
   sur le morceau actif.
2. On applique le théorème des fonctions implicites au système couplé, dont les inconnues sont la circulation γ
   (103 valeurs) et les déplacements libres u_f (287 valeurs).

   - Résidu fluide : R(γ, u, P, s) = 2|w|γ − Cl(α, Re).
   - Résidu structure : K_r(s) u_f − (Λ(s) F_g(γ, u, P, s))_f, où Λ est la rotation des appuis.

   On en déduit dY/dw = Y_P P_w + Y_s s_w − Y_z R_z⁻¹ (R_P P_w + R_s s_w), où :
   - z = (γ, u_f) ;
   - P désigne les cellules des polaires NeuralFoil ;
   - s désigne les propriétés de section par station (EA, EI1, EI2, GJ, β, centre de cisaillement).

Les différences finies ne servent qu'au contrôle, jamais au calcul.

## 1. Ce qui est fait et vérifié (07/12)

| Élément | Résultat |
|---|---|
| 4 états de référence (32/14, 52,9/12,5, 91,5/15,4, 110/14), FSI d'Antoine avec tolérances serrées | convergés ; écart de point fixe ≤ 8e-13 m ; résidu NPLLT ≤ 4e-14 |
| `fsiad/cas.py` : PCHIP, `np.interp` et Rodrigues avec branches figées | égal à scipy et numpy à 1e-15 près |
| `fsiad/polars.py` : P et dP/dw (NeuralFoil xxxlarge dans CasADi) | égal aux tables de bdfoil_v1 à 5e-15 près ; le réajustement Kulfan de bdfoil_v1 est exactement l'identité (2,5e-12 = arrondi) |
| `fsiad/interface.py` : déformation, rappel au jig, transfert, charges nodales, géométrie de fibre à partir de s (agent Sonnet) | valeurs ≤ 2e-13 ; dérivées ≤ 3e-8 face aux différences finies du code d'Antoine |
| `fsiad/aero.py` : positionnement, ligne, NPLLT, post-traitement, efforts des bandes (agent Sonnet, interrompu) | valeurs : coefficients à 1,7e-15, efforts à 1,8e-14, résidu à 5e-12 (même ordre que le code d'Antoine sous un bruit géométrique de 1e-16). **Dérivées non encore contrôlées** |
| `fsiad/section.py` : maillage de section, inerties, Saint-Venant, centre de cisaillement, w → profil (agent Sonnet, interrompu) | valeurs à 5e-16 en relatif ; dérivées à 1e-7..5e-9 aux petits pas, **mais sauts à partir d'un pas de 1e-5** (voir D1) |
| `fsiad/beam.py` : poutre bdStructure (écrite par Qwen, supervisée) | interrompu, pas de verdict |
| Différences finies de la chaîne complète d'Antoine : 3 directions de w × {polaires seules, structure seule} × 4 états × 2 pas (1e-4 et 3e-5) | polaires : les 2 pas concordent à 3e-7 ; structure : écart jusqu'à 3e-4 entre les 2 pas, cohérent avec les sauts de la section |

## 2. Travail restant, dans l'ordre

| # | Tâche | Méthode | Critère d'acceptation | Coût |
|---|---|---|---|---|
| P1 | Finir `aero.py` | Dérivées totales à travers γ résolu (le, twist, P), contre les différences finies du code d'Antoine, sur 2 états | ≤ 1e-6 en relatif | agent Sonnet, ~30 min |
| P2 | Finir `section.py` | Identifier chaque décision qui bascule : diagonale, échantillons de la peau intérieure, fusion de nœuds. Mesurer sa distance au basculement et la taille du saut. Valider la dérivée de la branche active | ≤ 1e-6 aux pas sans basculement ; carte des sauts | agent Sonnet, ~45 min |
| P3 | `beam.py` | Qwen relancé avec les tests cachés contre `LinearSystem3D` (K, Λ, ddl libres, résolution) | 1e-12 sur les valeurs, 1e-6 sur les dérivées | Qwen ~1 h de GPU, peu de jetons Claude |
| P4 | `coupled.py` (moi) | Assembler les deux résidus, vérifier qu'ils sont ≈ 0 à la référence (et polir par Newton si besoin), puis appliquer le théorème des fonctions implicites. Donner dY/dw et sa décomposition en part polaires et part structure | résidu ≈ arrondi | ~1 h |
| P5 | Validation finale | dY/dw contre les différences finies de la chaîne d'Antoine, déjà calculées (3 directions, 2 pas, 4 états), séparément pour les polaires et pour la structure | polaires ≤ 1e-5 ; structure : accord avec le pas sans basculement | ~15 min de calcul |
| P6 | Rapport | `index.html` concis : méthode, tableaux de contrôle, forces et faiblesses, rappel de l'étape 1 ; commit et push | | ~30 min |

Total estimé : 4 à 5 h. Les jetons Claude vont surtout aux sous-agents Sonnet ; Qwen gère la poutre.

## 3. Décisions à prendre (Adrian et Antoine)

- **D1. La section bdStructure n'est pas lisse en fonction du profil.** Le maillage dépend du profil : diagonale la plus courte de chaque cellule, échantillonnage à 64 points de la peau intérieure, fusion des nœuds proches. Une perturbation de ~1e-5 du profil fait basculer certaines de ces décisions, ce qui crée de petits sauts.
  - (a) On dérive la branche active, ce qui est exact pour la fonction gelée, et on mesure les sauts (P2).
  - (b) Antoine rend le maillage indépendant du profil (topologie fixe) dans bdStructure. C'est sa décision et son code.
  - (c) On ne garde que la part polaires. C'est **déconseillé** : la FSI est primordiale.
- **D2. Tangente de la fibre (axes des appuis).** Les pentes PCHIP en x sont nulles et figées. C'est exact ici, car il n'y a qu'une section et le x de la fibre est constant. Avec plusieurs sections, ce serait à revoir.
- **D3. Arrondi du `.xf` à 8 décimales dans cosa.** Il donne un écart de 3e-7 sur le w que bdfoil_v1 réajuste. La dérivée est prise sur les coordonnées exactes. Faut-il écrire le `.xf` à 17 chiffres dans le pipeline ?
- **D4. Bande de coin à la paroi.** Elle est singulière en potentiel et déjà signalée. La dérivée l'inclut, telle que le modèle la calcule.
- **D5. Où vit le code.** `fsiad` reste dans `cosa_study` (bdfoil_v1 n'est pas touché). Faut-il le proposer à Antoine plus tard ?
- **D6. La suite (section 4)** est à valider aussi, dans son principe.

## 4. Après l'étape 2 : de dY/dw au gain de vitesse

| Étape | Contenu | Méthode | Contrôle | Coût estimé |
|---|---|---|---|---|
| 3a | Surface de réponse FSI avec la vitesse comme 4e entrée (cant, rake, yaw, V) | La FSI dépend de la vitesse par q et Re ; on fait une FSI NPLLT × NeuralFoil à chaque nœud de Chebyshev 4D (~625 états par section) | Erreur de la surface sur des états hors nœuds, et contre l'AVL × XFOIL de l'étape 1 | ~18 min CPU par section |
| 3b | dS/dw de la surface | dY/dw de l'étape 2 à chaque nœud, puis la surface linéaire en ses valeurs nodales donne dS/dw exactement | dS/dw contre les différences finies de la surface entière dans 2 directions | ~10–20 min (1 solve de taille ~390 à 16 seconds membres par nœud) |
| 3c | Gradient de vitesse VPP | dV/dw = (dV/dq)·dS/dw à l'équilibre (théorème de l'enveloppe), avec les multiplicateurs de `vpp_multipliers.py`, sur les nœuds à équilibre unique | Différences finies du VPP complet dans 2 directions | ~10 min |
| 4 | Montée exacte de la section avec FSI | Montée du type `exact_ascent` avec ce gradient, sous les contraintes (Ixx/v, épaisseur...) ; comparaison avec l'optimum rigide | Contrôle final de l'optimum par la chaîne AVL × XFOIL FSI | Une nuit de calcul |

Ces étapes ne commencent qu'après la validation de l'étape 2 (P5).
