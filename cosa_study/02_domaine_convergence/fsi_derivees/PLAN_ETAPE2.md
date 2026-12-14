# Étape 2 : dérivées exactes de la FSI NPLLT par rapport à la section (plan à valider)

Plan écrit le 07/12 et mis à jour le 08/12 pour une reprise sur un autre poste (section 0).

## But

Calculer, pour un état FSI convergé (attitude et vitesse fixées), les dérivées exactes des 6 coefficients du foil
(Cx, Cy, Cz, Cmx, Cmy, Cmz) par rapport aux 16 poids de Kulfan w de la section. La chaîne est NPLLT × NeuralFoil côté
fluide et poutre bdStructure à section composite côté structure.

Les dérivées doivent être exactes, sans approximation. La méthode :

1. On réécrit en CasADi le code de bdfoil_v1 et de bdStructure, sans le modifier. Chaque choix discret est figé au point
   évalué : segment, branche, élément le plus proche, découpe à la surface... La fonction portée est donc exacte sur le
   morceau actif.
2. On applique le théorème des fonctions implicites au système couplé, dont les inconnues sont la circulation γ
   (103 valeurs) et les déplacements libres u_f (287 valeurs).

   - Résidu fluide : R(γ, u, P, s) = 2|w|γ − Cl(α, Re).
   - Résidu structure : K_r(s) u_f − (Λ(s) F_g(γ, u, P, s))_f, où Λ est la rotation des appuis.

   On en déduit dY/dw = Y_P P_w + Y_s s_w − Y_z R_z⁻¹ (R_P P_w + R_s s_w), où :
   - z = (γ, u_f) ;
   - P désigne les cellules des polaires NeuralFoil ;
   - s désigne les propriétés de section par station (EA, EI1, EI2, GJ, β, centre de cisaillement).

Les différences finies ne servent qu'au contrôle, jamais au calcul. Les règles détaillées et les interfaces des modules
sont dans `SPEC.md`.

## 0. Reprise sur un autre poste

Disposition des dépôts : les chemins sont relatifs, il faut des dépôts frères sous une même racine `<racine>`.
Sous Windows, cloner avec `git clone -c core.longpaths=true …` : certains chemins du cache de polaires de
`results/lhs_run` sont longs.
Test fait le 08/12 sur un clone neuf de ce dépôt : `check_cas` et `check_polars` passent, et l'état 32/14
reconstruit depuis git seul est identique à l'original (Cy à 15 chiffres, écart de point fixe 7,7e-13 m).

| Dossier | Dépôt | Branche | Rôle |
|---|---|---|---|
| `<racine>/Multifidelity-GP-Clean` | `git@github.com:adricoz/Multifidelity-GP.git`, **cloné sous ce nom** (`fsi_npllt_check.py` le nomme) | `feat/ixx-constraint` | cosa, cosa_study, ce dossier |
| `<racine>/bdfoil_v1` | `bdGit-56780/bdfoil_v1` | master | aéro (NPLLT, polaires, FSI) ; `cases/cfoil_r9800_fsi.json` |
| `<racine>/bdToolbox` | `bdGit-56780/bdToolbox` | master | `bdStructure/` (poutre, section composite) |
| `<racine>/MDS` | `bdGit-56780/MDS` | `feat/foil-correction` | VPP, seulement pour les étapes 3c–4 |

Variables d'environnement à positionner. Sans elles, ce sont les chemins du poste d'origine (voir
`pipelines/bdtoolbox_foil/bridge.py`) :

- `MFEGO_BDFOIL_V1_ROOT=<racine>/bdfoil_v1`
- `MFEGO_BDTOOLBOX_ROOT=<bdToolbox installé>`, avec `soft/` (xfoil, avl) et `bdSec`
- `BDFOIL_SOFT=<bdToolbox installé>/soft`

Environnement Python :

- venv Python 3.10.14 : `pip install -r requirements.txt` (ce dossier) ;
- pour MDS (étapes 3c–4) : `pip install -e <racine>/MDS --no-deps`.

Mise en route, depuis ce dossier, en priorité basse sur une machine partagée :

1. `python checks/check_cas.py` : les fonctions CasADi à branches figées contre scipy et numpy.
2. `python build_refs.py` : reconstruit les 4 états de référence dans `reference/*.pkl`. Ces fichiers ne sont pas
   dans git ; `build_refs.py` utilise `ctypes.windll`, donc tourne sous Windows.
3. `python checks/check_polars.py`, puis `python checks/check_interface.py` : ils doivent redonner
   `checks/results/polars.json` et `interface.json`.

Les entrées viennent toutes de git :

- la section `cosa/runs/2026-11-25_1957_ixxv095_rigidcodes_fsi_k10/cpmin_eval/sections/current_section/k8666af8b6890.xf` ;
- la structure `bdfoil_v1/cases/cfoil_r9800_fsi.json` ;
- les différences finies de contrôle `fd/results.jsonl`.

Pièges connus :

- Appeler `chk._init()` avant de lire un pickle. `load_state` le fait : il met bdfoil_v1 sur le `sys.path`.
- Contrôler PCHIP en erreur relative : l'erreur absolue est trompeuse sur les grandes valeurs.
- Utiliser des SX partout ; MX seulement pour la grande résolution Saint-Venant.
- La section n'est pas lisse en fonction du profil (D1) : les sauts apparaissent dès un pas de 1e-5. Ses
  différences finies ne valent qu'aux pas où aucune décision ne bascule (`checks/check_section.py` le teste).

## 1. Ce qui est fait et vérifié (07/12)

| Élément | Résultat |
|---|---|
| 4 états de référence (32/14, 52,9/12,5, 91,5/15,4, 110/14), FSI de bdfoil_v1 avec tolérances serrées | convergés ; écart de point fixe ≤ 8e-13 m ; résidu NPLLT ≤ 4e-14 |
| `fsiad/cas.py` : PCHIP, `np.interp` et Rodrigues avec branches figées | égal à scipy et numpy à 1e-15 près |
| `fsiad/polars.py` : P et dP/dw (NeuralFoil xxxlarge dans CasADi) | égal aux tables de bdfoil_v1 à 5e-15 près ; le réajustement Kulfan de bdfoil_v1 est exactement l'identité (2,5e-12 = arrondi) |
| `fsiad/interface.py` : déformation, rappel au jig, transfert, charges nodales, géométrie de fibre à partir de s | valeurs ≤ 2e-13 ; dérivées ≤ 3e-8 face aux différences finies de bdfoil_v1 + bdStructure |
| `fsiad/aero.py` : positionnement, ligne, NPLLT, post-traitement, efforts des bandes (interrompu) | valeurs : coefficients à 1,7e-15, efforts à 1,8e-14, résidu à 5e-12 (même ordre que bdfoil_v1 sous un bruit géométrique de 1e-16). **Dérivées non encore contrôlées** |
| `fsiad/section.py` : maillage de section, inerties, Saint-Venant, centre de cisaillement, w → profil (interrompu) | valeurs à 5e-16 en relatif ; dérivées à 1e-7..5e-9 aux petits pas, **mais sauts à partir d'un pas de 1e-5** (voir D1) |
| `fsiad/beam.py` : poutre bdStructure | brouillon interrompu dans `qwen_beam/fsiad/beam.py`, pas de verdict |
| Différences finies de la chaîne complète (bdfoil_v1 + bdStructure) : 3 directions de w × {polaires seules, structure seule} × 4 états × 2 pas (1e-4 et 3e-5) | polaires : les 2 pas concordent à 3e-7 ; structure : écart jusqu'à 3e-4 entre les 2 pas, cohérent avec les sauts de la section |

## 2. Travail restant, dans l'ordre

| # | Tâche | Méthode | Critère d'acceptation | Coût estimé |
|---|---|---|---|---|
| P1 | Finir `aero.py` | Dérivées totales à travers γ résolu (le, twist, P), contre les différences finies de bdfoil_v1, sur 2 états (`checks/check_aero.py`) | ≤ 1e-6 en relatif | ~30 min |
| P2 | Finir `section.py` | Identifier chaque décision qui bascule : diagonale, échantillons de la peau intérieure, fusion de nœuds. Mesurer sa distance au basculement et la taille du saut. Valider la dérivée de la branche active (`checks/check_section.py`) | ≤ 1e-6 aux pas sans basculement ; carte des sauts | ~45 min |
| P3 | `beam.py` | Port de `LinearSystem3D` (K, Λ, ddl libres, résolution) ; test d'acceptation `checks/check_beam.py` (le brouillon de `qwen_beam/` peut servir de départ) | 1e-12 sur les valeurs, 1e-6 sur les dérivées | ~1 h |
| P4 | `coupled.py` | Assembler les deux résidus, vérifier qu'ils sont ≈ 0 à la référence (et polir par Newton si besoin), puis appliquer le théorème des fonctions implicites. Donner dY/dw et sa décomposition en part polaires et part structure | résidu ≈ arrondi | ~1 h |
| P5 | Validation finale | dY/dw contre les différences finies déjà calculées (`fd/results.jsonl` : 3 directions, 2 pas, 4 états), séparément pour les polaires et pour la structure | polaires ≤ 1e-5 ; structure : accord avec le pas sans basculement | ~15 min de calcul |
| P6 | Rapport | `index.html` concis : méthode, tableaux de contrôle, forces et faiblesses, rappel de l'étape 1 ; commit et push | | ~30 min |

Total estimé : 4 à 5 h.

## 3. Décisions à prendre (l'équipe), avec la recommandation

- **D1. La section bdStructure n'est pas lisse en fonction du profil.** Le maillage dépend du profil : diagonale la plus
  courte de chaque cellule, échantillonnage à 64 points de la peau intérieure, fusion des nœuds proches. Une
  perturbation de ~1e-5 du profil fait basculer certaines de ces décisions, ce qui crée de petits sauts.
  - (a) On dérive la branche active, ce qui est exact pour la fonction gelée, et on mesure les sauts (P2).
  - (b) Le maillage de section de bdStructure devient indépendant du profil (topologie fixe). C'est une modification
    de bdStructure.
  - (c) On ne garde que la part polaires. C'est **déconseillé** : la FSI est primordiale.
  - *Recommandation :* (a) maintenant ; (b) si la carte des sauts de P2 montre qu'ils comptent pour la montée.
- **D2. Tangente de la fibre (axes des appuis).** Les pentes PCHIP en x sont nulles et figées. C'est exact ici, car il
  n'y a qu'une section et le x de la fibre est constant. Avec plusieurs sections, ce serait à revoir.
  - *Recommandation :* garder, avec un `assert` qui échoue si le x de la fibre n'est pas constant.
- **D3. Arrondi du `.xf` à 8 décimales dans cosa.** Il donne un écart de 3e-7 sur le w que bdfoil_v1 réajuste. La
  dérivée est prise sur les coordonnées exactes.
  - *Recommandation :* ne rien changer dans cosa pour l'instant (3e-7 est très en dessous de la précision du modèle) et
    le signaler dans le rapport.
- **D4. Bande de coin à la paroi.** Elle est singulière en potentiel et déjà signalée. La dérivée l'inclut, telle que le
  modèle la calcule.
  - *Recommandation :* la garder ainsi et le signaler dans le rapport.
- **D5. Où vit le code.** `fsiad` reste dans `cosa_study`, et bdfoil_v1 n'est pas touché.
  - *Recommandation :* le reverser dans bdfoil_v1 plus tard seulement, si l'équipe le juge utile.
- **D6. La suite (section 4)** est à valider aussi, dans son principe.

## 4. Après l'étape 2 : de dY/dw au gain de vitesse

| Étape | Contenu | Méthode | Contrôle | Coût estimé |
|---|---|---|---|---|
| 3a | Surface de réponse FSI avec la vitesse comme 4e entrée (cant, rake, yaw, V) | La FSI dépend de la vitesse par q et Re ; on fait une FSI NPLLT × NeuralFoil à chaque nœud de Chebyshev 4D (~625 états par section) | Erreur de la surface sur des états hors nœuds, et contre l'AVL × XFOIL de l'étape 1 | ~18 min CPU par section |
| 3b | dS/dw de la surface | dY/dw de l'étape 2 à chaque nœud, puis la surface linéaire en ses valeurs nodales donne dS/dw exactement | dS/dw contre les différences finies de la surface entière dans 2 directions | ~10–20 min (1 solve de taille ~390 à 16 seconds membres par nœud) |
| 3c | Gradient de vitesse VPP | dV/dw = (dV/dq)·dS/dw à l'équilibre (théorème de l'enveloppe), avec les multiplicateurs de `vpp_multipliers.py`, sur les nœuds à équilibre unique | Différences finies du VPP complet dans 2 directions | ~10 min |
| 4 | Montée exacte de la section avec FSI | Montée du type `exact_ascent` avec ce gradient, sous les contraintes (Ixx/v, épaisseur...) ; comparaison avec l'optimum rigide | Contrôle final de l'optimum par la chaîne AVL × XFOIL FSI | Une nuit de calcul |

Ces étapes ne commencent qu'après la validation de l'étape 2 (P5).

## 5. Révision du 08/12 : la suite du plan

Le plan a été repris et approuvé le 08/12. Sa version complète, avec la dérivation de la formule, les figures et le
journal, est dans le dépôt bdfoil_v1 : `doc/PLAN_derivees_fsi.md`. Ce qui change pour ce dossier :

| Décision | Tranché le 08/12 |
|---|---|
| D1, section non lisse | Le mailleur de bdStructure change : la diagonale d'une maille suit la parité de ses indices (i + j), plus sa longueur. `fsiad/section.py` suit la même règle. Mesuré : seul le centre de cisaillement sautait, de 2 à 6e-8 en relatif ; il ne saute plus |
| D5, où vit le code | Outil durable : `fsiad` est reversé dans bdfoil_v1 après la validation de l'étape 2 |
| Règle de racine du NP-LLT en FSI (`through_wall`) | Adoptée comme règle de bdfoil_v1 |
| Confiance de NeuralFoil | Champ de cas `polars.min_confidence`, défaut 0,90 ; la dérivée exige 0 |
| Environnement | Tout tourne dans le venv de bdToolbox (Python 3.14, CasADi 3.8.2, NeuralFoil 0.3.3) ; les états de référence et les différences finies sont refaits dans cet environnement, ceux du 07/12 restent en archive |
| Contrôle avant la montée | Pas finis de 0,5 et 1 mm comparés entre polaires NeuralFoil et XFOIL, avant de lancer l'étape 4 |

Travail restant, dans l'ordre : états de référence et différences finies refaits ; `aero.py` (dérivées à deux
états) ; `beam.py` ; `coupled.py`, part polaires puis part structure ; validation contre les différences finies ;
puis le reversement dans bdfoil_v1. Critères : valeurs à 1e-12 ; dérivées d'un module jugées par leur convergence en
h² ; dérivée de la chaîne à 1e-5.

Journal :
- 08/12 : `fsiad/section.py` suit la nouvelle règle de diagonale de bdStructure ; il redonne bdStructure à 3,0e-12
  près sur la section de l'étude (au-dessus du critère de 1e-12, à regarder).

## 6. Reversement dans bdfoil_v1 (09 et 10/12)

La dérivée vit désormais dans bdfoil_v1 (commits `742993c` à `de91f54` de sa branche `master`) : paquet
`bdfoil_v1.sensitivity` (le code de `fsiad`, imports refaits), point d'entrée `Session.fsi_sensitivity(attitude)`,
théorie au chapitre 9 de `doc/THEORY.md`, journal complet dans `doc/PLAN_derivees_fsi.md`.

| Point | Ce qui est fait |
|---|---|
| Appel | `Session.from_json(cas).fsi_sensitivity(attitude)` rend dY/dw (6 × 16) en part polaires et part structure, les résidus de l'état et la signature des décisions gelées |
| Cas accepté | NP-LLT, bloc `structure` à section composite, polaires NeuralFoil avec `polars.min_confidence` = 0, une section le long de l'envergure, sans volet ; sinon refus avec le champ du cas |
| Section | Elle doit être écrite depuis ses 16 poids de Kulfan (points à moins de 1e-6 corde de leur courbe) ; la section de série du C-foil est refusée. Cas d'exemple : `cases/cfoil_r9800_npllt_fsi.json`, section « MC2 » de cette étude |
| Confiance de NeuralFoil | Champ de cas `polars.min_confidence` ; vide, il lit encore `neuralfoil_polars.MIN_CONFIDENCE` au moment de l'appel, ce que les scripts de cette étude modifient |
| Incidence des polaires NeuralFoil | Comptée depuis l'axe x du fichier de section (`a34d86a`) ; inchangée pour une section écrite depuis ses poids, +3,4 % sur Cy pour la section de série |
| Coût | 22 à 35 s et 0,8 Go par état, sur tout poste : la jacobienne est évaluée une direction adjointe à la fois, sur 4 fils (construite d'un bloc : 79 Go et 10 à 16 min) |
| Contrôle | Les 4 états de l'étape 2 retrouvés à 9e-10 près (part polaires) et 7e-9 près (part structure) : `checks/check_bdfoil_entry.py` ; tests du paquet dans bdfoil_v1 (`tests/sensitivity/`, dont une différence finie de la FSI entière, 2e-6) |

Mesures du 10/12 (journal de bdfoil_v1) :
- Passage à l'échelle (`checks/c1_probe.py`) : 40 états de la boîte (cant, rake, yaw, vitesse) × 3 sections (MC2,
  arrivée mince de `coupled_ascent_2026-12-03_1100`, arrivée épaisse de `night_search_2026-12-03_fastest`) : 120 traités
  sur 120 ; 22 à 35 s par état ; les décisions gelées changent à chaque état et dès 1 % de pas de la section, donc la
  fonction construite ne se réutilise pas d'un pas de montée au suivant. Étape 3b estimée à 70 min par section sur
  4 processus.
- NeuralFoil contre XFOIL avant la montée (pas de 0,5 et 1 mm le long de la plus grande pente, de la même à angle de
  portance nulle fixé, et vers l'arrivée épaisse) : même signe partout sur les coefficients du foil (FSI comprise) ; sur
  le gain de vitesse (chaîne rigide, règle « le plus rapide », objectif de la montée à 36 nœuds), rapport XFOIL /
  NeuralFoil de 1,005 et 0,93 le long de la pente, 0,66 à 0,79 à angle de portance nulle fixé, 0,96 vers l'épaisse.
  Pente initiale à MC2 : 0,2399 nœud/mm avec NeuralFoil, 0,2313 avec XFOIL. Décision : la montée peut partir telle
  quelle, avec le contrôle XFOIL à l'arrivée.
- À savoir : le gain des tableaux du README (49 nœuds renormalisés) et l'objectif de la montée (36 nœuds à équilibre
  unique) ne se valent pas : 0,40 contre 0,24 nœud/mm à MC2.

14/12 : `fsiad/` et ses contrôles (`checks/check_*.py` sauf `check_bdfoil_entry.py`) sont retirés de ce dossier,
l'historique git les garde ; leurs équivalents sont les tests de bdfoil_v1 (`tests/sensitivity/`). Le seuil de
confiance de NeuralFoil passe désormais par le cas : `pipelines/bdtoolbox_foil/solvers.py` écrit
`polars.min_confidence` quand bdfoil_v1 a ce champ (depuis le 08/12), et garde l'ancienne méthode (variable du
module) pour un bdfoil_v1 plus ancien. `fsi_npllt_check.py` et `chain_structure.py` lisent le seuil du cas.
`qwen_beam/` importe encore `fsiad` et ne tourne plus.
