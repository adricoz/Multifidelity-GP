# Comparaison de COSA avec des EGO classiques (second tableau du 30/11)

Ce dossier vient après les améliorations de COSA ([dossier 01](../01_ameliorations_cosa/README.md)). Rien n'est lancé.

## Les quatre EGO du tableau

Transcription complète dans [seminaire/README.md](../seminaire/README.md). Tous : une condition de vent, simple
fidélité d'abord, multi-fidélité ensuite, et évaluation du coût de calcul.

| | Sur quoi EGO optimise | D'où viennent les efforts lus par le VPP | À déterminer (tableau) |
|---|---|---|---|
| EGO 1 | processus gaussien en dimension 10 sur la section | une surface de réponse en attitude, calculée pour chaque section avant l'appel du VPP | sigma_z ; preuve initiale et méthode robuste de comparaison ; sortir les hyperparamètres |
| EGO 2 | idem | un modèle d'efforts en dimension 13, fixe, importé de COSA ou construit a priori | méthode de construction |
| EGO 3 | idem | pas de modèle : le code est appelé aux points d'équilibre demandés par le VPP, avec un rayon de confiance autour de chaque point calculé | |
| EGO 4 | acquisition jointe sections / attitude | proposition d'Olivier, ou idée de notre côté | tout |

Décidé le 30/11 : EGO 1 tourne sur les vrais codes (NPLLT ou AVL x XFOIL) ; conditions 16/45, puis 14/90, puis 6/45.

## Ce qui a été dit au séminaire sur cette comparaison

- Plan d'Olivier (« ce que je ferais ») : EGO sur z en dimension 10 avec modèle d'effort supposé juste et une
  condition ; puis surface en dimension 13, d'abord figée ; puis multi-fidélité. L'algorithme actuel sert de
  comparaison.
- Comparer sur la même fonction : valeur de l'objectif selon le nombre d'appels au VPP, puis coût de calcul total.
  Pas de garantie d'optimum global.
- Deux sources d'incertitude sur V*(z) : l'ajustement entre les z observés, et le modèle d'effort à l'attitude
  optimale. La seconde devient un terme de bruit : Var(V*(z)) = Var(PG) + Var(mu). C'est le « sigma_z ? » du tableau.
- Critère d'acquisition et valeur de kappa : question ouverte. Admissibilité des sections : tirage avec rejet,
  classifieur ou optimisation sous contrainte, question ouverte.

## Briques déjà disponibles

| Besoin | Existant |
|---|---|
| VPP à une condition pour un modèle de foil quelconque | `vpp_acceleration/src/vpp_coupling.py` : `IntensSYVPP.set_foil`, `solve` |
| Codes aéro par niveau | `vpp_acceleration/src/foil_codes.py` : `FoilCodes.evaluate`, niveaux `nf_llt` (environ 0,6 s par point) et `avl` (11 à 15 s par point) |
| Espace de section et admissibilité | `vpp_acceleration/src/section_domain.py` : `load_search_space`, `ScoreBoxFamily` ; `section_pca.feasibility_function` |
| EGO de mfego (mérite : EI augmenté, bruit appris, niveaux) | `mfego/src/optimizer.py`, `acquisition.py`, `constrained.py` |
| Exemple d'EGO mfego sur un autre problème | `Code-Adri/Foil-Theory/src/foilopt/ego_mf.py` |
| Jumeau numérique (vérité gratuite, optimum de référence par recherche directe) | `vpp_acceleration/twin_experiments/` |
| COSA sur une condition | `scripts/run_real_vpp.py --search-profile` avec un profil à un noeud |

Manques relevés : mfego n'a que l'EI augmenté (ni probabilité d'amélioration, ni borne de confiance) ; aucune
optimisation de référence simple (évolution différentielle, tirage aléatoire) n'existe pour le problème de section ;
seulement 1,7 % de la boîte de scores est admissible.

## Esquisse d'EGO 1 (proposition de Claude du 30/11, non décidée)

Gardée pour mémoire. Adrian a demandé de ne pas démarrer.

1. Une note d'abord : notations du séminaire, problème, schéma de l'évaluation d'une section, décompte du coût,
   protocole de comparaison.
2. Un petit essai de calibration : erreur sur V* en fonction du nombre de points d'attitude de la surface de réponse,
   sur quelques sections ; c'est aussi une première mesure de sigma_z.
3. L'EGO lui-même avec `EGOOptimizer` de mfego, objectif -V*(z), admissibilité par la fonction existante.
4. Comparaison à budget égal : EGO 1 (plusieurs graines), tirage aléatoire admissible, COSA figé ; même juge pour la
   section finale de chaque méthode ; courbes en nombre de sections, d'appels au code et en temps.

Choix ouverts, tous à prendre par Adrian :

| Choix | Options |
|---|---|
| Niveau de la simple fidélité | NPLLT x NeuralFoil, ou AVL x XFOIL |
| Surface de réponse en attitude | processus gaussien en 3 dimensions, ou polynôme de Tchebychev |
| Nombre de points d'attitude par section | 10 à 80 |
| Plan initial et budget | 50 ou 100 sections ; 150 ou 300 sections |
| Sections sans équilibre VPP | exclues, ou modèle de succès |
| Foil rigide ou avec FSI | rigide d'abord (à signaler sur chaque résultat), ou FSI dès le début |
| Banc d'essai | vrais codes (décidé pour EGO 1) ; jumeau numérique en complément ou non |
