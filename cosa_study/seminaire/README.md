# Tableaux du 30/11/2026 (Adrian et Antoine)

Transcription des deux photos de ce dossier. Les passages marqués (lecture incertaine) sont à vérifier sur la photo.

Sur les deux tableaux, en rouge en haut à droite :

> Poser problème et résolution mathématique et schématique avant de coder avec Claude.

## Tableau 1 : améliorations de COSA

Photo : [tableau_1_ameliorations.jpg](tableau_1_ameliorations.jpg)

Colonne de gauche :

1. Critère de sélection des sections avec le Delta V remis en question.
2. Prendre en compte la covariance entre conditions de vent (+ entre composantes du torseur), notamment pour
   l'estimation de variance qui fait partie du critère actuel de sélection des sections.
3. Faire pour 1 seule condition de vent pour commencer.
4. Multiplicateurs dV/dC_qi (le vecteur d) à récupérer depuis le SLSQP du VPP directement. Flèche : « voir note
   fonctionnement ».
5. Faire le co-krigeage sur attitude + section (dimension 13) + enrichissement (infilling) en dimension 13 aussi.
6. Stratégie d'enrichissement : de (attitude, 3D) vers (section + attitude, 13D).
   Flèche : réévaluer les sections précédentes.
7. Faire tourner l'algorithme avec le VPP « pétorisé » (lecture incertaine ; Adrian, 30/11 : c'est le VPP d'Antoine,
   pas encore reçu).

À droite :

- Un schéma étiqueté « VPP » : axe vertical a (attitude), axe horizontal z (section), un nuage de croix, et une bande
  de croix entourée en bleu qui descend de gauche à droite.
- Légende : « Domaine de convergence du VPP de l'attitude en fonction des sections ».
- En bleu : « 16/45 - 14/90 », et « ? 6/45 ». Ce sont les conditions de vent TWS/TWA retenues, la troisième avec un
  point d'interrogation.

Explication d'Adrian (30/11) : le schéma est un test de convergence des sections en attitude. Il faut arriver à
définir ce sous-espace et à calculer sa dimension fractale, progressivement, avec son avis à chaque pas.
Voir [02_domaine_convergence](../02_domaine_convergence/README.md).

## Tableau 2 : les EGO de comparaison

Photo : [tableau_2_ego.jpg](tableau_2_ego.jpg)

1. **EGO 1** : SF (simple fidélité) ; processus gaussien en dimension 10, avec calcul de la surface de réponse sur les
   attitudes avant chaque appel du VPP ; « sigma_z ? » ; 1 condition de vent ; -> MF-NN.
   - -> Preuve initiale / méthode robuste de comparaison.
   - -> Sortir les hyperparamètres (et comparer ?).
2. **EGO 2** : SF ; processus gaussien en dimension 10 (sur lequel EGO optimise) + modèle de substitution en dimension
   13, sur le torseur, fixe, qu'on importe de l'autre algorithme (ASEC, donc COSA) ou qu'on construit a priori ;
   1 condition de vent ; -> MF-NN.
   - -> Méthode de construction à déterminer.
   - -> Pour comparer avec COSA et EGO 1.
3. **EGO 3** : objectif de se passer du modèle de substitution en utilisant les points d'équilibre demandés par le
   VPP. Définir un rayon de confiance autour de chaque point calculé et refaire un calcul si on en sort.
   SF ; processus gaussien en dimension 10 ; 1 condition de vent ; -> MF-NN.
4. **EGO 4** : proposition d'OLM (Olivier Le Maître) sur l'acquisition jointe sections / attitude, ou illumination de
   notre part.

En bas : + évaluation du coût computationnel.

« -> MF-NN » (Adrian, 30/11) : chaque EGO est d'abord fait en simple fidélité, puis étendu en multi-fidélité.

Voir [03_comparaison_ego](../03_comparaison_ego/README.md).

## Autres documents du séminaire

| Document | Où |
|---|---|
| Notes d'Antoine sur les trois demi-journées (`notes-Antoine.pdf`, 20 pages) | à déposer ici |
| Compte rendu de la réunion du 27/11, avec le tableau des actions A1 à D3 | [vpp_acceleration/doc/compte_rendu_reunion_le_maitre.tex](../../vpp_acceleration/doc/compte_rendu_reunion_le_maitre.tex) |
| Note d'Adrian sur la recherche de section (éq. 1 à 23), relue en séance | [vpp_acceleration/doc/note_complementaire_section_foil.tex](../../vpp_acceleration/doc/note_complementaire_section_foil.tex) |
| Note d'Olivier sur les sensibilités du VPP (multiplicateurs) | absente du disque, à déposer ici |

Prochaine visio avec Olivier et Aloïs : mercredi 9 décembre 2026, vers 10 h (heure à confirmer), puis tous les 15 jours
en alternant les sujets de Banuls Design et ceux d'Aloïs.
