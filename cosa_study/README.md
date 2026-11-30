# Étude COSA : suite du séminaire Le Maître

Espace de travail créé le 30/11/2026. Il enregistre ce qui a été dit et décidé ; il ne contient ni code ni calcul.

**COSA** est le nom de l'algorithme de recherche de section qui vit dans [vpp_acceleration](../vpp_acceleration/)
(appelé « ASEC » au tableau du 30/11). Le dossier `vpp_acceleration` garde son nom.

Signification (Adrian, 30/11) : **CO**krigeage-**S**ection **A**drian, ou **A**cquisition. Le sigle se lit aussi en
anglais (co-kriging, section, acquisition).

## D'où vient cette étude

- Séminaire des 26 et 27/11/2026 avec Olivier Le Maître, Aloïs, Hugo, Renaud et Antoine. COSA y a été relu équation
  par équation : le critère Delta V est remis en cause, l'écart-type de la vitesse est sous-estimé, les sensibilités
  peuvent se lire dans le VPP, et il manque une méthode de référence pour savoir si l'on est sur un optimum.
- Point du 30/11/2026 entre Adrian et Antoine : deux tableaux, transcrits dans [seminaire/](seminaire/README.md).

## Règles de travail

- Pas d'urgence. Aucun code, aucun calcul, aucun projet lancé sans demande explicite d'Adrian.
- Règle écrite en rouge sur les deux tableaux : poser le problème et sa résolution, en équations et en schéma, avant
  de coder.
- Conseil d'Olivier : une condition de vent, simple fidélité, une étape validée à la fois, toujours une référence à
  côté.
- Les choix de méthode sont pris par Adrian, avec les options chiffrées sous les yeux.

## Ordre des étapes

| Ordre | Sujet | Dossier | État |
|---|---|---|---|
| 1 | Améliorations de COSA (premier tableau) | [01_ameliorations_cosa/](01_ameliorations_cosa/README.md) | fiches écrites, rien de décidé |
| à placer | Domaine de convergence des attitudes, dimension fractale | [02_domaine_convergence/](02_domaine_convergence/README.md) | à définir avec Adrian, progressivement |
| 2 | Comparaison de COSA avec les EGO 1 à 4 (second tableau) | [03_comparaison_ego/](03_comparaison_ego/README.md) | tableau transcrit, esquisse d'EGO 1 non décidée |

## Décisions prises le 30/11/2026

| Sujet | Décision |
|---|---|
| Nom de l'algorithme | COSA : Cokrigeage-Section Adrian, ou Acquisition |
| Premières étapes | celles du premier tableau (améliorations de COSA) |
| Conditions de vent (TWS/TWA) | une seule à la fois : 16/45 d'abord, puis 14/90, puis 6/45 |
| « -> MF-NN » au bout de chaque EGO | l'EGO est fait en simple fidélité, puis étendu en multi-fidélité |
| Codes d'EGO 1 | les vrais codes, NPLLT ou AVL x XFOIL |
| VPP « pétorisé » | le VPP d'Antoine, pas encore reçu |
| Emplacement de l'étude | ce dossier, dans Multifidelity-GP-Clean |

## Décisions à prendre

- Ce que change la ligne « enrichissement de l'attitude 3D vers section + attitude 13D » : le modèle d'efforts de COSA
  est déjà joint en 13 dimensions (fiche 5 du dossier 01).
- Comment mesurer, justifier ou remplacer Delta V (fiche 1).
- D'où lire les multiplicateurs : SLSQP directement (SciPy à monter en 1.16) ou reconstruction déjà présente dans
  MDS (fiche 4).
- La définition du domaine de convergence et de sa dimension (dossier 02).
- Pour EGO 1 : niveau de fidélité, surface de réponse en attitude, nombre de points, budget, protocole de
  comparaison (dossier 03).
- Faut-il figer la version actuelle de COSA (étiquette git) avant de la modifier, pour garder un point de
  comparaison.
- Ce que l'on montre à Olivier à la visio du mercredi 9 décembre 2026 (vers 10 h, heure à confirmer).

## Documents de référence

- [Compte rendu de la réunion du 27/11](../vpp_acceleration/doc/compte_rendu_reunion_le_maitre.tex) (PDF dans
  `vpp_acceleration/doc/build/`), tableau des actions A1 à D3 en section 7.
- [Note sur la recherche de section, équations 1 à 23](../vpp_acceleration/doc/note_complementaire_section_foil.tex).
- [Description complète de l'algorithme](../vpp_acceleration/doc/algorithme_vpp_cible.tex).
- Notes d'Antoine sur les trois demi-journées du séminaire (`notes-Antoine.pdf`) : à déposer dans `seminaire/`.
- Note d'Olivier sur les sensibilités du VPP (multiplicateurs de Lagrange) : absente du disque, à déposer dans
  `seminaire/`.
