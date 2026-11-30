# Améliorations de COSA (premier tableau du 30/11)

Une fiche par ligne du tableau. Chaque fiche dit ce qui est demandé, ce que le code fait aujourd'hui, et ce qui reste
à décider. Aucune solution n'est arrêtée ici.

État du code relevé le 30/11/2026 sur la branche `feat/ixx-constraint`. Les chemins sont relatifs à
`Multifidelity-GP-Clean/vpp_acceleration/`, sauf mention contraire. Les numéros A1 à D3 renvoient au tableau des
actions du [compte rendu du 27/11](../../vpp_acceleration/doc/compte_rendu_reunion_le_maitre.tex).

## Fiche 1 : le critère Delta V remis en question

**Demandé.** Revoir le critère qui classe les sections candidates.

**Ce qui a été dit au séminaire.** Delta V multiplie une sensibilité de la vitesse aux efforts, calculée à section
fixée, par un écart d'efforts entre deux sections, les deux étant pris aux attitudes d'équilibre de la titulaire. Le
terme (dV*/du)(du/dz) est négligé. Rien ne dit que Delta V vaut V*(z) - V*(z_t). C'est peut-être un bon critère de
classement, sans que l'on sache pourquoi. L'après-midi : la présélection par Delta V met du bruit dans la boucle.

**Aujourd'hui dans le code.** `src/vpp_optimize.py` :

- `screen()` tire 256 candidates (une part locale autour de la titulaire, le reste uniforme dans la famille) et garde
  les 3 premières selon `gain + kappa * sigma` ;
- `first_order_scores()` calcule le gain : somme sur les conditions de w x (efforts de la candidate - efforts de la
  titulaire) x sensibilités, aux attitudes d'équilibre de la titulaire.

**Limite pour une mesure a posteriori.** `updates.json` garde les scores et les vitesses de la titulaire, mais ni les
scores des candidates ni les attitudes. Les runs existants ne permettent donc pas de comparer le gain prédit au gain
résolu sans ajouter des sorties.

**À décider.**

- Mesurer d'abord l'erreur de Delta V en fonction de la distance à la titulaire (action A4), ou le remplacer tout de
  suite ?
- Si on le garde : comment le justifier ; si on le remplace : par quoi.
- Lecture de Claude, à confirmer avec Olivier : la section n'entre dans l'équilibre que par les efforts, donc Delta V
  serait bien le premier ordre exact, et son défaut serait d'être utilisé pour de grands écarts.

## Fiche 2 : covariance entre conditions de vent et entre composantes du torseur

**Demandé.** Tenir compte de ces covariances dans l'estimation de variance du critère de sélection.

**Ce qui a été dit au séminaire.** L'écart-type somme des variances par condition, donc il est très sous-estimé : si
la surface de réponse de traînée monte, toutes les vitesses bougent dans le même sens. L'effet sur le classement est
peut-être nul, mais la valeur est fausse. Entre composantes : indépendance jugée acceptable par Olivier (modèles
construits séparément), contestée par un participant (forces et moments liés) ; non tranché.

**Aujourd'hui dans le code.** `first_order_scores()` ajoute `w**2 * variances @ d**2` condition par condition : pas
de covariance entre conditions, pas de covariance entre la candidate et la titulaire. Les 7 sorties (6 composantes et
Cpmin) sont 7 co-krigeages séparés, donc indépendants par construction. Avec 49 conditions de même poids, la
sous-estimation peut aller jusqu'à un facteur 7 (racine de 49).

**À décider.**

- Avec une seule condition (fiche 3), la covariance entre conditions n'existe pas : cette fiche se traite donc au
  moment de repasser à plusieurs conditions, ou on la traite avant sur le cas à 49 conditions ?
- Faut-il aussi la covariance candidate - titulaire ?
- Covariance entre composantes : la mesurer, ou garder l'indépendance.
- Renommer mu-chapeau et sigma-chapeau en V-barre et sigma_V (action A3, décidée au séminaire).

## Fiche 3 : une seule condition de vent pour commencer

**Demandé.** Faire tourner sur une seule condition.

**Décidé le 30/11.** Chaque condition traitée seule : TWS/TWA 16/45 d'abord, puis 14/90, puis 6/45.

**Aujourd'hui dans le code.** Pas d'option dédiée. `scripts/run_real_vpp.py --search-profile <fichier.json>` lit un
profil dont la liste `nodes` peut ne contenir qu'un noeud (`src/operating_profile.py`). Sans profil, 5 conditions de
même poids.

**À décider.** 6/45 porte un point d'interrogation au tableau : on le garde ? (Rappel du 29/10 : TWS inférieur à 5 nd
n'est pas un cas d'usage, 6 nd reste dedans.)

## Fiche 4 : multiplicateurs dV/dC_q à lire dans le SLSQP du VPP

**Demandé.** Obtenir les sensibilités d directement du solveur, sans relancer le VPP. Au séminaire : d = -T(u*)^T
lambda*, avec A^T lambda* = e_1 et A = dR/du. Décidé au séminaire : comparer ces sensibilités à celles de l'éq. 9
(action A1).

**Aujourd'hui dans le code.**

- Sensibilités par différences finies sur le VPP complet : `IntensSYVPP.speed_sensitivities` dans
  `src/vpp_coupling.py`, une résolution de plus par coefficient, soit 6 par condition (7 dans la version en pool).
  COSA garde la médiane des dernières évaluations.
- vpp_acceleration ne lit aucun multiplicateur. Il appelle son propre SLSQP (`_slsqp`).
- Le SciPy de `.venv-mds` est en 1.14 : il ne renvoie pas les multiplicateurs de SLSQP. Il faut SciPy 1.16 ou plus.
- MDS a déjà ce qu'il faut (`Code-Adri/MDS`, branche `feat/foil-correction`) :
  - `mds/solve/polar.py` : `kkt_multipliers(jac, grad, x, lb, ub)` retire les bornes actives et résout au sens des
    moindres carrés ; `Solver.sensitivity(...)` renvoie `dV_dF`, `lambda_eq`, `dV_dbound`, `kkt_residual`, `unique` ;
  - jacobienne exacte : `mds/sym/build.py`, accessible par `IntensSYVPP(solver="casadi").sym` ;
  - vérifications existantes : `MDS/scripts/casadi/multipliers_check.py`.
- À vérifier : casadi n'apparaît pas dans les paquets de `.venv-mds`.

**À décider.**

- Lecture directe dans SLSQP (monter SciPy, donc toucher à l'environnement) ou reconstruction par `kkt_multipliers`
  (rien à installer) ; ou les deux pour les comparer.
- Comment décider qu'une borne est active (question ouverte du séminaire).
- « Voir note fonctionnement » : de quelle note s'agit-il ? La note d'Olivier sur les sensibilités n'est pas sur le
  disque.

## Fiche 5 : co-krigeage attitude + section en dimension 13, enrichissement en 13D

**Demandé.** Un co-krigeage sur (section, attitude), dimension 13, et une stratégie d'enrichissement qui passe de
l'attitude seule (3D) à section + attitude (13D).

**Aujourd'hui dans le code.** Le modèle d'efforts est déjà joint :

- `TorsorCoKriging` (`src/vpp_targeted.py`) : un seul plan d'expériences imbriqué sur 13 entrées (10 scores de
  section, Cant_Eff, Rake_Eff, Yaw_Eff), 7 co-krigeages de mfego ;
- plan initial (`start_design`, `src/vpp_optimize.py`) : sections tirées dans la famille, attitudes en hypercube
  latin ;
- enrichissement (`candidates()` puis `choose`) : nuages de points autour des équilibres des 4 sections résolues
  (titulaire + 3 candidates), où la section bouge aussi, choisis par réduction de variance intégrée sur coût.

Au séminaire, le modèle avait été décrit comme « une surface par section, non réutilisée » ; ce n'est pas ce que fait
le code (action A5 : le redire à Olivier).

**À décider.** Ce qui change exactement par rapport à l'existant (Adrian, 30/11 : pas encore sûr, à affiner). Pistes
citées au séminaire : enrichir le long de la variété d'équilibre x*(z) des sections prometteuses, critère de variance
sur tout l'espace joint (C1), léger bruit sur les attitudes proposées pour ne pas reproposer le même point (C2).

## Fiche 6 : réévaluer les sections précédentes

**Demandé.** Après une mise à jour du modèle d'efforts, réévaluer les sections déjà résolues.

**Ce qui a été dit au séminaire.** Quand la surface de réponse change, les vitesses déjà calculées changent aussi, et
la meilleure section peut être dépassée. Pour Olivier, c'est un sujet de recherche original (action C3).

**Aujourd'hui dans le code.** À chaque mise à jour, `update()` résout de nouveau la titulaire et les 3 candidates. À
la fin, `compare_optima()` résout de nouveau les optima de région avec le modèle final. Les autres sections déjà
résolues ne sont jamais revues.

**À décider.** Quelles sections revoir (toutes, les meilleures, celles dont le modèle a le plus bougé), à quel
moment, et pour quel coût en appels du VPP.

## Fiche 7 : faire tourner l'algorithme avec le VPP d'Antoine

**Demandé.** Brancher COSA sur le nouveau VPP d'Antoine (« pétorisé » au tableau, lecture incertaine).

**État.** Pas encore reçu. En attente.

**À décider.** Rien avant réception.
