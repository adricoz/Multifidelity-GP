# COSA, boucle v2 : plan des changements et de leurs preuves

## Contexte

Deux audits (17/12 et 18/12) concluent que COSA n'a pas de garantie d'exploration et que son critère
d'enrichissement n'est pas propre. Depuis, beaucoup de choses ont été décidées ou changées en deux jours (nouveau
VPP, profil, contrainte, archive, pas de gradient, partie lointaine, point fixe). Adrian demande :

1. une **étude de convergence du point fixe VPP ↔ codes**, vérifiée contre de **vraies surfaces de réponse**
   calculées par les codes, proprement dans un notebook ;
2. un **plan écrit** de ce qui a été dit et de ce qui sera codé, où **chaque changement prouve sa promesse** dans un
   notebook, un changement à la fois, sans rien qui ressemble à du patchwork.

## Principes retenus (les points d'Adrian)

| # | Principe |
|---|---|
| 1 | Le cœur de COSA est un modèle des efforts en (section, attitude) ; l'étude (VPP) s'en sert. Ce n'est pas un EGO sur les sorties du VPP. |
| 2 | Couplage : l'étude dépend du modèle, qui est enrichi là où l'étude va. Critères propres et non aléatoires pour le définir et l'enrichir. |
| 3 | Structure gardée : sélection, prédiction, calcul. Tout sert un classement unique, qui décide quoi calculer et qui devient titulaire. |
| 4 | Près de la titulaire : tirage (aléatoire ou Sobol) et un pas de gradient sur le modèle, jugés par le ΔV (second ordre peut-être inutile). |
| 5 | Sections déjà vues : réévaluées avec le modèle amélioré, tous les n pas, comparées sur les mêmes critères. |
| 6 | Loin : enrichir le modèle coûte que coûte avec les codes, dans toute la boîte ; forcé, sans tirage aléatoire. |
| 7 | Loin : paris sur les sections prometteuses ou incertaines, puis évaluation honnête par les codes, points réinjectés dans le modèle. |
| 8 | La titulaire est évaluée par les codes de la même façon (comparaison équitable). |
| 9 | Le niveau de code est choisi par le critère de type IMSE ; multifidélité à L niveaux. |
| 10 | Les échecs du code haut niveau sont gérés. |
| 11 | Point fixe VPP ↔ codes : à intégrer seulement après étude de convergence et vérification contre de vraies surfaces. |
| 12 | Essais sur une condition de vent, avec un run de référence. Foil rigide pour l'instant. |
| 13 | **Critère de jugement de l'exploration (18/12)** : si on laissait tourner l'algorithme indéfiniment, explorerait-il tout le domaine ? Même idée qu'EGO : exploration globale à la limite, sans garantie d'optimum global à budget fini. |

## État au 18/12, 15 h 15

- **Commité et poussé** (`feat/fsi-direct`, dernier commit `021a45e`) : nouveau VPP en option (`--vpp exact`, rigide),
  profils `profile_v3` et `profile_v5`, modes à angle fixe, règle Ixx/v à la fibre neutre, lots 0-1 de l'audit, run
  de nuit du 17/12, note de conception.
- **Run de référence sur une condition** (`ref_1cond_free_nf100`, COSA actuel, 2 h) : fin prévue vers 15 h 15, tâche
  indépendante.
- **Écrit et testé dans une copie de travail, PAS appliqué au dépôt** (sous-agent, dossier temporaire
  `...\scratchpad\dev\cosa`) : archive et réévaluation, pas de gradient, enregistrement « gain prédit alors / relu
  après », correction du NaN à poids nul. 13 tests. Notebook `verifications_boucle_cosa.ipynb` non encore exécuté.
- **Mesures déjà obtenues, à ne pas perdre** :
  - archive + gradient seuls ne débloquent pas le test à deux bassins (perte 0,1000 kt à 1°/score, comme avant) ;
  - le pas de gradient aide peu : meilleur que le tirage dans 3 cas sur 6, +0,0005 kt en médiane ; à la section
    finale il sort du domaine (optimum sous contrainte) ;
  - des points isolés forcés à la variance maximale ne débloquent pas non plus le test (0, 1 et 0 point sur 30 dans
    le bon bassin) ; seulement 1,6 % des points de la boîte sont dans le domaine admissible ;
  - coût haut niveau : polaire payée une fois par section (220 s), puis 8 s par attitude ; un échec coûte 360 s et se
    répète (31 h sur 49 h le 17/12).

## Le notebook des preuves

Un seul notebook, `cosa_study/01_ameliorations_cosa/verifications_boucle_cosa.ipynb`, une partie par changement.
Chaque partie a la même forme : **la promesse** (une phrase), **la mesure** (calculée dans les cellules, avec
`assert`), **le verdict** (tenue, partielle, non tenue), **les limites**. Un tableau en tête récapitule promesses et
verdicts. Texte en français, pas à pas, code en anglais, figures plotly.

## Les lots, dans l'ordre

Un lot à la fois. Chaque lot se termine par son verdict et un commit ; le suivant ne démarre qu'après accord.

### Lot A — Point fixe VPP ↔ codes : convergence, et vérification contre de vraies surfaces (demandé en premier)

**Promesses à prouver ou réfuter**
1. Le point fixe converge, en quelques tours.
2. À la convergence, la vitesse est celle des codes : égale à celle du VPP résolu sur la vraie surface de réponse de
   la section, à l'erreur d'interpolation de cette surface près.
3. Il tient aussi loin des données et avec un modèle grossier.

**Décidé le 18/12** : référence au niveau bas pour toutes les sections et au niveau haut pour 4 sections ; degré 4,
plus le degré 6 sur quelques sections ; les 9 conditions de `profile_v5` (45, 80, 130°, trois vents chacune) ;
environ 1 h de calcul, en tâche indépendante.

**Protocole** (aucun changement de COSA : tout dans le notebook, avec un module d'aide testé)
- Sections : la section actuelle, la titulaire du run du 17/12, des proches (rayons 0,3 et 1), des lointaines.
- Référence « par les codes » : les codes sur toute la grille d'attitudes de la section (nœuds de Chebyshev,
  `vpp_exact.grid_points`), surface ajustée (`vpp_exact.fit`), VPP dessus (`ExactVPP.build`). Degré 4 (125 calculs),
  et degré 6 sur un sous-ensemble pour borner l'erreur d'interpolation de la référence elle-même.
- Point fixe : VPP sur le modèle, codes aux attitudes d'équilibre (`CodeRunner.run_tasks`), injection dans une COPIE
  du modèle, nouvelle résolution, jusqu'à ce que l'attitude ne bouge plus. Deux modèles de départ : le modèle final
  du run du 17/12, et un modèle grossier (le plan de départ seul).
- Enregistré à chaque tour : déplacement de l'attitude, vitesse, écart modèle / code au point calculé.
- Mesures : nombre de tours (distribution, proche / loin, bon / mauvais modèle) ; écart de vitesse et d'attitude à la
  référence ; cas où une inconnue du VPP reste libre (biais attendu du second ordre : mesuré) ; coût comparé à la
  surface complète, aux deux niveaux ; effet du mode d'injection (conditionnement seul ou réajustement).
- Échecs : la polaire d'une section est tentée une fois ; une section en échec est signalée et écartée de l'étude.

**Sortie** : verdict sur les trois promesses, et une recommandation chiffrée « point fixe ou surface complète »
pour juger une section. La décision reste à Adrian.

### Lot B — Appliquer les briques déjà écrites, et finir leurs preuves

**Décidé le 18/12** : après le lot A, pas en parallèle. Les deux briques sont appliquées (archive et pas de
gradient), éteintes par défaut.

- Reporter dans le dépôt la copie de travail (diff relu, fins de ligne, suite de tests complète).
- Parties du notebook : « Réévaluer les sections déjà vues » (rejeu complet du run du 17/12 : de combien bougent les
  sections jugées tôt, une section écartée reviendrait-elle, coût selon n) et « Un pas de gradient en plus du
  tirage ».
- Promesses : la réévaluation corrige des choix anciens à coût faible ; le gradient propose de meilleures candidates
  que le tirage. La seconde est pour l'instant **non tenue** (gain marginal) : le notebook le dira tel quel, et
  l'option reste éteinte par défaut.
- Tout reste optionnel (`--reevaluate-every`, `--n-reevaluated`, `--n-gradient`, `--recheck-last`).

### Lot C — Échecs du code haut niveau, par section

- Règle : un seul calcul haut niveau d'abord par section nouvelle, les autres attitudes ne partent que s'il réussit ;
  une section en échec n'est plus redemandée au niveau haut ; une titulaire sans aucun haut niveau réussi est
  signalée.
- Promesse : le temps perdu dans les échecs tombe (31 h sur 49 h le 17/12). Mesure sur un rejeu des enregistrements,
  puis sur un run.
- Limite à écrire : le niveau haut reste sans données là où XFOIL échoue.

### Lot D — Le critère d'enrichissement, proprement

- D'abord une note (mise à jour de `note_classement_exploration.md`) : le modèle de vitesse induit par le modèle des
  efforts ; la variance du gain prise à l'attitude d'équilibre de chaque section, avec ses propres sensibilités ; un
  seul critère (réduction de cette variance, pondérée sur les sections, divisée par le coût, d'où le choix du
  niveau) ; des nœuds d'intégration déterministes à la place des nuages tirés au hasard.
- Preuves : la variance généralisée redonne exactement `gain_variance` quand les attitudes sont celles de la
  titulaire ; l'erreur de vitesse ne dépend, au premier ordre, de l'erreur du modèle qu'à l'attitude d'équilibre
  (vérifié en perturbant le modèle ailleurs) ; part de la variance du gain retirée par lot, ancien critère contre
  nouveau.
- Selon le verdict du lot A, le point fixe y fournit les attitudes où calculer.

### Lot E — La partie lointaine

**Décidé le 18/12, définition de « loin »** : une section est lointaine si aucune section calculée ne se trouve à
moins d'une distance de corrélation du modèle. Quand il n'existe plus de section lointaine à cette échelle (le
domaine est couvert), on divise la distance et on recommence. Le nombre de sections évaluées par lot et le partage
entre proches et lointaines seront réglés après le lot A, avec les coûts mesurés.

**Le critère, en une phrase** : un EGO sur les sections. On calcule pour chaque section l'amélioration espérée de sa
vitesse (prometteuse ou incertaine), on prend le maximum sur tout le domaine admissible, et la section choisie est
**obligatoirement** calculée par les codes.

**Pourquoi il explore tout le domaine à la limite** (le même mécanisme qu'EGO) :
- une région sans données garde une incertitude grande sur la vitesse, donc une amélioration espérée positive ;
- une section calculée par les codes voit son incertitude tomber, donc son amélioration espérée tend vers zéro ;
- tôt ou tard, la région sans données a la plus grande amélioration espérée, et elle est choisie.
À budget infini, tout le domaine reçoit des calculs. À budget fini, aucune garantie d'optimum global : comme EGO.

**Ce qui remplace « évaluer la fonction » d'EGO** : la vitesse n'est pas observée directement. Évaluer une section,
c'est calculer les codes là où sa vitesse se joue (point fixe ou surface complète, selon le verdict du lot A) et
réinjecter ces points dans le modèle des efforts. Le modèle de vitesse est déduit du modèle des efforts par le VPP.

**Les trois conditions pour que la propriété tienne, chacune à vérifier** :
1. l'incertitude sur la vitesse d'une section est prise à sa propre attitude d'équilibre (lot D), et ne s'effondre
   pas là où il n'y a pas de données ;
2. calculer une section fait vraiment tomber son incertitude, y compris entre niveaux : le critère (amélioration
   espérée augmentée de mfego, qui choisit aussi le niveau selon son coût) finit par demander le niveau haut ;
3. le maximum est cherché sur tout le domaine admissible, par une recherche déterministe, et la boucle ne s'arrête
   jamais d'elle-même : seul le budget l'arrête.

**Limites à écrire telles quelles** : les preuves publiées (Vazquez et Bect 2010) supposent un modèle à paramètres
fixes ; avec des paramètres réajustés la propriété peut tomber (Bull 2011). Aucune ne couvre exactement notre cas.

**Indicateur d'optimalité** : comme dans EGO, la plus grande amélioration espérée restante sur le domaine, affichée
à chaque mise à jour. Petite, elle dit « d'après le modèle, plus rien à gagner nulle part » ; ce n'est pas une preuve.

**Preuves dans le notebook** :
- test à deux bassins (0 sur 3 aujourd'hui) : l'optimum global doit être trouvé ;
- **exploration à budget long** sur ce même problème analytique (peu coûteux) : le plus grand trou du domaine, la
  distance maximale entre une section admissible et la section calculée la plus proche, doit décroître vers zéro
  quand le nombre de calculs augmente ; avec COSA actuel, elle plafonne ;
- coût en part du budget, taille du modèle.

**Écarté** : les points isolés forcés à la variance maximale (mesurés : ils n'atteignent pas le bon bassin), le
tirage aléatoire, tout quota réglé à la main.

Sont aussi dans ce lot : la titulaire évaluée par les codes de la même façon que les lointaines.
- Références à lire avant de coder (résumés seulement vérifiés à ce jour) : Vazquez et Bect 2010, Bull 2011,
  Picheny et al. 2010, Bect et al. 2012, De Marchi et al. 2005, Santin et Haasdonk 2017.

### Lot F — Comparaison sur une condition de vent

- Référence : `ref_1cond_free_nf100` (COSA actuel). Puis le même run après chaque lot qui change la boucle.
- Mesures : vitesse atteinte, erreur du criblage (`scripts/screening_error.py`), temps de codes, part des échecs.

## Règles d'exécution

- Sous-agents Opus 5.5 pour l'écriture, relecture et relance des tests par moi.
- Machine partagée : charge vérifiée avant, peu de threads, priorité basse, 16 processus au plus ; runs longs en
  tâche planifiée indépendante avec la tâche anti-veille.
- Aucun fichier de `cosa/src` modifié pendant qu'un run l'utilise.
- Commit et push après chaque lot vérifié (sous `adricoz`, sans co-auteur).
- Une promesse non tenue est écrite comme telle ; rien n'est réglé pour faire passer un test.

## Vérification d'ensemble

- Tests : `..\.venv-mds\Scripts\python.exe -m pytest tests -m "not slow" -q -p no:cacheprovider` depuis `cosa/`
  (119 réussis aujourd'hui), plus les tests lents du nouveau VPP et le test à deux bassins.
- Notebook exécuté de bout en bout par `python -m nbconvert --to notebook --execute --inplace`, sans erreur.
- Chaque lot : son tableau « promesse / mesure / verdict » dans le notebook, et la ligne correspondante du tableau de
  tête.

## Une itération de la nouvelle boucle (validé le 18/12 pour la mise en place du week-end)

Valeurs de départ, toutes en option ; l'ancienne boucle reste le comportement par défaut.

**Sans code (modèle seul)**

| Famille | Nombre | Estimation du gain |
|---|---|---|
| Proches | 128 par suite de Sobol dans la zone de confiance, plus 3 sur la pente du gain | formule ΔV |
| Lointaines | 64 parmi les sections à plus d'une distance de corrélation des données (distance divisée par 2 quand il n'en reste plus) | VPP résolu sur le modèle, incertitude à leur propre équilibre |
| Anciennes | toute l'archive | formule ΔV ; tous les 5 pas, les 3 meilleures re-résolues par le VPP |
| Titulaire | 1 | VPP résolu sur le modèle |

**Avec les codes** : 9 sections par itération, 6 proches et 3 lointaines (le nombre de processus de codes, 10, fixe
l'ordre de grandeur : les polaires de 9 sections se calculent en parallèle). Chacune est calculée de la même façon,
au point fixe ou en surface complète selon le verdict du lot A. Dans chaque famille, les sections sont choisies par
l'amélioration espérée.

**Comparaison** : après réinjection des calculs, les 9 sections, la titulaire et les anciennes re-résolues sont
comparées sur leur vitesse (VPP sur le modèle mis à jour, mêmes conditions). La meilleure devient titulaire.

**Enrichissement** : uniquement les calculs de ces 9 sections, à leurs équilibres, niveau choisi par le critère de
mfego selon le coût. Le lot de 16 points en nuage, tiré au hasard, disparaît dans la nouvelle boucle.

**Autres réglages** : échecs haut niveau gérés par section (lot C) ; la boucle ne s'arrête plus seule, seul le budget
l'arrête ; plan de départ inchangé pour rester comparable à la référence.

**Problème ouvert** : sur 9 conditions de vent, le point fixe ajoute une centaine de points par section-itération
et la surface complète 125 par section ; le modèle grossit vite. À mesurer, non réglé.

### Lot G — Validation élargie du point fixe (dernière étape, demandée le 18/12)

Le lot A valide le point fixe sur 16 sections et 9 conditions, où l'équilibre est partout fixé par les équations. Avant
de s'appuyer dessus définitivement, refaire l'étude sur un jeu de conditions beaucoup plus large :

- **Conditions** : une grille serrée en angle et en vent sur tout le domaine valide du VPP, y compris les bords (vent
  fort, où la puissance des voiles n'est plus au maximum et où une inconnue du VPP devient libre ; petit temps ;
  approche de la borne de vitesse). Le cas « inconnue libre » n'a jamais été rencontré dans le lot A : il doit l'être
  ici, et son biais mesuré.
- **Sections** : celles de la carte de vérité, dont les surfaces complètes par les codes existent déjà et se
  réutilisent pour n'importe quel vent. Seuls les calculs du point fixe sont à faire.
- **Référence** : au degré 6 là où la précision par condition compte (le degré 4 se trompe de 0,003 nd par condition
  et de 0,003° en attitude).
- **Mesures** : convergence et nombre de tours par régime, écart de vitesse ET d'attitude à la référence, cas non
  convergés, comportement quand l'ensemble des bornes actives change d'un tour à l'autre.
- **Verdict** : les promesses P1 à P3 du lot A, rejugées sur ce jeu élargi.

Relecture indépendante du lot A (18/12, références re-résolues à part) : mêmes chiffres que le notebook. À la
convergence, l'écart à la référence de degré 6 est au plus de 0,0017 nd par condition et de 0,002° en attitude au
niveau bas, de 0,0004 nd et 0,0004° au niveau haut. Le modèle seul se trompait jusqu'à 0,028 à 0,036 nd et 0,03°.
