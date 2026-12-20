# COSA : propositions pour la réunion du 21/12

Ce document propose, il ne décide rien. Chaque proposition a la même forme : **le problème mesuré**, **la méthode
publiée** sur laquelle elle s'appuie (références vérifiées, liste en fin de document et dans `etat_de_l_art_cosa.md`),
**ce qui change dans COSA**, **le coût**, **la preuve à faire**. Les preuves déjà faites sont dans
`dossier_verifications.md` (numéros « V » ci-dessous). Tous les résultats sur les vrais codes sont obtenus avec un
foil **rigide**, sur une condition de vent (80° / 10,5 kt) sauf mention contraire.

Vocabulaire : *niveau 1* = NPLLT × NeuralFoil (0,2 s par calcul), *niveau 2* = AVL × XFOIL (une polaire par section,
puis 6 s par attitude). *Titulaire* = la meilleure section du moment. *Point fixe* = VPP sur le modèle, codes à
l'attitude d'équilibre trouvée, réinjection, jusqu'à ce que l'attitude ne bouge plus. 1 mkt = 0,001 kt.

---

## 1. En une page

**Ce qui est acquis**

| Fait mesuré | Chiffre | Preuve |
|---|---|---|
| La nouvelle boucle sort du mauvais bassin sur le banc analytique | perte 0,0000 à 0,0001 kt, contre 0,1000 kt pour l'ancienne | V21 |
| Sur le vrai problème, elle atteint la vitesse de l'ancienne avec trois fois moins de temps de codes | 14,2174 contre 14,2169 kt (surfaces complètes de niveau 2) ; 8 863 s contre 27 359 s | V33 |
| Les deux boucles battent un tirage uniforme très coûteux | meilleure de 1 185 sections tirées : 14,1606 kt pour 283 h de codes | V32 |
| Le point fixe converge et redonne la vitesse des codes | 2 à 6 tours ; écart ≤ 1,8 mkt au niveau 2 sur 99 conditions | V11, V26 |

**Ce qui ne tient pas, par ordre de gravité**

| Défaut | Chiffre | Proposition |
|---|---|---|
| Le niveau 2 n'est presque jamais demandé ; la boucle grimpe sur une illusion du niveau 1 | 30 itérations de suite au niveau 1, 67 mkt d'illusion | §3, F2 et F3 |
| L'exploration lointaine s'éteint après la première itération | amélioration espérée lointaine ≤ 10⁻⁵ kt ; trou 0,595 → 0,583 | §2, X2 |
| Sur le banc analytique, un EGO directement sur la vitesse fait au moins aussi bien que la nouvelle boucle | 7 cas sur 7 ; à 5 scores la nouvelle boucle trouve le bon bassin 3 fois sur 10, l'EGO 8 sur 8 | §6, puis §5 |
| Le temps n'est plus dans les codes | 100 s par itération pour 1 s de codes | §4, C1 |
| Le point fixe a une erreur propre | 1,2 mkt, due à la surface de Chebyshev | §3, F1 |

**Les quatre propositions principales**

1. **X2** : une section lointaine par itération est le centre du plus grand trou du domaine. Règle déterministe,
   publiée (Gonzalez 1985), qui garantit que le plus grand trou tend vers zéro.
2. **F2** : aucune section ne devient titulaire sans un point fixe de niveau 2 qui lui est propre.
3. **F1** : correction au premier ordre du point fixe par son dernier calcul de codes.
4. **Un banc rejoué sur la carte de vérité** (§5) : toutes les méthodes comparées sur de vraies sorties des codes, sans
   aucun nouveau calcul de codes.

---

## 2. Exploration de tout le domaine (priorité 1)

### 2.1 Le problème mesuré

Le critère voulu : *si on laissait tourner l'algorithme indéfiniment, toute région du domaine recevrait des calculs*.

- **Sur le banc analytique** (V22) : le plus grand trou reste figé à 0,140 pendant les 815 derniers calculs.
  L'amélioration espérée des sections lointaines vaut exactement 0 dans 49 itérations sur 60.
- **Sur le vrai problème** (V33) : après l'itération 0, elle reste entre 10⁻¹² et 10⁻⁵ kt. Le plus grand trou passe de
  0,595 à 0,583 en 36 itérations.
- **Deux causes identifiées.**
  1. Le modèle réajusté est sûr de lui loin des données : il prédit −0,3 kt avec une incertitude de 0,002 kt. C'est
     le défaut décrit par Bull (2011) : avec des paramètres réestimés, l'amélioration espérée peut ne jamais revenir
     dans une région, et aucun théorème ne garantit l'exploration.
  2. Une incohérence de notre règle : « loin » est mesuré par rapport aux données du niveau 2, alors que les sections
     lointaines sont calculées au niveau 1 (171 fois sur 180). L'ensemble des sections lointaines ne se vide donc
     jamais et la division par deux ne se déclenche pas.
- **Une limite qui ne dépend pas de la méthode** (V20) : diviser par deux la taille du plus grand trou coûte 19 fois
  plus de sections. Une garantie d'exploration est donc une garantie *à la limite* : aucune région n'est oubliée pour
  toujours. Elle ne promet pas une couverture fine à budget fini.

### 2.2 Options

| # | Option | Source | Garantie | Ce qui change | Coût |
|---|---|---|---|---|---|
| X1 | Mesurer « loin » par rapport aux données de **tout niveau** | correction de cohérence | aucune à elle seule | une ligne dans la règle | nul en calculs ; **mesurée au §6 : gagne sur 4 cas, perd sur 2** |
| X2 | Une section lointaine par itération = **le point admissible le plus éloigné de toutes les sections déjà calculées** (le centre du plus grand trou) | Gonzalez 1985, parcours « du plus éloigné d'abord » | le plus grand trou tend vers zéro, et vaut au plus 2 fois le meilleur possible pour ce nombre de sections | remplace 1 des 3 sections lointaines ; les 2 autres restent choisies par l'amélioration espérée | 1 section sur 9 |
| X3 | Une section lointaine par itération = le point suivant d'une suite de Sobol sur le domaine admissible | Bull 2011 (mélange ε) | les sections calculées remplissent le domaine, par construction | idem X2 | 1 section sur 9 |
| X4 | Bornes sur les longueurs de corrélation, resserrées quand l'incertitude au point choisi reste faible | Wang et de Freitas 2014 | aucune pour COSA (la vitesse n'est pas observée directement) | change l'ajustement du modèle | nul en calculs, risque sur la justesse du modèle |

**Pourquoi X2 plutôt que X3.** Les deux donnent la propriété demandée par construction, sans dépendre du modèle. X3
ignore où sont les données : un point de la suite peut tomber à côté d'une section déjà calculée. X2 va chaque fois
au milieu du plus grand trou. C'est aussi la forme limite de la règle « loin d'une distance de corrélation, puis on
divise par deux », pour laquelle aucune source n'avait été trouvée (V20) : la règle de Gonzalez en est la version
publiée, avec sa borne.

**Lien avec le modèle.** Avec un noyau fixé, choisir le point de plus grande variance du modèle donne aussi des
points répartis uniformément à la limite (Santin et Haasdonk 2017). Avec un noyau réestimé, ce résultat tombe. X2
mesure des distances et ne dépend d'aucun paramètre réestimé.

**Ce que X2 ne fait pas.** Elle ne dit rien sur la vitesse. Elle ajoute des données là où le modèle n'en a pas ; c'est
ensuite l'amélioration espérée, sur un modèle mieux informé, qui décide. Sur le vrai problème, la meilleure de 1 185
sections tirées uniformément reste 56 mkt sous l'optimum : l'exploration seule ne trouve pas l'optimum, elle évite
d'oublier un bassin.

**Une définition à poser ensemble** : la distance. Proposition de départ : distance euclidienne dans l'espace des
scores, comme pour les trous mesurés jusqu'ici. Elle ne doit pas utiliser les longueurs de corrélation réestimées,
sinon la garantie dépend à nouveau du modèle.

### 2.3 Preuves

- **Calculé dans le benchmark** (§6) : X1 et X3 sur 7 cas, 10 graines. X1 gagne sur 4 cas et perd sur 2 (bassin
  étroit, 5 scores) ; X3 ne change presque rien. Aucune des deux ne règle le cas à 5 scores.
- **À faire pour X2** : le même benchmark, plus la courbe « plus grand trou en fonction du nombre de sections »
  comparée à la borne de Gonzalez. Critère écrit d'avance : le trou décroît sans plateau sur 10 graines, et la perte
  finale n'est pas plus grande qu'avec la boucle actuelle au même temps de codes.

---

## 3. Point fixe et niveau de code (priorité 1)

Ces deux sujets n'en font qu'un : un point fixe juste, mais fait au niveau 1, ne dit pas la vitesse du niveau 2.

### 3.1 Le problème mesuré

- **Le point fixe lui-même est sain.** Il converge en 2 à 6 tours (V11, V26). Sur 99 conditions, tous les cas de
  niveau 2 sont à moins de 1,8 mkt de la référence.
- **Son erreur propre est identifiée** (V29) : 1,2 mkt sur le pire cas. Elle vient de la surface de Chebyshev de
  degré 10 que lit le VPP, qui ne passe pas exactement par le dernier calcul des codes. C'est le biais
  d'interpolation noté le 17/12.
- **Un point fixe au niveau 1 corrige très peu** (V30). Erreur sur la vitesse, face à la vérité du niveau 2 : 20,2 mkt
  avec le modèle seul, 17,4 mkt après un point fixe de niveau 1, 1,1 mkt après un point fixe aux deux niveaux.
- **La règle de niveau ne demande presque jamais le niveau 2.** Sur le vrai problème (V33), 30 itérations de suite au
  niveau 1 : la vitesse lue sur le modèle monte à 14,2805 kt, puis retombe à 14,2137 kt au retour du niveau 2. C'est
  un défaut publié des règles « réduction de variance par unité de coût » : Cordelier et al. (2026) ont dû ramener à
  la main le rapport de coût de 30 à 10 pour que le niveau haut soit échantillonné.
- **La règle d'équité a un trou** : elle compare titulaire et concurrente au niveau 2 seulement si l'une des deux a
  déjà un calcul de niveau 2. Quand aucune n'en a, elle ne fait rien.

### 3.2 Propositions

**F1. Corriger le point fixe au premier ordre par son dernier calcul de codes.**
- Formule : $V_{corrigée} = V + \frac{\partial V}{\partial C}\cdot\left(F_{codes}(a^*) - F_{surface}(a^*)\right)$, où
  $a^*$ est l'attitude d'équilibre, $F_{codes}$ le dernier calcul et $F_{surface}$ ce que le VPP a lu. Les dérivées
  $\partial V / \partial C$ sont celles, exactes, que le VPP fournit déjà.
- Appui : c'est le même développement au premier ordre que la formule du gain (V4, V17).
- Mesuré (V29) : tous les cas convergés passent sous 0,4 mkt, et des références de degré 6 à 14 s'accordent à
  0,01 mkt.
- Coût : nul. Changement : quelques lignes dans le point fixe.
- L'autre voie, plus lourde : que le VPP lise le modèle sans surface intermédiaire. Elle rejoint le chantier de coût
  C1 (§4).

**F2. Aucune titulaire sans point fixe de niveau 2 qui lui est propre.**
- Règle : une section qui bat la titulaire sur le modèle reçoit un point fixe de niveau 2 avant de la remplacer. La
  titulaire en a alors toujours un, et la comparaison se fait toujours au niveau 2 des deux côtés.
- Appui : le principe de rMFBO (Mikkola et al. 2023), où les décisions qui comptent sont prises au niveau haut et le
  niveau bas ne sert que là où il est sûr. Leur borne théorique ne se transfère pas à COSA ; le principe, oui. C'est
  aussi le principe 8 du plan.
- Coût, estimé sur le run V33 : 25 changements de titulaire, donc au plus 25 points fixes de niveau 2. Chacun coûte
  la polaire de la section (270 s près de l'optimum, 38 s en médiane ailleurs) plus 4 à 8 calculs de 6 s. Soit
  environ 2,1 h de temps de codes cumulé au plus : du même ordre que les 2,4 h de niveau 2 de la nouvelle boucle,
  loin des 7,5 h de l'ancienne.
- Preuve à faire : même run sur une condition ; la vitesse lue sur le modèle ne doit plus dépasser de plus de 2 mkt
  la vitesse validée, à aucune itération.

**F3. Remplacer la règle de niveau.** Trois règles publiées, à départager par une mesure avant tout choix :

| # | Règle | Source | Réglage |
|---|---|---|---|
| N1 | niveau 2 par défaut, niveau 1 seulement si son incertitude au point est sous un seuil | Mikkola et al. 2023 | un seuil |
| N2 | niveau 1 tant que son incertitude au point dépasse un seuil ; seuil doublé si l'on ne monte jamais | Kandasamy et al. (MF-GP-UCB, BOCA) | un seuil de départ |
| N3 | niveau 1 seulement si la variance de la correction entre niveaux, au point, est sous sa moyenne | Le Gratiet et Cannamela 2015 | aucun |

- Écarté : donner au niveau 1 un coût artificiel. C'est un réglage fait pour passer.
- Preuve à faire, sans calcul de codes : rejouer les trois règles sur la carte de vérité (§5), où les deux niveaux
  sont connus pour 1 168 sections. Mesures : erreur de vitesse de la titulaire au fil des itérations, temps de codes.
- Je ne recommande aucune des trois avant cette mesure. N3 est la seule sans réglage.

**F4. Point fixe ou surface complète.** Le point fixe est moins cher que la surface complète en dessous de 38
conditions de vent (surface de degré 4) ou 96 (degré 6) (V31). À 1 ou 9 conditions, on garde le point fixe. Au
niveau 2, la polaire domine : une fois payée, chaque attitude coûte 6 s. Le vrai choix au niveau 2 est donc « payer
ou non la polaire de cette section ».

---

## 4. Coût de calcul : où va le temps, et le plan pour le réduire

### 4.1 Mesures

| Mesure | Valeur | Source |
|---|---|---|
| Boucle v2, 111 min : VPP / codes / critères / ajustement du modèle | 51 / 40 / 12 / 8,5 min | V33 |
| Une itération au niveau 1 | 80 à 130 s, dont 1 s de codes | V33 |
| Calcul de niveau 1 / de niveau 2 (attitude) | 0,22 s / 6,1 s | V31 |
| Polaire XFOIL d'une section | médiane 38 s sur 1 187 sections ; 270 s pour la section actuelle et la région de l'optimum | `dossier_verifications.md` §10.3 |
| Échecs du niveau 2 dans l'ancien run de nuit | 31 h sur 49 h | V9, V16 |

Le temps d'une polaire est d'abord une propriété de la section : les deux mêmes sections, calculées sous deux charges
différentes, donnent 275 puis 327 s et 263 puis 269 s. C'est ce qui explique que la polaire ralentisse au fil d'un
run d'optimisation. Mesuré sur deux sections seulement.

### 4.2 Propositions

| # | Proposition | Gain attendu | Appui | Risque |
|---|---|---|---|---|
| C1 | **Mesurer puis réduire le temps de VPP par section candidate.** Aujourd'hui, chaque candidate lointaine demande une surface de Chebyshev de degré 10 (1 331 prédictions du modèle) avant résolution. D'abord séparer dans les enregistrements le temps de construction et le temps de résolution. | jusqu'à 51 min sur 111 | — (mesure d'abord) | aucun pour la mesure |
| C2 | **Cache des polaires partagé entre les runs.** La polaire de la section actuelle (270 à 330 s) est recalculée à chaque run ; les 1 187 polaires de la carte sont sur disque. | la polaire de toute section déjà vue | ingénierie, aucun changement de méthode | aucun si la clé contient section, Reynolds et transition |
| C3 | **F2 remplace les comparaisons de niveau 2 de l'ancienne boucle.** | déjà mesuré : temps de codes divisé par 3,1 | V33 | — |
| C4 | **Une seule condition de vent par section calculée**, choisie pour réduire l'erreur sur la vitesse moyenne. | casse le coût proportionnel au nombre de conditions | Williams et al. 2000 ; Toscano-Palmerin et Frazier | montré sur des fonctions tests jusqu'à 7 dimensions |
| C5 | **Classifieur des sections où XFOIL échoue.** Sur la droite entre les deux optima trouvés, XFOIL échoue sur 2 points sur 3. | ne plus payer les échecs | Sacher et al. 2018 | un modèle de plus ; moins bon quand la zone calculable est petite |

Ordre proposé : C2 et la mesure de C1 tout de suite, car ils ne changent pas la méthode. C4 et C5 quand on reviendra
à 9 conditions.

### 4.3 Comment justifier le coût

Une seule mesure, la même pour toutes les méthodes : **le temps de codes cumulé pour arriver à moins de 2 mkt de la
meilleure vitesse connue**, avec en plus le temps hors codes donné à part. Aujourd'hui on a, sur une condition :

| Méthode | Vitesse (surface complète de niveau 2) | Temps de codes |
|---|---|---|
| Tirage uniforme, 1 185 sections | 14,1606 kt | 283 h |
| Ancienne boucle, 2 h | 14,2169 kt | 7,6 h |
| Nouvelle boucle, 2 h | 14,2174 kt | 2,5 h |

Il manque, sur le vrai problème : la montée de gradient avec plusieurs départs, un EGO sur la vitesse, et plusieurs
graines. Le banc du §5 les donne sans calcul de codes.

---

## 5. Un banc rejoué sur la carte de vérité

**L'idée.** La carte de vérité contient, pour 1 168 sections réparties dans tout le domaine admissible, la surface
complète des efforts aux deux niveaux, sur 9 conditions. Répondre à « que donnent les codes pour cette section à
cette attitude » revient alors à lire une surface. On peut donc faire tourner n'importe quelle méthode sur ces
sections **sans aucun calcul de codes**, avec les temps de codes réels enregistrés pour chaque section (polaire
comprise), et sur autant de graines qu'on veut.

**Ce qu'on y compare** : ancienne boucle, nouvelle boucle avec et sans X2, F2 et les règles N1 à N3, EGO sur la
vitesse, tirage uniforme ; à 1 puis 9 conditions. C'est l'expérience que la littérature demande pour juger un modèle
composé (Astudillo et Frazier 2019), et que personne n'a faite pour ce problème.

**Ses limites, à écrire dans le notebook.**
- Le domaine est discret : la meilleure section de la carte est 56 mkt sous l'optimum. Le banc juge l'exploration, le
  choix du niveau et le classement, pas la convergence locale fine.
- Les surfaces sont de degré 4 : erreur de 5 mkt (V8). Deux méthodes à moins de 5 mkt l'une de l'autre ne sont pas
  départagées.
- La montée de gradient ne peut pas y tourner (elle sort des sections de la carte). Elle reste à comparer sur le banc
  analytique (§6) et par un run réel.

**Coût** : quelques heures de calcul hors codes ; aucune licence, aucune polaire.

---

## 6. Benchmark sur le banc analytique

Détail, méthodes et lois : V34 (`dossier_verifications.md`, partie 9) et `benchmark/benchmark_cosa.ipynb`. Budget de
4 000 s de temps de codes modélisé après le plan de départ, 10 graines, 552 runs.

**Nombre de runs finis dans le bon bassin, sur 10 (perte médiane en kt).**

| Cas | Nouvelle boucle | EGO sur la vitesse | Ancienne boucle | Montée de gradient | X3 (Sobol) | X1 (tout niveau) |
|---|---|---|---|---|---|---|
| 2 bassins | 9 (0,000) | 10 (0,000) | 1 (0,100) | 10 (0,003) | 10 | 10 |
| 5 bassins | 8 (0,000) | 10 (0,000) | 7 (0,000) | 10 (0,003) | 8 | 10 |
| bassin étroit | 7 (0,000) | 8 (0,000) | 0 (0,100) | 9 (0,000) | 6 | 4 |
| niveau 1 trompeur | 5 (0,051) | 10 (0,000) | 0 (0,101) | 0 (0,102) | 7 | 9 |
| zone d'échec du niveau 2 | 10 (0,000) | 10 (0,000) | 1 (0,100) | 10 (0,003) | 10 | 10 |
| 4 conditions | 8 (0,000) | 10 (0,000) | 0 (0,058) | 9 (0,003) | 9 | 10 |
| 5 scores | 3 (0,061) | 8 sur 8 (0,001) | 3 (0,070) | 8 (0,007) | 3 | 1 |

**Ce que le benchmark établit.**

1. La nouvelle boucle fait au moins aussi bien que l'ancienne sur les 7 cas, nettement mieux sur 5.
2. **Un EGO directement sur la vitesse fait au moins aussi bien que la nouvelle boucle sur les 7 cas.** L'écart est
   net quand le niveau 1 est trompeur (10 contre 5) et à 5 scores (8 sur 8 contre 3 sur 10). Ailleurs il est d'une
   ou deux graines sur 10, ce qui ne départage pas.
3. **À 5 scores la nouvelle boucle échoue 7 fois sur 10.** Le vrai problème en a 10 à 12. Les cas à 10 scores n'ont
   pas été calculés.
4. La montée de gradient avec redémarrages trouve le bon bassin tant que le niveau 1 ne trompe pas, mais elle garde
   le biais du niveau 1 (0,003 à 0,007 kt).
5. **X1 n'est pas une correction neutre** : elle gagne sur 4 cas et perd sur le bassin étroit (4 contre 7) et à 5
   scores (1 contre 3). X3 déplace le résultat d'une ou deux graines, dans les deux sens. Aucune ne règle le cas à 5
   scores. X2 n'est pas dans ce banc.

**Temps hors codes, médiane par run.** Nouvelle boucle : 400 à 900 s à 2 scores, 2 200 à 2 300 s avec 4 conditions ou
5 scores (pour 4 000 s de codes). EGO : 10 s à 2 scores, 7 800 s à 5 scores. Montée : 1 s.

**Ce que le benchmark ne dit pas.** Le banc est analytique. L'attitude n'y a qu'une inconnue (le lacet), contre
trois sur le vrai VPP. Il a 2 à 5 scores. Le temps hors codes de l'EGO est multiplié par 800 entre 2 et 5 scores :
personne ne l'a mesuré à 10 ou 12. Aucune de ces méthodes n'a été comparée à COSA sur le vrai problème.

**Conséquence pour les propositions.** X1 ne peut plus être proposée comme une correction sans risque (§2.2). Le
résultat à 5 scores doit être compris avant de coder X2 : rien ne dit que X2 le règle. La comparaison avec un EGO
sur la vitesse sur le vrai problème devient une priorité (§5 et §9).

---

## 7. Les autres promesses non tenues

| Promesse | Mesure | Proposition |
|---|---|---|
| D2 : incertitude du gain calibrée (V18) | prudente : l'erreur vraie vaut 0,5 à 0,75 fois l'annoncée | la garder telle quelle : une incertitude trop grande ne fausse pas le classement (V19) ; à revoir si X2 et F2 ne suffisent pas |
| B2 : pas de gradient (V15) | mieux que le tirage dans 1 cas sur 6 | laisser l'option éteinte |
| C : règle des échecs par section (V16) | 26 à 42 % du temps de niveau 2 économisé, 12 calculs réussis perdus sur 970 | décision à prendre : accepter cette perte, ou C5 |
| G1 : point fixe face à la référence sur 99 conditions (V26) | 98,7 % des cas ; les 32 échecs sont au niveau 1, au plus 4,1 mkt | F1, puis refaire la mesure avec une référence de degré plus élevé |
| E3 : coût borné de la boucle (V23) | calculs sous la borne, temps hors codes qui croît | C1 |
| Corrélations entre composantes des efforts (V2, V3) | modèle joint meilleur hors données, mis de côté le 16/12 | limite connue, inchangée |

---

## 8. Ce que COSA peut défendre face à l'existant

Résumé de `etat_de_l_art_cosa.md`, à lire pour le détail et les 73 références.

- **Presque toutes les briques sont publiées sous un autre nom** : optimisation bayésienne de fonctions composées
  (Astudillo et Frazier 2019), co-krigeage multi-fidélité, amélioration espérée, région de confiance. COSA ne doit pas
  se présenter comme une méthode nouvelle dans son ensemble.
- **Ce qui lui est propre** : l'équilibre du VPP choisit lui-même les attitudes où calculer les codes ; le modèle
  porte sur les efforts en (section, attitude) et non sur la vitesse ; les sensibilités exactes du VPP donnent le
  gain et son incertitude. Le travail publié le plus proche (Pocheau, Le Maître, Bañuls 2023) apprend des modèles des
  sous-systèmes d'un VPP avec l'équilibre, sans optimisation de forme.
- **Ce qu'on peut dire avec des chiffres** : §4.3.
- **Ce qu'on ne peut pas dire aujourd'hui** : que COSA explore tout le domaine (faux tant que X2 ou X3 n'est pas en
  place) ; qu'il est meilleur qu'un EGO sur la vitesse (sur le banc
  analytique c'est l'inverse, §6 ; jamais comparé sur le vrai problème, §5) ; qu'il trouve l'optimum global (aucune
  méthode ne le garantit à budget fini) ; que sa règle de niveau fonctionne (faux, §3).

---

## 9. Décisions à prendre lundi

1. Exploration : X2 (centre du plus grand trou), X3 (suite de Sobol) ou autre ; et la distance utilisée.
2. F1 (correction du point fixe) et F2 (pas de titulaire sans niveau 2) : oui ou non.
3. Règle de niveau : accord pour départager N1, N2, N3 sur le banc rejoué avant de choisir.
4. Banc rejoué sur la carte de vérité : oui ou non, et à combien de conditions.
5. C2 (cache des polaires) et la mesure de C1.
6. Règle des échecs par section : garder, ou attendre C5.
7. Retour de la FSI par le modèle CasADi : avant ou après ces chantiers. Tous les chiffres de ce document sont
   rigides.

8. Résultat du benchmark (§6) : comprendre d'abord l'échec à 5 scores, et comparer COSA à un EGO sur la vitesse
   sur le vrai problème (banc rejoué du §5, ou un run réel d'EGO), avant d'ajouter des options d'exploration ?

Ordre de travail proposé si tout est accepté : F1 et C2 (une demi-journée) ; diagnostic du cas à 5 scores sur le banc
analytique (une demi-journée) ; F2 et X2 avec leurs preuves sur le banc analytique (un jour) ; banc rejoué avec les
règles de niveau et l'EGO sur la vitesse (un à deux jours) ; puis un run réel sur une condition et un sur neuf.

---

## 10. Références citées ici

Statut de vérification détaillé dans `etat_de_l_art_cosa.md` (§6). Deux références ajoutées le 20/12, vérifiées sur
la notice de l'éditeur et le résumé seulement :

- T. F. Gonzalez, « Clustering to minimize the maximum intercluster distance », *Theoretical Computer Science* 38,
  293-306, 1985. DOI 10.1016/0304-3975(85)90224-5. Résultat utilisé : l'algorithme du plus éloigné d'abord donne un
  rayon de couverture au plus 2 fois l'optimal.
- G. Santin, B. Haasdonk, « Convergence rate of the data-independent P-greedy algorithm in kernel-based
  approximation », *Dolomites Research Notes on Approximation* 10, 68-78, 2017 (arXiv 1612.02672). Résultat utilisé :
  avec un noyau fixé (espaces de Sobolev), les points de plus grande variance sont répartis uniformément à la limite.

Déjà dans l'état de l'art : Bull 2011 ; Wang et de Freitas 2014 ; Mikkola et al. 2023 ; Kandasamy et al. (MF-GP-UCB,
BOCA) ; Le Gratiet et Cannamela 2015 ; Cordelier et al. 2026 ; Williams, Santner, Notz 2000 ; Toscano-Palmerin et
Frazier ; Sacher et al. 2018 ; Astudillo et Frazier 2019 ; Pocheau, Le Maître, Bañuls 2023.
