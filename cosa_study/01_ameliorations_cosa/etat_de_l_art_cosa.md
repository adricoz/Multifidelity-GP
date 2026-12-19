# COSA face à l'existant : état de l'art vérifié

Note du 19/12/2026. Étude bibliographique seulement : aucun calcul, aucun code. Toutes les références ont été ouvertes en
ligne pendant cette session (page de l'éditeur, arXiv, HAL, notice DOI). Pour chacune, la partie 6 dit ce qui a été
réellement lu (résumé seul ou texte complet). Une référence marquée **non vérifiée** n'a pas pu être ouverte : elle est
citée pour mémoire, et aucun argument ne repose sur elle. Les faits mesurés sur COSA viennent de `plan_boucle_v2.md`,
de `note_classement_exploration.md` et des audits du 17/12 ; ils sont pris tels quels.

---

## 0. Les mots, définis une fois

- **Processus gaussien (GP), ou krigeage.** Un modèle statistique d'une fonction inconnue. En tout point, il donne une
  **moyenne** (la prédiction) et un **écart-type** (l'incertitude). Aux points calculés, l'incertitude est nulle (ou
  égale au bruit) ; elle grandit quand on s'éloigne des données.
- **Noyau.** La fonction qui dit à quel point deux points proches se ressemblent. Les deux noyaux courants sont le
  **gaussien** (dit aussi SE, très lisse) et le **Matérn** (plus rugueux, de régularité réglable ν).
- **Hyperparamètres.** Les réglages du noyau : la variance (amplitude des variations) et les **longueurs de
  corrélation** (la distance au-delà de laquelle deux points ne se ressemblent plus). On les **estime** sur les données,
  en général par maximum de vraisemblance.
- **Multi-fidélité, co-krigeage.** Plusieurs codes de coût et de précision différents (ici niveau bas et niveau haut).
  Le co-krigeage modélise le niveau haut comme « niveau bas × ρ + correction δ », chaque morceau étant un GP.
- **Amélioration espérée (EI).** Pour un point candidat, la moyenne de la partie positive du gain sur le meilleur point
  actuel, calculée avec la loi gaussienne du modèle. Elle est grande si le point est prometteur ou incertain.
- **EGO** (*Efficient Global Optimization*). La boucle « ajuster le GP → maximiser l'EI → calculer la fonction au point
  choisi → recommencer ».
- **Optimisation bayésienne (BO).** Le nom général de cette famille (EGO en est le membre historique).
- **Fonction composée, boîte grise.** L'objectif s'écrit $f(x) = g(h(x))$ : $h$ est chère et inconnue (les codes), $g$
  est connue et bon marché (ici le VPP). On peut modéliser $h$ au lieu de $f$.
- **Dense.** Une suite de points est dense dans un domaine si elle finit par passer aussi près qu'on veut de chaque
  point du domaine. C'est la forme mathématique de « explorer tout le domaine à la limite ».
- **Consistance.** Une méthode est consistante si, à budget infini, la meilleure valeur trouvée tend vers le vrai
  optimum global.
- **Regret.** L'écart entre la valeur trouvée et l'optimum. Un regret qui décroît avec le nombre de calculs est une
  garantie de convergence avec une vitesse.
- **RKHS.** L'espace de fonctions naturellement associé à un noyau. Beaucoup de théorèmes supposent « la vraie fonction
  appartient au RKHS du noyau, avec une norme bornée » : en clair, la vraie fonction est aussi lisse que le noyau le
  suppose.
- **Région de confiance.** Une boule autour du meilleur point où l'on fait confiance au modèle ; son rayon grandit
  après un succès et rétrécit après un échec.
- **Point stationnaire.** Un point où aucune direction ne fait monter l'objectif au premier ordre (sommet local, col ou
  sommet sous contrainte). Converger vers un point stationnaire n'est pas trouver l'optimum global.

---

## 1. La réponse en une page

**COSA est-il justifié face à l'existant ?** Partiellement, et pas pour les raisons qu'on pourrait croire.

1. **Presque toutes les briques de COSA sont des méthodes publiées, parfois sous un autre nom.** Modéliser les efforts
   plutôt que la vitesse, c'est l'optimisation bayésienne de **fonctions composées** (Astudillo et Frazier 2019) et de
   **réseaux de fonctions** (Astudillo et Frazier 2021). Le co-krigeage à deux niveaux est celui de Kennedy et O'Hagan
   (2000) et de Le Gratiet et Garnier (2014). Propager l'incertitude des efforts vers la vitesse au premier ordre, avec
   les sensibilités, c'est le principe de BOIS (González et Zavala 2023) et du prédicteur linéarisé des codes emboîtés
   (Marque-Pucheu et al. 2019). Résoudre l'équilibre sur le modèle puis lancer les codes à l'équilibre prédit, et
   recommencer, c'est la boucle d'enrichissement d'EGMDO (Dubreuil et al. 2020). Choisir le niveau par « réduction de
   variance par unité de coût », c'est Le Gratiet et Cannamela (2015), MR-SUR (Stroh et al. 2022) et MFEGO (Meliani et
   al. 2019). Séparer recherche proche et recherche lointaine, c'est l'idée de TREGO (Diouane et al. 2023).
2. **Ce qui est propre à COSA** : la fonction extérieure n'est pas une formule explicite mais un **équilibre** (le VPP)
   qui **choisit lui-même** une partie des entrées des codes (l'attitude). Le modèle des efforts vit donc dans l'espace
   joint (section, attitude), il est interrogé à l'attitude d'équilibre de chaque section, et les sensibilités viennent
   du théorème de l'enveloppe sur le VPP exact. Aucune publication trouvée ne combine cela avec la multi-fidélité pour
   optimiser une section de foil. La publication la plus proche (Pocheau et al. 2023) construit des GP de
   sous-systèmes d'un VPP avec une condition d'équilibre, mais **n'optimise pas** de forme.
3. **Pourquoi c'est défendable a priori** : la littérature sur les fonctions composées montre des gains, parfois de
   plusieurs ordres de grandeur, quand la fonction extérieure est connue, **non linéaire**, et que les fonctions
   intérieures sont plus simples à modéliser que l'objectif. Notre VPP est non linéaire, et **un seul modèle d'efforts
   sert toutes les conditions de vent et toutes les sections**, comme le modèle joint (conception, conditions) de
   Williams, Santner et Notz (2000).
4. **Ce qu'on ne peut pas affirmer aujourd'hui** : (a) qu'il bat un EGO sur la vitesse à coût égal : aucune
   comparaison n'a été faite, et la littérature montre que le gain dépend du cas et peut être nul ; (b) qu'il explore
   tout le domaine à la limite : aucun théorème ne couvre des hyperparamètres réestimés, même pour l'EI simple (Bull
   2011 donne un contre-exemple), et la mesure de COSA montre l'échec ; (c) que le point fixe est moins cher qu'une
   surface complète : c'est faux avec beaucoup de conditions (99 conditions : même coût) ; (d) que la règle de niveau
   est bonne : elle ne demande jamais le niveau haut, défaut **documenté** dans la littérature pour ce type de règle.
5. **Les remèdes publiés existent** pour l'exploration (mélange avec des points qui remplissent l'espace, bornes sur
   les longueurs de corrélation, cadre de région de confiance à garantie) et pour le niveau (niveau haut par défaut,
   seuil sur l'incertitude du niveau bas, calcul final forcé au niveau haut). Leurs garanties supposent toutes que
   l'objectif est **observé directement** ; chez COSA, la vitesse est reconstruite. Seule une partie de chaque garantie
   se transfère (partie 5).

En une phrase : COSA est un assemblage cohérent de méthodes publiées, avec un élément réellement original (l'équilibre
qui choisit les entrées des codes) ; son intérêt face à un EGO sur la vitesse est plausible mais **non démontré**, et
ses deux propriétés clés (exploration à la limite, choix du niveau) ne tiennent pas encore.

---

## 2. Tableau : chaque élément de COSA et sa plus proche méthode publiée

| Élément de COSA | Méthode publiée la plus proche | Différence | Statut |
|---|---|---|---|
| GP sur les 6 efforts, VPP connu par-dessus | BO de fonctions composées EI-CF (Astudillo, Frazier 2019) ; réseaux de fonctions EIFN (2021) ; COBALT (Paulson, Lu 2022) | Chez eux, $g$ est une formule de $h(x)$ seul. Chez COSA, l'attitude est une entrée des codes **choisie par l'équilibre** ; multi-fidélité en plus | adapté |
| Co-krigeage à 2 niveaux | Kennedy, O'Hagan 2000 ; co-krigeage récursif (Le Gratiet, Garnier 2014) | aucune | publié |
| Incertitude de la vitesse au premier ordre, aux sensibilités de l'équilibre propre | BOIS (González, Zavala 2023) ; prédicteur linéarisé des codes emboîtés (Marque-Pucheu et al. 2019) | Eux linéarisent une $g$ explicite ; COSA utilise le théorème de l'enveloppe d'un équilibre implicite. Mesuré : premier ordre tenu, σ trop grand d'un facteur 1,3 à 2 | adapté |
| EI sur la vitesse induite | EI (Jones et al. 1998) ; EI-CF (EI exacte sous la loi non gaussienne induite, par Monte-Carlo) | COSA approxime la loi de la vitesse par une gaussienne | adapté |
| Candidates proches dans une boule autour de la titulaire | pas local de TREGO (Diouane et al. 2023) ; TuRBO (Eriksson et al. 2019) | COSA n'a ni test de décroissance suffisante ni règle de rayon ; c'est ce qui porte la garantie de TREGO | adapté, sans garantie |
| Candidates lointaines au-delà d'une longueur de corrélation, échelle divisée par 2 | aucune trouvée sous cette forme ; parentes : pas global d'EGO, points aléatoires ε-glouton (Bull 2011) | règle propre ; mesuré : couverture échoue à l'échelle 1/4, EI lointaine nulle | propre à COSA, non prouvé |
| Point fixe « VPP sur modèle → codes à l'équilibre → réinjection » | boucle d'enrichissement d'EGMDO (Dubreuil et al. 2020) ; GP de sous-systèmes de VPP avec vraisemblance d'équilibre (Pocheau et al. 2023) | EGMDO : couplage entre disciplines, arrêt sur un coefficient de variation, aucun théorème. COSA : mesuré convergent 2-6 tours, à 0,002-0,004 nd d'une surface complète | adapté, convergence mesurée, non prouvée |
| Choix du niveau par réduction de variance du gain / coût | Le Gratiet, Cannamela 2015 ; MR-SUR (Stroh et al. 2022) ; MFEGO (Meliani et al. 2019) | même famille ; défaut connu : sous-emploi du niveau cher | publié, défaut documenté |
| Hyperparamètres réestimés à chaque pas | pratique standard | les garanties d'EGO à paramètres fixes tombent (Bull 2011) | publié, sans garantie |
| 9 sections par itération (6 proches, 3 lointaines, meilleures EI de chaque famille) | q-EI, Kriging Believer, Constant Liar (Ginsbourger et al. 2010) | COSA prend les meilleures EI sans tenir compte des points déjà choisis dans le lot (risque de doublons) | adapté |
| Vitesse moyenne sur des conditions de vent | Williams, Santner, Notz 2000 ; Toscano-Palmerin, Frazier (intégrandes chères) | eux choisissent **une** condition par itération ; COSA calcule toutes les conditions | publié ; COSA plus coûteux |
| Échecs du niveau haut | EGO avec classifieur des zones non calculables (Sacher et al. 2018) ; contraintes inconnues (Gelbart et al. 2014) | règle « une tentative par section » (lot C) | à rapprocher du publié |
| Montée de gradient exacte + départs multiples | optimisation adjointe avec VPP (Tannenberg et al. 2026) ; départs multiples MLSL (Rinnooy Kan, Timmer 1987) | MLSL donne une garantie (tous les minima locaux trouvés avec probabilité 1) sous condition d'échantillonnage | publié |

---

## 3. Les cinq questions, une par une

### 3.1 Qu'existe-t-il pour cette structure de problème ?

La structure : objectif = solveur connu et bon marché (VPP), appliqué à des grandeurs intermédiaires chères (efforts),
avec un équilibre au milieu. Cinq familles existent.

**a) EGO directement sur la sortie (la vitesse), mono- ou multi-fidélité.**
- *Ce que c'est.* Jones, Schonlau et Welch (1998) : un GP sur l'objectif, on maximise l'EI, on calcule. Tests publiés :
  de 2 à 6 dimensions, 28 à 121 calculs pour atteindre 1 % de l'optimum (Hartman 6 D : 84 à 121).
- *Multi-fidélité.* Forrester, Sóbester et Keane (2007) : co-krigeage + EI ; d'après Stroh et al. (2022), le point est
  choisi au niveau haut, puis **tous** les niveaux y sont calculés (pas de choix de niveau par calcul). Huang et al.
  (2006) : EI « augmentée », qui choisit le point **et** le niveau, avec un facteur de corrélation au niveau haut et un
  rapport de coûts (facteurs connus par une source secondaire seulement). Meliani et al. (2019) : niveau choisi par
  réduction de variance divisée par le coût cumulé **au carré** (règle lue dans Cordelier et al. 2026).
- *Proximité à COSA.* C'est la référence naturelle à battre. Dans notre cas, « évaluer la vitesse d'une section par les
  codes » coûte un point fixe ou une surface complète : un EGO sur la vitesse serait donc un EGO en 10 dimensions dont
  chaque évaluation coûte ce prix. COSA s'en distingue en réutilisant les efforts entre sections et conditions.

**b) BO de fonctions composées et de réseaux de fonctions.**
- *Astudillo et Frazier 2019* (texte principal lu) : $f = g(h(x))$, un GP par sortie de $h$, critère EI-CF = EI sous la
  loi (non gaussienne) que le modèle de $h$ induit sur $f$, calculée par Monte-Carlo. Théorème 1 : si la méthode finit
  toujours par maximiser l'EI-CF, la meilleure valeur tend vers le maximum, « sous des conditions de régularité »
  données en annexe (annexe non lue). Expériences : dimensions 3 à 4, 4 à 12 sorties intermédiaires, 100 calculs ;
  regret de 2 à 5 ordres de grandeur plus petit que la BO standard à 50 calculs. Les auteurs notent qu'un tirage
  **aléatoire** avec le modèle composé est déjà fort : une grande part du gain vient de l'information contenue dans
  les sorties intermédiaires.
- *Astudillo et Frazier 2021* (réseaux de fonctions, texte lu en grande partie) : un GP par nœud d'un réseau acyclique.
  Théorème 1 : consistance presque sûre sous la loi a priori, sans exiger des points denses, avec un domaine compact,
  des fonctions continues, une maximisation exacte du critère. Expériences jusqu'à 9 nœuds ; gains de 5 % à plusieurs
  ordres de grandeur ; gains maximaux quand l'entrée totale est de grande dimension mais que chaque nœud a peu
  d'entrées ; coût du critère ≈ 122 s par itération contre 4 s pour l'EI.
- *COBALT* (Paulson et Lu 2022, texte lu jusqu'au § 4.3) : $f(x, h(x))$ avec contraintes, critère dérivé d'EI-CF résolu
  par IPOPT/CasADi. Jusqu'à 6 entrées et 24 sorties intermédiaires ; jusqu'à 3 ordres de grandeur de regret en moins.
  Limite écrite : efficace jusqu'à environ 10 dimensions. Pas de théorème de convergence.
- *Proximité à COSA.* C'est le cadre théorique le plus proche du cœur de COSA. Différence : chez eux $g$ ne choisit
  pas les entrées de $h$ ; chez COSA, le VPP choisit l'attitude.

**c) Optimisation multidisciplinaire avec modèles par discipline.**
- *EGMDO* (Dubreuil, Bartoli, Gogu, Lefebvre 2020, texte complet lu) : un GP par discipline ; l'incertitude des GP est
  propagée à travers l'analyse couplée par Monte-Carlo, chaos polynomial et décomposition de Karhunen-Loève ; EI
  calculée sur le champ aléatoire obtenu. Enrichissement : à la conception choisie, les disciplines sont calculées **au
  point de couplage résolu sur les moyennes des GP**, et on recommence tant que le coefficient de variation dépasse
  0,01. Aucun théorème ; arrêt au budget. Tests : 3 à 4 variables de conception, 12 à 19 appels par discipline,
  convergence dans 88 % des runs sur le cas analytique, un run convergé vers un faux minimum.
- *C-EGMDO* (Cardoso et al. 2024, résumé) : version avec contraintes et enrichissement adaptatif.
- *Proximité à COSA.* La boucle « résoudre le couplage sur le modèle, calculer les codes à la solution, réinjecter » est
  exactement celle du point fixe de COSA. Différence : leur propagation n'est pas au premier ordre (elle est plus
  chère), et l'équilibre de COSA est la couche extérieure d'une optimisation, pas un couplage entre disciplines.

**d) Région de confiance et BO local-global.**
- *Alexandrov, Dennis, Lewis, Torczon 1998* (texte lu) : gestion de modèles approchés par région de confiance ;
  convergence vers un point stationnaire si le modèle reproduit **la valeur et le gradient** de la vraie fonction au
  centre. Exige des gradients de la vraie fonction.
- *TuRBO* (Eriksson et al. 2019, texte lu) : régions de confiance avec GP locaux ; aucun théorème ; testé en 12 à 200
  dimensions.
- *TREGO* (Diouane, Picheny, Le Riche, Scotto Di Perrotolo 2023, texte lu) : chaque itération fait un pas EGO global ;
  s'il échoue, un pas local dans une région de confiance. Un pas est accepté s'il fait baisser la vraie fonction d'au
  moins une quantité imposée (fonction de forçage). Théorèmes 4.1 à 4.3 : les points limites sont stationnaires (au
  sens de Clarke), pour toute méthode locale. **Aucune garantie globale.** Tests en 2, 5, 10 dimensions.
- *Proximité à COSA.* La partie « proche » de COSA ressemble au pas local, sans la règle d'acceptation qui porte la
  garantie.

**e) Optimisation par gradient avec départs multiples.**
- *Rinnooy Kan et Timmer 1987* (rapport lu) : échantillonnage uniforme + recherches locales, avec une distance
  critique qui décroît ; théorème 2 : chaque minimum local est trouvé en un nombre fini d'itérations avec
  probabilité 1.
- *Tannenberg et al. 2026* (résumé) : optimisation d'un foil de 70 variables avec un VPP complet dans la boucle, par
  gradients adjoints ; les auteurs jugent le problème trop cher pour des méthodes sans dérivées. Pas de modèle
  substitut.
- *Proximité à COSA.* La montée de gradient exacte déjà essayée dans l'étude relève de cette famille ; elle demande
  des gradients des efforts par rapport à la section, que nos codes boîte noire ne donnent pas directement.

**f) Optimisation de foils ou d'appendices avec VPP.** Recherche large ; résultat : **aucune publication trouvée** qui
optimise une section avec un modèle substitut des efforts en (section, attitude) et l'équilibre du VPP dans la boucle.
Les pièces les plus proches :
- Pocheau, Le Maître, Banuls 2023 (*J. Sailing Technology*, résumé) : GP par sous-système d'un VPP, couplés par des
  conditions d'équilibre ; points ajoutés selon l'incertitude et la vraisemblance d'équilibre ; meilleur qu'un
  échantillonnage quasi-Monte-Carlo à coût égal. **Construit le VPP, n'optimise pas une forme.** C'est le prédécesseur
  méthodologique direct.
- Sacher et al. 2018 (résumé) : EGO avec classifieur des zones non calculables, appliqué à un hydrofoil flexible avec
  contrainte de cavitation ; pas de VPP.
- Foil flexible par EGO sous contrainte (*Ocean Engineering* 2018, résumé) : pas de VPP.
- VPP et foils AC75 en balayage paramétrique (72 conceptions, *JST* 2023, résumé) ; VPP avec analyses haute fidélité
  (Cella et al. 2021, texte lu : le test publié optimise 2 variables à vitesse fixée, pas à l'équilibre).

### 3.2 Modéliser les efforts plutôt que la vitesse : est-ce soutenu ?

**Ce qui le soutient.**
- Astudillo et Frazier (2019, 2021), COBALT, Uhrenholt et Jensen (2019, résumé) : gains nets, parfois énormes, sur des
  problèmes de 2 à 9 dimensions. Uhrenholt et Jensen argumentent qu'un GP sur l'objectif seul jette l'information des
  composantes.
- Marque-Pucheu et al. (2019, texte lu) : sur des codes emboîtés, le prédicteur linéarisé (un GP par code) est plus
  précis qu'un GP unique sur la composition, avec une incertitude mieux adaptée.
- Systèmes de GP pour chaînes de solveurs (Sanson, Le Maître, Congedo 2019, résumé) : nettement moins de points
  d'entraînement qu'un GP direct sur la chaîne.

**Ce qui le limite (conditions où il ne gagne pas).**
- Ye et al. 2026 (résumé) : en mono-objectif, il existe des cas où les sorties intermédiaires n'apportent **aucune**
  information de plus que l'objectif ; le gain est le plus net quand la fonction extérieure est **non bijective et non
  affine**.
- Buathong et al. 2024 (texte lu en partie) : quand les nœuds amont sont plus difficiles à modéliser que l'aval, la
  méthode composée fait jeu égal avec les autres.
- Astudillo et Frazier 2021 : coût du critère × 30 ; méthode montrée jusqu'à 9 nœuds seulement.

**Ce que cela coûte chez COSA.** Le modèle des efforts vit en 13 dimensions (10 scores + 3 angles) au lieu de 10 ;
il compte 6 efforts × 2 niveaux de GP ; il grossit d'environ 100 points par section-itération avec 9 conditions. En
échange : un seul modèle pour toutes les conditions et toutes les sections, et des sensibilités exactes.

**Lecture pour notre cas (raisonnement, pas résultat publié).** Les deux conditions favorables sont réunies : le VPP
est non linéaire (équilibre sous contraintes) et les efforts sont partagés par toutes les conditions de vent. Mais la
condition défavorable de Buathong peut aussi être réunie : les efforts en 13 D peuvent être plus difficiles à modéliser
que la vitesse moyenne en 10 D (dimension effective mesurée ≈ 4). Seule une comparaison directe tranchera : COSA contre
un EGO sur la vitesse (chaque évaluation = point fixe ou surface complète), à temps de codes égal.

### 3.3 Exploration avec des hyperparamètres réestimés

**Ce qui est prouvé à paramètres fixes.**
- *Vazquez et Bect 2010* (prépublication lue) : avec un noyau fixe, sans bruit, sur un domaine compact, la suite des
  points d'EI est **dense** pour toute fonction du RKHS, si le noyau a la propriété « pas de boule vide » (l'incertitude
  ne tend vers zéro qu'aux points d'accumulation des données). Condition suffisante : densité spectrale à décroissance
  polynomiale, vraie pour Matérn, **fausse pour le noyau gaussien**. Pas de vitesse.
- *Bull 2011* (texte lu) : à paramètres fixes, l'EI converge à la vitesse $n^{-1/d}$ (pour ν > 1), la vitesse optimale
  étant $n^{-\nu/d}$.
- *Bect, Bachoc, Ginsbourger 2019* (prépublication lue) : consistance de l'EI au sens « presque sûrement sous la loi a
  priori », noyau fixe et connu, pour tout GP à trajectoires continues. Leur preuve montre aussi qu'avec un noyau
  gaussien, l'incertitude peut **s'annuler loin des données** (points denses sur [0, 1/3] seulement → variance nulle
  sur tout [0, 1]).
- *Astudillo et Frazier 2019 et 2021* : la consistance s'étend aux fonctions composées et aux réseaux, toujours à loi a
  priori fixe.

**Ce qui tombe avec des paramètres estimés.**
- *Bull 2011, théorème 3* : avec l'échelle estimée par maximum de vraisemblance (et les longueurs bornées), il existe
  des fonctions pour lesquelles l'EI **ne converge jamais**, avec probabilité proche de 1. Cause : l'échelle estimée
  rétrécit comme $n^{-1/2}$.
- *Jones 2001* (texte lu) : traiter les paramètres estimés comme vrais peut sous-estimer grossièrement l'erreur, et
  faire « s'arrêter trop tôt ou chercher trop localement » ; exemple extrême d'un sinus échantillonné à ses crêtes :
  variance nulle partout, EI nulle partout.
- C'est exactement le symptôme mesuré chez COSA : une fois le modèle réajusté sûr de lui, l'EI lointaine est
  numériquement nulle et le plus grand trou du domaine cesse de rétrécir (1 graine sur 2).

**Remèdes publiés, avec leur garantie et leur prix** (tous lus en texte complet sauf mention).
- *Bull, définition 4, ε-glouton* : avec probabilité ε, le point est tiré uniformément dans le domaine. Théorème 5 :
  vitesse quasi optimale $(n/\log n)^{-\nu/d}$, y compris avec maximum de vraisemblance. Prix : une fraction ε du budget.
- *Bull, définition 3* : estimer l'échelle sans la division par $n$, garder les longueurs dans des bornes fixées.
  Théorème 4 : même vitesse qu'à paramètres fixes, en probabilité. Prix : aucun calcul de plus.
- *Wang et de Freitas 2014* : longueurs estimées dans des bornes ; règle pratique : si l'incertitude au point choisi
  reste sous un seuil 5 itérations de suite, on divise la borne supérieure des longueurs. Théorème 1 : borne de regret
  (bruit sous-gaussien, fonction dans le RKHS de la borne supérieure). C'est un **détecteur du symptôme de COSA**.
- *Berkenkamp, Schoellig, Krause 2019* (A-GP-UCB) : longueurs volontairement rétrécies au cours du temps ; pas de regret
  croissant sans connaître les hyperparamètres ; prix : facteur $g(t)^{3d/2}$ dans la borne. Critère UCB, pas EI.
- *Ziomek, Adachi, Osborne 2024* (LB-GP-UCB) : plusieurs modèles de longueurs différentes, équilibrés ; regret
  seulement $O(d \ln g(T))$ au-dessus d'un oracle ; noyau isotrope, bruit connu.
- *Ha et al. 2024* (prépublication) : points aléatoires choisis par un bandit + estimation consistante des
  hyperparamètres ; cadre bayésien, UCB.
- *SMAC* (Hutter et al., rapport lu) : alternance de candidats EI et de configurations aléatoires ; théorème de
  convergence pour des espaces **finis** seulement ; les auteurs notent qu'un tourniquet déterministe conviendrait aussi.

**Lequel entre dans COSA avec le plus petit changement, et quelle garantie se transfère ?**
- *Ce qui se transfère.* La **densité des sections calculées**. Si une fraction des sections lointaines est prise dans
  une suite qui remplit l'espace admissible (tirage uniforme chez Bull ; une suite à faible discrépance du type Sobol en
  est une version déterministe, dense par construction), alors l'ensemble des sections calculées devient dense : c'est
  le critère n° 13 du plan v2 « explorer tout le domaine à la limite », obtenu **par construction**, indépendamment du modèle
  et des hyperparamètres. Coût : la fraction ε du budget.
- *Ce qui ne se transfère pas.* Les **vitesses de convergence** de Bull, Wang et de Freitas, Berkenkamp : elles
  supposent qu'on observe directement l'objectif et qu'il est dans le RKHS du noyau. Chez COSA, on observe les efforts,
  et seulement aux attitudes d'équilibre : des sections denses ne donnent pas des données denses dans l'espace joint
  (section, attitude), et la vitesse est reconstruite au premier ordre. Ni la consistance d'EI-CF (loi a priori fixe,
  maximisation exacte, $g$ explicite) ni celle d'EGMDO (aucune) ne couvrent ce cas.
- *Point de contradiction à signaler.* Le plan v2 écarte le tirage aléatoire (principe 6). Le remède publié le plus
  simple et le mieux garanti est précisément un tirage aléatoire (ou son équivalent déterministe, dont la garantie de
  densité tient, mais pas le théorème 5 de Bull, démontré pour le tirage uniforme).
- *Point bon marché à vérifier dans le code (non vérifié ici).* Si les GP de COSA utilisent un noyau gaussien,
  l'hypothèse de Vazquez et Bect tombe et l'incertitude peut s'effondrer loin des données (Bect et al. 2019) ; un noyau
  Matérn satisfait l'hypothèse.

### 3.4 Le point fixe à travers un modèle, et le choix du niveau

**Comment le publié traite un équilibre résolu sur des modèles.**
- *Où enrichir.* EGMDO : aux variables de couplage résolues sur les moyennes des GP, à la conception choisie, en
  répétant jusqu'à une incertitude relative de 1 % ; les auteurs écrivent que ce point de couplage peut être
  faux au début et que la boucle est faite pour réduire cette erreur. Toutes les disciplines sont enrichies ensemble ;
  le choix de la discipline par sensibilité est laissé en perspective. Pocheau et al. 2023 : là où l'équilibre est
  probable (incertitude × vraisemblance d'équilibre).
- *Propagation de l'incertitude vers l'objectif.* Trois façons publiées : Monte-Carlo + chaos polynomial +
  Karhunen-Loève (EGMDO, exacte mais chère) ; linéarisation autour de la moyenne (Marque-Pucheu et al., jugée le
  meilleur compromis précision/temps ; BOIS, moments égaux à Monte-Carlo 10⁴ tirages en 10 s au lieu d'1 h, mais qui
  se dégrade loin du point de linéarisation et sur-explore quand l'incertitude est grande) ; tirage de Thompson par
  discipline (Baars et al. 2024, résumé). COSA est dans la deuxième famille, avec une différence réelle : la
  linéarisation passe par le théorème de l'enveloppe d'un équilibre, mesurée valide (D1 : 216 séries sur 216), et
  prudente (σ trop grand de 1,3 à 2, cohérent avec la remarque de BOIS sur la sur-exploration).
- *Convergence.* Aucune preuve dans EGMDO. Abboud et al. 2026 (texte lu en grande partie) : si l'application de point
  fixe est une contraction uniforme, le point fixe sur les modèles existe, est unique, et dépend de façon lipschitzienne
  des modèles, d'où une borne en probabilité sur l'erreur de sortie ; sans enrichissement adaptatif. Chaudhuri, Lam,
  Willcox 2018 annoncent une analyse de convergence rigoureuse (résumé seul : hypothèses non vues). Chez COSA : convergence
  **mesurée** partout testée (2 à 6 tours, 46 cas sur 46 au lot A), aucune preuve.
- *Coût avec beaucoup de conditions.* Williams, Santner, Notz (2000, texte lu) : pour un objectif moyenné sur des
  conditions, ils choisissent la conception par l'EI de la moyenne, puis **une seule condition**, celle qui réduit le
  plus l'erreur quadratique sur la moyenne : un seul calcul par itération. Motivation : calculer la moyenne complète
  coûtait 5 jours dans leur cas. Toscano-Palmerin et Frazier (texte lu) choisissent le couple (conception, condition)
  ensemble par valeur de l'information, avec une preuve de consistance pour les sommes finies, montrée jusqu'à 7
  dimensions. C'est la réponse publiée au constat « 99 conditions : le point fixe coûte autant que la surface
  complète ».

**Le choix du niveau par calcul.**
- *Règles publiées.* Réduction d'incertitude par unité de coût : Le Gratiet et Cannamela 2015, MR-SUR (Stroh et al.
  2022, qui unifie Huang 2006, Snoek 2012, Swersky 2013 et Le Gratiet-Cannamela), Meliani et al. 2019 (coût au carré),
  misoKG et taKG (valeur de l'information par coût), MF-MES (information sur le maximum par coût).
- *Le défaut « jamais le niveau cher » est documenté.*
  - Cordelier, Diouane, Bartoli, Laurendeau 2026 (vérifié directement) : avec la règle de Meliani et un rapport de
    coûts réel de 30, « les runs échantillonnaient rarement le niveau haut » ; ils ont abaissé le rapport à 10 dans le
    critère (correction ad hoc).
  - Wu, Toscano-Palmerin, Frazier, Wilson 2019 : les règles de rapport « sont attirées » par les fidélités quasi
    gratuites ; c'est le cas de la littérature antérieure.
  - Le Gratiet et Cannamela 2015 : les auteurs écrivent eux-mêmes que leur règle « favorise les simulations aux bas
    niveaux ».
  - Mikkola et al. 2023 : quand la source bon marché n'est pas informative, la part de requêtes bon marché reste élevée
    et le regret de la BO à un seul niveau n'est jamais atteint.
  - Stroh et al. 2022 : rien dans MR-SUR ne pousse à **apprendre** la corrélation entre niveaux.
- *Lecture chiffrée pour COSA (raisonnement, pas résultat publié).* Avec 0,4 s contre 8 s + 220 s de polaire, un calcul
  haut doit réduire la variance environ 20 fois plus qu'un calcul bas (environ 570 fois avec la polaire) pour être
  choisi ; avec le coût au carré de Meliani, environ 400 fois et plus de 300 000 fois. « Jamais le niveau haut » est le
  comportement **attendu** de la règle, pas un bogue.
- *Remèdes publiés.*
  - **Niveau cher par défaut, niveau bon marché sous condition, calcul final forcé** (rMFBO, Mikkola et al. 2023) :
    la proposition par défaut est celle d'une BO au niveau haut ; le niveau bas n'est accepté que si son incertitude
    au point est sous un seuil et son gain d'information par coût au-dessus d'un autre ; chaque run se termine par un
    calcul au niveau haut de la meilleure prédiction. Théorème 1 « sans dommage » : regret au plus celui de la BO à un
    niveau plus une borne, avec forte probabilité (GP multi-sorties à noyau connu ; utile surtout au début, selon les
    auteurs).
  - **Seuil sur l'incertitude du niveau bas** (MF-GP-UCB, Kandasamy et al. 2016 ; BOCA 2017) : on prend le niveau bas
    tant que son incertitude au point dépasse un seuil γ, sinon le niveau haut ; théorème de regret si l'on connaît une
    borne de l'écart entre niveaux. Règle pratique publiée : doubler γ si l'on n'est pas monté de niveau depuis un
    nombre d'itérations égal au rapport des coûts.
  - **Test sur la variance de la correction** (Le Gratiet et Cannamela 2015) : on descend d'un niveau seulement si la
    variance de la correction δ au point est sous sa moyenne intégrée.
  - **Coût artificiel** (Klein 2017, McLeod 2017, cités par Wu et al. ; Cordelier 2026) : gonfler le coût du niveau bas
    ou abaisser le rapport : réglage à la main, sans garantie.
- *Le « loin » mesuré sur les données hautes alors que les lointaines reçoivent du niveau bas.* Aucune publication
  trouvée ne traite ce cas précis. MR-SUR et rMFBO mesurent l'incertitude sur le modèle du niveau visé (le haut) : avec
  ces règles, une section lointaine ne cesse d'être « incertaine » que si son incertitude **au niveau haut** baisse,
  ce qui suppose des calculs hauts ou une corrélation entre niveaux bien apprise.
- *Coût fixe par section (la polaire de 220 s).* Aucune règle publiée trouvée qui traite explicitement un coût
  d'installation payé une fois par conception ; p-KGFN (Buathong et al. 2024) traite des coûts par nœud, pas ce cas.

### 3.5 Coût : leviers publiés applicables

| Levier | Source | Ce qu'il apporterait à COSA | Limite connue |
|---|---|---|---|
| Une seule condition (ou quelques-unes) par section calculée, choisie pour réduire l'erreur sur la moyenne | Williams, Santner, Notz 2000 ; Toscano-Palmerin, Frazier | casse le coût linéaire en nombre de conditions (99 conditions ≈ 343 calculs aujourd'hui) | montré jusqu'à 7 dimensions sur fonctions tests ; ajustement des hyperparamètres dominant |
| Surface de réponse par section, réutilisée par toutes les conditions | optimisation multipoint avec krigeage sur les conditions (Liem, Kenway, Martins 2015) ; Pocheau et al. 2023 | mesuré : avec beaucoup de conditions, la surface complète coûte autant que le point fixe et sert tout | Liem : par gradients ; Pocheau : pas d'optimisation de forme |
| Lots de points sans doublons | q-EI, Kriging Believer, Constant Liar (Ginsbourger et al. 2010) ; Wilson et al. 2018 | rendre les 9 sections d'un lot complémentaires | q-EI exacte intraitable au-delà de quelques dimensions ; heuristiques testées sur un cas 2 D |
| Réduction de dimension | KPLS (Bouhlel et al. 2016, **contenu non vérifié**) ; sous-espaces actifs (Constantine et al. 2014) ; modes de profils (Li, Bouhlel, Martins 2019) | moins d'hyperparamètres en 13 D ; la dimension effective mesurée ≈ 4 le suggère | sous-espaces actifs : besoin de gradients (le modèle des efforts les fournit, au prix de son erreur) ; base de données coûteuse chez Li et al. |
| GP passant à l'échelle | Titsias 2009 ; Hensman et al. 2013 ; GPyTorch (Gardner et al. 2018) ; revue Liu et al. 2020 | absorber ~100 points par section-itération | conçus pour n ≫ 10⁴ ; les approximations lissent la variance dont l'EI dépend |
| Modèles locaux en région de confiance | TuRBO (Eriksson et al. 2019) | taille de modèle bornée | aucune garantie |
| Classifieur des sections où le niveau haut échoue | Sacher et al. 2018 ; Gelbart et al. 2014 | ne plus payer les échecs (31 h sur 49 h le 17/12) | moins bon qu'un algorithme évolutionnaire quand la zone calculable est petite (Sacher) |

Rappel de coût d'exploration, à garder en tête : la couverture mesurée coûte ×19 sections par division par deux de la
distance de remplissage (dimension effective ≈ 4). Toute garantie « à la limite » est donc **asymptotique** : elle dit
qu'aucune région n'est oubliée pour toujours, pas qu'on peut se payer une couverture fine.

---

## 4. Ce qu'on ne peut pas affirmer aujourd'hui

1. « COSA est plus efficace qu'un EGO sur la vitesse » : aucune comparaison à coût égal ; la littérature montre des
   gains en moyenne pour les méthodes composées, mais aussi des cas sans gain (Ye et al. 2026, Buathong et al. 2024).
2. « COSA explore tout le domaine à la limite » : aucun théorème ne couvre des hyperparamètres réestimés, même pour l'EI
   simple (Bull 2011, contre-exemple) ; mesure de COSA : échec (EI lointaine nulle, trou qui stagne).
3. « COSA converge vers l'optimum global » : même EGO à paramètres fixes ne le garantit qu'asymptotiquement ; à budget
   fini, aucune méthode publiée ne le garantit.
4. « Le point fixe converge » au sens d'une preuve : seulement mesuré (2-6 tours) ; les seuls résultats théoriques
   voisins supposent une contraction (Abboud et al. 2026).
5. « Le point fixe est moins cher que la surface complète » : faux avec beaucoup de conditions (99 : même coût).
6. « L'incertitude de la vitesse est calibrée » : elle est prudente (erreur vraie = 0,5 à 0,75 × l'annoncée).
7. « La règle de niveau exploite le niveau haut » : non ; défaut connu de cette famille de règles.
8. « La méthode est nouvelle dans son ensemble » : seul l'élément « équilibre qui choisit les entrées des codes, en
   multi-fidélité, pour optimiser une forme » n'a pas d'équivalent trouvé ; le reste est publié.
9. « La règle loin + division par deux est une méthode établie » : aucune source trouvée.

---

## 5. Remèdes publiés : options pour la décision (non tranchées)

Classés par force de la garantie, puis par taille du changement, puis par coût. « Transfert » dit ce qui reste vrai
chez COSA, où la vitesse n'est pas observée directement.

### 5.1 Exploration

| # | Option | Garantie publiée (hypothèses) | Transfert à COSA | Changement | Coût |
|---|---|---|---|---|---|
| E1 | Une fraction ε des sections lointaines prise dans une suite qui remplit le domaine admissible (Bull 2011 déf. 4 ; SMAC) | densité certaine ; vitesse quasi optimale si tirage uniforme, observation directe, fonction dans le RKHS | **densité des sections calculées : oui, par construction** ; vitesse : non | petit (remplace une partie de la famille lointaine) | ε du budget |
| E2 | Bornes sur les longueurs de corrélation + réduction de la borne haute quand l'incertitude au point choisi reste faible (Wang, de Freitas 2014) | borne de regret pour l'EI à paramètres estimés (bruit sous-gaussien, fonction dans le RKHS) | idée transférable au modèle des efforts ; garantie : non (vitesse reconstruite) | petit (dans l'ajustement des hyperparamètres) | aucun calcul ; plus d'exploration |
| E3 | Estimateur d'échelle de Bull (déf. 3) | même vitesse qu'à paramètres fixes, en probabilité | idem E2 | très petit | aucun |
| E4 | Noyau Matérn au lieu de gaussien, si c'est le cas (Vazquez, Bect 2010 ; Bect et al. 2019) | condition de densité de l'EI à paramètres fixes | lève une cause connue d'effondrement de l'incertitude loin des données ; pas de garantie complète | très petit (à vérifier dans le code) | aucun |
| E5 | Cadre TREGO : pas global EGO, pas local en région de confiance avec acceptation par décroissance suffisante de la vitesse **calculée par les codes** | points limites stationnaires (fonction lipschitzienne) | partiel : la vitesse « par les codes » du point fixe (0,002-0,004 nd) joue le rôle de la vraie fonction, à cette erreur près | moyen (règle de rayon et d'acceptation sur la partie proche) | pas locaux seulement si le pas global échoue |
| E6 | Passer à un critère UCB à longueurs rétrécies (A-GP-UCB) ou équilibrées (LB-GP-UCB) | pas de regret croissant à hyperparamètres inconnus | non (même raison) | grand (change le critère) | facteur $g(t)^{3d/2}$ ou plusieurs modèles |

### 5.2 Point fixe et choix du niveau

| # | Option | Garantie publiée (hypothèses) | Transfert à COSA | Changement | Coût |
|---|---|---|---|---|---|
| N1 | Niveau haut par défaut, niveau bas seulement si son incertitude au point est sous un seuil, calcul final forcé au niveau haut de la titulaire (rMFBO, Mikkola et al. 2023) | « sans dommage » face à la BO à un niveau, avec forte probabilité (noyau connu) | la titulaire est jugée au niveau haut (déjà voulu : principe 8) ; la borne : non | moyen | plus de calculs hauts |
| N2 | Seuil γ sur l'incertitude du niveau bas, doublé si l'on ne monte pas (MF-GP-UCB, BOCA) | regret si l'écart entre niveaux est borné et connu (théorème) ; le doublement est une heuristique | la règle oui ; la borne non | petit (remplace le rapport variance/coût) | réglage de γ |
| N3 | Descendre de niveau seulement si la variance de la correction δ au point est sous sa moyenne (Le Gratiet, Cannamela 2015) | aucune garantie ; règle publiée | oui | petit | aucun |
| N4 | Une condition par section calculée, choisie pour réduire l'erreur sur la vitesse moyenne (Williams et al. 2000 ; Toscano-Palmerin, Frazier) | consistance pour sommes finies (Toscano-Palmerin) | partiel (même réserve que plus haut) | moyen (le point fixe ne calcule plus toutes les conditions) | casse le coût en nombre de conditions |
| N5 | Classifieur des sections où le niveau haut échoue (Sacher et al. 2018) | aucune garantie | oui | moyen | un modèle de plus |
| N6 | Coût artificiel du niveau bas (Cordelier 2026, Klein, McLeod) | aucune ; réglage à la main | oui | très petit | — (à éviter : c'est un réglage pour faire passer) |

Pour le point fixe lui-même, aucune option publiée n'apporte de preuve de convergence dans notre cadre ; la seule piste
théorique trouvée est la contraction (Abboud et al. 2026), qui demanderait de vérifier une constante de contraction
sur le VPP couplé au modèle. Ce n'est qu'une piste.

### 5.3 La comparaison qui manque

Toutes les sources s'accordent sur un point : l'intérêt d'un modèle composé se juge **par comparaison** avec la méthode
directe. L'expérience publiée la plus proche de notre question est celle d'Astudillo et Frazier (composé contre BO
standard, et contre un tirage aléatoire avec le modèle composé). Chez nous, l'équivalent serait : COSA, ancien COSA,
EGO sur la vitesse (évaluation = point fixe ou surface complète), montée de gradient avec départs multiples, et un
tirage aléatoire avec le modèle des efforts, tous à temps de codes égal.

---

## 6. Références et statut de vérification

« Lu » = ce qui a été ouvert dans cette session. Quand le site de l'éditeur bloquait, la prépublication de l'auteur
(arXiv, page personnelle) a été lue et la référence confirmée par la notice DOI (Crossref, OpenAlex, Semantic Scholar).

**EGO et multi-fidélité**
1. D. R. Jones, M. Schonlau, W. J. Welch, *Efficient Global Optimization of Expensive Black-Box Functions*, J. Global
   Optim. 13(4):455-492, 1998. DOI 10.1023/A:1008306431147. Texte complet (copie d'auteur).
2. M. C. Kennedy, A. O'Hagan, *Predicting the output from a complex computer code when fast approximations are
   available*, Biometrika 87(1):1-13, 2000. DOI 10.1093/biomet/87.1.1. Résumé seul.
3. A. I. J. Forrester, A. Sóbester, A. J. Keane, *Multi-fidelity optimization via surrogate modelling*, Proc. R. Soc. A
   463(2088):3251-3269, 2007. DOI 10.1098/rspa.2007.1900. Résumé seul ; règle de niveau via Stroh et al.
4. D. Huang, T. T. Allen, W. I. Notz, R. A. Miller, *Sequential kriging optimization using multiple-fidelity
   evaluations*, Struct. Multidisc. Optim. 32(5):369-382, 2006. DOI 10.1007/s00158-005-0587-0. Résumé seul (OSTI) ;
   facteurs de l'EI augmentée : source secondaire, formules exactes **non vérifiées**.
5. L. Le Gratiet, J. Garnier, *Recursive co-kriging model for design of computer experiments with multiple levels of
   fidelity*, Int. J. Uncertainty Quantification 4(5):365-386, 2014. DOI 10.1615/Int.J.UncertaintyQuantification.2014006914.
   Résumé (arXiv 1210.0686).
6. L. Le Gratiet, C. Cannamela, *Cokriging-based sequential design strategies using fast cross-validation techniques
   for multi-fidelity computer codes*, Technometrics 57(3):418-427, 2015. DOI 10.1080/00401706.2014.928233. Texte
   complet (arXiv 1210.6187v2).
7. G. Stroh, J. Bect, S. Demeyer, N. Fischer, D. Marquis, E. Vazquez, *Sequential design of multi-fidelity computer
   experiments: maximizing the rate of stepwise uncertainty reduction*, Technometrics 64(2):199-209, 2022.
   DOI 10.1080/00401706.2021.1935324. Texte complet (arXiv 2007.13553v2).
8. K. Kandasamy, G. Dasarathy, J. Oliva, J. Schneider, B. Póczos, *Gaussian process bandit optimisation with
   multi-fidelity evaluations*, NeurIPS 2016 ; version longue arXiv 1603.06288v4. Texte complet.
9. K. Kandasamy, G. Dasarathy, J. Schneider, B. Póczos, *Multi-fidelity Bayesian optimisation with continuous
   approximations* (BOCA), ICML 2017, arXiv 1703.06240. Section 3 lue.
10. M. Poloczek, J. Wang, P. I. Frazier, *Multi-information source optimization*, NeurIPS 2017, arXiv 1603.00389. Lu en
    partie.
11. J. Wu, S. Toscano-Palmerin, P. I. Frazier, A. G. Wilson, *Practical multi-fidelity Bayesian optimization for
    hyperparameter tuning*, UAI 2019, arXiv 1903.04703. Sections 2.3-2.4 lues.
12. S. Takeno et al., *Multi-fidelity Bayesian optimization with max-value entropy search and its parallelization*,
    ICML 2020, arXiv 1901.08275. Section 3 lue.
13. M. Meliani, N. Bartoli, T. Lefebvre, M.-A. Bouhlel, J. R. R. A. Martins, J. Morlier, *Multi-fidelity efficient
    global optimization: methodology and application to airfoil shape design*, AIAA Aviation 2019,
    DOI 10.2514/6.2019-3236. **Texte non vérifié** (notice Crossref seule) ; règle lue dans la réf. 14.
14. O. Cordelier, Y. Diouane, N. Bartoli, E. Laurendeau, *Multi-fidelity approaches for general constrained Bayesian
    optimization with application to aircraft design*, arXiv 2603.28987, 2026. Texte HTML lu ; phrases sur le niveau
    haut rarement échantillonné et le rapport de coûts 30 → 10 vérifiées directement.
15. P. Mikkola, J. Martinelli, L. Filstroff, S. Kaski, *Multi-fidelity Bayesian optimization with unreliable
    information sources*, AISTATS 2023, PMLR 206, arXiv 2210.13937. Sections 4-7 lues.
16. Non vérifiés : cfKG (Wu et Frazier, article séparé) ; Klein 2017 et McLeod 2017 (connus par la réf. 11 seulement).

**Fonctions composées, boîtes grises, codes emboîtés**
17. R. Astudillo, P. I. Frazier, *Bayesian optimization of composite functions*, ICML 2019, PMLR 97:354-363,
    arXiv 1906.01537. Texte principal lu ; annexe (hypothèses du théorème 1) non lue.
18. R. Astudillo, P. I. Frazier, *Bayesian optimization of function networks*, NeurIPS 2021, arXiv 2112.15311. Texte lu
    en grande partie.
19. P. Buathong, J. Wan, R. Astudillo, S. Daulton, M. Balandat, P. I. Frazier, *Bayesian optimization of function
    networks with partial evaluations*, ICML 2024, PMLR 235, arXiv 2311.02146v2. Texte principal lu.
20. A. K. Uhrenholt, B. S. Jensen, *Efficient Bayesian optimization for target vector estimation*, AISTATS 2019,
    PMLR 89:2661-2670. Résumé seul.
21. J. A. Paulson, C. Lu, *COBALT: COnstrained Bayesian optimizAtion of computationaLly expensive grey-box models
    exploiting derivaTive information*, arXiv 2105.04114 (revue annoncée Comput. Chem. Eng. 160:107700, 2022, non
    ouverte). Texte lu jusqu'au § 4.3.
22. C. Lu, J. A. Paulson, *No-regret constrained Bayesian optimization of noisy and expensive hybrid models using
    differentiable quantile function approximations*, arXiv 2305.03824v2, 2023. Résumé seul.
23. W. Xu, Y. Jiang, B. Svetozarevic, C. N. Jones, *Bayesian optimization of expensive nested grey-box functions*,
    arXiv 2306.05150, 2023. Résumé seul.
24. S. Marque-Pucheu, G. Perrin, J. Garnier, *Efficient sequential experimental design for surrogate modeling of nested
    codes*, ESAIM: P&S 23:245-270, 2019. DOI 10.1051/ps/2018011. Texte complet (arXiv 1712.01620).
25. R. Ye, S. Goli, M. Ali, P. Buathong, P. I. Frazier, *Investigating composite modeling in multi-objective Bayesian
    optimization for scientific design*, arXiv 2611.13565, 2026. Résumé seul.
26. L. D. González, V. M. Zavala, *BOIS: Bayesian optimization of interconnected systems*, arXiv 2311.11254, 2023. Texte
    lu.

**Analyses couplées sur modèles**
27. S. Dubreuil, N. Bartoli, C. Gogu, T. Lefebvre, *Towards an efficient global multidisciplinary design optimization
    algorithm*, Struct. Multidisc. Optim. 62:1739-1765, 2020. DOI 10.1007/s00158-020-02514-6. Texte complet (version
    auteur, Zenodo).
28. I. Cardoso, S. Dubreuil, N. Bartoli, C. Gogu, M. Salaün, *Constrained efficient global multidisciplinary design
    optimization using adaptive disciplinary surrogate enrichment*, Struct. Multidisc. Optim. 67:23, 2024.
    DOI 10.1007/s00158-023-03736-0. Résumé seul.
29. N. Bartoli et al., *Adaptive modeling strategy for constrained global optimization with application to aerodynamic
    wing design*, Aerosp. Sci. Technol. 90:85-102, 2019. DOI 10.1016/j.ast.2019.03.041. Résumé seul (peu pertinent ici).
30. F. Sanson, O. Le Maître, P. M. Congedo, *Systems of Gaussian process models for directed chains of solvers*, Comput.
    Methods Appl. Mech. Engrg. 352:32-55, 2019. DOI 10.1016/j.cma.2019.04.013. Résumé seul.
31. D. Ming, S. Guillas, *Linked Gaussian process emulation for systems of computer models using Matérn kernels and
    adaptive design*, arXiv 1912.09468v4. Résumé seul.
32. A. Chaudhuri, R. Lam, K. Willcox, *Multifidelity uncertainty propagation via adaptive surrogates in coupled
    multidisciplinary systems*, AIAA J. 56(1):235-249, 2018. DOI 10.2514/1.J055678. Résumé seul (hypothèses de
    l'analyse de convergence non vues).
33. A. Abboud, J. Garnier, B. Leturcq, S. de Lambert, *Uncertainty quantification in coupled multiphysics systems via
    Gaussian process surrogates: application to fuel assembly bow*, arXiv 2601.18480, 2026. Texte lu en grande partie.
34. K. Yuan, A. Renganathan, *Actively learned residual manifold surrogates of coupled multidisciplinary systems*,
    arXiv 2612.11162, 2026. Résumé seul.
35. S. Baars et al., *Partitioned surrogates and Thompson sampling for multidisciplinary Bayesian optimization*,
    arXiv 2408.08691, 2024. Résumé seul.
36. Non vérifiés : Ghoreishi et Allaire 2017 (AIAA J. 55(11), DOI 10.2514/1.J055893, page bloquée) ; travaux de
    réduction de modèle couplés à EGMDO (Berthelin et al.), aucune source primaire ouverte.

**Exploration, hyperparamètres, régions de confiance**
37. E. Vazquez, J. Bect, *Convergence properties of the expected improvement algorithm with fixed mean and covariance
    functions*, J. Stat. Plan. Inference, 2010. DOI 10.1016/j.jspi.2010.04.018. Prépublication lue (arXiv 0712.3744) ;
    version de la revue (volume, pages) non ouverte.
38. A. D. Bull, *Convergence rates of efficient global optimization algorithms*, JMLR 12:2879-2904, 2011. Texte complet.
39. J. Bect, F. Bachoc, D. Ginsbourger, *A supermartingale approach to Gaussian process based sequential design of
    experiments*, Bernoulli 25(4A):2883-2919, 2019. DOI 10.3150/18-BEJ1074. Prépublication lue (arXiv 1608.01118v3) ;
    page de la revue non ouverte.
40. N. Srinivas, A. Krause, S. Kakade, M. Seeger, *Gaussian process optimization in the bandit setting: no regret and
    experimental design*, ICML 2010 ; arXiv 0912.3995v4. Texte complet ; version IEEE Trans. IT (DOI
    10.1109/TIT.2011.2182033) non ouverte.
41. Z. Wang, N. de Freitas, *Theoretical analysis of Bayesian optimisation with unknown Gaussian process
    hyper-parameters*, arXiv 1406.7758, 2014. Texte complet.
42. F. Berkenkamp, A. P. Schoellig, A. Krause, *No-regret Bayesian optimization with unknown hyperparameters*, JMLR
    20:1-24, 2019. Texte complet.
43. J. Ziomek, M. Adachi, M. A. Osborne, *Bayesian optimisation with unknown hyperparameters: regret bounds
    logarithmically closer to optimal*, NeurIPS 2024, arXiv 2410.10384v3. Texte complet.
44. I. Bogunovic, A. Krause, *Misspecified Gaussian process bandit optimization*, NeurIPS 2021, arXiv 2111.05008. Texte
    complet.
45. D. R. Jones, *A taxonomy of global optimization methods based on response surfaces*, J. Global Optim. 21:345-383,
    2001. Texte complet.
46. F. Hutter, H. H. Hoos, K. Leyton-Brown, SMAC (rapport technique étendu, UBC). Texte complet.
47. V. Nguyen et al., *Regret for expected improvement over the best-observed value and stopping condition*, ACML 2017,
    PMLR 77:279-294. Texte complet.
48. H. Tran-The et al., AISTATS 2022, PMLR 151 (arXiv 2203.07875). Résumé et énoncés.
49. Ha et al., arXiv 2306.06844v3, 2024 (prépublication). Sections 5-6.
50. N. M. Alexandrov, J. E. Dennis, R. M. Lewis, V. Torczon, *A trust-region framework for managing the use of
    approximation models in optimization*, Struct. Optim. 15:16-23, 1998. DOI 10.1007/BF01197433. Texte complet
    (prépublication).
51. D. Eriksson, M. Pearce, J. Gardner, R. D. Turner, M. Poloczek, *Scalable global optimization via local Bayesian
    optimization* (TuRBO), NeurIPS 2019, arXiv 1910.01739v4. Texte complet.
52. Y. Diouane, V. Picheny, R. Le Riche, A. Scotto Di Perrotolo, *TREGO: a trust-region framework for efficient global
    optimization*, J. Global Optim. 86(1):1-23, 2023. DOI 10.1007/s10898-022-01245-w. Texte complet (arXiv 2101.06808v4).
53. A. H. G. Rinnooy Kan, G. T. Timmer, *Stochastic global optimization methods part II: multi level methods*, Math.
    Programming, 1987. DOI 10.1007/BF02592071. Texte complet (rapport Erasmus 8540/A) ; une formule illisible dans le scan.
54. I. O. Ryzhov, Oper. Res. 64(6):1515-1528, 2016. Résumé seul ; cadre de sélection entre bras indépendants, non
    applicable ici.
55. Non vérifiés : bornes inférieures de longueurs (Gramacy), EI à plancher de σ, EI pondérée ; De Marchi et al. 2005 et
    Santin et Haasdonk 2017 (cités dans le plan v2, non recherchés ici).

**Coût, conditions, échecs**
56. B. J. Williams, T. J. Santner, W. I. Notz, *Sequential design of computer experiments to minimize integrated response
    functions*, Statistica Sinica 10:1133-1152, 2000. Texte complet (sections 1, 3.1, 4, 5).
57. S. Toscano-Palmerin, P. I. Frazier, *Bayesian optimization with expensive integrands*, arXiv 1803.08661 ; SIAM J.
    Optim., DOI 10.1137/19M1303125 (volume et année non confirmés). Texte complet arXiv (sections 1, 4, 6).
58. D. Ginsbourger, R. Le Riche, L. Carraro, *Kriging is well-suited to parallelize optimization*, in *Computational
    Intelligence in Expensive Optimization Problems*, Springer, 2010, pp. 131-162. DOI 10.1007/978-3-642-10701-6_6.
    Texte complet.
59. J. T. Wilson, F. Hutter, M. P. Deisenroth, *Maximizing acquisition functions for Bayesian optimization*, NeurIPS
    2018, arXiv 1805.10196. Résumé seul.
60. M. A. Bouhlel, N. Bartoli, A. Otsmane, J. Morlier, *Improving kriging surrogates of high-dimensional design models by
    Partial Least Squares dimension reduction*, Struct. Multidisc. Optim. 53(5):935-952, 2016.
    DOI 10.1007/s00158-015-1395-9. Métadonnées seules : **contenu non vérifié**.
61. P. G. Constantine, E. Dow, Q. Wang, *Active subspace methods in theory and practice: applications to kriging
    surfaces*, SIAM J. Sci. Comput. 36(4):A1500-A1524, 2014 ; arXiv 1304.2070. Résumé seul.
62. J. Li, M. A. Bouhlel, J. R. R. A. Martins, *Data-based approach for fast airfoil analysis and optimization*, AIAA J.
    57(2):581-596, 2019. DOI 10.2514/1.J057129. Résumé seul.
63. M. Titsias, *Variational learning of inducing variables in sparse Gaussian processes*, AISTATS 2009, PMLR 5:567-574.
    Résumé seul.
64. J. Hensman, N. Fusi, N. D. Lawrence, *Gaussian processes for big data*, UAI 2013, arXiv 1309.6835. Résumé seul.
65. J. R. Gardner et al., *GPyTorch: blackbox matrix-matrix Gaussian process inference with GPU acceleration*, NeurIPS
    2018, arXiv 1809.11165. Résumé seul.
66. H. Liu, Y.-S. Ong, X. Shen, J. Cai, *When Gaussian process meets big data: a review of scalable GPs*, IEEE TNNLS
    31(11):4405-4423, 2020. DOI 10.1109/TNNLS.2019.2957109. Résumé seul.
67. R. P. Liem, G. K. W. Kenway, J. R. R. A. Martins, *Multimission aircraft fuel-burn minimization via multipoint
    aerostructural optimization*, AIAA J. 53(1):104-122, 2015. DOI 10.2514/1.J052940. Résumé seul.
68. M. Sacher, R. Duvigneau, O. Le Maître, M. Durand, E. Berrini, F. Hauville, J.-A. Astolfi, *A classification approach
    to efficient global optimization in presence of non-computable domains*, Struct. Multidisc. Optim. 58(4):1537-1557,
    2018. DOI 10.1007/s00158-018-1981-8. Résumé complet (dépôt institutionnel) ; volume et pages confirmés par recherche.
69. M. A. Gelbart, J. Snoek, R. P. Adams, *Bayesian optimization with unknown constraints*, arXiv 1403.5607 (UAI 2014,
    lieu non confirmé sur la page). Texte complet.
70. R. B. Gramacy, H. K. H. Lee, *Optimization under unknown constraints*, arXiv 1004.4027, 2010. Résumé seul.

**Applications voile et foils**
71. M. Pocheau, O. P. Le Maître, R. Banuls, *An active learning strategy for joint surrogate models construction with
    compatibility conditions: application to VPP*, J. Sailing Technology 8(1):76-95, 2023. DOI 10.5957/jst/2023.8.5.76.
    Résumé (notice OpenAlex, reconstruit), vérifié directement.
72. Optimisation d'un hydrofoil flexible par EGO sous contrainte de cavitation, Ocean Engineering 157:62-72, 2018.
    DOI 10.1016/j.oceaneng.2018.03.047. Résumé seul (Semantic Scholar) ; auteurs non relevés.
73. Optimisation du réglage d'une grand-voile par GP (soufflerie contre interaction fluide-structure), CSYS 2016,
    DOI 10.5957/csys-2016-003. Résumé seul. Version revue J. Fluids Struct. 69:209-231, 2017
    (DOI 10.1016/j.jfluidstructs.2016.12.006) : **non vérifiée**.
74. R. Tannenberg, K. Hochkirch, A. Walther, S. Turnock, S. Boyd, *Development of an adjoint system-based hydrofoil
    optimisation framework using algorithmic differentiation*, Optim. Eng., 2026. DOI 10.1007/s11081-025-10055-4.
    Résumé seul. Article voisin *Multi-condition hydrofoil optimisation using an adjoint VPP* (Ocean Eng. 339:122030,
    2025) : titre seul, **non vérifié**.
75. *VPP driven parametric design of AC75 hydrofoils*, J. Sailing Technology, 2023. DOI 10.5957/jst/2023.8.9.161.
    Résumé seul.
76. U. Cella, F. Salvadore, R. Ponzini, M. E. Biancolini, *VPP coupling high-fidelity analyses and analytical formulations
    for multihulls sails and appendages optimization*, J. Mar. Sci. Eng. 9(6):607, 2021. DOI 10.3390/jmse9060607. Texte
    complet.
77. *Hydrofoils design and multifidelity optimization for a flax fiber Moth*, J. Sailing Technology, 2025.
    DOI 10.5957/jst/2025.10.1.143. Résumé seul.
78. *Optimising hydrofoils using automated multi-fidelity surrogate models*, Ships Offshore Struct., 2024.
    DOI 10.1080/17445302.2024.2422518. Résumé seul.

**Limites de cette étude.** Plusieurs textes n'ont été lus qu'en résumé (indiqué ci-dessus) : les arguments reposent
sur les références lues en texte complet (Jones 1998, Bull 2011, Vazquez-Bect, Bect et al., Wang-de Freitas,
Berkenkamp et al., TREGO, Alexandrov et al., Dubreuil et al., Marque-Pucheu et al., Stroh et al., Le Gratiet-Cannamela,
Kandasamy et al., Mikkola et al., Williams et al., Toscano-Palmerin-Frazier, Astudillo-Frazier). Les hypothèses
exactes du théorème d'Astudillo et Frazier 2019 sont dans une annexe non lue. Pour les prépublications, la version
publiée n'a pas été comparée.
