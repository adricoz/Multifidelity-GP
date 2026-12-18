# COSA : classement, exploration et réévaluation — note de conception

Note du 18/12/2026. Elle fixe par écrit la structure discutée ce jour, avant tout code. Ce qui est **décidé** est
marqué comme tel ; le reste est ouvert. Rien de ceci n'est encore dans COSA.

## 1. Le problème à régler

Deux audits (17/12 et 18/12) arrivent au même constat : COSA n'a aucune garantie d'explorer le domaine. Une section ne
reçoit des calculs que si elle entre dans les trois premières du criblage, et le criblage juge les sections lointaines
avec une formule locale. Le test à deux bassins le montre : le modèle connaissait le bon bassin, la formule l'a caché.

Il y a deux pannes distinctes :

| Panne | Cause | Remède |
|---|---|---|
| La formule se trompe loin, alors que le modèle est bon | développement limité autour de la section en tête | ne pas utiliser la formule loin |
| Le modèle lui-même est faux et sûr de lui | pas de données dans la région | y mettre des calculs de codes |

## 2. Le principe retenu

**Loin des données, le modèle sert à choisir où regarder ; ce sont les codes qui jugent.**

La structure de COSA est gardée (décidé) : **sélection, prédiction, puis calcul**. Tout ce qui suit sert à construire un
classement ; le classement décide quelles sections sont réellement calculées, et laquelle devient titulaire.

## 3. Une mise à jour, étape par étape

### Étape 1 : les candidates

| Famille | D'où elles viennent | Statut |
|---|---|---|
| Proches | tirage dans la zone de confiance autour de la section en tête (aléatoire ou Sobol) | décidé |
| Proches, pente | quelques points le long de la pente du gain prédit par le modèle : un seul pas de montée de gradient, **en plus** du tirage | décidé |
| Lointaines | sections désignées par un critère de type EGO, fondé sur l'incertitude de la vitesse en fonction de la section | principe décidé, règle exacte ouverte |
| Anciennes | sections déjà résolues aux étapes précédentes | décidé |

### Étape 2 : la prédiction, qui donne le classement

| Famille | Comment on estime son gain | Appels aux codes | Coût par section |
|---|---|---|---|
| Proches | ΔV au second ordre, sur le modèle | aucun | négligeable |
| Lointaines | **surface complète par les codes, au niveau bas seulement** (grille d'attitudes de la section), puis VPP directement sur cette surface | 125 au degré 4 | environ 45 s |
| Anciennes | VPP re-résolu sur le modèle courant, tous les n pas | aucun | environ 6 s |

Pour les lointaines (décidé) : la variante « surface complète », et **obligatoirement au niveau bas**. Leur vitesse ne
repose alors sur aucune prédiction du modèle, et les points calculés enrichissent le modèle.

### Étape 3 : la sélection finale et le calcul

Les premières du classement reçoivent un **vrai enrichissement multifidélité**, avec autant de niveaux que le problème
en a (décidé ; le code doit rester écrit pour L niveaux). Les anciennes sections sont comparées **sur les mêmes
critères** que les nouvelles (décidé). Le titulaire est choisi à l'issue de cette étape, comme aujourd'hui.

## 4. Pourquoi c'est plus solide

- Chaque nombre dit d'où il vient : prédit par la formule, résolu sur le modèle, ou calculé par les codes.
- L'exploration ne dépend plus de la justesse du modèle loin, seulement de la règle qui choisit où regarder. Il suffit
  que cette règle finisse par couvrir le domaine.
- Une section écartée tôt, avec un modèle grossier, est rejugée quand le modèle s'améliore.

## 5. Les coûts (mesurés sur le run du 17/12, nouveau VPP, foil rigide)

| Opération | Temps |
|---|---|
| Un calcul au niveau bas (NPLLT × NeuralFoil) | 0,35 s |
| Un calcul au niveau haut (AVL × XFOIL) | environ 230 s |
| Une section résolue par le VPP sur le modèle | environ 6 s |
| Une section lointaine jugée par les codes au niveau bas (degré 4) | environ 45 s |
| Toute l'archive re-résolue en fin de run (225 sections) | environ 22 min |

Re-résoudre toute l'archive à chaque mise à jour coûterait environ 14 heures sur un run de 75 mises à jour : le coût
total est **quadratique** (l'archive grandit de 3 sections par mise à jour), d'où le recalcul tous les n pas. Variante
moins chère : reclasser toute l'archive par le ΔV, et ne re-résoudre que les premières.

## 6. Points ouverts

1. **Un seul classement pour trois familles (décidé le 18/12 : on réinjecte).** Les points calculés pour une
   section lointaine entrent dans le modèle, et son gain se lit sur le modèle mis à jour ; ne pas les réinjecter
   reviendrait à jeter des calculs. Rappel du problème : Le gain d'une proche vient du modèle multifidélité ; celui d'une
   lointaine vient du niveau bas seul, qui s'écarte du niveau haut de 0,02 kt en moyenne quadratique (résumé du run
   du 17/12), alors qu'on départage des sections à 0,01 kt près. Il faut une règle pour les mettre sur la même échelle :
   par exemple juger aussi la section en tête au niveau bas, ou réinjecter les points de la lointaine dans le modèle
   et lire son gain sur le modèle mis à jour.
2. **La règle qui désigne les lointaines.** Un critère de type EGO demande une incertitude sur la vitesse, à prendre
   aux attitudes d'équilibre de la section interrogée, pas à celles de la section en tête. En 10 dimensions, « loin »
   est immense : le critère doit tenir compte du coût, et le nombre de lointaines par mise à jour doit être borné.
3. **Le degré de la surface par les codes.** Au degré 4 (125 calculs), l'erreur d'interpolation sur le gain atteint
   0,005 kt (notebook `surface_par_section.ipynb`) ; au degré 6 (343 calculs, environ 2 min) elle tombe à 0,001 kt.
4. **La période n** de réévaluation de l'archive.
5. **Les échecs du code haut niveau** : une section dont la polaire échoue doit être traitée comme telle à l'étape 3
   (lot 4 du programme).
6. **La garantie d'exploration** : c'est un argument à écrire. Les résultats publiés (ci-dessous) supposent qu'une
   évaluation donne directement la valeur à optimiser et, pour certains, un modèle à paramètres fixes. Aucun ne couvre
   tel quel notre cas (deux niveaux de codes, vitesse reconstruite par un VPP, modèle réajusté).
7. **La FSI** : tout ce qui précède est pensé avec le foil rigide actuel.

## 7. Ordre de mise en œuvre proposé (un changement à la fois, chacun mesuré)

| Étape | Contenu | Mesure |
|---|---|---|
| 1 | ΔV au second ordre dans le criblage (U exact, H par différences du gradient exact) | `screening_error.py` : 23 % de fausses gagnantes le 17/12 |
| 2 | Archive et réévaluation tous les n pas | test à deux bassins (0 sur 3 aujourd'hui) |
| 3 | Lointaines jugées par les codes au niveau bas | test à deux bassins, coût en part du budget |
| 4 | Pas de gradient ajouté au tirage | gain par mise à jour |
| 5 | Classement unique et sélection finale multifidélité | run réel, jumeau numérique |

## 8. Références

Vérifiées pour leur existence et leur résumé seulement ; les hypothèses exactes des preuves restent à lire.

- E. Vazquez, J. Bect, *Convergence properties of the expected improvement algorithm with fixed mean and covariance
  functions*, Journal of Statistical Planning and Inference 140 (11), 2010 : la suite des points de l'amélioration
  espérée est dense dans le domaine, pour un modèle à paramètres fixes.
- A. D. Bull, *Convergence Rates of Efficient Global Optimization Algorithms*, JMLR 12, 2011 : avec des paramètres
  estimés, l'amélioration espérée peut ne jamais trouver l'optimum ; estimateurs qui rétablissent la convergence.
- N. Srinivas, A. Krause, S. Kakade, M. Seeger, *Gaussian Process Optimization in the Bandit Setting: No Regret and
  Experimental Design*, ICML 2010 : borne de regret pour la borne de confiance à poids croissant.
- V. Picheny, D. Ginsbourger, O. Roustant, R. Haftka, N.-H. Kim, *Adaptive Designs of Experiments for Accurate
  Approximation of a Target Region*, Journal of Mechanical Design, 2010 : variance intégrée pondérée par la région
  d'intérêt.
- J. Bect, D. Ginsbourger, L. Li, V. Picheny, E. Vazquez, *Sequential design of computer experiments for the estimation
  of a probability of failure*, Statistics and Computing 22 (3), 2012 : réduction d'incertitude pas à pas.
