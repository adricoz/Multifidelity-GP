# COSA, nouvelle boucle : le modèle de vitesse induit, l'exploration et le classement — note de référence

Note du 18/12/2026 (soir), qui remplace celle du matin. Elle est le texte de référence de la boucle v2
(`plan_boucle_v2.md`, lots D et E). Les preuves sont dans `verifications_boucle_cosa.ipynb`, partie D ; le code des
briques dans `cosa/src/section_speed.py` (testé, encore utilisé par rien). Rien de ceci n'est encore dans la boucle de
COSA. Chaque point est marqué **décidé**, **ouvert** ou **mesuré**.

## 1. Le problème

Deux audits (17/12 et 18/12) : COSA n'a aucune garantie d'explorer le domaine. Une section ne reçoit des calculs que si
elle entre dans les premières du criblage, et le criblage juge toutes les sections avec une formule locale, développée
autour de la titulaire. Deux pannes distinctes :

| Panne | Cause | Remède |
|---|---|---|
| La formule se trompe loin, alors que le modèle est bon | développement autour de la titulaire | juger chaque section à son propre équilibre |
| Le modèle lui-même est faux et sûr de lui | pas de données dans la région | y mettre des calculs de codes, forcés |

## 2. Ce qui est gardé (décidé)

- Le cœur de COSA est un **modèle des efforts** en (section, attitude) ; le VPP s'en sert. Ce n'est pas un EGO sur les
  sorties du VPP.
- La structure : **sélection, prédiction, calcul**. Tout sert un classement unique, qui décide quoi calculer et qui
  devient titulaire.
- Loin des données, **le modèle sert à choisir où regarder ; ce sont les codes qui jugent** : une section lointaine
  choisie est obligatoirement calculée, et ses calculs entrent dans le modèle (décidé le 18/12 : on réinjecte).
- Les sections déjà vues sont rejugées avec le modèle amélioré (lot B), sur les mêmes critères que les nouvelles.

## 3. Les mots, un à la fois

- **Section** $z$ : le profil, 10 scores d'ACP. **Attitude** $a$ : les trois angles du foil (cant, rake, yaw).
- **Efforts** $F(z, a)$ : les 6 coefficients du foil (Fx, Fy, Fz, Mx, My, Mz).
- **Modèle** : le co-krigeage, un modèle gaussien par effort et par niveau de code (niveau 1 : NPLLT × NeuralFoil ;
  niveau 2 : AVL × XFOIL). Il donne en tout point une **moyenne** et une **incertitude** (un écart-type). Le niveau que
  lit le VPP est le plus haut.
- **Condition** $c$ : un vent (angle TWA, force TWS), de poids $w_c$ dans le profil d'utilisation.
- **Équilibre** : pour une section et une condition, le VPP cherche la vitesse $V_c$ et l'attitude $a_c(z)$ où les
  forces s'équilibrent.
- **Sensibilités** $d_c(z) = \partial V_c / \partial F$ : de combien la vitesse change quand on change un effort à
  l'équilibre. Le nouveau VPP les donne exactement.

## 4. Le modèle de vitesse induit (décidé)

Le modèle des efforts, passé dans le VPP, donne un modèle de la vitesse sur l'espace des sections.

**Sa valeur.** $J(z) = \sum_c w_c V_c(z) / \sum_c w_c$, chaque $V_c$ résolu par le VPP sur la moyenne du modèle. Le
**gain** d'une section sur la titulaire $z_0$ est $G(z) = J(z) - J(z_0)$.

**Son incertitude, étape par étape.**
1. Le modèle se trompe d'une erreur $\varepsilon(z, a) = F(z, a) - \text{moyenne}(z, a)$, aléatoire et gaussienne
   pour le modèle.
2. Théorème des multiplicateurs (ou de l'enveloppe) : au premier ordre, l'erreur de vitesse ne dépend de $\varepsilon$
   **qu'à l'équilibre** : $\delta V_c = d_c(z) \cdot \varepsilon(z, a_c(z))$. Raison : si l'erreur est nulle à
   l'équilibre, l'ancien état vérifie encore toutes les équations ; quand une inconnue du VPP est libre (vrai
   maximum), sa pente compte aussi, mais seulement au second ordre.
3. L'erreur du gain est donc une **combinaison linéaire** de l'erreur du modèle en $2C$ points (la section et la
   titulaire, chacune à ses $C$ équilibres) :
   $$e(z) = \frac{\sum_c w_c\, [\,d_c(z) \cdot \varepsilon(z, a_c(z)) - d_c(z_0) \cdot \varepsilon(z_0, a_c(z_0))\,]}{\sum_c w_c}.$$
4. Une combinaison linéaire d'une variable gaussienne est gaussienne : sa variance se calcule **exactement** avec la
   covariance a posteriori du co-krigeage entre ces points (`gain_covariance`), toutes les paires de conditions et la
   paire (section, titulaire) gardées ; les 6 efforts sont des modèles indépendants, leurs variances s'ajoutent. On
   obtient aussi la covariance entre les gains de deux sections.

**Ce qui change par rapport à aujourd'hui.** COSA calcule cette variance (`gain_variance`) en prenant pour toutes les
sections **les attitudes et les sensibilités de la titulaire** : juste près d'elle, faux loin. La formule généralisée
redonne exactement l'ancienne quand on lui donne ces attitudes (test `test_section_speed.py`), et elle vaut 0 pour la
titulaire elle-même.

## 5. L'amélioration espérée (décidé, lot E)

Pour chaque section, $\mu$ = gain prédit, $\sigma$ = son écart-type. L'amélioration espérée est la moyenne de la partie
positive du gain :
$$EI(z) = \mu\, \Phi(\mu/\sigma) + \sigma\, \varphi(\mu/\sigma)$$
($\Phi$, $\varphi$ : répartition et densité de la loi normale ; $EI = \max(\mu, 0)$ si $\sigma = 0$). Elle est grande
si la section est **prometteuse** ($\mu$ grand) **ou incertaine** ($\sigma$ grand). C'est le critère d'un EGO, mais sur
le modèle de vitesse induit, avec une section évaluée par les codes et non par une mesure directe de la vitesse.

## 6. « Loin », avec la division par deux (définition décidée ; distance ouverte)

**Décidé le 18/12.** Une section est **lointaine** quand aucune section calculée ne se trouve à moins d'**une distance
de corrélation** du modèle. Quand il n'existe plus de section lointaine à cette échelle, la distance est **divisée
par 2** et on continue (`far_sections`).

**Quelle distance ? (ouvert)** Chaque effort et chaque niveau a ses longueurs de corrélation, une par dimension
(entrées ramenées à $[0, 1]$). La distance d'une section aux données est
$\sqrt{\sum_i (\Delta z_i / ((b_i - a_i)\, \ell_i))^2}$ vers la section calculée la plus proche. Candidates mesurées
sur le modèle du run `2026-12-18_1313_ref_1cond_free_nf100` (notebook, partie D) :

| Longueurs $\ell_i$ | Valeurs (boîte = 1) | Sections de la carte lointaines à l'échelle 1 |
|---|---|---|
| niveau haut entier, a priori, la plus courte des 6 efforts | 2,3 à 7,3 | 0 % (tout est « proche ») |
| correction du niveau haut $\delta_2$, la plus courte des 6 efforts | 0,44 à 0,75 | ≈ 20 % (vers les sections à données de niveau haut) |
| $\delta_2$, moyenne géométrique des 6 efforts | 0,64 à 1,19 | 0 % |
| $\delta_2$, moyenne pondérée par la part de chaque effort dans l'incertitude de la vitesse | 0,57 à 0,97 | 0 % |

Choix fait pour les mesures (proposé, **à valider**) : la correction $\delta_2$, la plus courte des 6 efforts, vers les
sections qui ont des données de niveau haut. Raisons : le niveau bas, très lisse (longueurs plus grandes que la boîte),
domine la mesure a priori et déclare tout proche, alors que 40 à 66 % de l'incertitude a posteriori du niveau haut est
portée par $\delta_2$ ; le minimum est prudent (aucun modèle d'effort n'extrapole). Les longueurs changent à chaque
réajustement des hyperparamètres.

## 7. Juger une section : le point fixe VPP ↔ codes (mesuré, lot A)

Évaluer une section, c'est calculer les codes **là où sa vitesse se joue** : résoudre le VPP sur le modèle, lancer les
codes aux attitudes d'équilibre, réinjecter, recommencer jusqu'à ce que l'équilibre ne bouge plus. Lot A : convergé
en 2 à 3 tours dans **46 cas sur 46**, à 0,0017 nd et 0,002° près de la référence des codes de degré 6, dans un régime
où les équations fixent l'équilibre (aucune inconnue libre rencontrée). La validation sur beaucoup plus de conditions,
bords compris, est le **lot G**. Point fixe ou surface complète pour la boucle : verdict du lot A favorable au point
fixe, choix **ouvert** jusqu'à décision.

## 8. Une itération de la nouvelle boucle (validé le 18/12 ; tout en option, l'ancienne boucle par défaut)

**Sans code (modèle seul).**

| Famille | Nombre | Estimation du gain |
|---|---|---|
| Proches | 128 points d'une suite de Sobol dans la zone de confiance (`sobol_sections` avec centre et rayon), plus 3 sur la pente du gain | formule ΔV |
| Lointaines | 64 parmi les sections lointaines (suite de Sobol reprise où elle s'était arrêtée) | VPP résolu sur le modèle, $\sigma$ à leur propre équilibre |
| Anciennes | toute l'archive | formule ΔV ; tous les 5 pas, les 3 meilleures re-résolues par le VPP |
| Titulaire | 1 | VPP résolu sur le modèle |

**Avec les codes.** 9 sections par itération, 6 proches et 3 lointaines, choisies dans chaque famille par l'EI ;
chacune calculée de la même façon (point fixe ou surface complète). **Comparaison** : après réinjection, ces 9
sections, la titulaire et les anciennes re-résolues sont comparées sur leur vitesse (VPP sur le modèle mis à jour) ; la
meilleure devient titulaire. **Enrichissement** : uniquement ces calculs, niveau choisi par le critère de mfego selon
le coût ; le nuage de 16 points tirés au hasard disparaît. La boucle ne s'arrête plus seule.

**Ouvert** : le critère exact du choix du niveau (réduction de la variance du gain pondérée sur les sections, divisée
par le coût : forme à écrire) ; la croissance du modèle (une centaine de points par section-itération sur 9
conditions) ; le partage proches / lointaines après mesure des coûts.

## 9. Ce qui est prouvé, mesuré, supposé

| Énoncé | Statut |
|---|---|
| La variance généralisée redonne l'ancienne aux attitudes de la titulaire, vaut 0 pour la titulaire, covariance symétrique positive | prouvé (algèbre) et testé |
| L'EI en forme fermée, juste à $\sigma = 0$ | testé contre une intégration numérique |
| Au premier ordre, l'erreur de vitesse ne dépend de l'erreur du modèle qu'à l'équilibre | mesuré, D1 **tenue** : 216 séries sur 216, erreur relative ≤ 0,5 % ; erreur nulle à l'équilibre → vitesse inchangée à 4e-11 nd près |
| $\sigma$ généralisé calibré, près et loin des données | mesuré, D2 **non tenue** : jamais trop petit (\|z\| ≤ 2 : 100 %), mais trop grand, ≈ 2 fois près des données, 1,3 à 1,4 fois loin (66 sections). La formule actuelle se trompe de 113 à 144 mnd sur le gain, contre 14 à 28 mnd |
| L'EI met en tête des sections vraiment bonnes | mesuré, D2b **tenue** (corrélation de rang 0,82 et 0,88) |
| La règle « loin + division par 2 » couvre le domaine | mesuré sur des distances, D3 **non tenue** au critère écrit : tient à $r$ = 1 et 1/2 (92 puis 1 755 sections ajoutées), échoue à 1/4 faute de candidates (2048) |
| Exploration de tout le domaine à budget infini | **supposé** : argument d'EGO (§ 10), non démontré pour notre cas |
| Le premier ordre suffit (équilibre peu déplacé par l'erreur du modèle) | supposé ; le biais du second ordre n'est pas dans $\sigma$ |
| Hyperparamètres du modèle fixes pendant l'argument | supposé ; faux dans la boucle (réajustements) |

## 10. Pourquoi l'exploration serait complète à la limite (argument, pas preuve)

Le même mécanisme qu'EGO : une région sans données garde un $\sigma$ grand, donc une EI positive ; une section calculée
voit son $\sigma$ tomber ; tôt ou tard la région vide a la plus grande EI et est choisie. Trois conditions, chacune à
vérifier : (1) $\sigma$ pris à l'équilibre propre de chaque section, sans s'effondrer loin des données (partie D2 : il
ne s'effondre pas, il est même trop grand) ;
(2) calculer une section fait vraiment tomber son $\sigma$, y compris entre niveaux (le critère finit par demander le
niveau haut) ; (3) le maximum est cherché sur tout le domaine admissible, de façon déterministe, et seule la limite de
budget arrête la boucle. **Indicateur** : la plus grande EI restante, affichée à chaque mise à jour ; petite, elle dit
« d'après le modèle, plus rien à gagner » — ce n'est pas une preuve.

## 11. Références et leurs limites

Vérifiées pour leur existence et leur résumé seulement ; les hypothèses exactes des preuves restent à lire. Aucune ne
couvre tel quel notre cas (deux niveaux de codes, vitesse reconstruite par un VPP, modèle réajusté).

- E. Vazquez, J. Bect, *Convergence properties of the expected improvement algorithm with fixed mean and covariance
  functions*, Journal of Statistical Planning and Inference 140 (11), 2010 : la suite des points de l'EI est dense
  dans le domaine, pour un modèle à paramètres fixes.
- A. D. Bull, *Convergence Rates of Efficient Global Optimization Algorithms*, JMLR 12, 2011 : avec des paramètres
  estimés, l'EI peut ne jamais trouver l'optimum ; estimateurs qui rétablissent la convergence.
- N. Srinivas, A. Krause, S. Kakade, M. Seeger, *Gaussian Process Optimization in the Bandit Setting: No Regret and
  Experimental Design*, ICML 2010 : borne de regret pour la borne de confiance à poids croissant.
- V. Picheny, D. Ginsbourger, O. Roustant, R. Haftka, N.-H. Kim, *Adaptive Designs of Experiments for Accurate
  Approximation of a Target Region*, Journal of Mechanical Design, 2010 : variance intégrée pondérée par la région
  d'intérêt (forme possible du critère du choix du niveau).
- J. Bect, D. Ginsbourger, L. Li, V. Picheny, E. Vazquez, *Sequential design of computer experiments for the estimation
  of a probability of failure*, Statistics and Computing 22 (3), 2012 : réduction d'incertitude pas à pas.
- Le plan cite aussi De Marchi et al. 2005 et Santin et Haasdonk 2017 (placement de points pour l'interpolation à
  noyau) : **non vérifiées** à ce jour.
