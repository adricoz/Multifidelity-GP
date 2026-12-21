# Choisir la section lointaine : ce que la littérature prouve (note du 21/12)

Théorie seule, pas de code. Termes : **EI** = amélioration espérée ; **maximiseur** = la section qui rend l'EI la plus
grande sur tout le domaine admissible ; **bassin** = ensemble des départs d'une recherche locale qui finissent au même
sommet ; **regret** = écart entre la meilleure vitesse trouvée et l'optimum.

## 1. Ce qui est établi (6 lignes)

1. Les preuves de convergence de l'EI supposent le **maximiseur exact** à chaque pas (Bull 2011 : « choisit x_{n+1}
   qui maximise l'EI », texte lu ; Astudillo-Frazier 2021, relevé local). Aucune preuve ne couvre un réservoir fixe de 64 points.
2. Calcul élémentaire (prouvable par nous) : N points tirés uniformément ratent une région de fraction p avec la
   probabilité (1−p)^N. Pour N = 64 : 0,73 (p = 0,5 %) à 0,99 (p = 0,01 %). Cela correspond aux 7 échecs sur 10 mesurés.
   Pour descendre à 5 % de ratés, il faut N ≈ 600 (p = 0,5 %) à 30 000 (p = 0,01 %).
3. Le seul résultat publié pour une maximisation **approchée** (Kim, Liu, Chen 2025) traite UCB et Thompson, pas l'EI.
   Il exige une grille qui **grandit** avec les itérations. Le surcoût de regret est en T^((d−1)/d), soit T^0,9 en 10 D.
4. L'EI s'annule **numériquement** sur la plus grande partie du domaine. Le problème s'aggrave avec la dimension et le
   nombre de contraintes. LogEI a les mêmes maximiseurs et se maximise bien mieux (Ament et al. 2023, résumé lu).
5. Les théorèmes sur l'EI Monte-Carlo (BoTorch) supposent une fonction extérieure **lipschitzienne**. Un équilibre à
   deux branches qui coexistent peut sauter d'une branche à l'autre : il ne l'est pas, sauf si la branche est fixée (point fixe).
6. Aucune source trouvée ne traite une fonction extérieure qui est un **équilibre implicite** lisant le modèle en un
   point qui dépend de la solution. Aucune ne mesure non plus la précision du premier ordre (méthode delta) *pour l'acquisition*.

## 2. Options pour « choisir la section lointaine »

Coût = nombre de résolutions d'équilibre (VPP sur le modèle) par itération. Une évaluation de l'EI au premier ordre = 1
résolution. En Monte-Carlo = N_MC résolutions sur des trajectoires tirées du GP.

| # | Définition | Source | Ce que la source prouve | Ce qui n'est PAS prouvé chez nous | À prouver / mesurer nous-mêmes | Coût / itér. |
|---|---|---|---|---|---|---|
| 0 (actuel) | max de l'EI sur 64 points de Sobol | aucune | rien | tout | déjà mesuré : 7 échecs sur 10 ; (1−p)^N l'explique | 64 |
| L1 | Maximisation globale **déterministe** de l'EI par DIRECT (on découpe des rectangles et on raffine ceux qui peuvent contenir le maximum, pour toutes les constantes de Lipschitz possibles) ; un point infaisable reçoit une valeur artificielle | Jones, Perttunen, Stuckman 1993 ; Finkel, Kelley 2004 | à la limite, les points remplissent le domaine (grille dense), donc on atteint le max global d'une EI continue ; si f est lipschitzienne, ses points d'accumulation sont stationnaires au sens de Clarke, y compris avec des contraintes générales | vitesse à budget fini en 10 D ; continuité de l'EI quand l'équilibre change de branche ; domaine admissible = 2 % de la boîte | sur le banc, rapport η = EI(choisie)/EI(max de référence) en fonction du nombre d'évaluations ; critère écrit d'avance (η ≥ 0,9 sur 10 graines) | 10³–10⁴ (à mesurer) |
| L2 | **Multi-départ local** : N montées quasi-Newton (L-BFGS-B) sur l'EI (ou LogEI), gradients exacts par différentiation de l'équilibre | Kim, Choi 2020 ; usage standard (Balandat et al. 2020) | avec N départs **indépendants**, la probabilité de rater le maximiseur global vaut (1−β)^N, où β est la probabilité qu'un départ tombe dans son bassin (Lemme 9, Th. 2 lus) | β inconnu ; des départs Sobol déterministes ne sont pas indépendants ; le théorème SAA de BoTorch porte sur le maximiseur global de l'approximation, pas sur la recherche locale | estimer β sur le banc (beaucoup de départs) puis prendre N = ln δ / ln(1−β) ; mesurer η comme en L1 | N × (20–100) + gradients |
| L3 | **Séparation et évaluation** (branch-and-bound) : borne haute de l'EI sur une boîte, à partir d'une borne basse de la moyenne et d'une borne haute de l'écart-type (l'EI croît avec les deux) | Jones, Schonlau, Welch 1998 (§ 4 lu) | maximum exact de l'EI à une tolérance près pour un GP direct ; les auteurs ont dû tronquer l'arbre (50 nœuds, 500 itér.) dès la dimension 6, sans garantie | borner la vitesse issue d'un équilibre sur une boîte : pas de méthode publiée trouvée ; la convergence d'EGO reste chez eux une **conjecture** | une borne d'intervalle de l'équilibre (travail de recherche) | inconnu, probablement prohibitif en 10 D |
| L4 | **Point admissible le plus éloigné** des sections calculées (option X2 de propositions_lundi.md) | Gonzalez 1985 (déjà au relevé) | le plus grand trou tend vers 0 et vaut au plus 2 fois l'optimal | ne cherche pas le maximiseur de l'EI : c'est une garantie d'exploration, pas de sommet | courbe trou/nombre de sections contre la borne (déjà planifiée) | ~0 (distances seules) |

**Écartées par l'exigence :** l'option 0 (tirage, aucune garantie). La grille aléatoire croissante de Kim-Liu-Chen l'est
aussi : tirage, et preuve pour UCB/TS seulement. **Combinables :** L1 ou L2 choisit *où* ; le critère maximisé peut être
l'EI au premier ordre, LogEI ou l'EI Monte-Carlo (§ 3). L4 se combine avec n'importe laquelle.

**Mesure peu coûteuse à faire avant toute option :** recalculer l'EI lointaine en log (formule stable). On saura alors si
les « 0 exacts » viennent d'un dépassement de capacité numérique ou d'un modèle trop sûr de lui.

## 3. EI composée, plusieurs régions, surconfiance (5 lignes chacune)

**EI sans linéarisation.** EI-CF (Astudillo-Frazier 2019, relevé) : on tire des échantillons du GP, on applique la fonction
extérieure, puis on fait la moyenne. On optimise à échantillons de base figés (SAA). Théorème (Balandat et al. 2020, énoncé lu) :
domaine compact, moyenne et covariance C¹, fonction extérieure lipschitzienne. Alors la valeur optimale et le maximiseur
de la SAA convergent presque sûrement, avec une vitesse exponentielle sous des conditions de moments. Chez nous,
l'équilibre lit les efforts en une attitude a* qui dépend du tirage. Il faut donc des **trajectoires** évaluables partout :
c'est l'échantillonnage par chemins (Wilson et al. 2020, résumé lu ; bornes d'erreur non lues). Couvre seulement si la
branche d'équilibre est unique et le jacobien de G inversible. Premier ordre : déjà au relevé (BOIS, Marque-Pucheu 2019) ;
rien de neuf trouvé.

**Plusieurs régions.** TuRBO entretient plusieurs modèles locaux et répartit les calculs par bandit, sans théorème
(Eriksson 2019, résumé). La montée locale de type GIBO converge vers un **point stationnaire** en O(d/n). Hypothèses :
f dans un RKHS, noyau C⁴ connu, sans bruit (Wu et al. 2023, théorème lu dans sa reformulation). Ce n'est pas une garantie
de sommet global. Portefeuille GP-Hedge : borne annoncée dans le résumé, énoncé **non vérifié**. TREGO est au relevé.

**Surconfiance, hyperparamètres réestimés.** Capone et al. 2022 : région de confiance sur les hyperparamètres, d'où une
borne d'erreur uniforme sans bornes a priori (résumé seul). Ziomek et al. : plusieurs longueurs de corrélation en
parallèle, regret à log g(T) de l'oracle, pour GP-UCB sur une observation directe (résumé). Fiedler et al. 2021 : bornes
rigoureuses, dégradation douce sous certaines erreurs de modèle (résumé). **Aucune ne couvre** l'EI d'une vitesse
reconstruite par un équilibre.

## 4. Les nombres de la recherche : ce que les mathématiques fixent

Cadre décidé : un seul critère, l'EI de la vitesse, maximisé sur tout le domaine admissible, plus la règle du point le plus
éloigné (L4). **q-EI** = EI d'un lot de q sections, E[max_i (V(z_i) − V*)⁺] (Ginsbourger et al. 2010, déf. lue).

| Nombre | Ce que disent les sources | Verdict |
|---|---|---|
| (a) q, sections par itération | Ajouter un point ne fait jamais baisser q-EI (c'est un max sur un ensemble plus grand ; immédiat). Aucun résultat ne donne un q optimal. | fixé par les ressources de calcul parallèle, pas par un résultat |
| (b) choix conjoint des q sections | Une seule formule : q-EI. Forme exacte pour q = 2, estimateur Monte-Carlo convergent (théorème central limite) au-delà (Ginsbourger et al. 2010, lu). Formule close pour q ≲ 10 (Chevalier, Ginsbourger 2013, résumé HAL). q-EI est **sous-modulaire, monotone, normalisée**. L'ajout glouton (chaque point maximise q-EI du lot augmenté) atteint donc au moins (1 − 1/e) du meilleur lot (Wilson et al. 2018, § 3.2 et annexe A.3, preuve lue). Hypothèses : ensemble de candidats **fini** (note 3), maximisation exacte à chaque ajout. Kriging Believer et Constant Liar sont déclarés **heuristiques** par leurs auteurs. Le « mensonge » L se choisit à la main (min, moyenne, max). | glouton sur q-EI : fixé par un résultat (sous ces 2 hypothèses). KB/CL : écartés par l'exigence (nombre L à la main, aucune preuve) |
| (c) part des points les plus éloignés | Bull 2011, Th. 5 (lu) : pour **tout** ε ∈ ]0, 1[, la stratégie EI-ε a la vitesse quasi optimale ; ε = 1 est exclu ; ε « doit être calibré ». Mais son pas d'exploration est un tirage uniforme, pas le point le plus éloigné : le transfert reste à prouver. Piste : sa preuve repose sur des points quasi uniformes, ce que la règle de Gonzalez donne sans hasard. Garantie à la limite : il suffit d'une infinité de pas « plus éloigné ». Les points ainsi choisis restent séparés d'au moins le trou final, même si d'autres points s'intercalent. La borne « 2 fois l'optimal » vaut donc pour leur nombre m (argument de Gonzalez, à rédiger par nous). Exploration déclenchée par un seuil de l'EI : rien trouvé avec preuve. Calendrier décroissant pour l'EI : rien trouvé. | toute valeur positive donne la garantie, aucune n'est optimale d'après les sources |
| (d) arrêt du maximiseur | DIRECT : rien trouvé qui fixe la tolérance pour une acquisition. Seule condition publiée : l'inexactitude cumulée Σ(1 − η_t) doit croître moins vite que T (Kim, Liu, Chen 2025), pour UCB/TS seulement. Le branch-and-bound donne une tolérance **certifiée**, pour un GP direct seulement (§ 2, L3). Arrêt d'EGO : max EI < 1 % de la meilleure valeur (Jones et al. 1998, lu), choisi sans preuve. | rien trouvé pour l'EI (toute suite 1 − η_t → 0 suffit pour UCB/TS) |

Point pour notre cas : q-EI exige la covariance **entre** les vitesses de deux sections candidates. Au premier ordre, c'est
d_iᵀ Σ_ij d_j. Le code actuel ne calcule que la variance d'une section. La sous-modularité vaut pour toute loi a priori
fixée (Monte-Carlo ou gaussienne jointe), elle couvre donc l'EI de la vitesse sous les 2 hypothèses de (b).
Chen, Mak, Wu (EI hiérarchique) annoncent une convergence globale avec exploration intégrée au critère (résumé seul ;
hypothèses et lieu de publication **non vérifiés**).

## 5. Références vérifiées (page éditeur / arXiv)

1. D. R. Jones, M. Schonlau, W. J. Welch, *Efficient global optimization of expensive black-box functions*, J. Global Optim. 13:455-492, 1998, doi:10.1023/A:1008306431147. Lu : § branch-and-bound, Hartman 6, Conjecture 1.
2. D. R. Jones, C. D. Perttunen, B. E. Stuckman, *Lipschitzian optimization without the Lipschitz constant*, JOTA 79(1):157-181, 1993, doi:10.1007/BF00941892. Notice seule ; la densité est lue chez [3].
3. D. E. Finkel, C. T. Kelley, *Convergence analysis of the DIRECT algorithm*, prépublication Optimization Online, 2004 (optimization-online.org/wp-content/uploads/2004/08/934.pdf). Lu : introduction, Th. 3.1 et 3.3, § 2.2 contraintes. Version revue non vérifiée.
4. J. Kim, S. Choi, *On local optimizers of acquisition functions in Bayesian optimization*, ECML-PKDD 2020, arXiv:1901.08350. Lu : Th. 1-2, Lemme 9.
5. H. Kim, C. Liu, Y. Chen, *Bayesian optimization with inexact acquisition: is random grid search sufficient?*, UAI 2025, PMLR 286, arXiv:2506.11831. Lu : définitions, hypothèses, bornes (version HTML).
6. M. Balandat et al., *BoTorch: a framework for efficient Monte-Carlo Bayesian optimization*, NeurIPS 2020, arXiv:1910.06403. Lu : Th. 1 et annexe D.1-D.2 ; D.3 (QMC) non lu.
7. S. Ament, S. Daulton, D. Eriksson, M. Balandat, E. Bakshy, *Unexpected improvements to expected improvement for Bayesian optimization*, NeurIPS 2023, arXiv:2310.20708. Résumé.
8. J. T. Wilson, F. Hutter, M. P. Deisenroth, *Maximizing acquisition functions for Bayesian optimization*, NeurIPS 2018, arXiv:1805.10196. Résumé.
9. J. T. Wilson, V. Borovitskiy, A. Terenin, P. Mostowsky, M. P. Deisenroth, *Efficiently sampling functions from Gaussian process posteriors*, ICML 2020, arXiv:2002.09309. Résumé.
10. A. D. Bull, *Convergence rates of efficient global optimization algorithms*, JMLR 12:2879-2904, 2011, arXiv:1101.3501. Lu : définition de la stratégie EI (maximiseur exact).
11. K. Wu, K. Kim, R. Garnett, J. Gardner, *The behavior and convergence of local Bayesian optimization*, NeurIPS 2023, arXiv:2305.15572. Th. 1-2 et hypothèses (via la version HTML).
12. D. Eriksson, M. Pearce, J. R. Gardner, R. Turner, M. Poloczek, *Scalable global optimization via local Bayesian optimization*, NeurIPS 2019, arXiv:1910.01739. Résumé.
13. E. Brochu, M. W. Hoffman, N. de Freitas, *Portfolio allocation for Bayesian optimization*, arXiv:1009.5419, 2011. Résumé ; lieu de publication non vérifié.
14. A. Capone, A. Lederer, S. Hirche, *Gaussian process uniform error bounds with unknown hyperparameters for safety-critical applications*, ICML 2022, PMLR 162, arXiv:2109.02606. Résumé.
15. J. Ziomek, M. Adachi, M. A. Osborne, *Bayesian optimisation with unknown hyperparameters: regret bounds logarithmically closer to optimal*, arXiv:2410.10384, 2024. Résumé ; lieu de publication non vérifié.
16. C. Fiedler, C. W. Scherer, S. Trimpe, *Practical and rigorous uncertainty bounds for Gaussian process regression*, AAAI 2021, 35(8):7439-7447, doi:10.1609/aaai.v35i8.16912, arXiv:2105.02796. Résumé.
17. D. Ginsbourger, R. Le Riche, L. Carraro, *Kriging is well-suited to parallelize optimization*, in Tenne, Goh (dir.), Computational Intelligence in Expensive Optimization Problems, Springer, ALO vol. 2, 2010, doi:10.1007/978-3-642-10701-6_6 (DOI lu dans l'URL éditeur). Texte lu (copie ouverte) : définition de q-EI, § 3.2, § 4.2.
18. C. Chevalier, D. Ginsbourger, *Fast computation of the multi-points expected improvement with applications in batch selection*, LION 7, 2013, p. 59-69, HAL hal-00732512. Résumé seulement (via le moteur de recherche, page HAL bloquée) ; DOI non vérifié.
19. Z. Chen, S. Mak, C. F. J. Wu, *A hierarchical expected improvement method for Bayesian optimization*, arXiv:1911.07285. Résumé ; lieu de publication non vérifié.

(Bull 2011 [10] : définition 4 et théorème 5 lus. Jones et al. 1998 [1] : règle d'arrêt lue. Wilson et al. 2018 [8] : § 3.2 et annexe A.3 lus.)

Déjà au relevé local, non refaits : Astudillo-Frazier 2019/2021, Vazquez-Bect 2010, Wang-de Freitas 2014, Gonzalez
1985, Santin-Haasdonk 2017, TREGO, BOIS, Marque-Pucheu 2019. **Non vérifié** : que la preuve de Vazquez-Bect suppose le
maximiseur exact (texte non relu).
