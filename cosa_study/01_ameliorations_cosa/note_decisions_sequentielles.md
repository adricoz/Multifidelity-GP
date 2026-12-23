# Décider plus souvent : lot glouton et mise à jour asynchrone (note du 23/12)

Théorie seule, pas de code. Termes :
- **lot** : les 9 sections choisies à une itération (6 proches, 3 lointaines) ;
- **en cours** : section dont les calculs de code sont lancés mais pas finis ;
- **croyance** (« kriging believer ») : on conditionne le modèle sur un point en cours comme s'il était calculé, avec pour
  valeur sa moyenne prédite ;
- **mensonge constant** (« constant liar ») : idem, avec une valeur L fixée à la main ;
- **fantaisie** : valeur tirée au hasard dans la loi prédite d'un point en cours ;
- **regret** : écart entre l'optimum et ce que l'algorithme a trouvé ;
- **UCB** : critère μ + β^½ σ ; **TS** (Thompson) : on tire une fonction dans la loi a posteriori et on prend son maximum.

## 0. Ce que fait la boucle aujourd'hui (code lu : `loop_v2.py`, `section_speed.py`, `point_fixe.py`)

1. Les 9 sections sont les 6 + 3 plus grandes EI calculées sur **le même** état du modèle (étape 5). Rien ne les empêche
   d'être redondantes.
2. Les points fixes des 9 sections tournent côte à côte (`run_fixed_points`). À chaque tour, les calculs d'un niveau
   partent ensemble, puis ceux du niveau suivant. Chaque tour attend donc le calcul le plus lent de chaque niveau.
3. Le modèle reçoit les vraies valeurs à chaque tour, mais on ne choisit une nouvelle section qu'une fois par itération.
4. La croyance est **déjà codée** : `sequential_design.append_observations`. Elle prolonge le facteur de Cholesky et
   prouve dans sa docstring que la moyenne a posteriori ne change pas (α' = (α, 0)). L'ancienne boucle (v1) s'en sert
   entre deux choix d'un lot (`vpp_optimize`, docstring et ligne `believe`).

## 1. Ce que la littérature prouve

| Source | Méthode | Ce qui est prouvé (où) | Hypothèses | Transfert chez nous |
|---|---|---|---|---|
| Ginsbourger, Le Riche, Carraro 2010 | croyance (KB) et mensonge constant (CL), ajout glouton | **rien** : les auteurs les appellent des « heuristic strategies » (§ 4.2, Alg. 1 et 2). KB peut « rester piégé » dans une région non optimale (§ 4.2.1). Sur Branin, CL[min(Y)] fait le mieux (§ 4.3), un seul cas test. | modèle mis à jour « without hyperparameter re-estimation » (§ 4.2.2) | KB = exactement notre croyance (§ 2). CL : pas de transposition directe (§ 2-ii) |
| Wilson, Hutter, Deisenroth 2018 | glouton sur q-EI | q-EI est sous-modulaire ; le glouton atteint au moins (1 − 1/e) du meilleur lot (§ 3.2, preuve dans le texte, normalisation en annexe A.3) | ensemble de candidats **fini** (note 3) ; pas glouton exact ; valeurs bornées inférieurement | le réservoir est fini (64 lointaines, 128 proches) : l'hypothèse tient. KB n'est **pas** ce glouton (une seule fantaisie, à la moyenne) : la borne ne couvre pas KB |
| Wu, Frazier 2016 | q-KG | « by construction », le lot est Bayes-optimal à un pas, avec bruit (déf. 4.1-4.2) | une seule décision restante | gère l'information partielle. Mais il demande la moyenne après fantaisie, donc une résolution VPP par fantaisie et par candidat (§ 2-ii) |
| Desautels, Krause, Burdick 2014 | GP-BUCB : UCB + observations imaginées = moyenne | la moyenne reste « precisely » la même, la variance baisse (§ 4, éq. 7-8). Th. 2 : P{R_T ≤ √(C₁ T e^{2C} β_T γ_T) + 2} ≥ 1 − δ, soit e^C fois la borne séquentielle. Th. 5 : après une initialisation par réduction de variance, facteur constant indépendant de B. **Même théorème pour le cas retardé/asynchrone** : file d'au plus B − 1 en cours (§ 3.1). GP-AUCB arrête le lot quand l'information imaginée dépasse C. | f tirée du GP supposé (noyau **connu**), k(x,x) ≤ 1, bruit gaussien i.i.d. (cas 1-2) ; argmax **exact** de l'UCB ; borne C de l'éq. 10 | non : critère UCB et pas EI, objectif observé directement. La structure (moyenne figée, variance conditionnée) est la nôtre |
| Contal et al. 2013 | GP-UCB-PE : 1er point UCB, les autres maximisent la variance mise à jour | le choix glouton utilise « the posterior variance does not depend on the values » (éq. 9). Th. 1 : borne de regret du lot, gain de l'ordre de √K à nombre d'itérations égal (résumé) | f ~ GP(0, k) connu, k ≤ 1 | non (UCB, objectif observé directement) |
| Snoek, Larochelle, Adams 2012 | en cours intégrés par Monte-Carlo | rien de prouvé. Éq. 7 : EI moyennée sur la loi gaussienne jointe des J en cours (§ 3.3). En parallèle, meilleur résultat « in significantly less time » (§ 4, LDA). | hyperparamètres intégrés par MCMC | idée transposable, mais chaque fantaisie change la moyenne (§ 2-ii) |
| Kandasamy et al. 2018 | TS asynchrone (asyTS), **sans** traitement des en-cours | Th. 1 (énoncé informel, § 3) : à nombre d'évaluations n égal, le séquentiel a la meilleure borne ; synchrone et asynchrone ont un facteur ξ_M en plus, et « synTS will outperform asyTS » en nombre d'évaluations. Th. 3 : à **temps** égal, durées aléatoires (uniforme, demi-normale, exponentielle) : n_seq ≤ n_syn ≤ n_asy, et la borne d'asyTS est la meilleure | f ~ GP(0, κ) connu ; énoncés formels en annexe (non lus) | non (objectif observé directement). L'argument « ouvriers inoccupés » se transpose, mais il faut le mesurer chez nous (§ 4) |
| Alvi et al. 2019 | asynchrone, pénalisation locale | empirique seulement (§ 6.2). À temps égal, l'asynchrone fait plus d'évaluations. À nombre égal, il est souvent au moins aussi bon pour la pénalisation, effet « less evident » pour TS et KB | hyperparamètres au maximum de vraisemblance ; durées simulées (demi-normale) | indication seulement |
| Takeno et al. 2020 | MF-MES asynchrone (multi-fidélité) | critère (x, m) = I(f*; f_x^(m) \| D_t, f_Q) / coût(m), espérance prise sur les en-cours f_Q (§ 3.2, éq. 7-8). Se ramène à une intégrale de dimension ≤ 2. « queries naturally occur asynchronously » en multi-fidélité. Pas de borne de regret trouvée pour la version parallèle. | GP multi-fidélité | même structure que notre règle de niveau (réduction / coût), ici conditionnée sur les en-cours |
| Folch et al. 2023 | multi-fidélité + lots asynchrones | empirique. On choisit x au niveau haut (critère pénalisé ou fantaisies, éq. 20), **puis** le niveau (seuil éq. 21, ou MF-MES par coût, espérance sur les en-cours, éq. 22). Croyance à la moyenne : succès empirique « restricted to » UCB, « may not work as well » avec d'autres critères (§ 4.2.2). | hyperparamètres appris (§ 5.3, conseils heuristiques) | c'est **notre** schéma (section par EI, puis niveau par réduction/coût). Aucune garantie |
| Wu, Toscano-Palmerin, Frazier, Wilson 2019 | taKG multi-fidélité, en lot | lot « naturally » par q-KG (§ 2.7). Th. 1-2 : gradient stochastique du critère et sa convergence, **pas** de regret | — | rien de garanti pour lot + multi-fidélité |

**Bilan.** Toutes les bornes de regret en lot ou asynchrone portent sur **UCB ou TS** : Desautels, Contal, Kandasamy.
Elles supposent l'objectif observé directement, sous un noyau connu. Pour un lot d'EI, le seul résultat est la borne
(1 − 1/e) du glouton sur q-EI. C'est une propriété de fonction d'ensemble, pas un regret. En multi-fidélité, aucune
garantie trouvée en lot ou en asynchrone.

## 2. Les formules chez nous

Notations de `gain_covariance` : K = 6 modèles d'effort indépendants (indice k). Σ_kⁿ(·,·) est la covariance a
posteriori du modèle k avec les n données (`joint_posterior_covariance`, bruit compris). Pour un candidat i, on empile
les points e_i = {(z_i, a_ic)} ∪ {(z₀, a₀c)}, c ∈ C_i (conditions résolues pour les deux), au niveau L. Les coefficients
sont c_ik = [b_ik ; −b₀k], avec b_ick = w_c d_ick / Σ_c w_c. Alors

  Var_n(G_i) = Σ_k c_ikᵀ Σ_kⁿ(e_i, e_i) c_ik.

Candidats proches (formule aux attitudes de la titulaire, `vpp_optimize.gain_variance`) : même formule avec a_ic = a₀c et d_i = d₀.

**(i) Une section s choisie au niveau l_s.** Ses calculs prévus sont P_s = {(z_s, a_sc, j) : c ∈ ok_s, j = 1..l_s},
soit n_s = l_s·|ok_s| points (niveaux emboîtés). On pose S_k = Σ_kⁿ(P_s, P_s) + N_k (N_k : bruit diagonal par niveau)
et v_ik = Σ_kⁿ(P_s, e_i) c_ik. Le conditionnement gaussien exact donne

  Var_{n|s}(G_i) = Var_n(G_i) − Σ_k v_ikᵀ S_k⁻¹ v_ik,   Cov_{n|s}(G_i, G_j) = Cov_n(G_i, G_j) − Σ_k v_ikᵀ S_k⁻¹ v_jk.

Pour i = s, c'est **exactement** la réduction que calcule déjà `level_ratios` (mêmes lignes : `v = c @ jpc(x_e, p)`,
`s = jpc(p, p) + noise`). Le lot glouton demande seulement de l'appliquer aux **autres** candidats. Après s₁, …, s_j,
même formule avec P = P_{s₁} ∪ … ∪ P_{s_j}, ou par mises à jour successives de rang n_s. Cela équivaut à
`append_observations` sur P puis `gain_covariance`. La règle de niveau des sections suivantes se calcule sur la
covariance conditionnée Σ^{n|P}.

Le terme de la section de référence z₀ (−b₀) est commun à tous les gains. Une section choisie près de z₀ réduit donc
σ pour **tous** les candidats.

**(ii) La moyenne.**
- *Croyance (KB, GP-BUCB, fantaisie unique chez Folch)* : la moyenne des efforts ne change nulle part. Le VPP résolu
  sur cette moyenne ne change donc pas non plus : μ_i, a_i, d_i restent les mêmes et **aucune résolution VPP n'est à
  refaire**. Seul σ_i baisse. Comme ∂EI/∂σ = φ(μ/σ) > 0, l'EI des candidats corrélés à s baisse : c'est la
  « répulsion ».
  Attention : σ_s ne tombe pas à 0 (bruit, l_s < L, premier ordre). Il faut donc **exclure explicitement** les
  sections déjà choisies.
  Variante « KB du livre » : la valeur crue entre dans Y, donc la meilleure valeur devient max(0, μ_s). Chez nous,
  cela revient à calculer l'EI de G_i − max(0, max_s μ_s).
- *Mensonge constant* : la valeur L est un scalaire de l'objectif. Chez nous on observe 6 efforts × C attitudes ×
  l_s niveaux. Un « mensonge sur la vitesse » n'a pas d'équivalent direct en efforts. Tout mensonge sur les efforts
  change la moyenne et oblige à refaire le VPP de tous les candidats.
- *Fantaisies Monte-Carlo (Snoek éq. 7, glouton q-EI incrémental, Takeno, Folch éq. 22)* : chaque tirage change la
  moyenne. Coût : (taille du réservoir) × (nombre de tirages) résolutions VPP par choix.
  Exception : q-EI = E[max_i (G_i)⁺], calculé directement sur la loi gaussienne jointe des gains au premier ordre
  (covariance pleine, `gain_covariance(full=True)` existe). Il ne demande **aucune** fantaisie ni résolution VPP.

**(iii) Asynchrone.** À l'instant t, on a les données réelles D_t et l'ensemble Q des sections en cours. Pour chacune,
on prend les points du **tour en cours** de son point fixe (leurs attitudes sont connues au lancement du tour). Pour
choisir une section dès qu'un ouvrier se libère :
- μ_i, a_i, d_i : VPP sur la moyenne du modèle conditionné sur D_t seul (la croyance ne change pas la moyenne) ;
- σ_i : formule (i) avec P = ∪_{q∈Q} P_q ;
- niveau : `level_ratios` sur la covariance conditionnée sur D_t ∪ P_Q. C'est l'analogue du critère de Takeno
  (éq. 7), à une différence près : chez nous la variance ne dépend pas des valeurs, donc l'espérance sur f_Q est triviale.

À la fin d'un tour (ou d'un point fixe, à décider), les vraies valeurs entrent. La moyenne change, donc il faut refaire
la résolution VPP de la titulaire et des réservoirs, puis la comparaison (étape 7). Quand un calcul échoue, on retire ses
points de P_Q (reconditionnement exact).

**(iv) Coût algébrique** (par modèle k ; N points de données, quelques milliers ; n candidats ; C conditions) :
- déjà payé à chaque itération : `gain_covariance` coûte O(N² n C), à cause du blanchiment W(X) = L⁻¹ c(D, X).
  La variable locale `g` contient déjà, pour chaque candidat, g_ik = W(X_i) b_ik − W(X₀) b₀k (N valeurs).
- un choix glouton : Σⁿ(P_s, e_i) c_ik = prior(P_s, e_i) c_ik − W(P_s)ᵀ g_ik.
  W(P_s) coûte O(N² n_s) et `level_ratios` le calcule déjà. Le reste coûte O(N n n_s) + O(n C n_s) + O(n_s³).
  Pour les 8 choix après le premier : ≈ 8 l_s / n d'un appel à `gain_covariance`, soit l_s/8 (lointain, n = 64) ou
  l_s/16 (proche, n = 128), et **0 résolution VPP**. Il faut que `gain_covariance` rende `g` (mémoire N·n·K, environ
  30 Mo pour N = 3400).
- q-EI (option O2) : covariance pleine n × n des gains, O(n² C²) en plus, puis tirages gaussiens. Toujours 0 VPP.
- asynchrone : à chaque fin de section, un conditionnement sur les vraies valeurs, puis 1 + n_lointain + (n_proches
  retenues) résolutions VPP et un `gain_covariance`. Par équivalent-itération, c'est jusqu'à 9 fois le coût actuel
  du critère. Ce coût se mesure dans les enregistrements existants (`times` : vpp, criteria, model_fit, codes).

## 3. Ce que la littérature ne couvre pas chez nous

| Point | Garantie publiée cassée ? |
|---|---|
| **Variance propagée au premier ordre.** G est une fonctionnelle non linéaire du GP (un équilibre). La croyance est exacte pour le G **linéarisé** en (a_i, d_i) fixés. Quand les vraies valeurs arrivent, a_i, d_i et μ_i bougent. Donc « la variance ne dépend pas des valeurs » est **faux** pour G au-delà du premier ordre. | aucune garantie ne s'appliquait : toutes supposent l'objectif = le GP observé avec bruit. Non prouvé. La borne (1 − 1/e) reste vraie pour la loi gaussienne utilisée, qui n'est qu'approchée. |
| **Attitudes des calculs inconnues avant la fin du point fixe.** P_s est fait des attitudes du tour 0. Or le tour 0 calcule **exactement** ces points (`FixedPoint` : tour 0 aux attitudes résolues sur le modèle courant). Les tours suivants ajoutent des points. Avec des hyperparamètres fixés, conditionner sur un sur-ensemble ne fait jamais monter la variance d'une fonctionnelle linéaire (on retranche un terme ≥ 0). | rien dans la littérature, mais facile à prouver par nous : sans échec, σ crue est une **borne haute** de σ après le point fixe (même linéarisation). La croyance est prudente. |
| **Calcul qui échoue** (sonde ratée). On observe moins de points que prévu, donc la σ crue est trop petite pour les candidats corrélés. | Desautels suppose que toute observation finit par arriver (retards, pas de pertes). Rien trouvé. Remède exact : retirer les points de l'échec dès qu'il est connu. |
| **Hyperparamètres réestimés en cours de route.** | Desautels, Contal, Kandasamy : noyau connu ; KB : « without re-estimation ». Snoek (MCMC), Alvi (vraisemblance), Folch (appris) : empirique seulement. Dans un lot synchrone il n'y a pas de réestimation entre deux choix. En asynchrone, il faut reconditionner les en-cours sous les nouveaux hyperparamètres (une factorisation). Non prouvé. |
| **Multi-fidélité, niveaux emboîtés.** | aucune borne trouvée en lot ou en asynchrone (Takeno, Folch, Wu 2019). |
| **EI et pas UCB ; référence z₀ aléatoire** (le gain soustrait l'erreur de la titulaire) ; deux linéarisations différentes pour proches et lointaines. | les regrets publiés portent sur UCB/TS. Le KB du livre a une meilleure valeur déterministe min(Y). La covariance jointe proches × lointaines n'est pas calculée par un seul appel. Non couvert. |

## 4. Options à décider (aucune n'est décidée)

| # | Variante | Ce qu'elle promet | Comment la mesurer sur le vrai problème |
|---|---|---|---|
| O0 | actuel : 9 EI sur le même état | — | référence |
| O1 | **lot glouton par croyance** : référence z₀ fixe, sections choisies exclues, niveau choisi sur la covariance conditionnée. Proches puis lointaines, ou entrelacées : à choisir. | lots moins redondants, coût ≈ 0 (pas de VPP). Ne change **pas** le nombre de mises à jour du modèle. Aucune garantie (heuristique chez ses auteurs). | *avant tout run* : corrélation moyenne des erreurs de gain des 9 sections choisies (`gain_covariance(full=True)`), sur des états de modèle sauvegardés si on en a. Si elle est faible, O1 n'apporte presque rien. *Ensuite* : dispersion de `predicted_minus_seen` dans un lot, part des lots où les 9 déçoivent ensemble, vitesse de la titulaire en fonction du temps de code, sur plusieurs graines, critère écrit d'avance. |
| O1b | O1 avec la « KB du livre » (référence max(0, μ_s)) | lot plus exploratoire quand une section est prédite meilleure | idem O1 |
| O2 | **glouton sur q-EI** (loi gaussienne jointe des gains, tirages figés) sur le réservoir fini | au moins (1 − 1/e) du meilleur lot **du réservoir** pour q-EI (Wilson 2018). La moyenne sur tirages figés reste sous-modulaire. 0 VPP. | q-EI du lot choisi contre O0 et O1 (même estimateur) ; puis comme O1 |
| O3 | **asynchrone** : une section nouvelle dès qu'un ouvrier se libère, en-cours traités par croyance (O1). Granularité : fin de point fixe ou fin de tour. | jusqu'à environ 9 fois plus de mises à jour du modèle, plus d'ouvriers inoccupés. Kandasamy (Th. 3, pour TS) et Alvi (empirique) : gain à **temps** égal, pas à nombre d'évaluations égal. | *avant tout run, sur les enregistrements* : (a) part de temps perdue aux barrières = 1 − Σ temps des calculs / (ouvriers × durée de l'étape codes), une borne haute du gain ; (b) surcoût par mise à jour (times vpp + criteria + model_fit) contre le temps de code d'une section. Si (b) ≥ temps d'une section, O3 perd. *Ensuite* : vitesse de la titulaire à temps égal **et** à budget de code égal. |
| O4 | TS asynchrone (Kandasamy) : tirer un chemin du modèle d'efforts, VPP sur ce chemin pour tout le réservoir | supprime la linéarisation et le traitement des en-cours | demande un échantillonnage par chemins du co-krigeage (absent) et n_réservoir résolutions VPP par choix. Long terme. |
| O5 | taille de lot adaptative (GP-AUCB : arrêter le lot quand l'information imaginée dépasse C) | une règle publiée pour « combien de sections par lot » | hypothèses non satisfaites (UCB, noyau connu) ; faible priorité |

Combinables : O1 ou O2 fournit le traitement des en-cours de O3. O0 → O1 est la marche la moins coûteuse, et la mesure
de corrélation dit d'avance si elle sert. Pour le « peu de décisions par run », seule O3 augmente le nombre de mises à
jour. O1/O2 ne font que diversifier un lot.

## 5. Références

Vérifiées à la source (texte intégral lu sauf mention) :
1. D. Ginsbourger, R. Le Riche, L. Carraro, *Kriging is well-suited to parallelize optimization*, in Computational Intelligence in Expensive Optimization Problems, Springer ALO 2, 2010, doi:10.1007/978-3-642-10701-6_6. Copie ouverte lue : § 4.1, § 4.2 (Alg. 1-2), § 4.3, conclusion.
2. J. T. Wilson, F. Hutter, M. P. Deisenroth, *Maximizing acquisition functions for Bayesian optimization*, NeurIPS 2018, arXiv:1805.10196. Lu : § 3.2 (sous-modularité, preuve, note 3).
3. J. Wu, P. I. Frazier, *The parallel knowledge gradient method for batch Bayesian optimization*, NIPS 2016 (en-tête du PDF), arXiv:1606.04414. Lu : résumé, § 2, déf. 4.1-4.2.
4. T. Desautels, A. Krause, J. W. Burdick, *Parallelizing exploration-exploitation tradeoffs in Gaussian process bandit optimization*, JMLR 15:4053-4103, 2014. Lu : § 3.1, § 3.4, § 4 (éq. 7-8), Th. 2, Cor. 3, Th. 5, GP-AUCB, § des expériences (noyau connu). Les symboles √, β, γ de Th. 2 ont été perdus à l'extraction du PDF et rétablis d'après le texte voisin (« a factor exp(C) larger »).
5. E. Contal, D. Buffoni, A. Robicquet, N. Vayatis, *Parallel Gaussian process optimization with upper confidence bound and pure exploration*, ECML-PKDD 2013, LNCS 8188, doi:10.1007/978-3-642-40988-2_15 (lieu vu via le moteur de recherche), arXiv:1304.5350. Lu : résumé, éq. 9, Th. 1.
6. J. Snoek, H. Larochelle, R. P. Adams, *Practical Bayesian optimization of machine learning algorithms*, NIPS 25, 2012 (lieu vu via le moteur de recherche), arXiv:1206.2944. Lu : § 3.3 (éq. 7), § 4.
7. K. Kandasamy, A. Krishnamurthy, J. Schneider, B. Póczos, *Parallelised Bayesian optimisation via Thompson sampling*, AISTATS 2018, PMLR 84:133-142 (page PMLR) ; prépublication arXiv:1705.09236 sous le titre *Asynchronous parallel Bayesian optimisation via Thompson sampling*. Lu : § 2-3 (Th. 1, Prop. 2, Th. 3 en version informelle, Table 1). Énoncés formels de l'annexe non lus.
8. A. S. Alvi, B. Ru, J. Calliess, S. J. Roberts, M. A. Osborne, *Asynchronous batch Bayesian optimisation with improved local penalisation*, ICML 2019, PMLR 97, arXiv:1901.10452. Lu : § 4, § 6.1-6.2.
9. S. Takeno et al., *Multi-fidelity Bayesian optimization with max-value entropy search and its parallelization*, ICML 2020, PMLR 119:9334-9345 (page PMLR), arXiv:1901.08275. Lu : résumé, § 3.2 (éq. 7-8), § 5.
10. J. P. Folch, R. M. Lee, B. Shafei, D. Walz, C. Tsay, M. van der Wilk, R. Misener, *Combining multi-fidelity modelling and asynchronous batch Bayesian optimization*, Computers & Chemical Engineering, 2023 (« to appear » sur l'arXiv v2 ; volume non vérifié), arXiv:2211.06149. Lu : § 4.2.2, § 5.2-5.3.
11. J. Wu, S. Toscano-Palmerin, P. I. Frazier, A. G. Wilson, *Practical multi-fidelity Bayesian optimization for hyperparameter tuning*, UAI 2019, PMLR 115:788-798 (page PMLR), arXiv:1903.04703. Lu : § 2.7, objet de Th. 1-2 (hypothèses complètes non relues).
12. J. González, Z. Dai, P. Hennig, N. Lawrence, *Batch Bayesian optimization via local penalization*, AISTATS 2016, PMLR 51:648-657 (page PMLR), arXiv:1505.08052. Lu : résumé (« heuristic »). Cité pour mémoire, sans garantie.

**Non vérifiés** (page bloquée ou non trouvée ; résumé connu seulement par le moteur de recherche) :
D. Ginsbourger, J. Janusevskis, R. Le Riche, *Dealing with asynchronicity in parallel Gaussian process based global
optimization*, rapport HAL hal-00507632, 2011 (critère EEI pour l'asynchrone) ; J. Janusevskis, R. Le Riche,
D. Ginsbourger, R. Girdziusas, *Expected improvements for the asynchronous parallel global optimization of expensive
functions: potentials and challenges*, LION 6, 2012, doi:10.1007/978-3-642-34413-8_37 ; formule close de q-EI de
Chevalier-Ginsbourger 2013 (résumé seul, déjà signalé dans la note du 21/12).
