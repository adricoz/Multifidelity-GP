# Dossier des vérifications de COSA, du 15/12/2026 au 20/12/2026

**Objet.** La liste de toutes les vérifications faites sur COSA pendant la semaine du 15 au 20 décembre 2026 : pour
chacune, la question, la méthode (formules et lois de tirage), les conditions exactes, les résultats chiffrés, le
verdict honnête et les figures qui le montrent. Chaque nombre de ce dossier a été relu dans une sortie de notebook, un
fichier de résultats ou un enregistrement de run ; la source est donnée à chaque fois. Rien n'a été recalculé par des
codes pour l'écrire : seules des lectures de fichiers de résultats (tableaux, journaux) ont été faites.

**Mode d'emploi.** La partie 1 est le tableau d'une page. La partie 2 donne le vocabulaire commun, défini une fois.
Les parties 3 à 9 détaillent chaque vérification, toujours dans le même ordre : (a) la question, (b) la méthode,
(c) les conditions, (d) les résultats, (e) le verdict et ses limites, (f) les figures. La partie 10 dit où va le temps
de calcul dans un vrai run. La partie 11 liste ce qui n'est pas vérifié. Deux sections sont laissées vides
volontairement : le run de la nouvelle boucle sur une condition (en cours) et le banc de comparaison (en cours).

**Unités.** Les vitesses sont en nœuds, notés kt (les notebooks écrivent « nd »). 1 mkt = 0,001 kt (un millinœud).
Les angles sont en degrés.

**Foil rigide.** Tout ce qui a été calculé à partir du 17/12 (nouveau VPP, parties A à H, carte de vérité, runs du
17/12 et du 18/12) l'a été avec un foil **rigide** : aucune interaction fluide-structure (FSI), donc aucune
déformation du foil sous la charge. Les quatre notebooks du 15 au 17/12 (covariance, mélange appris, ΔV, surface par
section) travaillent au contraire sur le modèle d'un run de novembre **avec** une correction FSI (surface FSI de
production) et, sauf `surface_par_section.ipynb`, avec l'ancien VPP. Chaque section le rappelle.

**Où sont les preuves.** Dossier `cosa_study/01_ameliorations_cosa/`. Les cinq notebooks ont été exportés en HTML
(sans réexécution) dans `html/` ; les figures plotly y sont présentes (voir partie 12).

| Notebook | Export HTML |
|---|---|
| `covariance_conditions.ipynb` | [html/covariance_conditions.html](html/covariance_conditions.html) |
| `modele_multi_sorties.ipynb` | [html/modele_multi_sorties.html](html/modele_multi_sorties.html) |
| `validite_delta_v.ipynb` | [html/validite_delta_v.html](html/validite_delta_v.html) |
| `surface_par_section.ipynb` | [html/surface_par_section.html](html/surface_par_section.html) |
| `verifications_boucle_cosa.ipynb` | [html/verifications_boucle_cosa.html](html/verifications_boucle_cosa.html) |

---

## 1. Tableau récapitulatif

Verdicts : **tenue**, **partielle**, **non tenue** (la promesse et son critère chiffré ont été écrits avant la mesure),
ou **mesure sans promesse** (une mesure faite pour savoir, sans critère écrit d'avance).

| n° | Date | Question posée | Verdict | Chiffre clé | Où est la preuve |
|---|---|---|---|---|---|
| 1 | 11/12 (repris le 15/12) | L'incertitude σ du gain change-t-elle si on tient compte de la corrélation des erreurs entre conditions de vent ? | mesure sans promesse | σ avec covariances / σ de COSA = 3,4 en médiane (2,4 à 3,9) | `covariance_conditions.ipynb`, parties 3 à 5 et bilan 7 |
| 2 | 15/12 | Les erreurs du modèle sont-elles corrélées entre composantes du torseur, et quel effet sur σ ? | mesure sans promesse | Fy-Fz-Mx corrélés à \|ρ\| ≈ 0,9 ; effet sur σ non déterminé (entre 0,27 et 1,57 fois σ) | `covariance_conditions.ipynb`, partie 6 |
| 3 | 16/12 | Un modèle joint des 6 composantes (mélange orthogonal appris) décrit-il mieux les données ? | mesure sans promesse (mis de côté) | log-vraisemblance +8 024 ; hors données +5,3 à +7,2 par observation | `modele_multi_sorties.ipynb`, parties 3 et 4 |
| 4 | 16/12 | Jusqu'où la formule ΔV du premier ordre prédit-elle bien le gain d'une section ? | mesure sans promesse | erreur ≈ 0,25 σ jusqu'à r ≈ 0,3 ; 1,07 σ à r ≈ 1 ; 5,8 σ pour les globales | `validite_delta_v.ipynb`, parties 3-4, bilan 6.1 |
| 5 | 16/12 | La formule du second ordre est-elle juste, et de combien réduit-elle l'erreur ? | mesure sans promesse | terme d'ordre 2 : formule / VPP = 0,996 à 1,000 ; erreur divisée par 13 à 80 | `validite_delta_v.ipynb`, partie 5.1-5.4, bilan 6.2 |
| 6 | 17/12 | Classées toutes ensemble, des candidates lointaines surestimées passent-elles devant les proches ? Le remplacement p → q coûte-t-il ? | mesure sans promesse | 0 globale dans le top 3, regret 0 ; forme en p 10 à 18 % moins bonne au-delà de r ≈ 0,3 | `validite_delta_v.ipynb`, parties 5.5-5.6, bilan 6.3 |
| 7 | 17/12 | Les instruments de mesure de COSA sont-ils justes, et le défaut d'exploration se reproduit-il sur un banc ? | mesure sans promesse | banc à deux bassins : perte 0,1000 kt pour les 3 graines à 1°/score ; criblage du 25/11 : 53 % des gagnantes prédites perdent | tests `cosa/tests/test_two_basins.py`, `test_gp_edges.py`, `test_audit_instruments.py`, script `scripts/screening_error.py` |
| 8 | 17/12 | Quelle erreur ajoute la surface de Chebyshev par section selon son degré, et à quel coût ? | mesure sans promesse | gain : 0,0053 kt au degré 4, 0,00092 au 6, 7·10⁻⁵ au 10 | `surface_par_section.ipynb`, bilan 5 |
| 9 | 17-18/12 | Que donne l'ancienne boucle de COSA avec le nouveau VPP (rigide) sur 32 conditions ? | mesure sans promesse | +0,155 kt sur la section actuelle ; 312 échecs du niveau 2 sur 762 calculs | `cosa/runs/2026-12-17_1837_vpp_exact_rigid_profile_v3_k10` |
| 10 | 18/12 | Run de référence de l'ancienne boucle sur une seule condition (80° / 10,5 kt) | mesure sans promesse | +0,476 kt ; 39 % des gagnantes prédites perdent | `cosa/runs/2026-12-18_1313_ref_1cond_free_nf100` |
| 11 | 18/12 | P1 : le point fixe VPP ↔ codes converge-t-il en quelques tours ? | tenue | 46/46 convergés, 2 tours en médiane, 3 au plus | `verifications_boucle_cosa.ipynb`, partie A |
| 12 | 18/12 | P2 : à la convergence, la vitesse est-elle celle des codes ? | partielle | écart par condition 0,0049 kt contre une référence qui se trompe elle-même de 0,0032 kt ; écart pondéré ≤ 0,0009 kt | partie A |
| 13 | 18/12 | P3 : cela tient-il loin des données et avec un modèle grossier ? | partielle | 32/32 convergés ; mêmes écarts que P2 | partie A |
| 14 | 18/12 | B1 : rejuger les sections déjà vues corrige-t-il des choix anciens, à coût faible ? | tenue | gagnante battue de plus de 0,002 kt dans 4 mises à jour sur 74 ; coût 3,1 % du run | partie B1 |
| 15 | 18/12 | B2 : un pas de gradient propose-t-il de meilleures candidates que le tirage ? | non tenue | mieux de plus de 0,002 kt dans 1 couple sur 6 | partie B2 |
| 16 | 18/12 | C : traiter un échec du niveau 2 par section supprime-t-il les échecs répétés sans changer ce que la boucle apprend ? | non tenue | 26 à 42 % du temps du niveau 2 économisé, mais 12 calculs réussis perdus sur 970 | partie C |
| 17 | 18/12 | D1 : l'erreur de vitesse ne dépend-elle, au premier ordre, que de l'erreur du modèle à l'équilibre ? | tenue | 216/216 séries ; perturbation nulle à l'équilibre → vitesse inchangée à 4·10⁻¹¹ kt | partie D |
| 18 | 18/12 | D2 : l'écart-type généralisé du gain est-il calibré ? | non tenue | jamais trop petit (\|z\| ≤ 2 : 100 %), mais trop grand (\|z\| ≤ 1 : 86 à 98 %) | partie D |
| 19 | 18/12 | D2b : l'amélioration espérée met-elle en tête des sections vraiment bonnes ? | tenue | corrélation de rang 0,82 (1 condition), 0,88 (9 conditions) | partie D |
| 20 | 18/12 | D3 : la règle « loin + division par 2 » couvre-t-elle le domaine ? | non tenue | tient à r = 1 et 1/2 ; candidates épuisées à 1/4 | partie D |
| 21 | 18/12 | E1 : la nouvelle boucle trouve-t-elle l'optimum global du banc à deux bassins ? | tenue | perte 0,0000 à 0,0001 kt (ancienne boucle : 0,1000 kt) | partie E |
| 22 | 18/12 | E2 : laissée tourner, explorerait-elle tout le domaine ? | non tenue | plus grand trou figé à 0,140 sur 815 calculs (graine 0) | partie E |
| 23 | 18/12 | E3 : à un coût borné ? | partielle | calculs sous la borne ; temps hors codes 10 → 19 s par itération | partie E |
| 24 | 18/12 | E4 : la chaîne marche-t-elle de bout en bout sur les vrais codes ? | tenue (contrôle) | 2 itérations, 8,7 min | partie E |
| 25 | 18/12 | La nouvelle boucle tourne-t-elle dans le vrai lanceur, avec les vrais codes (essai court) ? | mesure sans promesse | 1 itération de 96 s ; 9 sections au niveau 1 | `cosa/runs/2026-12-18_2209_smoke_v2_early` |
| 26 | 19/12 | G1 : sur 99 conditions, là où les équations fixent l'équilibre, le point fixe redonne-t-il la référence ? | non tenue | 2 382 cas sur 2 414 passent (98,7 %) ; pire écart 0,0041 kt | partie G |
| 27 | 19/12 | G2 : biais borné quand une inconnue est libre ou une attitude en butée ? | tenue | 372/372 et 6/6 ; au plus 0,0002 kt | partie G |
| 28 | 19/12 | G3 : sans équilibre, le point fixe rend-il une valeur fausse en silence ? | tenue | 376/376 échecs signalés | partie G |
| 29 | 19/12 | H1 : là où G1 échoue, l'écart vient-il de la référence et pas du point fixe ? | non tenue | 29 cas sur 45 passent ; une correction au premier ordre les fait tous passer (39/39) | partie H |
| 30 | 19/12 | H2 : un point fixe au niveau 1 seul suffit-il pour classer les sections ? | partielle | 87 % des paires serrées bien classées (modèle seul 85 %, deux niveaux 100 %) | partie H |
| 31 | 19/12 | H3 : un modèle de coût simple prédit-il les calculs du point fixe ? | partielle | erreur +24 % (niveau 1) et −9 % (deux niveaux) ; équilibre à 38 conditions contre une surface de degré 4 | partie H |
| 32 | 18-20/12 | Carte de vérité : que disent les codes sur 1 187 sections, et COSA fait-il mieux qu'un tirage uniforme ? | mesure sans promesse | à 80° / 10,5 kt : meilleure des 1 185 sections 14,1606 kt contre 14,2169 kt pour la section de COSA | `carte_verite/carte.csv` |
| 33 | 20/12 | Sur une condition, la nouvelle boucle atteint-elle la vitesse de l'ancienne, et à quel coût ? | mesure sans promesse | 14,2159 kt contre 14,2150 kt, temps de codes divisé par 3,1 ; mais 30 itérations de suite au niveau 1 seul et 0,067 kt d'illusion avant le retour du niveau 2 | `cosa/runs/2026-12-20_0721_v2_1cond_free_nf100`, partie 8 |
| 34 | 19-20/12 | Benchmark : à temps de codes égal, sur un banc analytique (7 cas, 10 graines), qui trouve le bon bassin ? | mesure sans promesse | nouvelle boucle ≥ ancienne sur les 7 cas ; EGO sur la vitesse ≥ nouvelle boucle sur les 7 cas ; à 5 scores la nouvelle boucle trouve le bon bassin 3 fois sur 10 | `benchmark/benchmark_cosa.ipynb`, partie 9 |

---

## 2. Le vocabulaire commun, une notion à la fois

- **Section** $z$ : le profil du foil, décrit par 10 scores d'ACP (analyse en composantes principales). Les scores
  sont « blanchis » : 1 vaut un écart-type de la famille de profils. La distance entre deux sections est la distance
  euclidienne entre leurs scores.
- **Domaine admissible** : les sections autorisées. Elles doivent appartenir à la famille de profils et respecter la
  contrainte de raideur $I_{xx}/v \ge$ une fraction de celle de la section actuelle. Deux domaines servent cette
  semaine : le domaine **convexe** (run `2026-11-11_1054_section_pca_convex_ixxv095`, runs de novembre et du 17/12) et
  le domaine **à courbure libre** (run `2026-11-26_1221_section_pca_free_ixxv095`, avec $v$ pris à la fibre neutre et
  le seuil 1,0 × la section actuelle, à partir du 18/12).
- **Attitude** $a$ : les trois angles du foil, cant, rake, yaw, dans la boîte cant 0 à 8°, rake −1,5 à 1,5°, yaw −6
  à 6°. Ce sont exactement les bornes du solveur du VPP.
- **Efforts** $F(z, a)$ : les 6 coefficients du torseur du foil (Fx, Fy, Fz, Mx, My, Mz). Un septième modèle prédit
  Cpmin (pression minimale), que le VPP ne lit pas.
- **Codes** : les calculs d'efforts. **Niveau 1** = NPLLT × NeuralFoil (rapide, moins précis). **Niveau 2** =
  AVL × XFOIL (plus précis). Au niveau 2, XFOIL calcule une fois par section une **polaire** (les coefficients du
  profil sur une plage d'incidences) ; les attitudes suivantes de la même section la relisent dans un cache.
- **Processus gaussien (GP), krigeage** : un modèle statistique d'une fonction inconnue qui donne en tout point une
  **moyenne** (la prédiction) et un **écart-type** (l'incertitude). Le noyau utilisé est le Matérn 5/2.
- **Co-krigeage** (multi-fidélité) : le niveau haut est modélisé comme $Z_2 = \rho Z_1 + \delta_2$, le niveau bas
  multiplié par $\rho$ plus une **correction** $\delta_2$, chaque morceau étant un GP. COSA a un co-krigeage par
  effort (7 modèles indépendants, `TorsorCoKriging`), sur les 13 entrées (10 scores + 3 angles).
- **Hyperparamètres** : les réglages du noyau (variance, longueurs de corrélation, bruit), estimés sur les données par
  maximum de vraisemblance. **Conditionner** = ajouter des points sans changer les hyperparamètres ; **réajuster** =
  les réestimer.
- **Condition de vent** $c$ : un couple (TWA, TWS), angle et force du vent réel, de poids $w_c$ dans le **profil
  d'utilisation**. Profils de la semaine : `profile_v2` (49 conditions, runs de novembre), `profile_v3` (32
  conditions, run du 17/12), `profile_v5` (9 conditions : TWA 45, 80, 130°, trois vents chacune, poids 1/9),
  `profile_1cond` (une seule condition, TWA 80° / TWS 10,5 kt).
- **VPP** (programme de prédiction de vitesse) : pour une section et une condition, il cherche l'**équilibre** du
  bateau, sa vitesse $V_c$ et son attitude $a_c$. L'**ancien VPP** (SLSQP, plusieurs départs) peut avoir deux
  équilibres par vent fort. Le **nouveau VPP** (MDS, solveur exact, CasADi) donne un équilibre par condition et ses
  dérivées exactes ; il lit le foil dans un fichier, une **surface de Chebyshev** de la section (partie 4.1).
- **Vitesse pondérée** $J(z) = \sum_c w_c V_c(z) / \sum_c w_c$ et **gain** $G(z) = J(z) - J(z_0)$ sur la
  **titulaire** $z_0$ (la meilleure section courante).
- **Sensibilités** $d_{ck} = \partial V_c / \partial C_k$ : de combien la vitesse d'équilibre change quand on ajoute
  une petite constante au coefficient $k$. Ancien VPP : différences finies. Nouveau VPP : exactes (théorème de
  l'enveloppe, à partir des multiplicateurs de l'équilibre).
- **Ensemble actif, degrés de liberté** : les inconnues du VPP (vitesse, dérive, gîte, assiette, déplacement, safran,
  *flat* de la voile) posées sur une borne, et les inégalités actives (plafond de gîte). $d$ = inconnues libres − 6
  équations − inégalités actives. Si $d = 0$, les équations seules fixent l'état ; si $d > 0$, une inconnue est
  **libre** et la vitesse est un vrai maximum.
- **Ancienne boucle de COSA** (une mise à jour) : 1) **criblage** de 256 sections tirées (la moitié dans la zone de
  confiance autour de la titulaire), notées sans VPP par $\mu + \kappa\sigma$ ($\kappa = 1$) ; 2) les 3 meilleures
  (le **trio**) et la titulaire sont résolues par le VPP, la plus rapide devient titulaire ; 3) **enrichissement** :
  un lot de 16 calculs de codes autour de leurs équilibres. Arrêt par un test de convergence et 3 redémarrages.
- **Nouvelle boucle (v2)** : un EGO sur les sections (partie 6), option `run_real_vpp.py --loop v2`.

---

## 3. Le modèle des efforts et son incertitude (15-16/12)

### 3.1 Vérification 1 — Covariance entre conditions de vent

**(a) La question.** COSA classe les candidates par $\mu + \kappa\sigma$. Jusqu'au 11/12, $\sigma$ était calculé comme
si les erreurs du modèle étaient **indépendantes d'une condition à l'autre**. Or le vent n'est pas une entrée du
modèle : deux conditions ne diffèrent que par l'attitude d'équilibre, et deux attitudes voisines ont des erreurs
corrélées par le noyau. Si ces corrélations sont positives, COSA sous-estime son incertitude. Cette mesure date du
11/12 (elle a conduit à intégrer la covariance dans COSA le même jour) ; le notebook a été repris le 15/12 pour y
ajouter la vérification 2. Elle est rappelée ici parce que la suite en dépend.

**(b) La méthode.**
1. Le gain prédit, composante $k$ par composante : $\Delta V(z) = \sum_c b_{ck}\, C_k(z, a_c)$ avec
   $b_{ck} = w_c d_{ck} / \sum_c w_c$ ($a_c$ : attitude d'équilibre de la titulaire).
2. Cas de deux conditions, contributions $u_c = b_c \sigma_c$ :
   $\sigma^2_{\text{exact}} = u_1^2 + u_2^2 + 2\rho u_1 u_2$ contre $\sigma^2_{\text{COSA}} = u_1^2 + u_2^2$. Avec $N$
   conditions égales et $\rho = 1$, le rapport vaut $\sqrt N$ ; pour des poids inégaux la borne est
   $\|u\|_1/\|u\|_2 \le \sqrt{N_\text{eff}}$, $N_\text{eff} = 1/\sum_c \tilde w_c^2$.
3. La covariance a posteriori du co-krigeage entre deux ensembles de points, sachant les données $D$ :
   $k_n(X_a, X_b) = c(X_a, X_b) - c(X_a, D)\, V^{-1} c(D, X_b)$ ($c$ : covariance du modèle, $V$ : celle des
   observations, bruit compris). Vérifié : sa diagonale redonne la variance de COSA pour les 6 composantes.
4. Trois écarts-types pour chaque candidate ($K_k$ : covariance a posteriori aux points $\{(z, a_c)\} \cup \{(z_0, a_c)\}$) :
   $\sigma^2_\text{COSA} = \sum_k \sum_c b_{ck}^2 \mathrm{Var}_k(z, a_c)$ ;
   $\sigma^2_\text{cond} = \sum_k b_k^\top K_k^{zz} b_k$ (covariances entre conditions) ;
   $\sigma^2_\text{diff} = \sum_k [b_k; -b_k]^\top K_k [b_k; -b_k]$ (en plus, la covariance candidate / titulaire :
   la variance exacte de $\mu$). Vérifié contre une écriture indépendante (`objective_covariance`).
5. Confiance dans « A bat B » : $P(i > j) = \Phi\big((\mu_i - \mu_j)/\sqrt{\mathrm{Var}_i + \mathrm{Var}_j - 2\,\mathrm{Cov}_{ij}}\big)$.
6. Comparaison aux codes : $E_s = \sum_c \sum_k b_{ck} [m_k(s, a_{s,c}) - C^\text{HF}_k(s, a_{s,c})]$ aux sections
   validées.

**(c) Les conditions.** Run `cosa/runs/2026-11-25_1957_ixxv095_rigidcodes_fsi_k10` pris à sa fin (profil `profile_v2`,
49 conditions dont 48 résolues à la titulaire, $N_\text{eff}$ = 44,4 ; co-krigeage de 1 135 points au niveau 1 et
387 au niveau 2 ; correction **FSI** ; ancien VPP). 256 candidates tirées comme le criblage de COSA (128 locales dans
le rayon 0,32, 128 globales, graines de COSA). Aucun appel aux codes ni au VPP.

**(d) Les résultats** (bilan 7 du notebook).
- Corrélations entre conditions faibles une à une : médiane de 0,05 (Fx) à 0,13 (Mz) ; 13 à 18 % des paires au-dessus
  de 0,5 ; surtout positives.
- Fx porte 85 % de la variance, et sa sensibilité est positive dans 45 conditions résolues, négative dans aucune : les
  48 × 47 petits termes croisés s'additionnent.
- $\sigma_\text{cond}/\sigma_\text{COSA}$ = 3,4 en médiane (2,4 à 3,9) ; 2,9 pour les locales, 3,7 pour les globales ;
  borne 6,7.
- Le top 3 ne change pas à la fin de ce run (écart entre 1re et 2e candidate 0,0015 kt, environ 5 $\sigma_\text{cond}$).
- L'écart-type d'une différence entre deux candidates du top 10 vaut 1,82 fois (1,01 à 2,56) celui que suppose COSA.
- Aux 4 sections validées par les codes : erreur vraie de 1,6 à 1,9 $\sigma_\text{COSA}$ pour 3 d'entre elles, contre
  0,7 à 0,8 $\sigma_\text{cond}$.

**(e) Verdict et limites.** Mesure sans promesse. L'effet existe et vaut un facteur 3 environ. Limites : un seul run,
à sa fin ; le début d'un run n'est pas testé (modèles intermédiaires non sauvegardés) ; la comparaison aux codes porte
sur 4 sections proches des données. Décision prise le 11/12 : la covariance entre conditions est dans COSA
(`gain_variance`).

**(f) Les figures** (`html/covariance_conditions.html`).
- Partie 1, « Deux conditions : σ exact / σ de COSA selon la corrélation ρ » : abscisse ρ, ordonnée le rapport.
- Partie 3.1 : six cartes de corrélation $R_k[c, c']$ entre conditions (une par composante), conditions rangées par
  TWA puis TWS.
- Partie 3.2, « Q1 — L'incertitude du gain avec et sans les covariances entre conditions » : abscisse σ COSA [kt],
  ordonnée σ cond [kt].
- Partie 4.2, « Q2 — Gain prédit et incertitude des 256 candidats » : abscisse μ [kt], ordonnée σ [kt].
- Partie 4.3, « Q2 — Probabilité que le mieux classé des deux soit vraiment meilleur » : abscisse P(i > j) sous
  l'hypothèse de COSA, ordonnée P(i > j) avec la covariance exacte.

### 3.2 Vérification 2 — Corrélation des erreurs entre composantes du torseur (15/12)

**(a) La question.** COSA a un co-krigeage **indépendant** par composante. Un appel aux codes donne pourtant les 6
composantes à partir de la même solution : une erreur de portance se retrouve dans plusieurs composantes. Ces erreurs
sont-elles corrélées, et l'incertitude du gain en est-elle changée ?

**(b) La méthode.**
1. Mesurer l'erreur que le modèle ferait sur une section **jamais calculée** : chaque observation $i$ du niveau 2 est
   prédite **sans** toutes les observations des sections à moins d'une distance $r$ de la sienne (validation croisée
   avec zone d'exclusion), formule par blocs, sans réajuster les hyperparamètres. Avec $C$ la covariance des
   observations, $\alpha = C^{-1}(z - m)$ et $B$ le bloc retiré :
   $z_B \mid \text{reste} \sim \mathcal N\big(z_B - [(C^{-1})_{BB}]^{-1}\alpha_B,\ [(C^{-1})_{BB}]^{-1}\big)$.
2. Erreur normalisée $\varepsilon_k(i)$ = (observé − prédit) / écart-type prédit ; corrélation
   $\rho_{kl} = \mathrm{corr}_i(\varepsilon_k(i), \varepsilon_l(i))$ sur les 387 observations. Incertitude
   statistique d'une corrélation sur $n$ points : $\pm 1{,}96/\sqrt{n-3}$ (transformation de Fisher), soit ±0,10 ici.
3. Trois rayons : $r = 0$ (le point seul, vérifié égal à `CoKriging.leave_one_out`), $r$ = 0,254 (distance médiane
   candidate locale → section calculée la plus proche), $r$ = 1,781 (même chose pour une globale).
4. Effet sur $\sigma$, sans hypothèse : $\mathrm{Var}(S) = A + B + C$ avec $A = \sum_k \mathrm{Var}(S_k)$ (connu : c'est
   $\sigma^2_\text{diff}$), $B$ = termes croisés au **même point** (donnés par la mesure de $\rho$), $C$ = termes
   croisés entre **points différents** (donnés ni par le modèle ni par les données). Bornes exactes de
   Cauchy-Schwarz avec $s_k = \sqrt{\mathrm{Var}(S_k)}$ :
   $\max\big(0,\ s_\max - \sum_{k\ne\max} s_k\big) \le \sigma \le \sum_k s_k$.

**(c) Les conditions.** Même run et mêmes 256 candidates qu'en 3.1 ; 1 522 points communs aux 6 co-krigeages.

**(d) Les résultats** (partie 6 et bilan Q4).
- Fy, Fz et Mx forment un bloc presque parfaitement corrélé ($|\rho| \approx 0{,}9$ à $0{,}95$) ; Fx n'est lié aux
  autres qu'à $\rho \approx +0{,}3$ (Fy, Mx), $-0{,}3$ (Fz), $-0{,}5$ (My). Les corrélations changent peu avec le rayon.
- Au passage : l'écart quadratique moyen de $\varepsilon$ vaut 0,54 à 0,81 selon composante et rayon (1 si $\sigma$
  était bien calibré) : point par point, l'écart-type annoncé est un peu trop grand.
- $B/A$ = −0,026 en médiane (−0,167 à −0,013) : la seule partie fixée par les données est petite et négative.
- Bornes : $\sigma/\sigma_\text{diff}$ entre 0,27 (médiane de la borne basse) et 1,57 (médiane de la borne haute) ;
  extrêmes 0,09 et 1,67.

**(e) Verdict et limites.** Mesure sans promesse. Les erreurs sont corrélées (mesuré) ; leur effet sur $\sigma$ n'est
**pas déterminé** (on ne sait même pas s'il l'augmente ou le diminue). Deux façons de conclure sans hypothèse : un
modèle joint des 6 composantes (vérification 3), ou les codes aux 48 attitudes de sections lointaines (précision
±0,29 avec 50 sections). Une première version de 6.2 contenait une hypothèse sur $C$ ; elle a été retirée à la demande
de l'utilisateur.

**(f) Les figures.** Partie 6.1, « Corrélation des erreurs du modèle entre composantes, au même point (validation
croisée avec zone d'exclusion r) » : trois cartes 6 × 6 de $\rho_{kl}$, une par rayon.

### 3.3 Vérification 3 — Un modèle joint des 6 composantes : le mélange orthogonal appris (16/12, mis de côté)

**(a) La question.** Peut-on mettre la covariance entre composantes **dans le modèle**, apprise sur les données, sans
hypothèse ajoutée, et le modèle décrit-il mieux les données ?

**(b) La méthode** (note `note_melange_appris.md`, d'après Bruinsma et al., ICML 2020, OILMM).
1. Écrire les 6 composantes comme une rotation de 6 processus indépendants : $y(x) = U u(x)$, $U$ matrice $6 \times 6$
   orthogonale. Chaque $u_i$ est un co-krigeage comme aujourd'hui.
2. Covariance entre composantes : $\mathrm{Cov}(y_k(x), y_l(x')) = \sum_i U_{ki} U_{li}\, c_i(x, x')$, au même point
   **et** entre points différents.
3. La vraisemblance se sépare (une rotation conserve les volumes) : $\log p(Y) = \sum_{i=1}^{6} \log p_i(Y u_i)$.
   Vérifié numériquement sur 40 observations et une rotation au hasard : densité jointe −434,4651 = somme des 6
   densités −434,4651.
4. Le modèle actuel est le cas $U = I$. Deux niveaux : $u_i^{(2)} = \rho_i u_i^{(1)} + \delta_i$, même $U$ aux deux
   niveaux (combinaison non trouvée dans la littérature). Composantes centrées réduites avant rotation.
5. Apprentissage de $U$ (15 angles) par alternance : à hyperparamètres fixés, $\log p(Y)$ est quadratique en $U$ (40
   départs au hasard + le départ courant) ; puis réentraînement des co-krigeages sur $Y U$. Arrêt si le gain est
   inférieur à 1 ou après 5 tours.
6. Comparaison : log-vraisemblance exacte
   $\log p(z) = -\tfrac12 (z - m)^\top C^{-1}(z - m) - \tfrac12 \log|C| - \tfrac N2 \log 2\pi$ ; test du rapport de
   vraisemblance ($2 \times$ gain contre une loi $\chi^2$ à 15 degrés de liberté) ; hors données (zone d'exclusion,
   rayons 0, 0,25, 1,78) : densité prédictive jointe $\log \mathcal N(e; 0, \Sigma)$, erreur quadratique, distance de
   Mahalanobis $e^\top \Sigma^{-1} e$ (6 attendu), corrélation restante.

**(c) Les conditions.** Run du 25/11 (FSI, ancien VPP), 1 135 + 387 points, mêmes points pour les 6 composantes ;
environ 40 min de calcul, 3 fils. Rien n'est changé dans COSA.

**(d) Les résultats** (partie 4 du notebook).
- Log-vraisemblance : 39 062,7 (A, modèle actuel) → 47 086,2 (B), soit +8 023,6 en 5 tours (dernier tour +21,7 :
  alternance pas tout à fait convergée). Statistique du rapport : 16 047,1 pour 15 paramètres, probabilité de queue 0.
- Hors données, densité prédictive jointe par observation : +5,3 (r = 0), +6,0 (candidate locale), +7,2 (candidate
  globale). Erreur quadratique identique (0,010 à 0,011 en unités réduites) : la moyenne ne change pas, l'incertitude
  jointe s'améliore.
- Corrélation restante maximale : 0,93-0,95 (A) contre 0,23-0,43 (B). Écart moyen entre corrélation annoncée et
  observée : 0,54 (A) → 0,16 (B). Mahalanobis moyen 2,1 à 3,9 pour 6 attendu (les deux modèles sont trop prudents).

**(e) Verdict et limites.** Mesure sans promesse. B décrit nettement mieux l'incertitude jointe. Limites : alternance
non convergée ; $U$ et hyperparamètres appris sur toutes les données (léger avantage à B hors données) ; un seul run à
sa fin ; stabilité de $U$ au fil d'un run, effet sur les choix de COSA et Cpmin non testés. **Décision du 16/12 :
mis de côté**, à présenter comme une limite connue de COSA (7 co-krigeages indépendants, corrélation Fy-Fz-Mx ≈ 0,9
ignorée dans $\sigma$) et une amélioration possible.

**(f) Les figures** (`html/modele_multi_sorties.html`). Partie 3.3, « La base apprise U : poids de chaque processus
(colonne) dans chaque composante (ligne) » ; partie 3.4, « Corrélation des erreurs entre composantes : observée, et
annoncée par chaque modèle » (trois cartes 6 × 6).

---

## 4. Le critère de sélection ΔV et la surface par section (16-17/12)

### 4.1 Vérification 4 — Validité de la formule ΔV au premier ordre (16/12)

**(a) La question.** COSA ne résout pas le VPP pour chaque candidate : il prédit son gain par une formule du premier
ordre. Quelle erreur fait cette formule seule, et comment grandit-elle avec la distance à la titulaire ?

**(b) La méthode.**
1. Changer de section, c'est changer la fonction des efforts : $\delta C(a) = C(z, a) - C(z_0, a)$.
2. Premier ordre : $V_c(z) - V_c(z_0) \approx \Delta V_c(z) = \sum_{k=1}^6 d_{ck}\, \delta C_k(a_c)$, $a_c$ l'attitude
   d'équilibre **de la titulaire** ; sur le profil, $\Delta V(z) = \sum_c w_c \Delta V_c(z) / \sum_c w_c$ (plus un terme
   FSI). Ce qui est négligé : le produit du déplacement d'attitude par la pente de $\delta C$, et la courbure de la
   vitesse.
3. Erreurs attendues, si $\delta C$ grandit comme $r = \lVert z - z_0 \rVert$ : un terme en $r^2$ (ordre 2 négligé) et
   un terme en $r$ (erreur relative $\varepsilon$ des différences finies sur $d$).
4. Le « gain vrai sur le modèle » : le VPP résolu avec les efforts de la candidate, depuis l'équilibre de $z_0$, sur
   **le même modèle**. La différence est l'erreur de la formule seule. Paires écartées : non convergées (0) et sauts de
   gîte de plus de 1° (changement d'équilibre de l'ancien VPP).
5. Vérifications dans les cellules : la moyenne pondérée des $\Delta V_c$ égale le $\mu$ de la fonction de COSA
   (`first_order_scores`) pour les 200 candidates ; vitesses de $z_0$ égales à celles du run à 1,2·10⁻⁶ kt près ; $d$
   égal au journal du run ; une seconde résolution et une seconde évaluation de $d$ redonnent les mêmes nombres.

**Les candidates et leur loi de tirage.** Locales : $z = z_0 + \rho\, \xi / \sqrt{10}$, $\xi \sim \mathcal N(0, I_{10})$
(distance typique $\rho$), gardées si admissibles, pour $\rho$ = 0,03, 0,1, 0,3 et 1 (40 chacune). Globales : 40
sections tirées par hypercube latin dans la boîte des poids de Kulfan, gardées si dans la famille puis encodées en
scores (`global_sections`). Distances médianes obtenues : 0,028 / 0,094 / 0,26 / 0,95 / 4,78.

**(c) Les conditions.** Run du 25/11 à sa fin (FSI, ancien VPP, `profile_v2`). 44 conditions sur 49 gardées (89,6 % du
poids) : 45/15, 53/15, 77/15, 64/14 écartées (le run était sur l'autre équilibre de vent fort) et 40/5 (jamais
convergée). 200 × 44 résolutions en 21,8 min sur 6 processus ; 8 800 paires, 173 sauts d'équilibre, 8 627 utilisées
(98,0 %).

**(d) Les résultats** (tableaux des parties 4.2 et 4.3, médianes par groupe r = 0,03 / 0,09 / 0,26 / 0,95 / 4,78).
- |erreur| / |gain vrai| : 0,05 / 0,03 / 0,02 / 0,08 / 0,26.
- |erreur| / $\sigma_\text{COSA}$ : 0,25 / 0,24 / 0,29 / 1,07 / 5,84.
- Corrélation de rang : 1,00 / 0,99 / 0,99 / 0,96 / 0,97 ; regret 0 pour les groupes locaux, 1,08·10⁻³ kt pour les
  globales.
- Formule optimiste (prédit plus que le vrai) : 68 % / 72 % / 93 % / 93 % / 95 % des candidates.
- |erreur| / $r^2$ ≈ constant (1,44 à 1,78·10⁻³ kt) pour $r \ge 0{,}26$ ; |erreur| / $r$ ≈ constant (3,3 à 3,7·10⁻⁴ kt)
  en dessous : deux régimes.
- Déplacement d'attitude (presque tout en yaw) : 0,003 / 0,013 / 0,043 / 0,244 / 1,099°.
- Les conditions où la voile n'est plus à pleine puissance (Flat < 1) portent 22 % de l'erreur pour 10 % du poids.

**(e) Verdict et limites.** Mesure sans promesse. Près de la titulaire ($r \lesssim 0{,}3$, le rayon de COSA en fin de
run vaut 0,32) la formule suffit ; à $r \approx 1$ elle atteint $\sigma$ ; pour les globales elle vaut 5,8 $\sigma$ et
avantage les lointaines (optimiste). Limites : un run à sa fin, ancien VPP, référence = VPP sur le modèle (pas les
codes), sensibilités fraîches alors que COSA les recalcule toutes les 3 mises à jour.

**(f) Les figures** (`html/validite_delta_v.html`).
- Partie 4.1, « Condition 68/12 : formule ΔV contre VPP » : à gauche abscisse gain vrai [kt], ordonnée ΔV [kt] ; à
  droite abscisse $r$, ordonnée |ΔV − gain vrai| [kt], échelles log, droite de pente 2 en repère.
- Partie 4.2, « Profil entier : formule ΔV contre VPP » : mêmes axes, gain moyen du profil.
- Partie 4.3, « Erreur de la formule ΔV rapportée au σ de COSA » : abscisse $r$, ordonnée |ΔV − gain vrai| / σ.
- Partie 4.4, « Part de chaque condition dans l'erreur du profil (groupe local, rayon 0,3) » : barres, une par
  condition rangée par TWS croissant, ordonnée médiane de $w \cdot |\text{erreur}|$ [kt] ; en orange les Flat < 1.

### 4.2 Vérification 5 — La formule du second ordre (16/12)

**(a) La question.** Peut-on garder une formule (aucun VPP par candidate) mais pousser le développement d'un ordre, et
la formule est-elle juste ?

**(b) La méthode.**
1. Notations : $u = (\text{cant}, \text{rake}, \text{yaw}, V)$ ; $F(z; u)$ les 6 coefficients (moyenne du modèle +
   correction FSI) ; $u_c$ l'équilibre de $z_0$ ; $\delta F(u) = F(z; u) - F(z_0; u)$ et $q = \delta F(u_c)$. La formule
   de COSA est $\Delta V_1 = d \cdot q$.
2. Cas traité : une inconnue sur sa borne (Flat = 1 ou vitesse à 24 kt), donc 6 inconnues pour 6 équations,
   équilibre fixé par les équations.
3. Près de $u_c$, $\delta F(u) \approx q + G(u - u_c)$. La constante seule donne $V_0 + d\cdot q + \tfrac12 q^\top H q$
   ($H = \partial^2 V / \partial C^2$, 6 × 6). La pente seule ne donne rien (nulle à l'équilibre). Ensemble : la
   constante déplace l'équilibre de $\delta u = U q$ ($U = \partial u^*/\partial C$, 4 × 6), où la pente ajoute
   $G U q$. D'où
   $$\Delta V_2 = d\cdot q + d\cdot G U q + \tfrac12 q^\top H q = d\cdot \delta F(u_c + U q) + \tfrac12 q^\top H q .$$
   $d$, $U$, $H$ ne dépendent que de la titulaire (une fois par condition).
4. $d$, $U$, $H$ par différences finies centrées sur le VPP : 12 résolutions ($\pm h_k$ sur chaque coefficient) pour
   $d$, $U$ et la diagonale de $H$, 30 résolutions (deux coefficients décalés ensemble, $+,+$ puis $-,-$) pour les
   termes croisés ; pas = 1/8 des pas de COSA ; chaque résolution doit garder l'ensemble actif de $z_0$.
5. **Vérification de la formule** : foil intermédiaire $F(z_0) + s\,\delta F$, VPP résolu à $+s$ et $-s$. La
   demi-somme des gains élimine les termes impairs : $\tfrac12[\text{gain}(+s) + \text{gain}(-s)] = c_2 s^2 + O(s^4)$,
   le terme d'ordre 2 mesuré par le VPP, comparé à la même demi-somme par la formule.

**(c) Les conditions.** Même run, mêmes 200 candidates, même gain vrai que la vérification 4. Équilibre fixé par les
équations à 41 conditions (95,1 % du poids) ; 3 conditions à inconnue libre écartées (68/15, 40/17, 60/17 : il
manque un terme en $G\cdot G$) ; 60/5 écartée (l'ensemble actif change dans le gabarit). Test sur 40 conditions
(94,0 % du poids) et 7 909 paires (42 écartées : la candidate change de borne active). $d$, $U$, $H$ : 37 conditions
en 10,8 min, un seul processus. Vérification de la formule : condition 68/12, 5 candidates à $r$ = 0,86 à 1,21,
$s$ = 0,25, 0,5, 1.

**(d) Les résultats** (parties 5.3 et 5.4, bilan 6.2).
- Terme d'ordre 2, formule / VPP : 0,996 à 1,000. Erreur à $s$ = 0,25 / 0,5 / 1 : 7,7·10⁻⁸ / 1,05·10⁻⁶ /
  1,31·10⁻⁵ kt contre 1,05·10⁻⁴ / 4,16·10⁻⁴ / 1,65·10⁻³ kt au premier ordre.
- Erreur du profil, médianes (r = 0,03 / 0,09 / 0,26 / 0,95 / 4,8) : COSA 4,7·10⁻⁶ / 1,3·10⁻⁵ / 4,7·10⁻⁵ /
  1,8·10⁻³ / 3,7·10⁻² kt ; ordre 1 avec $d$ centré 3,6·10⁻⁷ / 5,7·10⁻⁶ / 7,6·10⁻⁵ / 2,2·10⁻³ / 4,0·10⁻² ; **ordre 2**
  1,7·10⁻⁸ / 5,4·10⁻⁸ / 5,7·10⁻⁷ / 6,9·10⁻⁵ / 2,7·10⁻³ ; rapport ordre 2 / ordre 1 = 0,04 / 0,01 / 0,01 / 0,04 / 0,08.
- Erreur d'ordre 2 au plus 5 % de $\sigma$ pour les locales, 32 % pour les globales ; part de candidates surestimées 33
  à 60 % (le biais optimiste disparaît) ; corrélation de rang 1,00, regret nul ; déplacement $Uq$ prédit à moins de 1 %
  en local, 3 % pour les globales.
- $d$ centré contre $d$ avant de COSA : écart médian 0,53 %, au plus 1,9 % (110/14). Un $d$ plus précis divise l'erreur
  du premier ordre par 13 à $r \approx 0{,}03$ (le régime en $r$ venait des différences finies), mais l'augmente un peu à
  partir de $r \approx 0{,}3$ (7,6·10⁻⁵ contre 4,7·10⁻⁵ kt).
- Défaut trouvé en route : à TWA 92° / TWS 15 kt (vitesse 23,74 kt) un décalage de +Fz pousse la vitesse sur sa borne
  de 24 kt ; $\partial V/\partial F_z$ vaut 25,6 avec la différence avant de COSA contre 31,7 avec un pas 8 fois plus
  petit (diagnostic hors notebook, rapporté au bilan 6.2) : la valeur de COSA est tronquée par la borne.

**(e) Verdict et limites.** Mesure sans promesse. La formule est vérifiée numériquement sur une condition et réduit
l'erreur de 13 à 80 fois. Limites : ancien VPP ; une condition pour la vérification ; conditions à inconnue libre non
couvertes ; 42 résolutions du VPP par condition au lieu de 6 ; références de la littérature (Fiacco 1976, 1978 ;
Shapiro 1985 ; Büskens et Maurer 2001) vérifiées pour leur existence seulement. Le second ordre n'est **pas** dans COSA
(le 18/12 l'utilisateur l'a jugé peut-être inutile ; à reprendre si les mesures le demandent).

**(f) Les figures.** Partie 5.4, « Profil : erreur de la prédiction du gain, premier et second ordre » (abscisse $r$,
ordonnée |gain prédit − gain vrai| [kt]) ; « Part de chaque condition dans l'erreur (groupe local, rayon 0,3) » au
premier et au second ordre (barres par condition).

### 4.3 Vérification 6 — Classement mélangé et forme sans remplacement (17/12)

**(a) La question.** COSA trie toutes ses candidates ensemble. Une lointaine surestimée peut-elle prendre la place
d'une proche qui gagnait vraiment ? Et le remplacement de $p$ par $q$ dans la formule d'ordre 2 coûte-t-il quelque
chose ?

**(b) La méthode.**
1. Les 200 candidates triées ensemble par $\mu + \kappa\sigma$, avec $\mu$ = COSA, ordre 1 ou ordre 2, et $\kappa$ = 1
   (valeur du run) ou 0 ; on regarde les `N_TOP` = 3 premières : nombre de globales, meilleur gain vrai, regret, part
   des paires (locale, globale) inversées, corrélation de rang. Ligne de référence : tri par le gain vrai.
2. Forme sans remplacement : la relation exacte est $p = \delta F(u_c + U p)$, avec
   $\Delta V_2^{(p)} = d\cdot p + \tfrac12 p^\top H p$ ; $p$ résolu par point fixe depuis $p = q$ (12 itérations).

**(c) Les conditions.** Mêmes candidates, gains vrais et conditions que la vérification 5.

**(d) Les résultats** (parties 5.5, 5.6, bilan 6.3).
- Aucune globale dans le top 3 (ni dans le top 15), aucune paire inversée, regret nul, pour les trois prédictions et
  les deux $\kappa$. La première de chaque tri est la vraie meilleure (gain vrai 3,59·10⁻⁴ kt à $r$ = 0,05). 8
  candidates seulement ont un gain vrai positif.
- Les deux globales les mieux placées perdent 0,034 et 0,035 kt ; l'erreur médiane des 40 globales vaut 0,045 kt, la
  plus grande 0,27 kt (lecture de `validite_delta_v_solves.csv` rapportée au bilan 6.3).
- Point fixe sur $p$ : dernière itération ≤ 3,4·10⁻⁹ kt. Erreurs médianes forme $q$ / forme $p$ : 1,73·10⁻⁸ / 1,72·10⁻⁸
  (r = 0,03) … 2,7·10⁻³ / 3,1·10⁻³ kt (globales) ; rapport $p/q$ = 1,00 / 1,01 / 1,10 / 1,12 / 1,18. Plus grande erreur
  d'ordre 2 pour une globale : 0,023 kt.

**(e) Verdict et limites.** Mesure sans promesse. Dans ce tirage, l'optimisme de la formule ne change pas les sections
résolues ; ce n'est **pas** une garantie (un seul tirage, 40 globales contre 128 par mise à jour dans COSA, fin de run
seulement). Le remplacement $p \to q$ ne coûte rien. Décision du 17/12 : une validation statistique du classement
mélangé (plusieurs tirages) est voulue, plus tard.

**(f) Les figures.** Partie 5.5, « Gain vrai des premières candidates de chaque tri (κ = 1) ; croix = candidate
globale » : abscisse rang donné par le tri, ordonnée gain vrai [kt].

### 4.4 Vérification 8 — La surface de Chebyshev par section : erreur selon le degré (17/12)

**(a) La question.** Le nouveau VPP ne peut pas appeler le co-krigeage ; il lit une surface polynomiale par section.
C'est une erreur de plus, l'**erreur d'interpolation**. Combien vaut-elle selon le degré, sur ce qui compte pour COSA
(vitesse, gain, sensibilités), et combien coûte chaque degré ?

**(b) La méthode.**
1. La fonction à recopier : $F(z; a, V) = \mu(z, a) + r(z)\, b(a)\, V^2$ (moyenne du co-krigeage + correction FSI
   proportionnelle à $V^2$, $r(z) = I_{xx}(\text{actuelle}) / I_{xx}(z)$).
2. Passage à $[-1, 1]$ : $u = 2(a - a_\min)/(a_\max - a_\min) - 1$ sur la boîte cant 0-8°, rake ±1,5°, yaw ±6°,
   vitesse 6-24 kt.
3. Polynômes de Chebyshev : $T_k(\cos\theta) = \cos k\theta$ ($T_0 = 1$, $T_1 = u$, $T_{k+1} = 2u T_k - T_{k-1}$).
   Nœuds de première espèce : $u_j = \cos\big((2j+1)\pi / (2(n+1))\big)$, $j = 0..n$ (plus serrés aux bords, contre le
   phénomène de Runge). Base produit $T_i T_j T_k$ (et $T_l$ en vitesse), « degré $n$ » = de 0 à $n$ dans chaque
   direction : $(n+1)^3$ coefficients en attitude, $(n+1)^4$ avec la vitesse.
4. Système carré $\mathbf V \mathbf c = \mathbf y$ (une équation par nœud) : une **interpolation** exacte aux nœuds,
   l'erreur vit entre eux. Conditionnement 2,83 (3-D) et 4,00 (4-D). Résolution direction par direction (produit de
   Kronecker), vérifiée égale à la résolution pleine (écart 4,7·10⁻¹⁶).
5. Mesures : efforts sur 2 000 points tirés au hasard (uniformes) dans la boîte ; dérivées par différences centrées
   (pas $h_1$ = 0,01° et $h_2$ = 0,032°, plancher de bruit 4,8·10⁻⁷ et 5,4·10⁻⁴) ; vitesse, gain et sensibilités du
   VPP contre le **degré 12** pris comme référence ; écart de la référence au modèle estimé au premier ordre
   $\delta^{(n)}_c = \sum_k (dV_c/dq_k)(S_n - F)_k(a_c, V_c)$, vérifié sur les écarts entre degrés.

**(c) Les conditions.** Modèle final du run du 25/11 (**avec FSI**), 49 conditions ; nouveau VPP par
`vpp_v3.SectionVPP` ; 13 sections (titulaire, 4 à $r$ = 0,3, 4 à $r$ = 1, 4 globales, tirées comme en 4.1) ; degrés 2
à 12 ; un processus, 2 fils, 17,4 min.

**(d) Les résultats** (bilan 5).
- Direction vitesse exacte dès le degré 2 (écart 10⁻¹⁷-10⁻¹⁶) ; la correction FSI pèse 8 à 19 % de l'étendue des
  efforts.
- Efforts : du degré 4 au degré 12, le pire écart relatif passe de 2,5·10⁻³ à 2,2·10⁻⁴ (Fx), un facteur 10 seulement ;
  les sections globales convergent plus vite (2,3·10⁻⁵ au degré 12).
- Dérivées premières aux équilibres : 1,2 % (degré 4) à 0,17 % (12) de la plus grande pente ; dérivées secondes : 20 %
  à 4,4 %, et jamais mieux que 30 % près des faces de la boîte.
- Contre le degré 12, pire écart sur le **gain** : 0,0039 kt (degré 2), 0,0053 (4), 0,00092 (6), 0,00023 (8),
  7·10⁻⁵ (10) ; vitesse d'une condition 0,018 / 0,029 / 0,0039 / 0,0016 / 0,00064 kt ; sensibilités 3 % / 0,74 % /
  0,51 % / 0,21 % (degrés 4 à 10). Référence à environ 4·10⁻⁵ kt du modèle (estimation).
- Équilibres : 3 666 convergés, aucun hors de la boîte ni sur une face ; 342 sur la borne de vitesse de 24 kt ; 35/6,6
  et 40/5,0 sans équilibre à tout degré (3,4 % du poids).
- Coût par section : 3,0 / 4,2 / 7,1 / 12,5 / 22 s (degrés 4 / 6 / 8 / 10 / 12, fichier isotrope) ; avec le degré 2 en
  vitesse seulement, même polynôme à 2·10⁻¹² kt près et partie VPP 5,3 s au lieu de 15,4 s au degré 12.
- Défaut repéré, non corrigé : `vpp_v3.section_rs_file` confond une surface 4-D de degré 7 ($8^4$) avec une 3-D de
  degré 15 ($16^3$).

**(e) Verdict et limites.** Mesure sans promesse. Le degré 4 laisse sur le gain un écart supérieur au gain minimal de
COSA (0,002 kt) ; dès le degré 6 il passe dessous. Interprétation non démontrée : convergence lente due au noyau
Matérn 5/2 près des points d'apprentissage. **Décision du 17/12 : degré 10 sur les trois angles, degré 2 en vitesse**
(degré 0 en vitesse en mode rigide). Limites : un seul modèle, 13 sections toutes moins bonnes que la titulaire, effet
sur les décisions non mesuré.

**(f) Les figures** (`html/surface_par_section.html`).
- Partie 1.4, coupe de Fy le long du yaw au centre de la boîte : à gauche Fy [coefficient] contre yaw [°] (modèle et
  degrés 2, 4, 8) ; à droite l'écart [coefficient], échelle log.
- Partie 2.3 : écart max / étendue de l'effort contre le degré $n$, deux panneaux (titulaire / 12 autres sections).
- Partie 2.4, « Différences finies du modèle : le plancher de bruit » : abscisse pas $h$ [°], ordonnée écart entre deux
  pas voisins / plus grande dérivée.
- Partie 3.3, « Équilibres au degré 12 dans la boîte (pointillés) » : cant contre yaw et cant contre rake.
- Partie 3.5, « Vitesse et gain : écart au degré de référence » : abscisse degré $n$, ordonnée écart au degré 12 [kt].
- Partie 3.6, « L'estimation au premier ordre contre l'écart mesuré entre degrés » : abscisse V(n) − V(12) mesuré,
  ordonnée δ(n) − δ(12) estimé.

---

## 5. Audit, instruments et runs de l'ancienne boucle (17-18/12)

### 5.1 Vérification 7 — Audit externe, instruments de mesure (lot 0) et banc d'essai (lot 1), 17/12

**(a) La question.** Un audit externe (`audit_2026-12-17.md`) conclut que COSA n'a pas de garantie d'exploration
(défaut 1.1), que le score de criblage est contredit par les runs (1.2), qu'un échec XFOIL est traité comme un échec
ponctuel (1.3) et que le résumé final est faux avec des NaN (1.4). Avant de corriger quoi que ce soit, il faut des
instruments justes (lot 0) et un banc qui échoue aujourd'hui (lot 1).

**(b) La méthode.**
- Lot 0 : la vitesse pondérée du résumé ignore désormais les valeurs manquantes au numérateur **et** au dénominateur
  (`run_real_vpp.weighted_speed`) ; le gain d'une mise à jour est gardé sous la clé `update_gain` ; le test de
  convergence ne compte que les gains positifs. Chaque point a un test (`cosa/tests/test_audit_instruments.py`).
- Lot 1, banc à deux bassins (`cosa/tests/two_basins.py`, vraies classes de COSA, codes et VPP analytiques).
  **La vérité**, sur 2 scores $z \in [-3, 3]^2$ et l'attitude :
  $$c_{d0}(z) = 0{,}02 - A_L\, e^{-|z - z_L|^2 / (2W^2)} - A_G\, e^{-|z - z_G|^2/(2W^2)},$$
  $A_L$ = 0,002, $A_G$ = 0,003, $W$ = 0,8, bassin local $z_L = (-1, 0)$, bassin global $z_G = (2, 1)$ ;
  $F_y = S_0 (\text{yaw} + c\, z_1)(1 + 0{,}02(\text{cant} - 4))$, $F_x = -[c_{d0}(z) + K_I F_y^2] - 0{,}002\,\text{rake}^2$,
  $S_0$ = 0,1, $K_I$ = 0,05 ; le niveau 1 a un biais (portance × 1,05, $K_I$ × 0,9, terme $-0{,}0005\, z_2$). Le VPP de
  chaque condition équilibre la force latérale : $\text{yaw}^* = -c\, z_1 + T/S_0$, vitesse $V = V_0 + G F_x$, avec
  $V_0$ = 13, $G$ = 100, conditions (45°, 12 kt) avec $T$ = 0,1 et (60°, 16 kt) avec $T$ = 0,2. Donc
  $V(z) = V_0 - G[c_{d0}(z) + K_I T^2]$ : bassins de 0,2 et 0,3 kt, optimum en $z_G$ quel que soit $c$. Le
  **décalage** $c$ (degrés de yaw par unité de score) rend le problème difficile : l'attitude d'équilibre bouge avec la
  section. Plan de départ : 60 points au niveau 1 (sections uniformes dans la boîte, attitudes par hypercube latin),
  15 au niveau 2 (maximin parmi les premiers) ; réglages des vrais runs (lots de 16, 256 criblées, trio, $\kappa$ = 1,
  rayon 1, gain minimal 0,002 kt, convergence (10, 0,01), 3 redémarrages, graine de criblage 1000 + graine).
  **Perte** = $V(z_G) - V(\text{titulaire finale})$.
- Lot 1, cas limites du GP (`cosa/tests/test_gp_edges.py`) et erreur de criblage le long d'un run
  (`cosa/scripts/screening_error.py`) : pour chaque candidate du trio, gain prédit contre gain du VPP sur le même
  modèle, lus dans `updates.json`.

**(c) Les conditions.** Banc : 40 lots, mode « pool », $c$ = 0,5 et 1,0, graines 0, 1, 2. Erreur de criblage : runs du
25/11, du 17/12 et du 18/12 (sortie du script relue le 20/12 ; le script ne fait que lire `updates.json`).

**(d) Les résultats.**
- Banc (docstring de `test_two_basins.py`, mesures du 17/12) : $c$ = 0,5, perte 0,0000 kt pour les 3 graines (136 /
  405, 133 / 421, 131 / 420 calculs dans le bassin global / au total) ; $c$ = 1,0, perte 0,1000 kt pour les 3 graines
  (3 / 291, 3 / 257, 4 / 259). Le test à $c$ = 1 est marqué « échec attendu strict » : le jour où il passe, la suite le
  signale.
- Cas limites du GP (docstring de `test_gp_edges.py`) : `gain_variance` égale la covariance jointe à 5·10⁻¹¹ près ; la
  réduction promise par l'enrichissement égale la réduction obtenue (10⁻¹² à 2·10⁻¹¹) ; données dégénérées finies ;
  vérité lisse couverte à 100 %, vérité avec un saut de 0,5 couverte à 19-37 % près du saut (limite connue d'un noyau
  stationnaire).
- Erreur de criblage (sortie du script, relue le 20/12) : run du 25/11, 210 candidates, 155 prédites gagnantes dont
  53 % perdent, |erreur| / σ médian 5,8 ; premier tiers du run 69 % perdent, 17,7 σ.

**(e) Verdict et limites.** Mesure sans promesse : le défaut d'exploration est reproduit (0 sur 3 à 1°/score) et sert
de cible. Le banc a 2 scores et 2 conditions : il teste un mécanisme, pas la difficulté du vrai problème.

**(f) Les figures.** Aucune (tests et script en texte).

### 5.2 Vérification 9 — Le run de nuit du 17/12 (ancienne boucle, nouveau VPP, rigide)

**(a) La question.** Premier run réel de COSA (ancienne boucle) avec le nouveau VPP exact, **foil rigide**. Que
trouve-t-il, combien de temps passe-t-il dans quoi, et l'erreur du criblage baisse-t-elle avec des sensibilités
exactes ?

**(b) La méthode.** Ancienne boucle telle quelle (`run_real_vpp.py --vpp exact`), surface par section de degré 10 ;
lecture des fichiers du run (`results/summary.txt`, `run.log`, `data/evaluations.csv`, `results/updates.json`,
`results/profile_profile_v3.csv`).

**(c) Les conditions.** Dossier `cosa/runs/2026-12-17_1837_vpp_exact_rigid_profile_v3_k10` (`config.json`) : domaine
convexe, $k$ = 10, profil `profile_v3` (32 conditions de poids 1/32 : près TWA 34-47°, TWS 9-15 kt ; travers TWA
68-92°, TWS 8,6-12,4 kt), niveaux `nf_llt` et `avl`, transition forcée à 3 % sans repli à 5 %, plan de départ 256 /
64, lots de 16, 10 processus de codes, 6 processus VPP, graine 0, 3 redémarrages, 600 min au plus.

**(d) Les résultats.**
- Durée 596,5 min ; 74 lots ; plan de départ 21,1 min (niveau 2 : 56 réussis sur 64) ; boucle finie à 564,5 min ;
  validation jusqu'à 596,4 min. Plan final (1 189, 334) points.
- Meilleure section 13,0412 kt contre 12,8861 kt pour la section actuelle (+0,155 kt, corrigé par le niveau 2, 32
  conditions, 100 % de la probabilité). Optima des 4 régions : 13,0388 / 13,0402 / 13,0410 / 13,0394 kt.
- Par allure (lu dans `profile_profile_v3.csv`, vitesses du modèle, non corrigées par le niveau 2) : au près, −0,094 kt
  en moyenne, la section gagne sur 3 conditions sur 16 (de −0,483 à +0,177 kt) ; au travers, +0,399 kt en moyenne,
  gagne sur 16 sur 16 (+0,188 à +0,679 kt). L'optimiseur échange le près contre le travers (poids 50/50).
- Calculs : niveau 1, 1 349 calculs (474 s) ; niveau 2, 762 calculs (176 925 s = 49,1 h de temps de code) dont
  **312 échecs** (31,26 h, tous des dépassements de 3 × 120 s, durée 360,3 à 361,4 s, message « polar end gap »), sur
  128 sections ; 260 lignes « level 2 failed » dans le journal.
- Validation : region_1 et region_3 validées par le niveau 2 sur 18,8 % et 43,8 % de la probabilité seulement.
- Erreur de criblage (script relu le 20/12) : 225 candidates, 151 prédites gagnantes dont **23 %** perdent ; |erreur| /
  σ médian **0,3** (25/11 : 53 % et 5,8) ; quantile 90 % de l'erreur +0,0080 kt (premier tiers : +0,0617 kt).

**(e) Verdict et limites.** Mesure sans promesse. L'erreur de criblage baisse nettement, mais le bateau, le profil et
la FSI ont changé en même temps : la baisse ne peut pas être attribuée aux seules dérivées exactes. Les échecs XFOIL
restent le premier poste de temps (partie 10). Foil rigide.

**(f) Les figures.** Celles du run, hors notebooks : `figures/index.html`, `convergence.html`, `speeds.html`,
`sections.html`, `validation.html`, `profile_profile_v3.html` dans le dossier du run.

### 5.3 Vérification 10 — Le run de référence du 18/12 sur une seule condition

**(a) La question.** Pour juger la nouvelle boucle, il faut une référence : l'ancienne boucle sur **une** condition
(TWA 80°, TWS 10,5 kt, profil `profile_1cond`, choix d'essai, pas une loi d'usage), même domaine et mêmes codes que la
carte de vérité.

**(b) La méthode.** Ancienne boucle, nouveau VPP rigide, criblage au premier ordre ; lecture des fichiers du run.

**(c) Les conditions.** `cosa/runs/2026-12-18_1313_ref_1cond_free_nf100` : domaine libre, $I_{xx}/v \ge$ 9,8812·10⁻⁴ =
1 × la section actuelle (fibre neutre), 120 min, 10 processus de codes, 6 VPP, lots de 16, 3 redémarrages.

**(d) Les résultats** (`summary.txt`, `run.log`, `evaluations.csv`).
- Durée 127,1 min ; 22 lots ; plan de départ 11,0 min (niveau 2 : 63 sur 64) ; plan final (526, 160).
- Meilleure section 14,2150 kt contre 13,7389 kt (+0,476 kt, corrigé par le niveau 2, une condition).
- Niveau 1 : 528 calculs (217 s) ; niveau 2 : 189 calculs (27 142 s = 7,5 h), dont 27 échecs (2,71 h) sur 16 sections.
- Erreur de criblage : 69 candidates, 51 prédites gagnantes dont **39 %** perdent, |erreur| / σ médian 0,6.

**(e) Verdict et limites.** Mesure sans promesse : c'est la référence de la comparaison sur une condition. Une
condition n'est pas une loi d'usage ; foil rigide. Un run court sur `profile_v5` lancé à 12:10 le même jour a été
arrêté à la main après 27 min et n'est pas exploitable.

**(f) Les figures.** Celles du dossier du run (`figures/`).

---

## 6. Les preuves de la boucle v2 : `verifications_boucle_cosa.ipynb` (18-19/12)

Le notebook suit le plan `plan_boucle_v2.md` : un lot à la fois, chaque partie avec **la promesse**, **la mesure**
(calculée dans les cellules, avec des `assert`), **le verdict** (critère chiffré écrit avant la mesure), **les
limites**. Son tableau de tête récapitule les verdicts. Tout y est rigide. Export :
[html/verifications_boucle_cosa.html](html/verifications_boucle_cosa.html).

### 6.1 Partie A — Le point fixe VPP ↔ codes (vérifications 11, 12, 13), 18/12

**(a) La question.** Pour juger une section, COSA résout le VPP sur un **modèle** des efforts. Le point fixe corrige
ce modèle là où le bateau navigue vraiment. Converge-t-il (P1) ? Redonne-t-il la vitesse des codes (P2) ? Même loin
des données et avec un modèle grossier (P3) ?

**(b) La méthode.**
1. **Le point fixe**, condition par condition : tour 0, VPP sur le modèle → attitudes $a_c^{(0)}$ ; tour $k$ : codes
   aux 9 attitudes $a_c^{(k)}$ (l'écart modèle − code est noté avant injection), injection par **conditionnement**
   (sans réajuster), nouvelle résolution → $a_c^{(k+1)}$. Arrêt quand toutes les attitudes bougent de moins de 10⁻³° et
   toutes les vitesses de moins de 10⁻⁴ kt, ou après 10 tours. Le module `point_fixe.py` est testé
   (`test_point_fixe.py`) sur un cas analytique : effort $F = (2 + z)a + 0{,}25 a^2$, modèle = dernière observation +
   pente fixe $b$ ; le VPP sur ce modèle fait $a_{k+1} = a_k + (T - F(a_k))/b$ (méthode de la corde), de facteur de
   contraction $1 - F'(a^*)/b$ : convergence si $0{,}5\,F'(a^*) < b$.
2. **La référence « par les codes »** : le code aux $(n+1)^3$ nœuds de Chebyshev de la boîte d'attitudes, le polynôme
   de degré $n$ qui passe par ces valeurs, le VPP résolu dessus ; $n$ = 4 (125 calculs) partout, $n$ = 6 (343) sur un
   sous-ensemble. Son erreur propre $\varepsilon = \max|V_{d6} - V_{d4}|$.
3. Vérifications : la surface de degré 4 donnée au VPP ou interpolée au degré 10 donne les mêmes équilibres
   (4,5·10⁻¹¹ kt) ; la résolution du notebook redonne exactement celle de COSA (écart 0).
4. Écarts : $e_c = V_\text{point fixe} - V_\text{réf}$ par condition, $E_w$ = écart de vitesse pondérée.
5. **Critères écrits avant** : P1 tenue si tous convergent en 5 tours au plus, partielle si 80 % en 10 ; P2 tenue si
   $|e_c| \le \varepsilon$ partout, partielle si $|E_w| \le$ 0,002 kt partout ; P3 = P1 et P2 sur les points fixes
   partis de M2 ou sur une section lointaine.
6. Diagnostic hors critère : erreur de la référence en $a^*$ traduite en vitesse,
   $\delta_\text{réf} = \partial V/\partial C \cdot (F_\text{code}(a^*) - F_\text{réf}(a^*))$.

**(c) Les conditions.** Modèle final du run du 17/12 (M1 : 1 189 + 334 points) et modèle grossier M2 (même classe,
plan de départ seul : 256 + 56, hyperparamètres réajustés) ; 9 conditions de `profile_v5` ; 16 sections : actuelle,
titulaire, 4 proches à 0,3 et 4 à 1 (`local_sections`, graines 1 et 2, loi $z_0 + \rho\xi/\sqrt{10}$), 6 lointaines
(`global_sections`, graine 3). Expériences : **E1** (VPP sur la prédiction de niveau 1, codes de niveau 1, 32 points
fixes), **E1r** (pareil avec réajustement à chaque tour, 6), **E2** (VPP sur le niveau haut, les deux codes à chaque
équilibre, 4 sections au niveau 2, 8). Niveau 2 : un calcul d'essai d'abord par section. 8 processus de codes, 4 VPP.

**(d) Les résultats** (tableau de tête et sections 1 à 6 de la partie).
- P1 : 46 points fixes sur 46 convergent ; tours : 2 en médiane, 3 au plus ; aucun cycle.
- Référence : $\varepsilon$ = 0,00319 kt par condition au niveau 1, 0,00200 au niveau 2 ; 0,00047 et 0,00046 kt sur la
  vitesse pondérée. La référence de degré 4 n'est donc pas assez précise pour juger à 0,002 kt près.
- P2 : max $|e_c|$ = 0,0049 kt (1,5 $\varepsilon$), max $|E_w|$ = 0,0009 kt, 414 conditions. E1 : $|E_{w,0}|$ médian
  0,00231 kt (modèle seul) → 0,00052 kt (point fixe). E2 : 0,00583 → 0,00027 kt. Contre la référence de degré 6
  (72 conditions en E1) : max 0,00488 → 0,00169 kt ; médiane de $|e - \delta_\text{réf}|$ 0,00007 kt.
- P3 : 32/32 convergés (2 tours en médiane, 3 au plus), mêmes écarts maximaux.
- Aucune inconnue libre dans les 414 conditions (ensemble actif « Flat high » partout) : le biais du second ordre n'a
  pas pu être testé. Réajuster ou conditionner : écart de vitesse au plus 0,00031 kt.
- Coût pour juger une section : niveau 1, surface de degré 4 = 125 calculs (29,4 s de code) contre point fixe 18 à
  20 calculs (3,3 à 3,8 s) ; niveau 2, surface 125 calculs (699 s) contre point fixe 20 à 27 calculs (117 à 151 s,
  plus autant de calculs de niveau 1) ; polaire : 157 s en moyenne sur 4 essais, aucun échec ; 3 à 4 résolutions du VPP
  par point fixe.

**(e) Verdicts et limites.** P1 **tenue** ; P2 **partielle** ; P3 **partielle**. P2 et P3 sont partielles parce que la
référence de degré 4 se trompe elle-même de plus que la marge. Une relecture indépendante (18/12 au soir, références
re-résolues à part, rapportée dans `plan_boucle_v2.md`) donne les mêmes chiffres. Limites : 16 sections, 9 conditions
où l'équilibre est partout fixé par les équations, niveau 2 sur 4 sections ; $\varepsilon$ mesuré sur 4 sections
seulement ; le point fixe ne sert que les conditions résolues (une autre condition demande de nouveaux tours) ; M2 est
reconstruit aujourd'hui. Décision de l'utilisateur : le point fixe juge les sections dans la nouvelle boucle.

**(f) Les figures.**
- Section 1, « Déplacement de l'équilibre d'un tour au suivant » : abscisse tour, ordonnée plus grand déplacement
  d'attitude [°] (log), tirets = tolérance 10⁻³°.
- Section 2, « Ce que disait le modèle seul, et la limite du point fixe » : |écart de vitesse pondérée à la
  référence| [kt] au tour 0 et à la convergence.
- Section 2 bis, « Écart à la référence contre l'erreur de la référence en a* » : abscisse $\delta_\text{réf}$ [kt],
  ordonnée $e$ [kt].

### 6.2 Partie B1 — Réévaluer les sections déjà vues (vérification 14), 18/12

**(a) La question.** Une section jugée tôt avec un modèle grossier, puis écartée, n'est jamais revue. Re-résoudre les
sections déjà vues avec le modèle amélioré corrige-t-il des choix anciens, à coût faible ? (Option
`--reevaluate-every n` : toutes les $n$ mises à jour, l'archive est notée par $\mu + \kappa\sigma$ et les 3
meilleures sont résolues par le VPP.)

**(b) La méthode.** Rejeu complet du run du 17/12 sur son modèle final : retrouver les sections résolues à chaque
mise à jour (`updates.json` ne garde pas les scores du trio ; on les retrouve par les points `near_state` de
`history.csv`), les re-résoudre, comparer. **Critère écrit avant** : (a) une mise à jour où une section résolue avec la
gagnante est plus rapide qu'elle de plus de 0,002 kt sur le modèle final ; (b) la meilleure section de l'archive est
parmi les 3 choisies par la note ; (c) réévaluer tous les 5 pas coûte au plus 5 % du run. Tenue si (a), (b), (c).

**(c) Les conditions.** Run du 17/12, 75 mises à jour, **32 conditions** de `profile_v3` ; VPP seul, aucun code ; 4
processus. Vérification : la section finale redonne exactement les vitesses du run (écart 0).

**(d) Les résultats.**
- 170 écartées sur 170 retrouvées ; 226 sections distinctes (296 couples section, mise à jour), re-résolues en 9,0
  min, 0 échec sur 7 232 résolutions.
- Dérive d'une même section entre son modèle et le modèle final : |écart| médian 0,35 / 0,58 / 0,36 mkt par tiers du
  run, au plus 9,47 mkt.
- (a) La gagnante reste la plus rapide de sa mise à jour dans 58 cas sur 74 ; battue de plus de 0,002 kt dans 4.
- (b) La note classe l'archive avec une corrélation de rang 0,99 ; la vraie meilleure est parmi les 3 choisies.
- (c) Une section 9,7 s, classement de 226 sections 64,4 s ; tous les 5 pas : 3,06 % du run (tous les pas : 16,2 % ;
  tous les 25 : 0,44 %).
- (d, hors critère) Aucune écartée ne bat la section finale ; la meilleure est à −0,36 mkt.
- Option `--recheck-last` montrée sur le banc à deux bassins ($c$ = 1, graine 0, 20 lots) : erreur RMS du gain
  « prédit alors » 44,72 mkt contre « vu au pas suivant » 14,13 mkt en première moitié du run ; 0,76 contre 0,15 mkt
  en seconde moitié.

**(e) Verdict et limites.** **Tenue.** Mais : sections retrouvées et non enregistrées ; tout est jugé sur le modèle
final (pas les codes) ; la règle n'est testée qu'en fin de run (« aurait-elle changé le chemin du run ? » n'est pas
mesuré) ; la note reste une formule locale. Le banc à deux bassins échoue toujours avec cette option.

**(f) Les figures.** Section 3, « Même section, modèle de la mise à jour contre modèle final » (abscisse mise à jour,
ordonnée V(modèle u) − V(modèle final) [mkt]) ; section 4, « Écart de la meilleure écartée à la gagnante, au moment du
jugement et à la fin » ; section 5, « Les sections écartées, rejugées sur le modèle final » (abscisse mise à jour où
elle a été écartée, ordonnée écart à la section finale [mkt]) ; section 6, « Archive : note du criblage contre VPP,
autour de la section finale » (abscisse μ avec barres σ, ordonnée gain vrai [mkt]) ; section 8, « Deux bassins : gain
d'une section sur le titulaire, au pas n et au pas n + 1 ».

### 6.3 Partie B2 — Un pas de gradient en plus du tirage (vérification 15), 18/12

**(a) La question.** En 10 dimensions, 128 tirages couvrent mal la zone de confiance. Le gradient du gain prédit
propose-t-il de meilleures candidates ?

**(b) La méthode.** Gain prédit autour de $z_0$ :
$\mu(z) = \sum_c w_c d_c\cdot[F(z, a_c) - F(z_0, a_c)] / \sum_c w_c$, pente
$g = \sum_c w_c d_c\cdot \partial F/\partial z(z_0, a_c) / \sum_c w_c$ (différences centrées de `predict`, vérifiées
contre la dérivée analytique du noyau de Matérn 5/2). Candidates $z_0 + t\, r\, g/\lVert g\rVert$, $t$ = 1/3, 2/3, 1 ;
une candidate hors famille est abandonnée. **Critère** : (a) part des couples (centre, rayon) où une candidate du
gradient reste dans la famille ; (b) part de ceux où elle bat de plus de 0,002 kt la meilleure des 3 tirées gardées
par le criblage ; tenue si (a) ≥ 75 % et (b) ≥ 75 %, partielle si (b) ≥ 50 %.

**(c) Les conditions.** Même rejeu que B1 ; 6 centres (section finale, départ du run, premier titulaire de chaque
région) × 3 rayons (0,1, 0,3, 1) ; 128 tirées + 3 du gradient par couple.

**(d) Les résultats.** Gradient vérifié (erreur relative 1,3·10⁻⁶ au pas de COSA). (a) 6 couples sur 18 (33 %),
aucun à la section finale (la pente pousse contre la contrainte). (b) mieux de plus de 0,002 kt dans 1 couple sur 6
(17 %), mieux tout court dans 3, écart médian +0,50 mkt.

**(e) Verdict et limites.** **Non tenue.** Modèle figé, version simple (pas de projection le long de la contrainte),
un seul pas, peu de centres. L'option reste éteinte par défaut.

**(f) Les figures.** « Gradient du gain prédit en la section finale : erreur contre le pas » ; « Candidates du gradient
et meilleures tirées : prédiction contre VPP » (abscisse μ [mkt], ordonnée gain vrai [mkt]).

### 6.4 Partie C — Les échecs du niveau 2 traités par section (vérification 16), 18/12

**(a) La question.** Quand la polaire XFOIL échoue, tous les points de niveau 2 de la section échouent (≈ 360 s
chacun), mais la boucle n'exclut qu'un voisinage de 10⁻³ du point. Traiter l'échec comme une propriété de la section
supprime-t-il les échecs répétés, sans changer ce que la boucle apprend ?

**(b) La méthode.** Règle (`--hf-by-section`) : une **sonde** d'abord (un seul calcul de niveau 2 pour une section
nouvelle, les autres seulement si elle réussit) ; une section en échec n'est plus redemandée au niveau 2 ; un titulaire
sans calcul de niveau 2 propre est signalé. **Rejeu** sur les lots enregistrés de 4 runs (aucun code lancé).
**Critère** : (a) plus aucun échec répété ; (b) tous les calculs retirés avaient échoué (le modèle reçoit les mêmes
points) ; (c) sur le banc à deux bassins muni d'une région d'échec (rayon 0,4 autour du bassin local), exactement un
échec par section en échec avec l'option, plus sans. Tenue si (a), (b), (c) ; non tenue si (a) ou (c) échoue.

**(c) Les conditions.** Runs du 17/12, du 18/12, du 25/11 et du 12/11 ; banc $c$ = 1, graine 0, 40 lots.

**(d) Les résultats.**
- Faits : 17/12, 762 calculs de niveau 2 sur 327 sections, 312 échecs (31,26 h sur 49,15 h), 128 premiers échecs et
  184 répétitions ; 18/12 : 189, 27 échecs (2,71 h sur 7,54 h) ; 25/11 : 786, 154 échecs ; 12/11 : 822, 354 échecs
  dont 10 non liés à la polaire. Des sections réussissent **après** un échec (6, 0, 2, 5) : l'échec dépend aussi de la
  limite de temps, donc de la charge.
- (a) 0 échec répété restant ; non dépensé : 20,5 h (42 % du temps de niveau 2), 2,0 h (26 %), 11,6 h (33 %), 15,2 h
  (29 %), dont des polaires calculées en double évitées (110, 23, 119, 92) ; non récupéré : 334 premiers échecs
  (33,5 h).
- (b) 12 calculs réussis retirés sur 970 points de niveau 2 du modèle (4, 0, 3, 5).
- (c) Le banc n'exerce pas la règle : 3 échecs avec et sans l'option, aucune section en double échec sans elle.

**(e) Verdict et limites.** **Non tenue** au critère écrit ((b) et (c) échouent). Le niveau 2 reste sans données là où
XFOIL échoue ; la règle ne lit pas le message d'erreur (un échec AVL ferme aussi la section) ; rejeu de la séquence
enregistrée, pas nouveau run. Question ouverte : accepter de perdre environ 1 % des calculs réussis pour 26 à 42 % du
temps de niveau 2, ou affiner (relancer une fois les dépassements de temps).

**(f) Les figures.** « Run du 17/12 : durée des calculs haut niveau (AVL × XFOIL) » (histogramme, abscisse log10 de la
durée [s]) ; « Rejeu de la règle : temps de code haut niveau, par run ».

### 6.5 Partie D — Le modèle de vitesse induit (vérifications 17 à 20), 18/12

**L'idée commune.** Le modèle des efforts, passé dans le VPP, induit un modèle de la vitesse sur l'espace des
sections : sa **valeur** est le VPP résolu sur la moyenne ; son **incertitude** vient du théorème de l'enveloppe. Au
premier ordre, l'erreur de vitesse ne dépend de l'erreur du modèle $\varepsilon = F - \text{moyenne}$ qu'à l'équilibre :
$\delta V_c = d_c(z)\cdot \varepsilon(z, a_c(z))$. L'erreur du gain est donc une combinaison linéaire de l'erreur
gaussienne du modèle en $2C$ points :
$$e(z) = \frac{\sum_c w_c [d_c(z)\cdot\varepsilon(z, a_c(z)) - d_c(z_0)\cdot\varepsilon(z_0, a_c(z_0))]}{\sum_c w_c},$$
gaussienne, de variance exacte (fonction `gain_covariance`, avec $b_{ick} = w_c d_{ick}/\sum_c w_c$ et $W = L^{-1}c(D,\cdot)$) :
$$\mathrm{Cov}(G_i, G_j) = \sum_k b_i^\top c(X_i, X_j) b_j - b_i^\top c(X_i, X_0) b_0 - b_0^\top c(X_0, X_j) b_j + b_0^\top c(X_0, X_0) b_0 - (W_i b_i - W_0 b_0)^\top (W_j b_j - W_0 b_0).$$
L'**amélioration espérée** : $EI(z) = \mu\,\Phi(\mu/\sigma) + \sigma\,\varphi(\mu/\sigma)$ ($\max(\mu, 0)$ si $\sigma = 0$).
**Distance aux données** : $\sqrt{\sum_i ((z_i - z'_i)/((b_i - a_i)\ell_i))^2}$ vers la section calculée la plus proche ;
une section est **lointaine** si cette distance dépasse l'échelle $r$ ; quand il n'en reste plus, $r \to r/2$.

**Conditions communes.** Modèle final du run du 18/12 (526 + 160 points, une seule condition) ; vérité = copie figée de
la carte de vérité (67 sections, 66 utilisées hors titulaire), surfaces de degré 4 au niveau 2, 9 conditions ; VPP
exact rigide, 4 processus. Longueurs retenues (choix ouvert) : celles de la correction $\delta_2$, la plus courte des 6
efforts (0,44 à 0,75 de la boîte), vers les 132 sections qui ont des données de niveau 2. Avec les longueurs a priori
du niveau haut entier (2,3 à 7,3), 0 % des sections de la carte seraient lointaines ; avec ce choix, 20,9 % à l'échelle
1. Part de la variance a posteriori portée par $\delta_2$ : 0,40 (Fx) à 0,67 (Mz).

**Vérification 17 — D1.** *(a)* L'erreur de vitesse ne dépend-elle, au premier ordre, que de l'erreur à l'équilibre ?
*(b)* On ajoute une **bosse** gaussienne en attitude (largeur 0,2 de la boîte, amplitude $t$ × étendue de l'effort,
$t$ ∈ {10⁻³, 3·10⁻³, 10⁻², 3·10⁻²}, et 10⁻⁹ pour le plancher du solveur) aux coefficients de la surface : (i) centrée
sur l'équilibre, prédiction $\Delta V = t\, d\cdot\text{bosse}(a_c)$ ; (ii-a) centrée à une largeur et décalée pour être
nulle à l'équilibre (pente non nulle) ; (ii-b) nulle avec sa pente. Prédiction pour (ii) : $\Delta V = 0$. Critère : (i)
erreur relative ≤ 1 % et pente log-log entre 0,95 et 1,05 ; (ii) $|\Delta V| \le \max(1\,\%\ \text{de}\ |\Delta V_{(i)}|,\ 10 \times \text{plancher})$.
*(c)* 4 sections × 9 conditions × 2 efforts dominants = 216 séries, 1 116 résolutions, 0 échec. *(d)* 216/216
conformes ; (i) erreur relative au plus 0,48 % à $t$ = 10⁻³, pentes 0,956 à 1,027 ; (ii) $|\Delta V|$ au plus 4,6·10⁻⁸
fois le cas (i) (au plus 4,0·10⁻¹¹ kt ; plancher 1,8·10⁻¹² kt). *(e)* **Tenue.** Limites : toutes les séries ont $d = 0$
(l'inconnue libre n'est pas exercée) ; la bosse est ajoutée à la surface lue par le VPP. *(f)* Deux panneaux : $|\Delta V|$
contre $t$, cas (i) puis cas (ii).

**Vérification 18 — D2.** *(a)* L'écart-type généralisé du gain est-il calibré, y compris loin des données ? *(b)* Pour
chaque section : $z = (\text{gain vrai} - \mu)/\sigma$. Critère : dans chaque case {1 condition, 9 conditions} × {proche,
loin} d'au moins 10 sections, $|z| \le 2$ pour au moins 90 % et $|z| \le 1$ entre 50 et 85 % (une gaussienne donne
95,4 % et 68,3 %) ; même mesure pour la formule actuelle de COSA. *(c)* 66 sections (52 proches, 14 lointaines).
*(d)* Modèle induit : $|z| \le 2$ pour 100 % dans les 4 cases ; $|z| \le 1$ pour 98 % (1 condition, proche), 86 %
(loin), 96 % (9 conditions, proche), 86 % (loin) ; σ médian 35,0 / 40,7 / 24,0 / 27,2 mkt pour une erreur RMS de μ de
17,6 / 28,0 / 13,8 / 20,5 mkt. Formule actuelle de COSA : $|z| \le 2$ pour 31 / 50 / 8 / 29 % ; erreur RMS de μ 117 /
113 / 136 / 144 mkt. Par tiers de distance (9 conditions) : σ médian 22,7 → 25,0 → 26,9 mkt, erreur RMS 12,3 → 10,7 →
21,2 mkt. *(e)* **Non tenue** : 0 case calibrée sur 4, parce que σ est **trop grand** (environ deux fois près des
données), jamais trop petit. La formule actuelle de COSA se trompe lourdement loin de la titulaire. Limites : vérité de
degré 4 (erreur ≈ 0,5 mkt pondérée, jusqu'à 3 mkt par condition, hors de σ) ; une titulaire, un modèle, hyperparamètres
figés ; le biais du second ordre n'est pas dans σ. *(f)* Gain vrai contre gain prédit, et $z$ contre la distance de
corrélation à la donnée la plus proche.

**Vérification 19 — D2b.** *(a)* L'EI met-elle en tête des sections vraiment bonnes ? *(b)* Critère : (1) le gain vrai
moyen du premier décile selon l'EI dépasse celui de toutes les sections de plus de 2 erreurs-types d'un décile tiré
au hasard ; (2) la meilleure vraie est dans ce décile ; avec 1 et 9 conditions. *(d)* 1 condition : décile EI (7
sections) −353,2 mkt contre −715,2 (2 ET = 228,3), meilleure vraie dedans, corrélation de rang 0,82 (μ seul 0,997,
criblage actuel 0,98) ; 9 conditions : −71,2 contre −267,0 (2 ET = 127,8), meilleure vraie dedans, rang 0,88 (criblage
actuel 0,93). Aucune section de la carte ne bat la titulaire (meilleur gain vrai −107 et −34 mkt). *(e)* **Tenue.**
L'EI sacrifie une partie du classement à l'exploration, comme voulu ; le test porte sur le classement relatif.

**Vérification 20 — D3.** *(a)* La règle « loin + division par 2 » couvre-t-elle le domaine ? *(b)* Candidates : les
2 048 premières sections admissibles d'une suite de Sobol **brouillée** (graine 0) sur la boîte des scores (indices
jusqu'à 90 513) ; témoin : 1 024 sections d'une autre suite (graine 1), jamais candidates ; départ : les sections du run
avec données de niveau 2 ; on ajoute la première lointaine dans l'ordre de la suite ; quand il n'en reste plus,
$r \to r/2$. Critère : à chaque échelle couverte $r$, le plus grand trou du témoin est au plus $2r$ ; tenue si vrai à
chaque échelle et au moins deux échelles atteintes sans épuiser les candidates. *(d)* Au départ 16 % des candidates
lointaines à $r$ = 1 ; couvert à $r$ = 1 après 92 ajouts (trou témoin 1,23 → 1,13), à $r$ = 1/2 après 1 755 de plus
(trou 0,815) ; à $r$ = 1/4, candidates épuisées, trou 0,815. Diviser l'échelle par 2 a coûté environ 19 fois plus de
sections (dimension effective ≈ 4,2). À 3 lointaines par itération : environ 31 itérations pour $r$ = 1, 600 pour 1/2.
*(e)* **Non tenue** (faute de candidates à 1/4). Limites : ensemble fini (dans la boucle la suite se prolonge),
distances figées. *(f)* Trou témoin contre le nombre de sections ajoutées.

### 6.6 Partie E — La nouvelle boucle : un EGO sur les sections (vérifications 21 à 24), 18/12

**(a) La boucle.** `cosa/src/loop_v2.py`, une itération : 1) titulaire résolue sur le modèle ; 2) **proches** : 128
points d'une suite de Sobol brouillée (graine + itération) dans la boule de confiance (rayon × 1,5 si la titulaire
change d'au moins 0,002 kt, × 0,7 sinon, entre 0,1 et 3), gain par la formule à l'attitude de la titulaire, EI ;
3) **lointaines** : les 64 points suivants d'**une** suite de Sobol reprise d'une itération à l'autre, admissibles et à
plus d'une distance de corrélation des données de niveau 2 ; gain par le VPP sur le modèle, σ à leur propre équilibre,
EI ; 4) archive tous les 5 pas ; 5) sélection des 6 proches et 3 lointaines de plus grande EI ; 6) **niveau** de chaque
section = celui qui maximise le rapport
$$\frac{\text{réduction de la variance de son gain par des calculs aux niveaux } 1..l \text{ à ses équilibres}}{\sum_{j=1}^{l} \big(n_\text{points}\, t_j + t^\text{polaire}_j\big)},$$
($t_j$ : temps moyen mesuré d'un calcul ; tant qu'un niveau n'est pas mesuré, les coûts de réglage 1 et 6) ; puis les
points fixes ; échecs par section (partie C) ; 7) comparaison sur le modèle mis à jour ; **équité** : celle de la
gagnante ou de la titulaire qui n'a pas de calcul de niveau 2 en reçoit un ; 8) enregistrements. Seul le budget arrête
la boucle.

**Le banc.** Celui de la vérification 7, avec un VPP exact et des temps de codes modélisés (niveau 1 : 0,4 s ; niveau
2 : 8 s par attitude + polaire 220 s au premier calcul d'une section). Budget = temps de codes de la boucle (plan de
départ exclu). **Plus grand trou** : sur 1 024 sections fixes (Sobol, graine 2026), la plus grande distance à la section
calculée la plus proche, dans le cube unité. Un essai de mise au point ($c$ = 1, graine 0, 20 itérations) a précédé
l'écriture des critères ; aucun réglage n'en a été tiré.

**Vérification 21 — E1.** *(b)* Critère : perte v2 ≤ 0,001 kt dans les 6 cas ($c$ = 0,5 et 1 ; graines 0, 1, 2), au même
budget que l'ancienne boucle. *(d)* Ancienne boucle : s'arrête seule après 16 à 26 lots, budget B de 2 152 à 3 121 s ;
perte 0 à $c$ = 0,5, **0,1000 kt** dans les 3 cas $c$ = 1 (3, 3, 4 calculs dans le bassin global). v2 : perte 0,0000 kt
dans 5 cas et 0,0001 kt dans le dernier ; 11 à 22 itérations ; elle dépasse le budget d'au plus une itération (0,1 à
13 %) ; à $c$ = 1, c'est une section **lointaine** qui fait passer la titulaire dans le bassin global (itération 1 ou 2).
*(e)* **Tenue.** Le banc a 2 scores et 2 conditions.

**Vérification 22 — E2.** *(b)* Critère : sur un budget long ($c$ = 1, graines 0 et 1 ; ancienne boucle 120 lots au plus,
v2 60 itérations), le trou de la v2 décroît encore dans la seconde moitié, et celui de l'ancienne non. *(d)* Ancienne :
0,229 → 0,115 en 291 calculs (graine 0) et 0,211 → 0,172 en 257 (graine 1), arrêtée seule. v2 : graine 0, 0,229 →
0,140 à mi-parcours → **0,140** à la fin (1 630 calculs, aucun recul sur les 815 derniers) ; graine 1, 0,211 → 0,162
→ 0,122 (1 518 calculs). Pourquoi : dès l'itération 7 (graine 0) ou 9 (graine 1) la plus grande EI des lointaines vaut 0
en double précision ; les 3 lointaines retenues ont une EI nulle dans 49 itérations sur 60 (graine 0) ; le modèle
réestimé est sûr que le loin est moins bon (μ ≈ −0,3 kt, σ de 0,0003 à 0,002 kt) ; les lointaines sont évaluées au
niveau 1 dans 171 cas sur 180 alors que « loin » se mesure aux données de niveau 2. *(e)* **Non tenue** (une graine sur
deux). C'est la limite connue (Bull 2011, hyperparamètres estimés) ; rien n'est prouvé à la limite.

**Vérification 23 — E3.** *(b)* Critère : calculs par itération sous la borne structurelle (9 sections + au plus 13
évaluations d'équité) × 10 tours × 2 conditions × 2 niveaux = 880, **et** temps hors codes non croissant (médiane du
dernier quart ≤ premier quart). *(d)* Médianes 22 à 36 calculs par itération, au plus 162 : sous la borne. Temps hors
codes : 10 → 19 s sur les runs longs, pics de 250 à 560 s aux réajustements. Points fixes : 1 866 convergés, 12 au
plafond de 10 tours (partie H, annexe) ; 1 tour médian près, 2 loin. Part du temps de codes aux lointaines : 2 à 50 %.
Écart gain prédit − gain vu après les codes : médiane de |écart| 0,0007 kt (loin), < 0,0001 (près) ; dans 2σ pour
98 % des lointaines, 85 % des proches. Projection (pas une mesure) à 9 conditions : 9 points par section évaluée, 81
par itération. *(e)* **Partielle.**

**Vérification 24 — E4.** *(b)* Contrôle : 2 itérations depuis l'état final du run du 18/12, vrais codes, 2 proches + 1
lointaine par itération, 3 processus de codes. *(d)* Les deux itérations tournent (255 et 265 s, dont 220 et 235 s de
VPP) ; la règle choisit le niveau 1 pour les 6 sections ; points fixes en 2 tours ; titulaire 14,2165 puis 14,2168 kt
sur le modèle ; calculs niveau 1 : 13 (8 s), niveau 2 : 1 (361 s) ; 8,7 min en tout. Contrôle hors boucle du niveau 2 :
la polaire de la titulaire finale **échoue** (361 s perdus, section fermée au niveau 2) ; sur la titulaire du run, point
fixe aux niveaux 1 et 2 convergé en 2 tours (269 s de codes). *(e)* **Tenue (contrôle, pas un résultat sur la
vitesse)**. À noter : la règle n'a jamais demandé le niveau 2.

**(f) Les figures de la partie E.** Section E2 : plus grand trou (cube unité) contre le nombre de calculs de codes de la
boucle, ancienne boucle et v2, deux graines ; échelle lointaine $r$ contre l'itération de la v2.

### 6.7 Vérification 25 — Premier essai de la nouvelle boucle dans le vrai lanceur (18/12, 22:09)

**(a) La question.** `run_real_vpp.py --loop v2` tourne-t-il de bout en bout avec les vrais codes ?
**(b) La méthode.** Essai court ; lecture de `run.log` et `summary.txt`.
**(c) Les conditions.** `cosa/runs/2026-12-18_2209_smoke_v2_early` : domaine libre, `profile_1cond`, plan de départ
30 / 8, 6 proches + 3 lointaines, 3 processus de codes, 2 VPP, limite 4 min.
**(d) Les résultats.** Plan de départ 3,2 min (8 sur 8 au niveau 2) ; une itération de 96 s : 9 points fixes finis en 3
tours, 9 sections évaluées **toutes au niveau 1** ; nouvelle titulaire = une section **lointaine** (13,9950 kt sur le
modèle, gain +0,3075 kt) ; plus grande EI restante 0,126 (proches) et 0,343 (lointaines) ; plan final (57, 8) ; fin à
10,8 min. Validation par le niveau 2 : 14,0029 kt contre 13,7277 kt pour la section actuelle (une condition). Résumé :
la titulaire finale est rendue **sans calcul de niveau 2 propre**.
**(e) Verdict.** Mesure sans promesse : la chaîne tourne. Rien sur la qualité (une itération, plan minuscule).
**(f) Figures.** Celles du dossier du run.

### 6.8 Partie G — Validation élargie du point fixe sur 99 conditions (vérifications 26 à 28), 19/12

**(a) La question.** La partie A n'a vu que 9 conditions où l'équilibre est partout fixé par les équations. Le point
fixe tient-il sur une grille large, cas difficiles compris (petit temps sans équilibre, vent fort sur la borne de 24 kt,
inconnue libre, attitude en butée) ?

**(b) La méthode.**
1. Grille : TWA ∈ {40, 50, 60, 75, 90, 105, 120, 135, 145, 150, 155}° × TWS ∈ {6, 7, 8, 10, 12, 14, 16, 18, 20} kt = 99
   conditions, choisie avant l'étude pour contenir toutes les classes.
2. **Classe** d'un cas (section, niveau, condition) selon ce qui fixe l'équilibre de référence (première qui
   s'applique) : sans équilibre ; inconnue libre ($d > 0$) ; borne d'attitude ; borne de vitesse ; autre borne (safran) ;
   plafond de gîte ; rapide (> 20 kt) ; normale.
3. Référence de degré 6 (343 calculs par section et par niveau) ; son erreur propre bornée par le degré 8 (729 calculs)
   au niveau 1 sur 3 sections : $\varepsilon_V(c)$, $\varepsilon_A(c)$ par classe ; seuils
   $\tau_V(c) = \varepsilon_V(c) + 2\cdot10^{-4}$ kt, $\tau_A(c) = \varepsilon_A(c) + 2\cdot10^{-3}$° ; au niveau 2,
   $\varepsilon$ multiplié par $R(c) = \max(1, \max|V_{d4} - V_{d6}|_{\text{niv.}2} / \max|V_{d4} - V_{d6}|_{\text{niv.}1})$.
4. Un cas **passe** s'il est résolu, convergé, avec $|e_V| \le \tau_V$ et $e_A \le \tau_A$.
5. Critères : **G1** (classes à équations fixées) tenue si tous passent, partielle si ≥ 95 % et $|e_V| \le$ 0,002 kt
   partout ; **G2** (inconnue libre, borne d'attitude) tenue si tous passent ; **G3** (sans équilibre) tenue si aucune
   valeur fausse n'est rendue en silence (un état rendu serait vérifié en relançant le VPP sur la référence depuis cet
   état).

**(c) Les conditions.** 11 sections de deux domaines : 6 convexes (partie A ; modèles du run du 17/12, entraîné sur 32
conditions) et 5 libres (carte de vérité, copie figée de 147 sections ; modèles du run du 18/12, entraîné sur une
condition). Niveau 2 sur 5 sections. Deux modèles de départ M1 / M2. Expériences E1 (niveau 1) et E2 (deux niveaux).
3 168 cas. 4 processus de codes.

**(d) Les résultats.**
- Classes des 1 584 états de référence : normale 823, rapide 24, plafond de gîte 216, borne de vitesse 110, autre
  borne 34, inconnue libre 186, borne d'attitude 3, sans équilibre 188 (lecture du notebook).
- Erreur propre de la référence (degré 6 contre 8, 276 conditions) : au plus 0,00256 kt et 0,00839°.
- Les 32 points fixes convergent : 2 à 4 tours au niveau 1, 2 à 6 au niveau 2 ; chaque condition en 2 tours médians.
- **G1** : 2 382 cas sur 2 414 passent (98,7 %) ; tous les cas de niveau 2 passent (au plus 0,0018 kt) ; les 32 échecs
  sont au niveau 1, sur 4 sections, au plus 0,0041 kt. Le modèle seul se trompait jusqu'à 0,73 kt (normale) et 1,56 kt
  (plafond de gîte, un autre équilibre).
- Diagnostic hors critère : les limites partant de M1 et de M2 coïncident (écart médian 0,00002 kt) ; contre un degré 8,
  les écarts de `convexe:local1_0` à 120° tombent de 0,0041 à 0,0017 kt ; pour le safran en butée (150°/18 kt) les
  degrés 6 et 8 ne s'accordent pas.
- **G2** : inconnue libre 372/372 (au plus 0,0002 kt et 0,0065°) ; borne d'attitude 6/6 (échantillon mince).
- **G3** : 376 cas sans équilibre de référence, tous signalés en échec par le point fixe.
- Distance aux données : erreur du modèle seul, médiane 0,00135 kt (près) contre 0,00425 (loin) ; point fixe 0,00009
  contre 0,00008 kt.
- Coût pour 99 conditions : point fixe 206 à 268 calculs de niveau 1, 283 à 384 de niveau 2 par section, contre 343
  pour la surface de degré 6 (qui sert toutes les conditions) ; au niveau 2, 1 586 à 2 221 s de codes contre 1 996 s.

**(e) Verdicts et limites.** G1 **non tenue** (le pire écart 0,0041 kt dépasse 0,002 kt), G2 **tenue**, G3 **tenue**.
Limites : la borne $\varepsilon$, mesurée sur 3 sections, ne vaut pas partout ; niveau 2 sans contrôle de degré 8 ;
borne d'attitude sur 3 situations seulement ; avec la règle de la partie A (5 tours au plus), P1 serait partielle (un
point fixe de niveau 2 en 6 tours).

**(f) Les figures.** « Ce qui fixe l'équilibre de référence (niveau 1, degré 6) » : carte des classes, abscisse TWS,
ordonnée TWA, deux sections ; « Convergence par condition, toutes expériences » (histogramme des tours) ; « Écart à la
référence de degré 6 : le modèle seul, puis le point fixe » (chaque cas, couleur de sa classe, échelle log).

### 6.9 Partie H — Le point fixe consolidé (vérifications 29 à 31), 19/12

**Vérification 29 — H1.** *(a)* Là où G1 échoue, l'écart vient-il de la référence ? *(b)* Référence de niveau 1 montée
aux degrés 10, 12 et 14 sur 6 sections ; pas de degré $\Delta_n = |V_n - V_{n-2}|$. Référence **convergée** si
$\Delta_{n^*} \le 5\cdot10^{-4}$ kt, $\Delta_{n^*} \le \Delta_{n^*-2} + 2\cdot10^{-5}$ kt et $\Delta_{A,n^*} \le 5\cdot10^{-3}$° ;
un cas passe si $|V_\text{pf} - V_{n^*}| \le \Delta_{n^*} + 2\cdot10^{-4}$ kt et l'écart d'attitude
$\le \Delta_{A,n^*} + 2\cdot10^{-3}$°. Diagnostic : modèle final de chaque point fixe reconstruit, résidus en $a^*$ du
co-krigeage et de la surface de degré 10 traduits en vitesse. *(c)* 53 cas jugés (32 échecs de G1, 26 « autre borne »).
*(d)* Pas de degré des cas normaux : 2,6 → 1,6 → 1,0 → 0,7 mkt (convergence lente, cause non identifiée) ; référence
convergée pour 45 cas, dont 29 passent ; plus grand $|e^*|$ 1,11 mkt (contre 4,10 au degré 6). Le co-krigeage passe par
le dernier calcul (résidu ≤ 0,11 mkt en vitesse), mais la **surface de degré 10** lue par le VPP non (résidu jusqu'à
1,27 mkt sur les cas jugés, 1,48 sur toutes les conditions). Correction au premier ordre
$V + \partial V/\partial C\cdot(F_\text{code} - F_{10})(a^*)$ : 39/39 cas à référence convergée passent, plus grand écart
0,39 mkt. Le pire écart de G1 (4,1 mkt) = environ 2,9 mkt d'erreur de la référence de degré 6 + 1,2 mkt d'erreur propre
du point fixe. *(e)* **Non tenue** au critère écrit ; tous ces écarts restent sous 2 mkt. Limites : 6 sections, niveau 1
seulement ; la correction n'est pas dans COSA. *(f)* « H1 : la référence converge-t-elle, et l'écart est-il le sien ? » :
à gauche $\Delta_n$ contre le degré, à droite $\delta$ contre l'écart point fixe − référence.

**Vérification 30 — H2.** *(a)* La règle de niveau de la boucle a toujours choisi le niveau 1 : un point fixe de niveau
1 seul suffit-il pour classer les sections ? *(b)* Trois façons de juger : (a) modèle seul, (b) point fixe niveau 1 seul
(VPP sur le niveau haut), (c) point fixe deux niveaux ; vérité = surface de degré 4 du niveau 2 de la carte. Paires
**serrées** : gains vrais séparés de 0,005 à 0,05 kt. Critère : ≥ 90 % des paires serrées bien classées par (b) =
tenue, ≥ 75 % = partielle (au moins 30 paires). *(c)* 182 sections (rangs 2 à 184 de la copie figée de 723), condition
80° / 10,5 kt, M1 (une condition) et M2 ; (c) sur une section sur 2 ; les 9 conditions sur un sous-ensemble. Calcul
arrêté à la main après la 182e section (noté dans `work_lot_H/status.txt`). *(d)* Erreur de vitesse RMS (M1) : (a) 20,2
mkt, (b) 17,4, (c) 1,1 ; biais +1,4 → +3,5 mkt ; M2 : 25,4 → 22,4. Paires serrées bien classées : (a) 84,7 %, **(b)
87,0 %**, (c) 100 % (1 471 paires ; 344 pour (c)) ; paires résolues 98,5 / 98,8 / 100 % ; Spearman 0,997 / 0,998 /
1,000 ; couverture de (b) : $|z| \le 1$ 86 %, $|z| \le 2$ 99 %. L'erreur de (b) suit l'écart entre les deux codes (pente
0,37, $R^2$ = 0,36) : un calcul de niveau 1 corrige $Z_1$ mais laisse la correction $\delta_2$ apprise ailleurs.
Contrôle (c) : 99 % des cas sous l'erreur d'une surface de degré 4 + 2 tolérances. *(e)* **Partielle.** Sur les 91
sections qui ont aussi (c), (b) ne fait pas mieux que le modèle seul (84,6 % contre 85,5 %). Limites : vérité de degré
4, M1 n'a vu qu'une condition, chaque section jugée seule. *(f)* « Condition du run (80° / 10,5 kt), modèle M1 » :
$|V - V_\text{vrai}|$ contre la distance aux données de niveau 2, et erreur de (b) contre $V_\text{niv.1} - V_\text{niv.2}$.

**Vérification 31 — H3.** *(a)* Un modèle de coût simple prédit-il les calculs du point fixe, et où point fixe et
surface complète coûtent-ils autant ? *(b)* Calculs d'un point fixe $= \rho(C)\, C_s$ avec $\rho(C) = a + b\log_{10} C$
(calculs par condition), ajusté sur les médianes à $C$ = 1 et 99, prédiction à $C$ = 9 ; tenue si erreur < 20 % pour les
deux sortes. Équilibre des coûts : $\rho(C^*) C^* = (n+1)^3$. *(d)* Niveau 1 seul : $\rho(9)$ prédit 2,48, mesuré 2,00
(+24 %) ; deux niveaux : 2,72 contre 3,00 (−9 %). Équilibre (codes seuls, médiane [quartiles]) au niveau 2 : 38 [31-47]
conditions contre un degré 4, 96 [78-119] contre un degré 6, 191 [156-240] contre un degré 8 ; au niveau 1 avec VPP et
conditionnement : 18 / 67 / 148. Erreur propre d'une surface de niveau 1 : 6,0 / 2,6 / 1,6 / 1,0 mkt aux degrés 4 / 6 /
8 / 10. Temps unitaires (carte de vérité, 715 sections) : calcul de niveau 1 0,223 s, de niveau 2 6,07 s, polaire 28 s
(médiane, voir partie 10.3), échec de polaire 1,0 % ; VPP 2,98 s + 0,119 s par condition. *(e)* **Partielle.**
*(f)* « Calculs d'un point fixe selon le nombre de conditions, contre une surface complète ».

**Annexe de H — les 12 points fixes plafonnés du banc (partie E).** 12 sur 1 878, mais seulement 6 sections distinctes
comptées deux fois ; tous à la **première itération**, sur le plan de départ seul (60 + 15 points), au niveau 1, avec
un écart gain prédit − gain vu de 0,10 kt en médiane ; dès l'itération suivante tous convergent en 1 ou 2 tours. Cause
probable non vérifiée (les tours ne sont pas enregistrés) : les points fixes d'une itération partagent le même modèle.

---

## 7. Vérification 32 — La carte de vérité par les codes (18-20/12)

**(a) La question.** Disposer d'un juge indépendant de la recherche : pour beaucoup de sections du domaine, la vraie
surface de réponse des codes et la vitesse du VPP résolu dessus. Sert de vérité aux parties D, G et H, et permet de
comparer COSA à un tirage uniforme.

**(b) La méthode** (`carte_verite/README.md`, `setup.json`, script `carte_verite.py`). Pour chaque section : codes aux
$5^3$ = 125 nœuds de Chebyshev de la boîte d'attitudes, aux deux niveaux, surface de degré 4, VPP aux 9 conditions de
`profile_v5`. Au niveau 2, une sonde d'abord (qui paie la polaire) ; si elle échoue, statut « probe failed », pas de
nouvel essai. Sections : `current`, `best_ref_1cond` (meilleure du run du 18/12), puis les points admissibles d'**une**
suite de Sobol brouillée (graine 0) sur la boîte des scores, dans l'ordre de la suite (tout préfixe est une couverture
uniforme).

**(c) Les conditions.** Domaine libre, $k$ = 10, $I_{xx}/v \ge$ 1 × actuelle (fibre neutre), codes du run du 18/12,
transition 3 %, sans repli ; foil **rigide** ; 8 processus de codes, priorité basse ; un essai sur 3 sections le 18/12
de 17:26 à 17:38 (`status.txt`), puis une longue reprise arrêtée par la limite de temps le 20/12 à 06:13.

**(d) Les résultats** (`carte.csv`, `status.txt`, `codes/data/evaluations.csv`, lus le 20/12).
- 1 187 sections (2 nommées + 1 185 Sobol). Les 1 185 Sobol sont admissibles parmi les 51 802 premiers points de la
  suite (indice maximal 51 801) : environ 2,3 % de la boîte est admissible.
- Niveau 1 : 1 187 réussies, 148 375 calculs, 9,87 h de code. Niveau 2 : 1 168 réussies, 16 sondes en échec, 3 « runs
  failed » ; 146 391 calculs dont 44 en échec ; **283,2 h** de code. Durée de la dernière reprise : 36,57 h pour 1 184
  sections (32,4 sections par heure).
- Les 1 168 sections réussies au niveau 2 ont un équilibre aux 9 conditions.
- Sur les 9 conditions (niveau 2) : section actuelle 12,4104 kt ; `best_ref_1cond` 12,5047 kt ; meilleure Sobol
  `sobol_0041045` 12,5364 kt ; 203 sections Sobol sur 1 166 font mieux que l'actuelle, 7 mieux que `best_ref_1cond`.
- À la seule condition 80° / 10,5 kt (niveau 2) : actuelle 13,7388 kt ; **`best_ref_1cond` 14,2169 kt** ; meilleure
  Sobol `sobol_0002605` 14,1606 kt ; 341 sections font mieux que l'actuelle, **aucune** mieux que `best_ref_1cond`.
  Même lecture au niveau 1 (13,7485 / 14,2315 / 14,1743 kt).

**(e) Verdict et limites.** Mesure sans promesse. Sur la condition qu'il optimisait, le run de référence de COSA (2 h,
7,5 h de code de niveau 2) trouve une section meilleure que les 1 185 sections du tirage uniforme (283 h de code de
niveau 2), de 0,056 kt. Ce n'est pas une comparaison à coût égal (le tirage ne cherche pas). Limites : surfaces de
degré 4 (erreur ≈ 0,5 mkt pondérée, jusqu'à 3 mkt par condition, partie G : jusqu'à 4 mkt au niveau 2) ; foil rigide ;
`best_ref_1cond` a été optimisée sur une seule condition, ce qui explique que 7 sections la battent sur 9 conditions.

**(f) Les figures.** Aucune figure propre (table `carte.csv`) ; elle alimente les figures des parties D, G et H.

---

## 8. Vérification 33 — Run de la nouvelle boucle sur une condition (20/12)

**Question.** Sur le même problème que le run de référence du 18/12 (vérification 10), la nouvelle boucle (v2)
atteint-elle la même vitesse, et à quel coût ? Aucune promesse chiffrée n'avait été écrite : c'est une mesure.

**Conditions.** Identiques au run de référence : une condition de vent (80° / 10,5 kt), foil RIGIDE, domaine libre du
26/11 avec 10 modes, contrainte Ixx/v ≥ 1,0 fois l'actuelle (v à la fibre neutre), plan de départ 256 calculs au
niveau 1 et 64 au niveau 2, mêmes graines, 10 processus de codes et 6 de VPP, limite de 2 h. Seule la boucle change
(`--loop v2` : 6 sections proches et 3 lointaines par itération). Run : `cosa/runs/2026-12-20_0721_v2_1cond_free_nf100`
(`results/summary.txt`, `results/updates.json`, `run.log`).

**Résultats.**

| | Ancienne boucle (18/12) | Nouvelle boucle (20/12) |
|---|---|---|
| Vitesse de la meilleure section, validée par un calcul de niveau 2 à son équilibre | 14,2150 kt | 14,2159 kt |
| Section actuelle (même validation) | 13,7389 kt | 13,7362 kt |
| Calculs de niveau 1 / niveau 2 | 528 / 189 | 945 / 107 |
| Temps de codes cumulé, niveau 1 / niveau 2 | 217 s / 27 142 s | 332 s / 8 531 s |
| Durée du run | 127 min | 125 min |

1. **Même vitesse, trois fois moins de temps de codes.** L'écart de 0,0009 kt est sous le seuil de 0,002 kt. Le temps
   de codes cumulé passe de 27 359 s à 8 863 s (divisé par 3,1).
2. **Les deux sections finales sont différentes.** Distance de 2,15 dans l'espace des scores, écart maximal de 0,154
   sur un poids de Kulfan, pour la même vitesse. Mesure du 20/12 (`carte_lot_F/carte.csv`, surfaces complètes de degré 4 aux
   deux niveaux, comme la carte de vérité) : au niveau 2, 14,2169 kt pour la section de la référence et 14,2174 kt pour
   celle de la nouvelle boucle. Trois points sur la droite qui les joint (à 25, 50 et 75 % du chemin) donnent au
   niveau 1 14,2356, 14,2334 et 14,2323 kt (extrémités 14,2315 et 14,2351 kt) : la vitesse est plate le long de la
   droite, à 0,004 kt près. Ces trois points sont **hors du domaine admissible** (contrainte), et XFOIL échoue sur
   deux d'entre eux ; le troisième vaut 14,2209 kt au niveau 2. Ce sont donc deux optima sous contrainte distincts,
   de même vitesse, sur une crête plate que la contrainte coupe. Les écarts de 0,004 kt sont de l'ordre de l'erreur
   d'une surface de degré 4 (0,005 kt, vérification 8) : on ne peut pas les départager.
3. **Des itérations 1 à 30, la boucle n'a calculé qu'au niveau 1** (le niveau 2 n'apparaît qu'à l'itération 0, puis à partir de la 31). La vitesse de la titulaire lue sur le
   modèle est montée de 14,128 à 14,2805 kt (itérations 0 à 30, 68 min). Au retour du niveau 2
   (itération 31), elle est retombée à 14,2137 kt : 0,067 kt de la montée étaient une illusion du niveau 1.
   C'est le résultat de H2 (vérification 30) sur le vrai problème. La règle d'équité ne dit rien quand ni la titulaire
   ni sa concurrente n'ont de calcul de niveau 2 (`loop_v2.py`, étape 7).
4. **La partie lointaine est inactive.** Après l'itération 0, la plus grande amélioration espérée d'une section
   lointaine reste entre 10⁻¹² et 10⁻⁵ kt ; le plus grand trou du domaine (tous niveaux) passe de 0,595 à 0,583. La
   seule section lointaine devenue titulaire l'est à l'itération 0. C'est le résultat de E2 (vérification 22) sur le
   vrai problème.
5. **Le temps de la boucle (111 min) n'est pas celui des codes.** VPP 51 min, codes 40 min, critères 12 min, ajustement
   du modèle 8,5 min. Une itération au niveau 1 dure 80 à 130 s, dont 1 s de codes et 50 à 100 s de VPP (une surface de
   Chebyshev construite par section candidate). Les 40 min de codes sont presque toutes dans les 5 dernières
   itérations (calculs de niveau 2, polaires XFOIL de sections nouvelles).

**Limites.** Une graine, une condition, foil rigide. La meilleure section de la référence a aussi été jugée par sa
surface complète de niveau 2 (14,2169 kt, vérification 32) ; celle de la nouvelle boucle aussi le 20/12 (14,2174 kt, point 2). L'erreur du
criblage (`scripts/screening_error.py`) n'est pas mesurée : le script ne lit pas les enregistrements de la nouvelle
boucle.

## 9. Vérification 34 — Benchmark à coût de codes égal (19-20/12)

**Question.** Sur des problèmes dont la réponse exacte est connue, à temps de codes égal, la nouvelle boucle fait-elle
mieux que l'ancienne, qu'une montée de gradient et qu'un EGO directement sur la vitesse ? Aucune promesse chiffrée
n'avait été écrite : c'est une mesure.

**Où.** `benchmark/benchmark_cosa.ipynb` (49 cellules, 0 erreur, toutes les formules, lois et graines y sont écrites),
construit par `benchmark/build_benchmark_notebook.py` à partir de `benchmark/results/` (552 runs, 126,6 heures de
processus). Code : `problems.py`, `harness.py`, `variants.py` ; tests `test_benchmark.py` (14 réussis). Le tableau
ci-dessous a été recalculé le 20/12 à partir des enregistrements, indépendamment du notebook : mêmes chiffres.

**Le problème modèle.** Celui de la vérification 21, généralisé (`problems.py`). Deux niveaux de code. La traînée de
profil est une somme de bassins gaussiens dans l'espace des scores ; l'équilibre en lacet se déplace de 1° par unité
du premier score. Le niveau 1 est biaisé (portance × 1,05, traînée induite × 0,9, pente de traînée 0,0005 z₂). La
vitesse d'une section a une forme fermée : l'optimum et les bassins sont exacts.

**Les cas.** Dispositions tirées par `default_rng(20000 + graine)`, retirées tant que le départ est dans le bassin
global ou que le niveau 1 est trompeur (sauf `deceptive`).

| Cas | Scores | Ce qu'il teste |
|---|---|---|
| `two_basins` | 2 | disposition de la vérification 21 : global (2 ; 1) 0,3 kt, local (−1 ; 0) 0,2 kt |
| `five_basins` | 2 | 5 bassins tirés par graine |
| `narrow` | 2 | bassin global de largeur 0,3 au lieu de 0,8 |
| `deceptive` | 2 | le niveau 1 inverse les profondeurs du bassin global et du bassin local |
| `fail_region` | 2 | le niveau 2 échoue dans un disque de rayon 0,7 entre le départ et l'optimum |
| `four_conditions` | 2 | 4 conditions, la traînée induite dépend de z₁ : l'optimum est un compromis |
| `k5` | 5 | 3 bassins, largeur 0,8·√(5/2) |
| `k5_small_domain`, `k10` | 5, 10 | **non calculés** (temps), sauf la montée de gradient |

**Les méthodes.**

| Nom | Méthode |
|---|---|
| `v1` | ancienne boucle, réglages des vrais runs ; elle s'arrête seule |
| `v1r` | la même, autorisée à redémarrer jusqu'au bout du budget |
| `v2` | nouvelle boucle, réglages par défaut |
| `ego` | `mfego` (`EGOOptimizer.run`, inchangé) directement sur la vitesse ; une vitesse = un point fixe sur le lacet (3 calculs par condition) ; plan de départ 60 vitesses de niveau 1 et 12 de niveau 2 (3 350 s, contre 3 444 s pour les boucles) |
| `ascent` | montée de gradient au niveau 1 seulement (copie de `exact_ascent.py`), 50 s par pas ; redémarrages ajoutés, tirés uniformément dans le domaine (`rng(50000 + graine)`) |
| `v2_mix` | v2 où 1 section lointaine par itération est le point suivant d'une suite de Sobol fixe (option X3 des propositions) |
| `v2_anylevel` | v2 où « loin » est mesuré par rapport aux données de tout niveau (option X1) |
| `v2_mixany` | les deux à la fois (partiel) |

**Coût.** Temps de codes modélisé : 0,4 s par calcul de niveau 1 ; 8 s par calcul de niveau 2 plus 220 s de polaire
par section. Budget B = 4 000 s après le plan de départ. Lecture (a) : la section rendue quand le temps de codes
atteint B. Lecture (b) : quand temps de codes + temps hors codes mesuré atteint B.

**Résultats, lecture (a), 10 graines : nombre de runs finis dans le bassin global (perte médiane en kt).**

| Cas | `v2` | `ego` | `v1` | `v1r` | `ascent` | `v2_mix` | `v2_anylevel` |
|---|---|---|---|---|---|---|---|
| `two_basins` | 9 (0,000) | 10 (0,000) | 1 (0,100) | 5 (0,050) | 10 (0,003) | 10 (0,000) | 10 (0,000) |
| `five_basins` | 8 (0,000) | 10 (0,000) | 7 (0,000) | 9 (0,000) | 10 (0,003) | 8 (0,000) | 10 (0,000) |
| `narrow` | 7 (0,000) | 8 (0,000) | 0 (0,100) | 1 (0,100) | 9 (0,000) | 6 (0,049) | 4 (0,100) |
| `deceptive` | 5 (0,051) | 10 (0,000) | 0 (0,101) | 0 (0,101) | 0 (0,102) | 7 (0,001) | 9 (0,000) |
| `fail_region` | 10 (0,000) | 10 (0,000) | 1 (0,100) | 6 (0,000) | 10 (0,003) | 10 (0,000) | 10 (0,000) |
| `four_conditions` | 8 (0,000) | 10 (0,000) | 0 (0,058) | 0 (0,058) | 9 (0,003) | 9 (0,000) | 10 (0,000) |
| `k5` | 3 (0,061) | 8 sur 8 (0,001) | 3 (0,070) | 3 (0,070) | 8 (0,007) | 3 (0,061) | 1 (0,087) |

La lecture (b) donne le même classement ; `v1r` y retombe à 3 sur 10 sur `two_basins` et `fail_region`.
`v2_mixany` : 9 sur 9, 10, 7, 8 et 5 sur 5 sur les cinq premiers cas ; non calculé ailleurs.

**Temps hors codes, médiane par run.** `v2` : 400 à 900 s à 2 scores et 2 conditions, 2 200 à 2 300 s avec 4
conditions ou 5 scores. `ego` : 10 s à 2 scores (112 s sur `narrow`), 7 800 s à 5 scores. `ascent` : 1 s au plus.

**Ce qu'on lit.**

1. **La nouvelle boucle fait au moins aussi bien que l'ancienne (`v1`) partout**, et nettement mieux sur 5 cas sur 7.
   Seule exception avec redémarrages : `v1r` fait 9 contre 8 sur `five_basins`.
2. **L'EGO sur la vitesse fait au moins aussi bien que la nouvelle boucle partout.** L'écart est net sur `deceptive`
   (10 contre 5) et sur `k5` (8 sur 8 contre 3 sur 10) ; ailleurs il est d'une ou deux graines sur 10, ce qui ne
   départage pas.
3. **À 5 scores, la nouvelle boucle ne trouve le bon bassin que 3 fois sur 10**, comme l'ancienne. La montée avec
   redémarrages y arrive 8 fois sur 10.
4. **La montée de gradient** trouve le bon bassin quand le niveau 1 n'est pas trompeur, mais sa perte ne descend pas
   sous le biais du niveau 1 (0,003 kt à 2 scores, 0,007 kt à 5). Sur `deceptive` elle échoue 10 fois sur 10.
5. **Les variantes d'exploration ne sont pas neutres.** « Loin à tout niveau » gagne sur 4 cas et perd sur `narrow`
   (4 contre 7) et `k5` (1 contre 3). La suite de Sobol change le résultat d'une ou deux graines, dans les deux sens.
   Aucune ne règle le cas à 5 scores. Les causes de ces pertes ne sont pas identifiées.

**Limites.**
- Problème analytique, lisse et sans bruit ; l'attitude n'a qu'une inconnue (le lacet), contre trois sur le vrai VPP.
- 2 à 5 scores, contre 10 à 12 sur le vrai problème. Les cas à 10 scores et à petit domaine n'ont pas été calculés.
- Temps de codes modélisés, un seul budget, un seul jeu de réglages par méthode.
- `ego` sur `k5` : 8 graines sur 10. `v2_mixany` partiel.
- La montée est simplifiée (pas de garde NeuralFoil, pas de cavitation) et ses redémarrages sont tirés au hasard.
- L'option X2 (centre du plus grand trou) n'est pas dans ce banc.
- Aucune comparaison avec l'EGO ou la montée sur le vrai problème.

---

## 10. Coûts mesurés

### 10.1 Où va le temps dans un vrai run de l'ancienne boucle (run de nuit du 17/12)

Sources : `results/summary.txt`, `run.log` (lignes « batch … selection … (update …), … s » et « loop done »),
`data/evaluations.csv` (temps de code par étiquette : `start`, `batch<n>`, validation). Attention : le temps de code
que la ligne « loop done » du journal attribue à la boucle (niveau 2 : 158 510 s) inclut le plan de départ ; le
tableau sépare les deux. Deux mesures du temps sont à distinguer : le **temps d'horloge** (ce qu'on attend) et le
**temps de code** (somme des durées de tous les calculs, sur tous les processus).

| Poste | Temps d'horloge | Temps de code |
|---|---|---|
| Plan de départ (256 + 64 calculs) | 21,1 min | niveau 1 : 115 s ; niveau 2 : 2,95 h (dont 8 échecs, 0,80 h) |
| Boucle, 74 lots | 543,4 min (de 21,1 à 564,5 min) | niveau 1 : 322 s ; niveau 2 : 41,1 h (dont 260 échecs, 26,05 h) |
| — dont sélection (criblage, VPP du trio et de la titulaire, choix du lot) | 1,63 h au total ; 72,9 s médiane par lot | |
| — dont VPP de la mise à jour (inclus dans la sélection) | 0,72 h ; 35 s médiane | |
| — dont phase des codes du lot (durée du lot − sélection) | 7,29 h ; **361,1 s** médiane par lot (quartiles 360,6-361,3) | |
| Validation finale | 31,9 min | niveau 2 : 5,12 h (dont 44 échecs, 4,41 h) |
| Total | 596,5 min | niveau 1 : 474 s ; niveau 2 : 176 925 s = 49,1 h |

Dans le temps de code du niveau 2 (49,15 h) :
- **échecs** : 312 calculs, 31,26 h (64 %), tous de 360,3 à 361,4 s (trois essais XFOIL de 120 s) ; dans la boucle,
  260 échecs = 26,05 h ;
- **premier calcul réussi d'une section** (il paie la polaire) : 199 calculs, 10,53 h, médiane 219,6 s ;
- **calculs suivants réussis** : 251 calculs, 7,35 h, médiane 8,0 s, mais 95 d'entre eux durent plus de 60 s : ce sont
  des polaires calculées **en même temps** par plusieurs processus pour la même section nouvelle (la partie C en compte
  110 dans la boucle).
- Le niveau 1 est négligeable (474 s pour 1 349 calculs, médiane 0,35 s dans la boucle).

**Lecture.** La phase des codes d'un lot dure en médiane 361,1 s, exactement la durée d'un dépassement de temps XFOIL :
le lot attend son calcul le plus lent, et c'est presque toujours un échec. Le premier poste de temps d'horloge et de
temps de code est donc l'échec de polaire. Les réajustements des hyperparamètres (7, de 312 à 1 230 points) ne sont pas
chronométrés séparément dans le journal.

### 10.2 Les autres runs et calculs de la semaine

| Source | Temps d'horloge | Niveau 1 | Niveau 2 | Échecs du niveau 2 |
|---|---|---|---|---|
| Run du 18/12, une condition (10 processus de codes, 6 VPP) | 127,1 min ; plan de départ 11,0 min ; 22 lots, phase des codes médiane 343,1 s, sélection médiane 12,6 s | 528 calculs, 217 s | 189 calculs, 7,54 h | 27 calculs, 2,71 h, 16 sections |
| Essai v2 du 18/12 (3 processus, 2 VPP) | 10,8 min ; une itération de 96 s | 59 calculs, 27 s | 10 calculs, 726 s | 0 |
| Partie A (8 processus) | E1 4,8 min, E1r 24,0 min, E2 3,8 min | 4 290 calculs, 0,26 h | 1 036 calculs, 1,74 h | 0 |
| Partie E, E4 (3 processus, VPP dans le noyau) | 2 itérations : 255 et 265 s, dont VPP 220 et 235 s, critères 28 s, ajustement du modèle 1,6 et 1,5 s, codes 3,7 et 0,7 s | 13 calculs, 8 s | 1 calcul, 361 s (échec) | 1 |
| Carte de vérité (8 processus) | 36,57 h | 148 375 calculs, 9,87 h (28,8 s par section) | 146 391 calculs, 283,2 h (839 s par section en médiane) | 44 calculs, 1,67 h, 19 sections |

Coûts unitaires mesurés ailleurs : résolution du VPP sur le modèle, 2,98 s + 0,119 s par condition (partie H3) ;
surface par section 3,0 à 22 s selon le degré (vérification 8) ; dans `validite_delta_v.ipynb`, 200 × 44 résolutions en
21,8 min sur 6 processus, et $d$, $U$, $H$ pour 37 conditions en 10,8 min sur un processus.

### 10.3 Le temps d'une polaire XFOIL : trois mesures qui ne s'accordent pas

Le plan (`plan_boucle_v2.md`) et le banc analytique prennent 220 s par polaire, la partie H3 annonce 28 s. Les données
de chaque source (premier calcul réussi de niveau 2 d'une section, qui calcule la polaire ; lu le 20/12) :

| Source | Domaine de sections | Processus de codes | n | Médiane | Quartiles |
|---|---|---|---|---|---|
| Run de nuit 17/12 | convexe | 10 (+ 6 VPP) | 199 | 219,6 s | 91,8 - 262,8 s |
| Run du 18/12 | libre | 10 (+ 6 VPP) | 133 | 53,5 s | 11,4 - 160,1 s |
| Partie A (sondes) | convexe | 8 (+ 4 VPP) | 4 | 139,3 s (moyenne 157 s) | 18,4 - 331,9 s (min - max) |
| Essai v2 18/12 | libre | 3 | 10 | 26,6 s | 12,2 - 96,3 s |
| Carte de vérité, `evaluations.csv` | libre | 8 | 1 171 | 37,3 s | 12,0 - 79,0 s |
| Carte de vérité, `carte.csv`, colonne `L2_polar_s` (sections réussies) | libre | 8 | 1 168 | 37,1 s | 12,0 - 79,6 s |

**Ce que les données expliquent.**
- **Une différence de définition, petite.** Les « 28 s » de la partie H3 ne sont pas la durée de la sonde : le
  notebook calcule médiane(`L2_polar_s` − durée médiane d'un calcul de niveau 2), soit la polaire **seule**, sans le
  calcul d'attitude qui l'accompagne (`build_verifications_notebook.py`, lignes 5312-5313), sur les 715 sections de sa
  copie figée. Sur les 715 premières sections réussies de la carte, la médiane de la sonde vaut 34,1 s, moins 6,07 s
  d'un calcul d'attitude : 28 s. Les deux autres chiffres (≈ 220 s, ≈ 37 s) comptent la sonde entière. Cela n'explique
  que 6 s de l'écart.
- **Le nombre de processus n'explique pas l'écart à lui seul.** À réglages égaux (10 processus de codes, 6 VPP), le run
  du 17/12 a une médiane de 220 s et celui du 18/12 de 54 s.
- **La durée change au cours d'un run d'optimisation, pas dans la carte.** Médiane par tiers du run (temps écoulé) :
  17/12, 139 → 233 → 251 s ; 18/12, 34 → 57 → 153 s. Carte, par tiers de rang : 38,6 → 32,7 → 42,7 s. Un run se
  concentre peu à peu autour de son optimum ; la carte tire uniformément dans le domaine.
- **Les polaires en double** : dans l'ancienne boucle, plusieurs processus calculent en même temps la polaire d'une même
  section nouvelle (95 calculs « suivants » de plus de 60 s le 17/12, 12 le 18/12) ; dans la carte, la sonde passe
  d'abord (0 cas).

**Ce qui n'est pas établi.** Deux causes restent possibles et ne se séparent pas avec ces données : (1) la durée de la
polaire dépend des **sections** calculées (domaine convexe le 17/12, libre ensuite ; et sections de plus en plus proches
de l'optimum au fil d'un run), (2) la **charge** de la machine partagée (non enregistrée ; elle a pu changer d'un soir à
l'autre et au cours d'une nuit). Avec les données du 19/12, l'écart n'était donc pas expliqué.

**Mesure ajoutée le 20/12, qui tranche en grande partie.** Les deux mêmes sections ont été calculées deux fois, sous
deux charges différentes : dans la carte de vérité (8 processus de codes) et le 20/12 (`carte_lot_F/carte.csv`,
4 processus de codes à côté des 11 du banc de comparaison). Durée de la polaire : section actuelle 275 s puis 327 s ;
meilleure section de la référence 263 s puis 269 s. Pour les 1 187 sections de la carte, la médiane est de 38 s
(quartiles 12 et 83 s, de 7 à 369 s). La durée de la polaire est donc d'abord une **propriété de la section** : la
section actuelle et la région de l'optimum ont des polaires lentes (environ 270 s), les sections tirées au hasard des
polaires rapides. C'est ce qui explique la montée au fil d'un run d'optimisation, absente dans la carte. La charge
compte pour 2 à 19 % sur ces deux sections. Deux sections seulement : à confirmer sur davantage.
Conséquence pratique : les temps de 220 s du banc analytique (partie E) et les coûts du plan surestiment
probablement la polaire pour le domaine libre ; inversement, les 28 s de H3 la sous-estiment pour les sections que
visite un run.

---

## 11. Ce qui n'est pas vérifié, ou reste ouvert

**Physique et modèle.**
- **FSI** : tout ce qui date du 17/12 et après est rigide. Le point fixe avec FSI, la boucle v2 avec FSI et la carte
  avec FSI ne sont pas mesurés.
- **Covariance entre composantes** : mesurée (vérification 2), modèle joint testé (vérification 3) mais mis de côté ;
  son effet sur σ et sur les choix de COSA n'est pas déterminé.
- **Calibration de σ** : trop grand près des données (D2), un peu trop grand dans H2 ; pas de correction testée.
- **Efforts du niveau 1 peu lisses en attitude** (H1) : cause non identifiée.
- **Interpolation de la surface de degré 10 dans le point fixe** : la correction au premier ordre (H1) est mesurée sur
  des modèles reconstruits, pas intégrée à COSA ; une alternative exacte (co-krigeage écrit en CasADi) n'est pas
  étudiée.

**Critère de sélection et exploration.**
- **Second ordre du ΔV** : vérifié sur l'ancien VPP, une condition pour la formule ; pas refait avec le nouveau VPP et
  ses dérivées exactes ; terme manquant quand une inconnue est libre ; pas dans COSA.
- **Classement mélangé** : un seul tirage, fin de run ; validation statistique décidée pour plus tard.
- **Exploration à la limite** (E2 non tenue) : l'EI des lointaines s'éteint quand le modèle réestimé est sûr de lui
  (limite de Bull 2011). Les remèdes publiés listés dans `etat_de_l_art_cosa.md` (partie 5.1) ne sont pas testés.
- **Règle « loin »** (D3 non tenue) : couverture épuisée à l'échelle 1/4 ; choix de la distance de corrélation ouvert.
- **Règle de choix du niveau** : sur les vrais codes elle n'a jamais demandé le niveau 2 (E4, essai v2) ; H2 montre que
  le niveau 1 seul corrige peu ; une boucle v2 peut donc rester au niveau 1. Les variantes publiées (même document,
  partie 5.2) ne sont pas testées.
- **Équité** : quand la sonde de niveau 2 échoue, le remplacement de la titulaire se fait quand même (signalé
  seulement).
- **Croissance du modèle à 9 conditions** : seulement projetée (E3), pas mesurée.

**Point fixe.**
- Validé là où les équations fixent l'équilibre et sur 99 conditions (G), mais avec une référence dont l'erreur n'est
  bornée que sur quelques sections ; niveau 2 sans contrôle de degré 8 ; cause des 12 points fixes plafonnés du banc non
  vérifiée (tours non enregistrés).

**Échecs du niveau 2.**
- Un échec est en partie un dépassement de temps (dépend de la charge) ; la règle par section perd environ 1 % des
  calculs réussis ; relancer une fois les dépassements n'est pas testé ; le niveau 2 reste sans données là où XFOIL
  échoue.
- La durée d'une polaire (partie 10.3) : expliquée d'abord par la section (mesure du 20/12 sur deux sections), à confirmer sur davantage.

**Comparaisons.**
- Aucune comparaison publiée ni mesurée de COSA contre EGO sur la vitesse à coût égal (état de l'art, partie 5.3) ; le
  banc de comparaison et le run v2 sont en cours (parties 8 et 9).
- Aucune recherche directe multi-départs sur le vrai problème (le seul test qui dirait si un bassin est manqué en vrai,
  audit étape 8).
- Le banc à deux bassins a 2 scores et 2 conditions : il ne dit rien de la difficulté du vrai problème (10 scores,
  environ 2,3 % de la boîte admissible).

**Instruments.**
- Les runs n'enregistrent pas les scores du trio ni les vitesses par condition des candidates ; les tours des points
  fixes de la boucle v2 ne sont pas enregistrés.
- Certains chiffres de l'audit externe marqués « sous-audit » n'ont pas été recomptés.

---

## 12. Note sur les exports HTML

Les cinq notebooks ont été convertis le 20/12 par `nbconvert --to html` **sans réexécution** (sorties enregistrées
telles quelles). Les figures plotly sont présentes dans les cinq fichiers, toutes avec leurs données (sorties HTML
avec `Plotly.newPlot`) : 7 dans `covariance_conditions.html`, 3 dans `modele_multi_sorties.html`, 8 dans
`validite_delta_v.html`, 7 dans `surface_par_section.html`, 24 dans `verifications_boucle_cosa.html`, soit autant que
de figures dans les notebooks. La bibliothèque plotly.js est incluse dans chaque fichier : les pages s'ouvrent sans
connexion. Les tableaux mis en forme (pandas Styler) sont aussi rendus. Pour l'export, le dossier des modèles de page
de nbconvert de l'environnement `bdToolbox` a dû être indiqué (`JUPYTER_PATH`), celui de `.venv-mds` n'en ayant pas.
