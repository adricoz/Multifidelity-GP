# Étude 02 : le nuage d'équilibres du VPP et la direction de l'optimum — la théorie, point par point

Ce fichier suit la théorie utilisée dans les notebooks de ce dossier, dans l'ordre où elle se construit. Chaque point
donne : **l'idée**, **la formule**, **ce qui a été mesuré**, **les hypothèses**, **où le voir**, et une case
**Mes notes** à remplir.

Tout est calculé avec NPLLT x NeuralFoil, foil **rigide**, section constante le long du foil. Les nombres cités
viennent des notebooks (état du 04/12/2026). Les points 13 à 17 datent du 03/12 : résultat du run de nuit, origine des
efforts, sections de COSA, montée couplée, EGO à un niveau et comparaison des coûts. Le point 18 date du 04/12 : le
multi-départ de la nuit du 03/12 et ce que NeuralFoil fausse.

## Les notebooks et les fichiers

| Fichier | Ce qu'il contient |
|---|---|
| `convergence_attitude.ipynb` | Le nuage d'équilibres, les deux équilibres du VPP, l'hypercube de 1 000 sections (parties 1 à 18) |
| `alpha0_et_crete.ipynb` | L'angle de portance nulle, le plafond de vitesse, les lois 1-2-3, les chemins à $\alpha_0$ fixé, l'explorateur (TWA 45) |
| `alpha0_et_crete_twa90.ipynb` | Le même à TWA 90 |
| `caracteristiques_et_polaire.ipynb` | Les 10 caractéristiques géométriques, la polaire, le gradient de traînée, la preuve de la direction |
| `contraintes_et_recherche.ipynb` | Paramètres utiles, contraintes, profil de COSA, run de nuit (partie 6), nuage moyenné et sections de COSA (partie 7) |
| `montee_couplee.ipynb` | Les montées de gradient couplées ($\alpha_0$ et le reste ensemble) depuis MC2 et depuis la crête, par la chaîne complète ; les méthodes comparées à coût égal, multi-départ compris (partie 5) ; toutes les sections trouvées côte à côte et superposées à l'échelle (partie 6) |
| `outils_sections.py` | Les fonctions communes (géométrie, polaires, lois, chemins, figure à curseur) |
| `results/` | Tous les calculs gardés ; `results/lhs_run/` : les scripts qui les produisent |

---

## 1. Les objets

- **Section.** 16 poids de Kulfan $w$ (8 extrados, 8 intrados) ; ou 10 **scores** $z$ de la PCA. MC2 = la section
  actuelle du bateau ; on note $\Delta z = z - z^{MC2}$.
- **VPP.** Pour une section et une condition de vent (TWA, TWS), il cherche l'équilibre du bateau : 7 inconnues, dont
  la vitesse $s$ et l'**attitude** du foil $a = (\text{cant}, \text{rake}, \text{yaw})$ = (gîte, assiette, dérive).
- **Nuage.** L'ensemble des points $a(z)$ (et des vitesses $s(z)$) quand $z$ parcourt les sections tirées.
- **Profil.** Une liste de conditions de vent (les « nœuds ») avec un poids chacune.

**Hypothèse à garder en tête.** Deux équilibres du VPP peuvent coexister (quand les voiles sont réduites, `Flat` < 1) :
à TWA 45 au-dessus de 15 nœuds de vent ; à TWA 90 entre 6 et 13,5 nœuds pour certaines sections. On s'en protège par
**continuation** (point 11).

> **Mes notes :**
>
> &nbsp;

## 2. Tout est linéaire des scores à la forme

**L'idée.** Doubler un score double la déformation qu'il produit ; deux scores s'additionnent.

**La formule.** $w(z) = \bar w + B\,z$ (PCA), et la forme est une somme pondérée de fonctions de base par $w$
(Kulfan). Donc toute grandeur **linéaire dans la forme** s'écrit $f(z) = f^{MC2} + m^\top \Delta z$, avec 10
coefficients $m$ fixes.

**Mesuré.** Écart entre $\alpha_0$ et sa formule linéaire sur 997 sections : $10^{-14}$ degré.

**Où.** `alpha0_et_crete.ipynb` partie 4 ; `caracteristiques_et_polaire.ipynb` partie 2.

> **Mes notes :**
>
> &nbsp;

## 3. Le nuage et sa loi de distribution

**L'idée.** Le nuage n'a pas de loi propre : c'est l'**image** de la loi des sections par le VPP. Si on tire les
sections uniformément dans le domaine admissible, la densité du nuage en un endroit dit seulement combien de sections
y tombent.

**Le tirage.** Hypercube latin dans la boîte des scores, puis rejet des sections non admissibles (2,6 % de la boîte
est admissible ; 64 000 points donnent 1 635 sections, on garde les 1 000 premières).

**La forme du nuage.**

- Toutes conditions confondues, les équilibres sont près d'une **surface** $\text{rake} = f(\text{cant}, \text{yaw})$
  (écart 0,018°).
- À une condition fixée, ils sont près d'une **ligne** (dimension 1), et la place sur la ligne est presque linéaire en
  les scores : $\text{yaw}^* \approx a + b^\top z$ ($R^2$ = 0,995).
- Conséquence : la loi de $\text{yaw}^*$ est celle d'une combinaison linéaire des scores. Les « trous » de la ligne
  sont des hasards de tirage (10 sections nouvelles tirées exprès : 6 tombent dans le trou).
- L'ordre des sections le long de la ligne est le même à toutes les vitesses de vent (Spearman $\ge$ 0,997).

**Où.** `convergence_attitude.ipynb` parties 10 à 13 et 17.

> **Mes notes :**
>
> &nbsp;

## 4. L'angle de portance nulle $\alpha_0$ place la section dans le nuage

**L'idée.** La portance d'un profil vaut $C_L \approx 2\pi(\alpha - \alpha_0)$. À l'équilibre le foil doit fournir une
force donnée, donc un $(\alpha - \alpha_0)$ donné : si $\alpha_0$ change de 1°, l'équilibre se déplace d'environ 1°.

**La formule** (théorie des profils minces ; $y_c$ = ligne de cambrure, $x/c = (1 - \cos\theta)/2$) :

$$\alpha_0 = -\frac{1}{\pi}\int_0^\pi \frac{dy_c}{dx}\,(\cos\theta - 1)\,d\theta .$$

Le poids $(\cos\theta - 1)$ vaut 0 au bord d'attaque et $-2$ au bord de fuite : c'est la cambrure **arrière** qui
compte. L'épaisseur n'intervient pas.

**Mesuré.**

- $\alpha_0$ explique 95 à 96 % du lacet d'équilibre à toutes les vitesses de vent (pente 0,75 à 0,83 °/° à TWA 45,
  0,9 à 1,1 à TWA 90). Avec l'$\alpha_0$ lu sur la polaire NeuralFoil : 99,3 %.
- MC2 : $\alpha_0 = -3{,}94°$ ; l'hypercube va de $-6{,}8°$ à $-1{,}3°$.
- Formule des profils minces contre polaire : $-0{,}09° \pm 0{,}17°$.

**Hypothèses.** Profil mince, fluide parfait, 2D. La pente n'est pas 1 parce que cant et rake bougent aussi (non
vérifié).

**Où.** `alpha0_et_crete.ipynb` parties 2 à 4 ; `caracteristiques_et_polaire.ipynb` partie 6.

> **Mes notes :**
>
> &nbsp;

## 5. La vitesse en fonction du lacet, puis de deux nombres

**Étape 1 : le plafond.** Tracée contre $\alpha_0$ (ou contre le lacet d'équilibre), la vitesse a un bord supérieur en
parabole. $\alpha_0$ fixe la hauteur du plafond ; le reste de la forme dit si la section l'atteint. $\alpha_0$ seul
explique 57 % des écarts de vitesse à TWA 45 / TWS 14.

**Étape 2 : le modèle à deux nombres.**

$$s(z) - s(\text{MC2}) \approx F\big(\alpha_0(z),\; C_D(z;\, C_L^w)\big),$$

avec $F$ un polynôme de degré 2 **complet** à deux variables (6 coefficients, terme croisé compris) :

$$F(a, d) = F_0 + F_1\,a + F_2\,d + F_3\,a^2 + F_4\,a\,d + F_5\,d^2, \qquad a = \alpha_0 - \alpha_0^{MC2}\ [\text{deg}], \quad d = 10^4\,(C_D - C_D^{MC2})$$

et $C_D$ la traînée de la polaire à la **portance de travail** $C_L^w$. On choisit $C_L^w$ comme la portance qui
explique le mieux la vitesse. Toutes les lois de degré 2 de ce dossier sont complètes : en 10 scores, 1 constante,
10 termes simples et 55 produits $z_i z_j$ ($i \le j$), soit 66 coefficients.

**Les variables sont-elles normalisées ?** Non : ce sont des écarts à MC2 dans leurs unités ($a$ en degrés, $d$ en
dix-millièmes de $C_D$, scores de la PCA). Cela ne change pas la loi : un polynôme de degré 2 complet donne
exactement les mêmes prédictions quand on change l'unité ou l'origine de ses variables (vérifié : écart de
$10^{-15}$ nœud, même erreur leave-one-out). Cela change la **valeur des coefficients** : on ne peut pas comparer
$F_1$ et $F_2$ directement. Pour comparer, on regarde ce que chaque terme fait bouger sur les sections (son
écart-type), à TWA 45 / TWS 14 :

| Terme | $F_1 a$ | $F_2 d$ | $F_3 a^2$ | $F_4\,a\,d$ (croisé) | $F_5 d^2$ |
|---|---|---|---|---|---|
| Écart-type [nœud] | 0,058 | 0,064 | 0,068 | 0,018 | 0,004 |

(écart-type de la vitesse : 0,098 nœud). Sans le terme croisé, la part expliquée passe de 93,9 % à 93,0 %.
La normalisation compte en revanche dès qu'on parle de **direction** : la plus grande pente (points 8 et 16) et le
sous-espace actif (point 10) dépendent des unités choisies.

**Pourquoi c'est légitime.** Dans la chaîne, la section n'agit que par sa polaire 2D : forme $\to$ polaire $\to$
efforts 3D $\to$ VPP. C'est une propriété du calcul. Ce qui est un **résultat**, c'est que deux nombres suffisent.

**Mesuré** (part des écarts de vitesse expliquée, sur des sections non vues, TWA 45) :

| Variables | 8 nœuds | 14 nœuds |
|---|---|---|
| $\alpha_0$ + épaisseur maximale | 79 % | 72 % |
| Les 10 caractéristiques géométriques (degré 2) | 98 % | 95 % |
| $\alpha_0$ de la polaire + $C_D$ à $C_L$ = 0,5 | 99 % | 97 % |

$C_L^w$ = 0,40 à 8 nœuds, 0,45 à 10, 0,50 à 12 et 14.

**Où.** `alpha0_et_crete.ipynb` partie 5 ; `caracteristiques_et_polaire.ipynb` parties 7 et 9.

> **Mes notes :**
>
> &nbsp;

## 6. Juger une loi : l'erreur « leave-one-out »

**L'idée.** Une loi avec beaucoup de coefficients colle toujours aux points qui ont servi à l'ajuster. On veut son
erreur sur une section **qu'elle n'a pas vue**.

**La formule.** On retire la section $i$, on ajuste sur les autres, on prédit $i$. Pour des moindres carrés, pas besoin
de refaire les ajustements : avec $h_i$ le « levier » de la section $i$ (diagonale de $A(A^\top A)^{-1}A^\top$),

$$e_i^{LOO} = \frac{y_i - \hat y_i}{1 - h_i}, \qquad R^2_{LOO} = 1 - \frac{\text{moyenne}(e_i^{LOO\,2})}{\text{variance}(y)} .$$

**Exemple.** À TWA 45 / TWS 14 : loi de degré 2 en 10 scores, erreur 0,022 nœud pour un écart-type de 0,098. La loi
de degré 3 a une erreur plus petite (0,014) mais ses optimums sont faux (elle extrapole) : le leave-one-out ne
protège pas de l'extrapolation.

**Où.** `alpha0_et_crete.ipynb` parties 7 et 8.

> **Mes notes :**
>
> &nbsp;

## 7. Dix caractéristiques géométriques à la place des scores

**L'idée.** Une section = deux fonctions : la ligne de cambrure $y_c$ et l'épaisseur $t$. On décompose chacune en
modes de fréquence croissante.

**Les formules.**

$$K_n = -\frac{1}{\pi}\int_0^\pi \frac{dy_c}{dx}(\cos n\theta - 1)\,d\theta, \qquad
B_n = \frac{2}{\pi}\int_0^\pi \big(t - t_{TE}\,x\big)\sin n\theta\; d\theta .$$

$K_1 = \alpha_0$ ; moment $C_{m0} = \tfrac{\pi}{2}(K_1 - K_2)$ ; $B_1$ = épaisseur d'ensemble ; $B_2$ = épaisseur
vers l'avant.

**« On ne perd rien ».** Les 10 caractéristiques $f$ et les scores sont liés par $f = f^{MC2} + M\,\Delta z$. On ne
perd rien si et seulement si $M$ ($10 \times 10$) est inversible.

**Mesuré.** Conditionnement de $M$ : 12,7. Scores reconstruits à $5 \times 10^{-14}$. Les modes d'ordre 6 et plus ont
une part indépendante nulle : la famille a exactement 10 degrés de liberté.

**Où.** `caracteristiques_et_polaire.ipynb` parties 2 à 5.

> **Mes notes :**
>
> &nbsp;

## 8. Les gradients

**a. Gradient d'une loi de degré 2.** Si $\hat s = c + g^\top \Delta z + \tfrac12 \Delta z^\top H \Delta z$, alors
$\nabla \hat s = g + H\,\Delta z$ : la pente dépend de l'endroit où on est.

**b. Dérivée d'une fonction composée.** Avec le modèle à deux nombres :

$$\nabla s = \underbrace{\frac{\partial F}{\partial \alpha_0}}_{a}\,\nabla\alpha_0 + \underbrace{\frac{\partial F}{\partial C_D}}_{b}\,\nabla C_D .$$

$a$ et $b$ : deux nombres qui dépendent du vent (VPP). $\nabla\alpha_0$ et $\nabla C_D$ : deux directions de l'espace
des formes qui n'en dépendent pas (aérodynamique 2D).

**c. Garder $\alpha_0$ fixe.** On retire à une direction $d$ sa partie le long de $c = \nabla\alpha_0$ :

$$P\,d = d - \frac{c^\top d}{c^\top c}\,c .$$

**d. Garder une contrainte $h(z)$ constante** (rigidité) : même projection avec $\nabla h$ à la place de $c$ ;
$\nabla h$ est calculé par différences finies : $\partial h/\partial z_j \approx [h(z + \epsilon e_j) - h(z - \epsilon e_j)]/2\epsilon$.

**e. Pourquoi le gradient de traînée est « lissé ».** NeuralFoil est un réseau de neurones : sa dérivée en un point
est irrégulière. On ajuste donc une loi de degré 2 de $C_D$ sur les 997 polaires et on dérive cette loi (même
traitement que la vitesse).

**Mesuré.**

- À $\alpha_0$ fixé, l'angle entre la montée de vitesse (VPP) et la descente de traînée (NeuralFoil) : 8 à 11° à MC2
  (24 à 33° avec la dérivée locale, non lissée).
- $a\,\nabla\alpha_0 + b\,\nabla C_D$ explique 97 à 99 % de la pente de la vitesse à MC2.
- Prix de la traînée : 0,003 nœud par $10^{-4}$ de $C_D$ à 8 nœuds de vent, 0,014 à 14 nœuds.
- La direction en géométrie : amincir (mode 1 : $-0{,}81$), reculer l'épaisseur (mode 2 : $-0{,}50$), reculer un peu
  la cambrure.

**Où.** `caracteristiques_et_polaire.ipynb` parties 9 et 10.

> **Mes notes :**
>
> &nbsp;

## 9. Suivre la pente : les chemins

**L'idée.** On part d'une section et on avance à petits pas dans la direction de plus forte pente, éventuellement
projetée.

**La formule.** $\dfrac{dz}{d\ell} = \dfrac{P\,\nabla \hat s(z)}{\|P\,\nabla \hat s(z)\|}$, où $\ell$ est la distance
parcourue dans l'espace des scores. Pas de 0,01 ou 0,015 ; avec une contrainte, chaque pas est suivi d'un petit retour
sur la surface $h$ = constante, le long de $\nabla h$.

**Continuité.** Tant que les contraintes actives ne changent pas, la direction varie continûment. Quand une contrainte
devient active, le chemin reste continu mais fait un coude.

**Mesuré** (TWA 45 / TWS 14, depuis MC2, gain réel au VPP) :

| Chemin | Distance 2 | Rigidité $I_{xx}/v$ | Épaisseur |
|---|---|---|---|
| Libre, modèle à deux nombres | +0,082 nœud | 0,55 | 8,4 % |
| Référence (loi à 66 coefficients) | +0,087 | — | — |
| Rigidité gardée | +0,047 | 1,00 | 11,4 % |
| 6 directions au hasard | $-0{,}02$ à $-0{,}22$ | — | — |

Sans contrainte, il n'y a pas de sommet : la traînée baisse quand on amincit, de 19 % jusqu'à environ 4 %
d'épaisseur (NeuralFoil et XFOIL d'accord). C'est la contrainte de rigidité qui arrête.

**Où.** `alpha0_et_crete.ipynb` parties 11 à 13 ; `caracteristiques_et_polaire.ipynb` partie 10 ;
`contraintes_et_recherche.ipynb` partie 4.

> **Mes notes :**
>
> &nbsp;

## 10. Combien de paramètres comptent : le sous-espace actif

**L'idée.** Si la pente de la vitesse pointe presque toujours dans les mêmes directions, seules ces directions
comptent.

**La formule.** $C = \dfrac1N\sum_i \nabla s_i\,\nabla s_i^\top = \sum_j \mu_j\,a_j a_j^\top$. Si on ne garde que les
$m$ premières directions $a_j$, l'erreur sur la vitesse est bornée par une constante fois $\mu_{m+1} + \dots + \mu_{10}$.

**Mesuré** (TWA 45 / TWS 14) : parts de la pente 72 %, 16 %, 8 % ; vitesse expliquée avec 1, 2, 3 directions : 63 %,
86 %, 93 % (plafond à 95 %).

**À retenir.** Les 7 autres directions ne changent presque pas la vitesse, mais elles servent à tenir les
contraintes. On ne les supprime pas : on leur donne ce rôle.

**Où.** `contraintes_et_recherche.ipynb` partie 2.

> **Mes notes :**
>
> &nbsp;

## 11. Comment les points sont choisis

| Quoi | Comment | Pourquoi |
|---|---|---|
| Les 1 000 sections | Hypercube latin + rejet | Couvrir tout le domaine sans a priori |
| Les 100 sections du profil | Tirage au hasard parmi les 1 000 | 6 coefficients par nœud : 100 points suffisent (contrôle : 93,0 % expliqués contre 93,6 % avec les 996) |
| Les équilibres du VPP | **Continuation** : départ depuis l'équilibre de la même section au vent juste au-dessus, ou depuis celui de MC2 au même nœud ; on garde l'équilibre convergé le plus rapide | Éviter les faux équilibres à voiles réduites (2 213 corrigés à TWA 90, 3 nœuds trop lents en moyenne) |
| Les candidats du run de nuit | Tirés autour des sections admissibles connues (large) et des meilleures (serré), gardés s'ils respectent le domaine et la rigidité | La région admissible est une petite part de la boîte |
| Le choix parmi les candidats | Mérite de `mfego` : amélioration espérée augmentée x rapport de coût x rapport d'information, par niveau | Choisit le point **et** le niveau (loi ou VPP) |
| Plusieurs points par itération | « Kriging believer » : après chaque choix, le modèle croit sa propre prédiction | Les choix suivants vont ailleurs |

Le mérite et ses facteurs sont détaillés dans `Doc-GP-mfego` (chapitre sur les contraintes).

> **Mes notes :**
>
> &nbsp;

## 12. Le profil : une loi de distribution des conditions, et le nuage moyenné

**Le profil est une loi de probabilité discrète** sur les conditions de vent : des nœuds $(\text{TWA}_c, \text{TWS}_c)$
de poids $w_c$, $\sum_c w_c = 1$. Pour `profile_v2` : 49 nœuds en 4 modes (près 39 %, portant 39 %, queue du portant
9 %, points posés à la main 14 %).

**L'objectif de COSA est une espérance** sur cette loi :

$$S(z) = \sum_c w_c\,V_c(z) .$$

**Contrôle.** Recalculée avec les poids du profil, cette somme redonne la vitesse moyenne enregistrée par COSA pour
ses meilleures sections (11,248856 et 14,981711 nœuds).

**Le nuage moyenné.** Pour chaque section, on moyenne sur les nœuds, avec les poids, **l'écart à MC2** :

$$\overline{\Delta s}(z) = \sum_c w_c\,\big(V_c(z) - V_c(\text{MC2})\big), \qquad
\overline{\Delta a}(z) = \sum_c w_c\,\big(a_c(z) - a_c(\text{MC2})\big) .$$

On moyenne les **écarts** et non les valeurs, parce que l'attitude change beaucoup d'une condition à l'autre (cant de
0,3° à plus de 4°) : la moyenne brute mélangerait surtout les conditions, pas les sections.

**La recette** (fichier `results/profile_profile_v2_nf_llt.csv`, une ligne par section et par nœud) :

```python
p = pd.read_csv(OUT / "profile_profile_v2_nf_llt.csv")
p = p[p["converged"] == True]
mc2 = p[p["section_file"] == MC2].set_index("node")
p = p[p["node"].isin(mc2.index) & (p["section_file"] != MC2)].copy()
for column in ["speed", "cant", "rake", "yaw"]:
    p["d_" + column] = p[column] - p["node"].map(mc2[column])        # gap to MC2 at the same node
cloud = p.groupby("section_file").apply(lambda d: pd.Series(
    {c: np.average(d[c], weights=d["weight"]) for c in ["d_speed", "d_cant", "d_rake", "d_yaw"]}))
```

**Pourquoi le nuage moyenné reste lisible.** $\alpha_0$ est une propriété de la section : il ne dépend pas de la
condition. Moyenner sur les conditions ne déplace donc pas les sections horizontalement (axe $\alpha_0$), seulement
verticalement. Si chaque condition a une parabole de sommet $\alpha_{0,c}^*$ et de courbure $\kappa_c$, la somme est
encore une parabole, de sommet

$$\bar\alpha_0 = \frac{\sum_c w_c\,\kappa_c\,\alpha_{0,c}^*}{\sum_c w_c\,\kappa_c} :$$

la moyenne des optimums, pondérée par le poids **et la courbure**. Une condition où la vitesse est très sensible à
$\alpha_0$ compte plus.

**Mesuré** (94 sections au hasard qui ont un équilibre aux 48 nœuds ; nombres de la partie 7 du notebook) :

- Dans le nuage moyenné, $\alpha_0$ explique 86 % du gain moyen sur des points non vus (parabole, sommet à
  $-1{,}8°$, intervalle à 95 % de $-2{,}1°$ à $-1{,}2°$) et 95 % du décalage moyen de lacet (pente 0,86).
- À $\alpha_0$ donné, il reste 0,08 nœud de dispersion du gain moyen.
- Test : les meilleures sections de COSA sur le profil complet et celle du run de nuit ($-1{,}86°$, $+0{,}357$ nœud)
  sont toutes entre $-3{,}0°$ et $-1{,}4°$.

| Mode | $\bar\alpha_0$ par la formule (lois par nœud) | Sommet de la parabole du nuage moyenné | Meilleure section de COSA |
|---|---|---|---|
| Près | $-3{,}93°$ | $-3{,}6°$ | $-3{,}88°$ |
| Portant | $-1{,}65°$ | $-1{,}5°$ | $-1{,}41°$ |
| Profil complet | $-2{,}10°$ | $-1{,}8°$ | $-1{,}9°$ à $-2{,}4°$ (les huit meilleures) |

Le portant est 3,5 fois plus courbé que le près (courbures $-0{,}21$ contre $-0{,}06$ nœud/deg²) : c'est lui qui tire
l'optimum du profil complet. MC2 ($-3{,}94°$) est réglée pour le près.

**Limites.** La formule suppose des optimums libres ; sous contraintes communes il faut la refaire. Nos sections
s'arrêtent à $\alpha_0 = -1{,}1°$ et sont rares au-delà de $-1{,}7°$ : le côté droit du sommet n'est pas établi.

**Où.** `contraintes_et_recherche.ipynb` partie 5 (formule) et partie 7 (nuage moyenné tracé, sections de COSA).

> **Mes notes :**
>
> &nbsp;

## 13. Le run de nuit du 02/12

- **Objectif :** $\sum_c w_c\,(V_c(z) - V_c(\text{MC2}))$ sur `profile_v2` (48 nœuds où MC2 a un équilibre).
- **Niveau 1 :** $\sum_c w_c\,F_c(\alpha_0, C_D)$. **Niveau 2 :** le VPP aux 48 nœuds.
- **Admissible :** règles du domaine ; $I_{xx}/v \ge$ MC2 avec $v$ = demi-épaisseur maximale ; pression minimale XFOIL
  $\ge \min(\text{celle de MC2},\; -9{,}2\,C_L)$ aux portances 0,2, 0,45 et 0,8.
- **D'où vient $9{,}2\,C_L$ :** à force de portance constante $V^2 \propto 1/C_L$, donc le nombre de cavitation
  $\sigma \propto C_L$ ; calé sur $\sigma$ = 4,14 à $C_L$ = 0,45 (14,25 nœuds, foil à 1,5 m).
- **Fichiers :** `results/night_search_2026-12-02/` (`evaluations.csv`, `best.json`, `search.log`, `nodes_w*.csv`).
- **Lecture :** partie 6 de `contraintes_et_recherche.ipynb`.

**Résultat** (fin normale à 6 h 55, 345 itérations, 4 208 sections au VPP, 85 refusées par la cavitation).

| | MC2 | Meilleure section admissible |
|---|---|---|
| Gain moyen sur le profil | 0 | $+0{,}357$ nœud |
| $\alpha_0$ | $-3{,}94°$ | $-1{,}86°$ |
| Épaisseur maximale | 12,25 % | 15,0 % |
| Cambrure maximale | 4,16 % | 3,45 % |
| $I_{xx}/v$ (rapport à MC2) | 1,000 | 1,001 (contrainte active) |

Gain par mode : près $-0{,}04$, portant $+0{,}66$, queue de portant $+0{,}69$, manuel $+0{,}43$ nœud.

**Regard critique.**

- 13 nœuds (27 % du poids, portant à TWS $\ge$ 12,5 nœuds) portent 0,313 des 0,357 nœud. Le bateau ne vole pas :
  à ces nœuds sa vitesse passe de 14 à plus de 21 nœuds entre 12,5 et 15,4 nœuds de vent, et le foil soulage la
  coque (déplacement porté par la coque : 11,1 t sous 10 nœuds de vitesse, 9,1 t au-dessus de 20). C'est là que la
  vitesse est la plus sensible à la section.
- 3 nœuds butent sur la borne de 24 nœuds de l'inconnue vitesse du VPP : 0,040 nœud du gain n'est pas un vrai
  équilibre.
- La loi du niveau 1 classe mal les meilleures sections (corrélation 0,61 avec le VPP dans les 10 % meilleures).
- La recherche était guidée par la loi, qui contient $\alpha_0$ : finir à $-1{,}86°$ n'est pas une preuve
  indépendante. $\alpha_0$ n'a jamais été fixé ; l'EGO ne voit que les 10 scores.

> **Mes notes :**
>
> &nbsp;

## 14. D'où viennent les efforts que le VPP demande

**L'idée.** À chaque itération, le VPP a une attitude du foil (cant, rake, yaw) et demande le torseur du foil : 3
forces et 3 moments, en coefficients (MDS les multiplie par $\tfrac12\rho S V^2$). On lui donne ceux du vrai code
aéro, pas ceux d'une loi.

**Comment, pour une section.**

1. Le code NPLLT x NeuralFoil sur le vrai foil en C (arc de rayon 9,8 m, corde 0,70 m, même section sur toute
   l'envergure), à 125 attitudes : une grille 5 x 5 x 5, cant de 0 à 8°, rake de $-1{,}5$ à 1,5°, yaw de $-6$ à 6°.
2. Une surface de réponse qui **passe exactement** par ces 125 valeurs : un polynôme de Tchebychev de degré 4 par
   angle, pour chaque composante.
3. Le VPP lit cette surface à l'attitude qu'il veut.

Chaque section a ses 125 calculs et sa surface : aucun modèle entre sections.

**Mesuré** (40 attitudes au hasard, MC2 et la section du run de nuit) : erreur de la surface contre le code, en
pourcentage de la taille de la composante : 0,03 à 0,04 % sur $F_y$, $F_z$, $M_x$ ; 0,03 à 0,14 % sur $M_y$, $M_z$ ;
0,11 à 0,42 % sur $F_x$ (la traînée). La boîte des 125 attitudes est celle des bornes du VPP : pas d'extrapolation.

**Ce que le code aéro suppose** (limites de la chaîne) : foil rigide ; une seule vitesse de calcul (8,49 m/s,
Reynolds 5 millions), donc des coefficients indépendants de la vitesse du bateau ; pas de traînée de vague,
enfoncement fixe ; polaires NeuralFoil.

**Où.** `convergence_attitude.ipynb` partie 3 (les 125 attitudes, la surface, sa précision entre les nœuds) ; code
dans `cosa/src/foil_codes.py`.

> **Mes notes :**
>
> &nbsp;

## 15. Les sections de COSA dans la même chaîne

**L'idée.** Les meilleures sections des runs COSA (29/10 au 26/11) ont été trouvées par un autre algorithme et
d'autres codes. Les recalculer ici, aux mêmes 48 nœuds, donne un test indépendant.

**Mesuré.**

| Section | Gain profil | $\alpha_0$ | Épaisseur | $I_{xx}/v$ (rapport à MC2) |
|---|---|---|---|---|
| Run de nuit | $+0{,}357$ | $-1{,}86°$ | 15,0 % | 1,00 |
| Meilleure de COSA (09/11) | $+0{,}341$ | $-1{,}97°$ | 12,2 % | 0,90 |
| COSA run 8 (29/10) | $+0{,}330$ | $-2{,}27°$ | 12,5 % | 0,98 |
| COSA portant seul (26/11) | $+0{,}314$ | $-1{,}41°$ | 10,5 % | 0,95 |
| COSA près seul (26/11) | $+0{,}006$ | $-3{,}88°$ | 8,1 % | 0,95 |

**La propriété.** Les huit meilleures sections ont un $\alpha_0$ entre $-1{,}9°$ et $-2{,}4°$, alors que leur
épaisseur va de 10,3 à 15,0 % et leur cambrure maximale de 1,6 à 3,4 %. Le maximum n'est pas une forme : c'est une
famille de formes qui partagent $\alpha_0 \approx -2°$. Le reste change le gain d'environ 0,03 nœud.

**Limites.** L'écart de 0,016 nœud entre le run de nuit et COSA n'est pas significatif : les sections de COSA sont
optimisées pour d'autres codes et tiennent une contrainte $I_{xx}/v$ plus lâche.

**Où.** `contraintes_et_recherche.ipynb` partie 7 ; `results/cosa_bests_profile_v2_nf_llt.csv`.

> **Mes notes :**
>
> &nbsp;

## 16. La montée couplée : $\alpha_0$ et le reste ensemble, sans loi approchée

**L'idée.** Monter vers le maximum du gain moyen en laissant tout bouger ensemble ($\alpha_0$ compris), et en ne
demandant le gain qu'à la chaîne complète : ni loi de vitesse, ni loi de traînée.

**Les variables.** $x$ = les 10 caractéristiques géométriques du point 7 ($\alpha_0$ en premier), en écart à MC2,
chacune comptée en écarts-types sur l'hypercube. Elles reconstruisent la section exactement. On peut borner
$\alpha_0$ seul (une marge autour de son sommet) sans toucher aux autres.

**Le gradient par la chaîne.** Pour chaque caractéristique $j$, deux sections voisines et leur gain par le VPP :

$$g_j = \frac{\bar G(x + h\,e_j) - \bar G(x - h\,e_j)}{2h}, \qquad h = 0{,}05$$

soit 20 sections par gradient. La part de la pente portée par $\alpha_0$ est $g_1^2 / |g|^2$.

**Le pas.** Pour un rayon $t$, on prend le point qui maximise $g \cdot d$ avec $|d| \le t$ **et** les contraintes
tenues exactement (règles du domaine : linéaires ; $I_{xx}/v \ge$ MC2). Plusieurs rayons sont essayés, la chaîne
dit lequel gagne le plus.

**Trois définitions** (des choix, pas des approximations).

- *L'équilibre* : là où le VPP en a plusieurs, le plus rapide parmi plusieurs départs, pour MC2 comme pour toutes les
  sections. Les départs supplémentaires sont pris aux 10 nœuds où le run de nuit a montré plusieurs équilibres.
- *La distance entre formes* : en écarts-types de chaque caractéristique. La plus grande pente en dépend.
- *La borne de 24 nœuds* du VPP est gardée, comme dans COSA.

**Mesuré à MC2.**

- Pente : 0,314 nœud par écart-type, dont 92 % le long de $\alpha_0$.
- Premier pas (rayon 0,8, $I_{xx}/v$ active) : $+0{,}221$ nœud obtenu, $+0{,}241$ prévu par le gradient.
- Le gradient de la loi à deux nombres (point 8) est à 10° de celui de la chaîne au total, mais sa partie à
  $\alpha_0$ fixé en est à environ 60° (cette partie n'est elle-même répétable qu'à 16° près).
- Avec la règle « le plus rapide », MC2 est plus rapide de 0,06 à 0,20 nœud à quatre nœuds : la référence à un seul
  départ y était sur un équilibre lent.

**Résultat de la montée du 03/12** (9 itérations en 1 h 05, arrêt sur la durée, 217 sections calculées).

| Étape | Gain [nœud] | $\alpha_0$ | Pente [nœud par écart-type] | Part de la pente le long de $\alpha_0$ |
|---|---|---|---|---|
| 0 (MC2) | 0 | $-3{,}94°$ | 0,314 | 92 % |
| 1 | $+0{,}221$ | $-3{,}22°$ | 0,212 | 82 % |
| 2 | $+0{,}309$ | $-2{,}16°$ | 0,063 | 6 % |
| 3 | $+0{,}318$ | $-2{,}42°$ | 0,065 | 51 % |
| 4 | $+0{,}330$ | $-2{,}14°$ | 0,071 | 4 % |
| 9 (fin) | $+0{,}339$ | $-2{,}03°$ | 0,051 (étape 8) | 1 % (étape 8) |

- **Deux phases.** En deux pas, $\alpha_0$ arrive à son sommet et la montée a 91 % de son gain final. Ensuite la
  pente restante est dans le reste de la forme : 7 pas pour $+0{,}03$ nœud.
- **Le couplage se voit.** À l'étape 3, un grand pas dans le reste de la forme a déplacé $\alpha_0$ à $-2{,}42°$ et
  la moitié de la pente est revenue sur $\alpha_00$ : le sommet en $\alpha_0$ se recale quand le reste bouge. Il
  reste entre $-2{,}0°$ et $-2{,}2°$.
- **Le gradient du reste ne vaut que tout près.** Au-delà de 0,1 à 0,2 écart-type, le gain obtenu n'est plus que 10 %
  du gain prévu, et les grands pas font perdre (jusqu'à $-0{,}49$ nœud à l'étape 3).
- **Arrivée :** $\alpha_0 = -2{,}03°$, épaisseur 12,1 %, cambrure maximale 1,4 %, $I_{xx}/v$ exactement sur la
  contrainte. La pente qui reste est surtout « plus mince » (mode d'épaisseur 1), bloquée par $I_{xx}/v$.
- **Avec la même règle d'équilibre :** montée $+0{,}339$ (217 sections) ; run de nuit $+0{,}352$ (4 208 sections) ;
  meilleure section de COSA $+0{,}337$. Trois formes différentes (épaisseur 12,1, 15,0 et 12,2 %), le même
  $\alpha_0$ à 0,2° près.

**Limites.**

- Le gain n'est pas lisse : aux nœuds où les voiles sont réduites, le solveur ne retrouve pas toujours l'équilibre
  rapide (gîte 6,0° ou 7,8°, 0,09 nœud au nœud, 0,002 nœud sur le gain moyen). Dans le gradient, un voisin qui a
  changé d'équilibre n'est pas utilisé.
- Changer **une** caractéristique d'un écart-type en gardant les neuf autres déplace les scores de 2,3 à 5,3 unités :
  plus que la demi-largeur de la boîte. Les pas restent donc petits.
- La montée part de MC2 : elle trouve un maximum accessible depuis MC2, pas forcément le meilleur du domaine.
- Elle s'est arrêtée sur la durée, pas sur un critère : les derniers pas gagnent 0,001 nœud, l'ordre de grandeur du
  bruit des changements d'équilibre. Elle n'est donc pas « convergée » au sens strict.

**Où.** `montee_couplee.ipynb` (résultat complet de la montée) ; `results/lhs_run/coupled_ascent.py` ;
`results/coupled_ascent_2026-12-03_1100/`.

> **Mes notes :**
>
> &nbsp;

## 17. Départ depuis la crête, EGO à un niveau, et ce que chaque méthode coûte

**Une montée de gradient n'est pas un EGO.** Elle n'a ni modèle ni mesure d'incertitude : elle suit la pente et ne
voit que le voisinage du point courant. Un EGO ajuste un processus gaussien sur toutes les sections calculées et
choisit la suivante par le mérite de `mfego` (compromis entre « prédit bon » et « mal connu ») : il voit tout son
domaine.

**Quatre recherches, la même chaîne, la même règle d'équilibre** (le plus rapide). L'unité de coût est une section
passée dans la chaîne (125 calculs aéro, puis le VPP aux 48 nœuds).

| Méthode | Sections calculées | Durée | Meilleur gain | $\alpha_0$ | Épaisseur |
|---|---|---|---|---|---|
| Montée de gradient depuis MC2 | 217 | 67 min | $+0{,}339$ | $-2{,}03°$ | 12,1 % |
| Montée de gradient depuis la crête | 257 (plus les 100 du nuage) | 48 min | $+0{,}345$ | $-1{,}94°$ | 11,5 % |
| EGO court autour de l'arrivée de la montée | 100 (plus les 474 des montées) | 25 min | $+0{,}345$ | $-1{,}96°$ | 11,4 % |
| EGO dans la bande de $\alpha_0$ | 220 | 59 min | $+0{,}349$ | $-1{,}89°$ | 15,7 % |
| *EGO de la nuit, recalculé avec la même règle* | *4 208* | *13 h* | *$+0{,}352$* | *$-1{,}86°$* | *15,0 %* |

- **Le départ depuis la crête** : la meilleure section admissible du nuage au hasard ($+0{,}299$ nœud,
  $\alpha_0 = -2{,}16°$, épaisseur 14,3 %, $I_{xx}/v$ = 1,21). La montée l'amincit jusqu'à buter sur $I_{xx}/v$.
- **L'EGO dans la bande** : `mfego` à **un seul niveau, le code couplé au VPP** (aucune loi). Bande de $\alpha_0$ de
  $-2{,}80°$ à $-1{,}66°$ : là où l'EGO de la nuit a mis 95 % de ses sections. Borne exacte, puisque $\alpha_0$
  est linéaire dans les scores. 40 sections uniformes dans la bande, puis 15 lots de 12.
- **L'EGO court** : le même, dans une boule de rayon 0,4 écart-type autour de l'arrivée de la montée ; il réutilise
  les 126 sections que les montées avaient déjà calculées dans cette boule.

**Ce que ça apprend.**

- **Deux régions hautes, toutes deux sur la contrainte $I_{xx}/v$.** Une région *épaisse* (15 à 16 %), trouvée par
  les deux EGO ($+0{,}349$ à $+0{,}352$) ; une région *mince* (11,5 à 12 %), trouvée par les deux montées
  ($+0{,}339$ à $+0{,}345$). Elles sont à environ 4 écarts-types l'une de l'autre.
- **Les deux montées se rejoignent.** Départs à 3,2 écarts-types l'un de l'autre, arrivées à 0,65.
- **Chaque méthode manque l'autre région.** Les sections minces essayées par l'EGO de la bande ne dépassent pas
  $+0{,}324$ (57 essais) ; les montées n'atteignent jamais la région épaisse. *(Avec un seul essai par méthode. Le
  multi-départ du point 18 le contredit : une graine de l'EGO finit mince, une montée finit épaisse.)*
- **L'EGO court ne trouve rien de mieux autour de l'arrivée de la montée** : $+0{,}0007$ nœud, sous le bruit. Cette
  arrivée est donc bien un maximum local.
- **Sans loi, 220 sections suffisent** à retrouver la région de la nuit (à 0,9 écart-type de sa meilleure section).
- **$\alpha_0$ doit rester libre.** Les meilleures sections vont de $-1{,}86°$ à $-2{,}03°$, et pendant les montées
  le sommet en $\alpha_0$ se déplace quand le reste de la forme bouge. Le figer avec 0,2° d'erreur coûterait environ
  0,003 nœud (estimation : pente de 0,33 nœud par degré à MC2, parabole). Son rôle est de **borner** le domaine : la
  bande ne gêne pas (3 % des essais de l'EGO à moins de 0,05° du bord).

**Limites.**

- Un seul essai par méthode (une graine, un départ). L'écart entre les deux régions (0,004 à 0,007 nœud) est du même
  ordre que le bruit des changements d'équilibre (0,002 nœud) : on ne peut pas dire laquelle est la meilleure.
- Rien ne dit qu'il n'y a que deux régions hautes.
- Les voisins utilisés pour les gradients ne respectent pas tous $I_{xx}/v$ : ils servent de données, jamais de
  résultat (un de ces voisins avait été pris à tort comme meilleur par l'EGO court ; corrigé).
- Tout est en rigide.

**Où.** `montee_couplee.ipynb` parties 1 à 5 ; `results/lhs_run/band_ego.py` (les deux EGO), `coupled_ascent.py` ;
`results/band_ego_2026-12-03/`, `results/local_ego_2026-12-03/`, `results/coupled_ascent_2026-12-03_e00096/`.

> **Mes notes :**
>
> &nbsp;

## 18. Le multi-départ de la nuit du 03/12, et ce que NeuralFoil fausse

**L'idée.** Un seul essai par méthode ne permet pas de les classer. On relance donc chaque méthode plusieurs fois
(autres graines, autres départs), avec le même budget : environ 220 sections passées dans la chaîne. On ajoute deux
recherches :

- **le combo** : deux gradients depuis MC2 donnent la bande de $\alpha_0$, puis l'EGO à un niveau cherche dans cette
  bande ;
- **l'EGO à deux niveaux de la nuit du 02/12, relancé** (`mfego` : la loi, puis la chaîne, sans bande), avec la même
  règle d'équilibre et le même budget que les autres.

**La bande donnée par les gradients.** Le long de $\alpha_0$, on prend la pente du gain linéaire :
$s(\alpha_0) = \kappa\,(\alpha_0 - \alpha_0^\star)$. Le gain est alors une parabole de sommet $\alpha_0^\star$, et la
bande est l'endroit où elle perd moins de $\Delta$ :

$$\alpha_0^\star \pm \sqrt{2\Delta / (-\kappa)}.$$

Avec deux gradients (45 sections), on trouve $\alpha_0^\star = -1{,}97°$ et $\kappa = -0{,}160$ nœud/degré². Pour
$\Delta = 0{,}05$ nœud, la bande va de $-2{,}76°$ à $-1{,}18°$.

**Les douze runs** (chaîne NPLLT x NeuralFoil, règle « le plus rapide », rigide, 8 runs de nuit de 17 h 09 à 0 h 11) :

| Méthode | Run | Sections comptées | Durée | Meilleur gain | $\alpha_0$ | Région |
|---|---|---|---|---|---|---|
| EGO à deux niveaux, relancé | même règle | 228 + 100 du nuage | 68 min | $+0{,}3518$ | $-1{,}90°$ | épaisse |
| EGO dans la bande | graine 1 | 220 | 58 min | $+0{,}3507$ | $-2{,}00°$ | épaisse |
| EGO dans la bande | graine 0 (point 17) | 220 | 59 min | $+0{,}3494$ | $-1{,}89°$ | épaisse |
| EGO dans la bande | graine 3 | 220 | 57 min | $+0{,}3492$ | $-1{,}91°$ | épaisse |
| Combo | bande $-2{,}76°$ à $-1{,}18°$ | 175 + 45 | 37 min | $+0{,}3457$ | $-1{,}91°$ | mince |
| EGO court (point 17) | — | 100 + 474 | 25 min | $+0{,}3454$ | $-1{,}96°$ | mince |
| Montée | depuis e00096 (point 17) | 257 + 100 | 48 min | $+0{,}3447$ | $-1{,}94°$ | mince |
| EGO dans la bande | graine 2 | 220 | 58 min | $+0{,}3445$ | $-1{,}95°$ | mince |
| Montée | depuis MC2 (point 16) | 217 | 67 min | $+0{,}3392$ | $-2{,}03°$ | mince |
| Montée | depuis e00003 | 221 + 100 | 52 min | $+0{,}3372$ | $-2{,}09°$ | épaisse |
| Montée | depuis e00033 | 201 + 100 | 46 min | $+0{,}3355$ | $-1{,}98°$ | mince |
| Montée | depuis e00004 | 177 + 100 | 41 min | $+0{,}3220$ | $-1{,}92°$ | mince |

**Le gain moyen à coût égal** (meilleur gain connu une fois ce nombre de sections payé, moyenne sur les runs) :

| Méthode | Runs | après 120 sections | après 220 sections | Dispersion des arrivées |
|---|---|---|---|---|
| EGO dans la bande | 4 | $0{,}339$ | $0{,}348$ | 0,003 nœud |
| EGO à deux niveaux, relancé | 1 | $0{,}328$ | $0{,}351$ | — |
| Combo | 1 | $0{,}336$ | $0{,}346$ | — |
| Montée de gradient | 5 | $0{,}286$ | $0{,}329$ | 0,008 nœud |

**Les sections trouvées** (`montee_couplee.ipynb`, partie 6, avec MC2 et la meilleure section COSA) :

| Groupe | Épaisseur max | Cambrure max | Distance entre elles |
|---|---|---|---|
| Épaisse (5 runs) | 15 % à $x/c = 0{,}13$ | 3,3 à 3,6 % à $x/c = 0{,}08$ | 0,4 à 1,5 écart-type |
| Mince (4 runs : combo, EGO court, montée e00096, graine 2) | 11,4 % à $x/c = 0{,}29$-$0{,}31$ | 1,7 à 1,9 % à $x/c = 0{,}21$-$0{,}32$ | environ 3,8 écarts-types de la meilleure |
| MC2 | 12,3 % à $x/c = 0{,}27$ | 4,2 % à $x/c = 0{,}33$ | 4,9 écarts-types de la meilleure |

**Ce que ça apprend.**

- **$\alpha_0$ de l'optimum est reproductible.** Les douze runs finissent entre $-2{,}09°$ et $-1{,}89°$, quels que
  soient la méthode et le départ, tous sur la contrainte $I_{xx}/v$. Le sommet de la loi du nuage moyenné
  ($-1{,}81°$, intervalle $-2{,}07°$ à $-1{,}18°$, point 12) le prévoyait. C'est la propriété la mieux établie de
  l'étude.
- **Deux formes différentes donnent le même $\alpha_0$.** La section épaisse a une cambrure forte, très en avant. La
  mince a une cambrure faible, placée vers le milieu de la corde. $\alpha_0$ fixe où est le sommet, pas la façon d'y
  arriver.
- **La région épaisse est un point, pas une crête.** Cinq runs indépendants y retombent à moins de 1,5 écart-type les
  uns des autres.
- **Les montées s'arrêtent sur des sommets locaux.** Leur dispersion (0,008 nœud) est presque trois fois celle des
  EGO, et elles sont nettement plus basses à coût égal.
- **La bande aide au début, pas à la fin.** Après 120 sections, l'EGO dans la bande est devant l'EGO à deux niveaux
  (0,339 contre 0,328). Après 220, l'EGO à deux niveaux, sans bande, fait aussi bien ($+0{,}352$). Les écarts
  finaux entre EGO sont de l'ordre de la dispersion entre graines : on ne peut pas classer les EGO entre eux.

**Ce que NeuralFoil fausse : la région épaisse est probablement un artefact.** Les sections épaisses sont loin de tout
ce que COSA cherchait. On a donc comparé leurs polaires NeuralFoil et XFOIL.

| Section | $C_D$ NeuralFoil ($10^{-4}$), $C_L$ = 0,2 / 0,45 / 0,8 | $C_D$ XFOIL ($10^{-4}$) | $C_{L,\max}$ XFOIL |
|---|---|---|---|
| MC2 | 83,5 / 83,2 / 86,0 | 84,2 / 83,5 / 86,9 | 1,78 |
| Meilleure de la nuit du 02/12 (épaisse) | 75,6 / 78,8 / 93,7 | 80,9 / 84,3 / 94,2 | 1,16 |
| Meilleure de l'EGO dans la bande (épaisse) | 75,9 / 78,8 / 92,4 | 81,6 / 85,4 / 95,5 | 1,30 |
| Arrivée de la montée depuis la crête (mince) | 76,3 / 79,1 / 89,2 | 77,1 / 79,2 / 89,3 | 1,70 |

- Entre $C_L$ = 0,2 et 0,6, XFOIL donne **5 à 6 points de traînée de plus** que NeuralFoil sur les sections
  épaisses ; sur toutes les autres, les deux codes s'accordent à 0,5 point près.
- L'indice de confiance de NeuralFoil (0,93 à 0,96) **ne signale rien**.
- Mise dans la loi à deux nombres, la traînée XFOIL **inverse le classement** : épaisses $0{,}264$ à $0{,}269$ nœud,
  minces $0{,}300$ à $0{,}302$ (avec la traînée NeuralFoil, toutes vers $0{,}30$).
- Les sections épaisses respectent toutes nos contraintes (domaine libre, $I_{xx}/v$, règle de cavitation XFOIL :
  $C_{p,\min} = -2{,}81$ à $C_L$ = 0,45, limite $-4{,}14$). Mais leur extrados n'est pas convexe sur 45 à 51 % de la
  corde : elles sont hors du domaine convexe de tous les runs COSA complets jusqu'au 25/11. C'est pourquoi COSA ne
  les a jamais cherchées.

**Conséquence.** Sur cette chaîne, l'écart entre les deux régions (environ 0,005 nœud) est bien plus petit que
l'erreur de NeuralFoil sur la région épaisse (environ 0,035 nœud). « L'EGO bat la montée » mesure donc **en partie**
l'aptitude de l'EGO à exploiter l'erreur du code. Le résultat sur $\alpha_0$, lui, ne dépend pas de cette région : les
sections minces sont au même $\alpha_0$.

**Limites.**

- Un seul run pour l'EGO à deux niveaux et pour le combo.
- Tout est en rigide, et sur NeuralFoil.
- Le test qui tranche n'est pas fait : la chaîne NPLLT x XFOIL (code `xfoil_llt` de COSA) sur les sections des deux
  régions.

**Où.** `montee_couplee.ipynb` parties 5 et 6 ; `results/multistart.log` ; `results/lhs_run/launch_multistart.ps1`,
`band_ego.py` (`--band_from` : la bande par les gradients), `night_search.py` (`--rule`, `--sections`),
`profile_fastest.py` ; `results/band_ego_2026-12-03_*`, `results/coupled_ascent_2026-12-03_*`,
`results/night_search_2026-12-03_fastest/`.

> **Mes notes :**
>
> &nbsp;

## 19. Ce qui est établi, et ce qui ne l'est pas

**Établi (dans la chaîne NPLLT x NeuralFoil, foil rigide).**

- $\alpha_0$ place la section dans le nuage, à TWA 45 et TWA 90.
- Deux nombres de la polaire expliquent 94 à 99 % des écarts de vitesse à une condition.
- À $\alpha_0$ fixé, la direction qui fait gagner est celle qui baisse la traînée ; vérifié au VPP contre des
  directions au hasard, à TWA 45 / TWS 14 **seulement** (voir « pas établi »).
- L'objectif du profil est celui de COSA, et la moyenne pondérée des optimums retrouve l'$\alpha_0$ de ses sections.
- Dans le nuage moyenné, $\alpha_0$ seul explique 86 % du gain moyen ; le sommet est à $-1{,}8°$ (intervalle
  $-2{,}1°$ à $-1{,}2°$), et les meilleures sections de COSA et du run de nuit y sont (points 12 et 15).
- Au près, MC2 est déjà au maximum : la meilleure de 4 201 sections n'y gagne que 0,009 nœud.
- Les efforts donnés au VPP sont ceux du code, à 0,03-0,4 % près (point 14).
- À MC2, 92 % de la pente du gain moyen est le long de $\alpha_0$ (gradient par la chaîne, point 16).
- $\alpha_0$ borne le domaine mais doit rester libre dans la recherche (point 17).
- **L'$\alpha_0$ de l'optimum est reproductible** : douze runs, cinq méthodes, des départs différents, tous entre
  $-2{,}09°$ et $-1{,}89°$, tous sur la contrainte $I_{xx}/v$ (point 18).
- Il existe au moins deux régions hautes au même $\alpha_0$ : une épaisse (cambrure forte en avant), qui est un
  point, et une mince (cambrure faible au milieu) (point 18).
- À coût égal, les EGO font mieux que les montées de gradient et dépendent moins du départ (point 18).
- Sur la chaîne NeuralFoil, la région épaisse est favorisée par une traînée trop basse de 5 à 6 points par rapport à
  XFOIL, et la confiance de NeuralFoil ne le signale pas (point 18).

**Pas établi.**

- Rien avec la déformation du foil. Une section plus mince se déforme plus : le gain peut changer de signe.
- La cavitation n'est lue que par XFOIL, à trois portances, avec une règle simple. Le modèle Cpmin à trois niveaux
  (NeuralFoil, XFOIL, CFD) existe mais ne couvre que 1,1 % des sections de ce domaine.
- La définition de $v$ (demi-épaisseur maximale ou fibre la plus éloignée) n'est pas tranchée.
- NeuralFoil est entraîné sur XFOIL : leur accord n'est pas une validation indépendante.
- Les directions sont mesurées autour de MC2 ; ailleurs l'angle monte jusqu'à 20°.
- Aux nœuds de transition (4 sur 48), la loi à deux nombres explique moins de 80 %.
- Sur le profil, la direction à $\alpha_0$ fixé donnée par la loi n'est pas celle de la chaîne (environ 60° d'écart
  à MC2).
- Le côté droit du sommet en $\alpha_0$ : nos sections s'arrêtent à $-1{,}1°$.
- Ce qui fixe le gain à $\alpha_0$ donné (0,06 à 0,11 nœud entre la parabole et les meilleures sections) n'a pas de
  loi géométrique.
- Le gain n'est pas une fonction lisse de la section aux nœuds où les voiles sont réduites : le choix de l'équilibre
  n'est pas entièrement maîtrisé.
- Trois nœuds butent sur la borne de vitesse de 24 nœuds du VPP.
- Laquelle des deux régions hautes est la meilleure, et s'il y en a d'autres : il faut la chaîne NPLLT x XFOIL sur
  les deux régions (point 18).
- Le classement des EGO entre eux (bande, combo, deux niveaux) : écarts finaux de l'ordre de la dispersion entre
  graines, un seul run pour deux d'entre eux.

**Questions ouvertes.**

- Polynôme ou processus gaussien pour la traînée et la pression minimale ?
- Étendre le modèle Cpmin au domaine libre.
- Vérifier la section finale avec plusieurs départs du VPP, puis avec la déformation.
- Une règle de confiance qui écarte une section quand les traînées XFOIL et NeuralFoil divergent (la polaire XFOIL
  est déjà calculée pour la cavitation).

> **Mes notes :**
>
> &nbsp;

## 20. La distance entre deux formes, en millimètres (montée exacte du 04/12)

**L'idée.** Parler de « plus grande pente » ou d'un « pas de 1 mm » demande une distance entre deux sections qui ne
dépende pas des coordonnées choisies (poids de Kulfan, scores de la PCA, caractéristiques). On prend le déplacement des
deux faces du profil, en moyenne quadratique le long de la corde.

**La formule.** Deux sections $w$ et $w + \delta w$ (16 poids de Kulfan : 8 pour l'extrados, 8 pour l'intrados). Le
terme de bord de fuite ne change pas, donc chaque face se déplace de

$$\delta y_{\text{ext}}(x) = C(x)\sum_{k=0}^{7} \delta w^{\text{ext}}_k\,B_k(x), \qquad
\delta y_{\text{int}}(x) = C(x)\sum_{k=0}^{7} \delta w^{\text{int}}_k\,B_k(x),$$

avec $C(x) = \sqrt{x}\,(1-x)$ (fonction de classe), $B_k(x) = \binom{7}{k}\,x^k (1-x)^{7-k}$ (polynômes de Bernstein)
et $x$ l'abscisse le long de la corde, en fraction de corde. La distance est la moyenne quadratique (rms) de ces
déplacements sur les deux faces, en millimètres :

$$d(w,\, w+\delta w) = c\,\sqrt{\frac12\int_0^1 \Big(\delta y_{\text{ext}}(x)^2 + \delta y_{\text{int}}(x)^2\Big)\,dx},
\qquad c = 700\ \text{mm (la corde)}.$$

**En matrices.** $d^2 = c^2\,\delta w^\top M\,\delta w$ avec

$$M = \frac12\begin{pmatrix} G & 0 \ 0 & G \end{pmatrix}, \qquad G_{jk} = \int_0^1 C(x)^2\,B_j(x)\,B_k(x)\,dx .$$

L'intégrande est un polynôme de degré 17 : Gauss-Legendre à 12 points l'intègre exactement (écart à une règle des
trapèzes à 2 001 points : $4\cdot10^{-7}$). La montée travaille dans les variables $u = c\,L^\top (w - w^{MC2})$, avec
$M = L\,L^\top$ (Cholesky) : $|u|$ est alors exactement la distance à MC2 en mm, et la plus grande pente est le gradient
ordinaire en $u$ (en $w$ : la direction $M^{-1} g_w$).

**Ce que la mesure voit, et ce qu'elle ne voit pas.**

- Le déplacement est vertical, à $x$ fixé (pas normal à la paroi), avec un poids uniforme le long de la corde (pas le
  long de l'abscisse curviligne) : le bord d'attaque ne compte pas plus que le reste.
- Elle ne mesure que l'amplitude, pas la pente ni la courbure : des ondulations de 0,3 à 0,8 mm coûtent aussi peu
  qu'un déplacement lisse de même taille. Une mesure fondée sur la pente ou la courbure reste un choix ouvert.
- La direction de plus grande pente ne dépend pas des coordonnées : la même forme de déplacement sort, que l'on parte
  des poids, des scores ou des caractéristiques (même espace de formes).

**Exemple.** À MC2, la pente du gain est de 0,239 nœud par mm. La section de la montée exacte du 04/12 est à 13,0 mm
de MC2.

**Où.** `results/lhs_run/section_direction.py` (fonction `metric`) ; `results/lhs_run/exact_ascent.py` (variables $u$) ;
`chaine_invariance_derivees.ipynb` parties 6 et 7.

> **Mes notes :**
>
> &nbsp;
