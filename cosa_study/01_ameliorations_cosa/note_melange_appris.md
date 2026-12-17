# Note théorique — un modèle joint des composantes du torseur par mélange orthogonal appris

**Article de référence.** W. Bruinsma, E. Perim, W. Tebbutt, J. S. Hosking, A. Solin, R. E. Turner,
*Scalable Exact Inference in Multi-Output Gaussian Processes*, ICML 2020, PMLR 119:1190–1201,
[arXiv 1911.06287](https://arxiv.org/abs/1911.06287). PDF à côté de cette note : `references/bruinsma2020_oilmm.pdf`.
Les numéros de sections et de propositions ci-dessous sont ceux de la version arXiv.

**Test associé.** `modele_multi_sorties.ipynb` (même dossier).

---

## 1. Le problème

COSA modélise chaque composante du torseur (Fx, Fy, Fz, Mx, My, Mz) par un co-krigeage séparé. La covariance entre
deux composantes vaut donc 0 par construction. Or la mesure (`covariance_conditions.ipynb`, partie 6) montre que les
erreurs du modèle sont corrélées entre composantes. On veut un modèle où cette covariance est apprise sur les données.

Un modèle de $p$ sorties corrélées, écrit sans précaution, demande d'inverser une matrice de taille $np \times np$
($n$ points, $p$ sorties) : un coût en $n^3 p^3$. L'article montre une famille de modèles où le calcul reste
**exact** et ne coûte que $p$ problèmes à une sortie.

## 2. Le modèle de départ : le mélange linéaire instantané (ILMM, section 2.1)

$$y(t) = H\, x(t) + \varepsilon(t), \qquad \varepsilon \sim \mathcal{N}(0, \Sigma).$$

- $y(t)$ : les $p$ sorties au point $t$ (chez nous : les 6 composantes à un point section + attitude) ;
- $x(t) = (x_1, \dots, x_m)$ : $m$ processus gaussiens **indépendants**, chacun avec son noyau ;
- $H$ : matrice $p \times m$ de mélange (la « base »). Sa colonne $i$ dit comment le processus $x_i$ se répartit sur
  les sorties ;
- « instantané » : les sorties au point $t$ ne mélangent que les processus au **même** point $t$.

La covariance entre sorties n'est plus nulle : $\mathrm{Cov}\big(y(t), y(t')\big) = H\, K(t,t')\, H^\top$, avec $K$
diagonale (les noyaux des $x_i$). C'est un cas du modèle linéaire de corégionalisation (LMC) de la géostatistique.

## 3. Premier résultat : il suffit de regarder les données projetées (propositions 1 à 3)

On définit la projection

$$T = (H^\top \Sigma^{-1} H)^{-1} H^\top \Sigma^{-1} \qquad (m \times p).$$

$T y$ est la meilleure estimation de $x$ à partir de $y$ (moindres carrés pondérés par le bruit). L'article montre
que $Ty$ est une **statistique suffisante** : tout ce que les données $y$ disent sur les processus $x$ est contenu dans
$Ty$. Donc conditionner sur $y$ ($p$ valeurs par point) ou sur $Ty$ ($m$ valeurs par point) donne exactement le même
résultat. Le bruit des données projetées est $\Sigma_T = (H^\top \Sigma^{-1} H)^{-1}$.

Limite de l'ILMM : $\Sigma_T$ n'est pas diagonale en général. Les $m$ processus, indépendants a priori, deviennent
corrélés une fois les données vues : il faut encore un système de taille $nm$.

## 4. Second résultat : avec une base orthogonale, tout se sépare (OILMM, section 3)

L'OILMM est l'ILMM avec deux contraintes :

$$H = U S^{1/2}, \quad U^\top U = I_m, \quad S \text{ diagonale positive} ; \qquad \Sigma = \sigma^2 I_p + H D H^\top, \quad D \text{ diagonale}.$$

Les colonnes de $U$ sont des directions orthogonales dans l'espace des sorties, $S$ leurs échelles. Le bruit a une
part commune à toutes les sorties ($\sigma^2$) et une part portée par chaque processus ($D$). Alors (proposition 8) :

$$T = S^{-1/2} U^\top, \qquad \Sigma_T = \sigma^2 S^{-1} + D \quad \text{(diagonale)}.$$

Comme le bruit projeté est diagonal, **les processus restent indépendants après avoir vu les données** (section 3.4).
Le modèle joint se réduit à $m$ krigeages ordinaires, le $i$-ième entraîné sur la ligne $i$ de $TY$, c'est-à-dire sur
les données projetées sur la direction $i$. La vraisemblance exacte (proposition 9) :

$$\log p(Y) = \underbrace{-\tfrac{n}{2}\log|S| - \tfrac{n(p-m)}{2}\log(2\pi\sigma^2) - \tfrac{1}{2\sigma^2}\big\|(I - UU^\top) Y\big\|^2}_{\text{corrections de la projection}} \;+\; \sum_{i=1}^{m} \log \mathcal{N}\big((TY)_i \,\big|\, 0,\; K_i + (\tfrac{\sigma^2}{S_{ii}} + D_{ii}) I\big).$$

Coût : $n^3 m$ au lieu de $n^3 p^3$, sans approximation.

**Apprentissage (section 3.2).** $H$ est un paramètre du modèle, appris en maximisant cette vraisemblance, comme les
longueurs de corrélation.

## 5. Ce que la contrainte d'orthogonalité coûte (section 3.1)

L'article est explicite, et il faut le garder en tête :
- si tous les processus ont le **même** noyau et que le bruit est uniforme, tout ILMM s'écrit comme un OILMM : aucune
  perte ;
- si les noyaux **diffèrent** (notre cas), un OILMM peut reproduire la covariance entre sorties **au même point** de
  n'importe quel ILMM, mais pas forcément leur covariance entre deux points différents.

L'orthogonalité est donc une restriction réelle du modèle, sur la façon dont les sorties sont liées d'un point à un
autre. C'est le prix du découplage exact.

## 6. Notre cas

| Article | Chez nous |
|---|---|
| $p$ sorties, $m \le p$ processus | $p = m = 6$ : autant de processus que de composantes |
| $t$ | un point (section, attitude) |
| $x_i$ : GP de variance 1 | $u_i$ : un co-krigeage à deux niveaux, variance dans son noyau (le rôle de $S$) |
| bruit $\sigma^2 I + H D H^\top$ | le bruit de chaque co-krigeage (le rôle de $D$) |
| $H$ appris par gradient | $U$ appris par alternance (voir ci-dessous) |

Avec $m = p$, $U$ est une rotation complète ($U U^\top = I$) : les deux derniers termes de correction disparaissent,
et il reste $\log p(Y) = \sum_i \log p_i(Y u_i)$. C'est un simple changement de variables : une rotation conserve les
volumes. Le notebook le vérifie numériquement (partie 3.2). Avec $U = I$, on retrouve le modèle actuel de COSA.

Trois choses que nous ajoutons et qui **ne sont pas dans l'article** :
1. **Deux niveaux de fidélité.** Chaque $u_i$ est un co-krigeage autorégressif ($u_i^{(2)} = \rho_i u_i^{(1)} + \delta_i$),
   avec la même base $U$ aux deux niveaux. Je n'ai pas trouvé cette combinaison dans la littérature.
2. **Composantes centrées réduites.** Les 6 composantes n'ont pas les mêmes unités ; on les divise par des constantes
   fixées avant d'appliquer $U$. L'annexe P de l'article décrit une idée voisine (base orthogonale après
   blanchiment par le bruit).
3. **Apprentissage par alternance.** À hyperparamètres fixés, $\log p(Y)$ est quadratique en $U$ ; on alterne ce pas
   avec l'entraînement habituel des co-krigeages. C'est une façon de maximiser la même vraisemblance.

## 7. À retenir

- La covariance entre composantes entre dans le modèle par une base $U$ **apprise par vraisemblance**, pas mesurée à
  part.
- Le calcul reste exact et coûte 6 co-krigeages, comme aujourd'hui.
- Le modèle actuel est le cas $U = I$ : la comparaison se fait par vraisemblance et par prédiction hors données.
- Hypothèses qui restent : mélange linéaire au même point, base orthogonale (section 5), même base aux deux niveaux.

## 8. Résultat du premier test (run du 25/11, `modele_multi_sorties.ipynb`)

Log-vraisemblance 39 063 (modèle actuel) → 47 086 (base apprise). Hors données d'entraînement, la densité prédictive
jointe gagne 5 à 7 unités par observation ; la moyenne prédite est inchangée. Il reste une corrélation de 0,2 à 0,4
entre processus (0,9 entre composantes aujourd'hui).

*Lecture de l'article : sections 1 à 3.7 et annexes M à S. Sections 3.8, 3.9, 4 (expériences) et annexes A à L non
lues en détail.*
