# Cpmin et marge de cavitation aux états VPP

Run `2026-11-25_1957_ixxv095_rigidcodes_fsi_k10`. Pour chaque section, ses propres équilibres VPP du profil (attitude et vitesse, FSI de la RS de production dans le VPP), recalculés en AVL × XFOIL bdfoil_v1 **à la vraie vitesse**, en rigide et en **FSI itérative bdfoil_v1** (structure du cas d'Antoine cfoil_r9800_fsi, raideur de chaque section par bdStructure). xtr 3 %, repli à 5 % si XFOIL échoue.

Marge d'une bande = σ + Cpmin, σ = (p_atm + ρgh − p_v)/q, h = profondeur du quart de corde sous la surface libre. **Marge < 0 = cavitation.** « min » = la pire bande de l'envergure, « p20 » = 20ᵉ percentile des bandes (convention de la RS de production).

## Raideur de section (station du milieu, bdStructure)

| section | EI1 [N·m²] | GJ [N·m²] |
|---|---|---|
| meilleure FSI 25/11 | 1.47e+06 | 3.5e+05 |
| section actuelle | 1.99e+06 | 4.18e+05 |
| meilleure rigide 12/11 | 1.92e+06 | 4.22e+05 |

## FSI bdfoil_v1 itérative

| section | groupe | marge min (pire état) | état (TWA/TWS, V) | s bande [m] | Cpmin bande | marge p20 (pire état) | états < 0 (min) |
|---|---|---|---|---|---|---|---|
| meilleure FSI 25/11 | près | +1.085 | 53/15.4, 19.5 kt | 0.02 | -0.980 | +1.440 | 0/16 |
| meilleure FSI 25/11 | portant | +0.700 | 77/15.4, 23.9 kt | 3.25 | -0.994 | +0.808 | 0/20 |
| meilleure FSI 25/11 | manuels | +0.705 | 80/17.0, 24.0 kt | 3.25 | -0.994 | +0.731 | 0/12 |
| section actuelle | près | -3.454 | 53/15.4, 19.3 kt | 3.25 | -6.066 | -1.036 | 4/16 |
| section actuelle | portant | -4.383 | 83/15.4, 23.6 kt | 3.25 | -6.128 | -2.980 | 10/20 |
| section actuelle | manuels | -4.438 | 80/17.0, 24.0 kt | 3.25 | -6.131 | -3.084 | 4/12 |
| meilleure rigide 12/11 | près | +1.122 | 53/15.4, 19.5 kt | 0.02 | -0.940 | +1.426 | 0/16 |
| meilleure rigide 12/11 | portant | +0.776 | 83/15.4, 24.0 kt | 0.02 | -0.584 | +0.911 | 0/20 |
| meilleure rigide 12/11 | manuels | +0.779 | 80/17.0, 24.0 kt | 0.02 | -0.582 | +0.914 | 0/12 |

## Rigide (pour comparaison)

| section | groupe | marge min (pire état) | état (TWA/TWS, V) | s bande [m] | Cpmin bande | marge p20 (pire état) | états < 0 (min) |
|---|---|---|---|---|---|---|---|
| meilleure FSI 25/11 | près | +0.997 | 53/15.4, 19.5 kt | 0.02 | -1.068 | +1.313 | 0/16 |
| meilleure FSI 25/11 | portant | +0.626 | 77/15.4, 23.9 kt | 0.02 | -0.743 | +0.787 | 0/20 |
| meilleure FSI 25/11 | manuels | +0.682 | 80/17.0, 24.0 kt | 0.02 | -0.679 | +0.813 | 0/12 |
| section actuelle | près | -3.430 | 53/15.4, 19.3 kt | 3.25 | -6.052 | -0.602 | 4/16 |
| section actuelle | portant | -4.352 | 83/15.4, 23.6 kt | 3.25 | -6.102 | -2.086 | 10/20 |
| section actuelle | manuels | -4.406 | 80/17.0, 24.0 kt | 3.25 | -6.105 | -2.204 | 4/12 |
| meilleure rigide 12/11 | près | +1.110 | 53/15.4, 19.5 kt | 0.02 | -0.952 | +1.401 | 0/16 |
| meilleure rigide 12/11 | portant | +0.732 | 77/15.4, 23.8 kt | 0.02 | -0.648 | +0.888 | 0/20 |
| meilleure rigide 12/11 | manuels | +0.764 | 80/17.0, 24.0 kt | 0.02 | -0.596 | +0.891 | 0/12 |

## États sans résultat complet

- aucun

Repli xtr 5 % utilisé sur 0 états sur 144.

Limites : équilibres VPP issus de la FSI de la RS (pas recalculés avec la FSI bdfoil_v1) ; Cpmin XFOIL 2D à la cl et au Re de chaque bande, sans effet 3D (jonction, tip) ; la bande de pied contre le mur est singulière (bdfoil_v1 la signale).

## Lecture (26/11)

- **La meilleure section FSI du 25/11 ne cavite nulle part.** Sa marge la plus faible est de +0,70, en FSI au portant à 24 kt (77°/15,4 kt de vent), sur la bande de bout. Au p20, la marge reste ≥ +0,81. La section rigide du 12/11 fait à peu près pareil (+0,78). La FSI bdfoil_v1 change peu ces marges (de +0,63 en rigide à +0,70 en FSI pour la meilleure).
- **La section actuelle cavite selon XFOIL** sur toute l'envergure au portant, avec un Cpmin de −2,3 à −6,1 pour des cl de 0,0 à 0,3. Le pic est sur l'**intrados, au bord d'attaque même (x/c 0,0005)** : contrôle XFOIL direct à cl 0,15, Re 6e6, Cpmin −4,14. C'est une section très cambrée (4,2 %) utilisée bien en dessous de son cl d'adaptation : l'écoulement contourne le nez par en dessous.
  - Pour cette section, NeuralFoil donne −0,9 et la RS de production −0,69. **Le −4 est un pic d'aspiration très localisé, que seul un calcul plus fidèle (CFD 2D) peut confirmer ou corriger.**
  - Les sections optimisées ont un pic modéré : −0,68 à x/c 0,05 pour la meilleure, −0,52 à x/c 0,39 pour celle du 12/11.
- Les pires bandes sont souvent celles des extrémités : le pied contre le mur (s = 0,02 m), où l'écoulement est singulier, et le bout (s = 3,25 m), où cl tend vers 0. Le vrai minimum sur l'envergure est donc pessimiste ; le p20 l'est moins.

Figure : figures/cpmin.html. Données : cpmin_eval/marges.csv, cpmin_eval/results.jsonl.
