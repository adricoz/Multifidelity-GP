# Pic d'aspiration du bord d'attaque : contrôle CFD 2D (26/11/2026)

**Question.** XFOIL (n_crit 1, transition forcée 3 %, 250 panneaux) donne à la section actuelle du C-foil un Cpmin ≈ −4 à
cl 0,15, Re 6e6, à l'intrados au nez (x/c 0,0005), contre −0,9 pour NeuralFoil et −0,69 pour la surface de réponse de
production. XFOIL exagère-t-il ce pic ?

**Réponse : non.** La CFD 2D confirme le pic à 0,1 près (−4,14 contre −3,98 au même CL), au même endroit (intrados,
x/c 0,0004) et avec la même distribution au nez (écart ≤ 0,13 sur Cp de x/c 0,0005 à 0,05). Ce sont NeuralFoil et la
surface de réponse qui le manquent (NeuralFoil : première station de couche limite à 1,56 % de corde). À cl 0,30 le
pic baisse à −2,2 (CFD et XFOIL d'accord à 0,01). La section « best » n'a pas de pic au nez : Cpmin −0,69 à x/c 0,047
intrados, CFD et XFOIL d'accord à 0,007. L'origine : à cl 0,15 la section actuelle travaille à α = −2,6° et son nez
fin prend le pic à l'intrados.

| Section | α [°] | CL CFD | Cpmin CFD (x/c, face) | Cpmin XFOIL au CL CFD (x/c, face) | Cp intrados x/c 0,002 / 0,005 / 0,01 CFD ; XFOIL |
|---|---|---|---|---|---|
| actuelle, cl ≈ 0,15 | −2,622 | 0,1467 | **−4,14** (0,0004, intrados) | −3,98 (0,0006, intrados) | −2,67 / −1,74 / −1,21 ; −2,73 / −1,73 / −1,21 |
| actuelle, cl ≈ 0,30 | −1,323 | 0,2937 | **−2,21** (0,0004, intrados) | −2,23 (0,0006, intrados) | −1,53 / −0,97 / −0,68 ; −1,55 / −0,99 / −0,69 |
| best, cl ≈ 0,15 | −0,778 | 0,1437 | **−0,69** (0,047, intrados) | −0,69 (0,048, intrados) | +0,75 / +0,40 / −0,01 ; +0,74 / +0,38 / −0,03 |

**Réglages.** CFD = niveau « CFD 2D L1′ » du Cpmin-Surrogate (`cpmin/cfd.py` → bdfoil_v1 `section2d.run_point` sur
`pair_sources(...)[0]`) : simpleFoam k-ω SST entièrement turbulent (Tu 0,052 %, νt/ν 0,009, valeurs NASA TMR),
`case2d.Settings` par défaut sauf 4 rangs MPI, arrêt runTimeControl (|ΔCL| < 1e-5, |ΔCD| < 1e-6 sur 500 it), Re 6e6,
α = celui d'XFOIL à cl 0,15 / 0,30. Maillage C, 64 448 cellules, 257 points sur la section (pas 2e-4 c au nez, 32
faces pour x/c < 0,002), première maille 2,5e-7 c (y+ paroi ≈ 0,11 au pic ; le « y+ max » 10-12 de OpenFOAM vient
d'ailleurs sur la paroi, probablement le culot du bord de fuite), champ lointain 500 c. XFOIL = bdfoil_v1
`run_section_cp` (n_crit 1, xtr 3 %, 250 panneaux, PPAR t 0,5 r 0,02) au CL de la CFD ; avec xtr 0,5 % (plus proche
d'une CFD entièrement turbulente), Cpmin identique à 0,003 près. Avec le panneautage XFOIL par défaut (script de
contrôle), le pic à cl 0,15 vaut −4,14 au lieu de −3,94 : la sensibilité au panneautage est de l'ordre de l'écart
CFD/XFOIL.

Données : `Cpmin-Surrogate/data/cpmin_check_2026-11-26` (`*_cl*.json`, Cp XFOIL `*_xfoil_*.csv`, Cp CFD
`cache/<clé>/wall.csv`) ; cas OpenFOAM dans WSL `~/bdcfd/cpmin_check_2026-11-26/cfd2d`. Durées (4 rangs, nice 10) :
12,9 / 17,3 / 21,1 min (4 315 / 8 889 / 9 355 itérations).
