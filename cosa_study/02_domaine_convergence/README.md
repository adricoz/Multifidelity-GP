# Domaine de convergence des attitudes en fonction des sections

Sujet du schéma de droite du [premier tableau](../seminaire/README.md). Rien n'est défini ici : ce dossier attend
l'avis d'Adrian, pas à pas.

## Ce qui est sur le tableau

Un plan avec la section z en abscisse et l'attitude a en ordonnée, un nuage de croix, et une bande de croix entourée
qui descend de gauche à droite. Légende : « Domaine de convergence du VPP de l'attitude en fonction des sections ».

Adrian, 30/11 : c'est un test de convergence des sections en attitude ; il faut arriver à définir ce sous-espace et à
calculer sa dimension fractale ; tout cela se fait progressivement, avec son avis.

## Lien avec le séminaire

- Olivier parle de la variété d'équilibre x*(z) : pour une condition de vent, à chaque section correspond une attitude
  d'équilibre. Avec 49 conditions, 49 variétés.
- Sa vision : échantillonner l'espace joint surtout autour de la section optimale et de cette variété ; un modèle de
  x*(z) aiderait à choisir les attitudes et à initialiser le VPP.
- Son doute : beaucoup d'effort pour des surfaces robustes en 13 dimensions, alors que les zones utiles se réduisent à
  quelques variétés.

## Données déjà sur le disque

| Fichier (dans `vpp_acceleration/runs/<run>/`) | Contenu | Limite |
|---|---|---|
| `results/validation.csv` | attitude d'équilibre par section validée et par condition | quelques sections par run |
| `results/profile_profile_*.csv` | cant, rake, yaw effectifs, vitesse, par section et par noeud du profil | idem |
| `data/evaluations.csv` | tous les points d'efforts calculés (13 entrées + sorties) | ce sont les points des nuages autour des équilibres, pas les équilibres |
| `2026-11-13_hugo_inputs/profile_samples.csv` | 500 conditions tirées, une seule section (MC2) | une section |

`updates.json` ne garde pas les attitudes des sections résolues. Il n'existe donc pas aujourd'hui de fichier qui donne
l'équilibre de chaque section résolue pendant un run.

## Questions pour Adrian

1. Que représentent les croix : des points du plan d'expériences, les itérés du VPP, ou les équilibres trouvés ?
2. « Convergence » : l'ensemble des attitudes où le VPP converge, ou l'ensemble des attitudes d'équilibre atteintes ?
3. Dans quel espace mesurer : les 3 angles du foil, les 7 inconnues du VPP, ou l'espace joint (section, attitude) en
   dimension 13 ?
4. Une condition de vent à la fois (16/45 d'abord), ou toutes ensemble ?
5. Quelle définition de la dimension fractale (comptage de boîtes, dimension de corrélation, autre) ?
6. À quoi sert le nombre obtenu : dimensionner le plan d'expériences, choisir où enrichir, autre ?
