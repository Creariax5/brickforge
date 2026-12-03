---
title: "Copilote spatial : un petit modèle qui apprend où accrocher une pièce, sur tous les sets LDraw"
date: 2026-12-03
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "La note 24 a montré que Claude sait quelles pièces prendre mais pas où les poser. On entraîne un petit transformeur (17 M de paramètres) sur les 1 511 sets de l'OMR LDraw, pas seulement les BrickHeadz. Il répond à « quelle pièce poser, et sur quel point d'accroche de quelle pièce voisine ? ». Chaque pose est décrite par une accroche entre points d'accroche, pas par une grille : 97 % des poses accrochées se reconstruisent exactement. L'entraînement dure 28 min sur le Mac Studio. Premier résultat : il apprend quelle pièce poser (35 %) et sur quelle voisine (51 %), mais pas la rotation, parce que notre description d'une pose n'est pas unique. L'accroche complète n'est juste qu'à 2,4 %."
cover: /research/assets/26-cover.png
tags: copilote spatial, apprentissage, transformeur, points d'accroche, OMR LDraw
metrics: sets = 1 511 ; poses = 861 604 ; poses accrochées = 76 % (exactes 97 %) ; questions d'entraînement = 523 710 ; paramètres = 17 M ; entraînement = 28 min ; pièce juste = 35 % ; porteuse juste = 51 % ; rotation juste = 21 % ; accroche complète = 2,4 % (validation)
---

## Objectif
Dans la note 24 (sac de pièces), Claude choisissait les bonnes pièces mais les posait mal. Il ne « voit » pas l'espace. L'idée est de lui donner un **copilote spatial** :
- Claude garde le plan d'ensemble : le sujet, les traits à exagérer, la zone à construire ;
- le copilote propose, pour une pièce donnée, ses meilleures **accroches** ;
- l'Atelier les vérifie (rien ne vole, aucune collision), puis Claude choisit sur le rendu.

Florian propose d'apprendre sur **tous les sets LEGO** disponibles, pas seulement les BrickHeadz : la façon d'accrocher une pièce est la même partout. La méthode reste universelle (objectifs 1 et 2).

## Méthode
Le code est dans `brickforge/copilote/` : `donnees.py`, puis `jeu.py`, puis `modele.py`.

### 1. Les données : l'OMR LDraw
- L'Official Model Repository de LDraw (licence CCAL 2.0) : **1 472 sets indexés**, 1 905 fichiers `.mpd`.
- Ils ont été téléchargés avec une pause d'une seconde entre deux fichiers. 62 échecs dus à une panne DNS ont été rattrapés.
- 1 883 modèles sont lus ; 22 fichiers échouent encore (une ligne LDraw inattendue, « C »).

### 2. Pas de grille : des points d'accroche
Le premier essai rangeait chaque pièce sur une grille de tenons et de plates. Il ne marchait pas :
- avec le coin de la boîte de chaque pièce, 26 % des pièces de la Haunted House tombaient hors de la grille ;
- avec l'origine de la pièce, on descend à 10 % sur ce set, mais sur tout l'OMR, **287 000 poses sur 631 000** restent hors grille (Technic, pièces tournées, pattes de la tortue).

Florian a proposé de décrire chaque pièce **par où elle s'accroche** plutôt que par où elle est.

Pour chaque pièce, on cherche ses liaisons avec les pièces déjà posées (points d'accroche LDCad : tenons, trous, axes, clips…). La **porteuse** est la pièce posée avant elle avec laquelle elle partage le plus de liaisons. La pose s'écrit alors :

> porteuse, son point, mon point, sens, rotation autour de l'axe, glissement le long de l'axe

Cette description ne dépend pas du repère : elle reste la même quand on tourne le modèle.

### 3. Le jeu d'entraînement
- **Une question** = « voici les 48 pièces autour de l'endroit où l'on construit ; quelle pièce poser, et où l'accrocher ? ».
  - Les 48 pièces sont les 8 dernières posées, plus les plus proches de la dernière.
  - Chacune est décrite par sa pièce, sa couleur, sa position relative (x et z en demi-tenons, y en plates) et son orientation (24 orientations, plus « autre »).
- **La réponse** a 8 jetons : pièce, couleur, porteuse (un numéro dans le contexte), son point, mon point, sens, rotation (pas de 5°), glissement (pas de 0,05 tenon).
- La pièce et la couleur viennent en premier. Le même modèle répond donc aussi à « où poser **cette** pièce ? » : on lui impose la pièce, il donne l'accroche. C'est l'usage prévu depuis l'Atelier.
- **Fausses pièces retirées** : primitives LDraw, segments de câbles et de tuyaux souples, LSynth.
- **Augmentation** : un quart de tour au hasard pour chaque question, appliqué pendant l'entraînement.
- **Séparation par set**, jamais par question :
  - 4 % des sets en test, 4 % en validation ;
  - 8 BrickHeadz sont toujours en test : 40274, 40348, 41592, 41603, 41611, 41614, 41621, 41625.

### 4. Le modèle
- Un transformeur à préfixe : il lit le contexte dans les deux sens, puis écrit la réponse jeton par jeton.
- Dimension 384, 8 couches, 6 têtes : **17 M de paramètres**.
- **Une pièce du contexte = un jeton** : la somme des plongements de ses 6 champs.
- La perte ne porte que sur la réponse.
- AdamW, lr 3e-4, échauffement de 1 000 pas puis cosinus, lots de 256, calcul bf16.
- 8 000 pas, soit environ 4 passages sur le jeu.
- Mac Studio M4 Max, PyTorch MPS.

## Résultats chiffrés

### Les données
| | |
|---|---|
| Sets | 1 511 (1 883 modèles) |
| Poses de pièces | 861 604 |
| Pièces différentes | 8 200 ; 593 couvrent 90 % des poses ; 2 677 ne sont vues qu'une fois |
| Couleurs | 130 |
| Taille d'un modèle | médiane 149 pièces, maximum 10 759 |
| Poses **accrochées** | **659 496 (76 %)** |
| …reconstruites **exactement** par l'accroche | **642 447 (97 % des accrochées)** |
| …avec une rotation libre / un glissement | 143 576 / 181 267 |
| Sur la grille de tenons (pour comparaison) | 332 922 (39 %) |

Les poses sans accroche sont surtout de fausses pièces : des cylindres primitifs (26 720), des segments de câbles Power Functions (16 697), des tuyaux pneumatiques (14 651), des segments LSynth.

### Le jeu
| Partie | Modèles | Questions | Porteuse hors des 48 voisines (question écartée) |
|---|---|---|---|
| Entraînement | 1 721 | 523 710 | 78 649 (13 %) |
| Validation | 86 | 13 923 | 1 272 (8 %) |
| Test | 75 | 13 369 | 1 763 (12 %) |

Vocabulaire : 7 036 jetons. Il est appris sur l'entraînement seulement : une pièce vue moins de deux fois devient « inconnue ».

### La vitesse d'entraînement
| Version | Questions / s | Durée prévue |
|---|---|---|
| 1. Six jetons par pièce (298 jetons par question), tête de sortie sur toute la séquence | < 170 | > 25 h pour 60 000 pas |
| 2. Un jeton par pièce (57 jetons), tête sur la réponse seule, données sur la puce graphique | 1 079 | |
| 3. Version 2 en bf16 | **1 222** | **28 min pour 8 000 pas** |
| Version 2, lots de 1 024 | 954 | |
| Version 2 avec d = 256 et 6 couches | 2 253 | 15 min |

Le Mac calcule déjà presque au maximum de sa puce graphique. Le reste du gain vient d'un nombre de passages raisonnable : 4 au lieu de 29.

### L'apprentissage (validation, vérité imposée aux jetons précédents)
- **pièce** : la bonne pièce du premier coup.
- **accroche** : la pièce et la couleur sont imposées, et les 6 champs de l'accroche doivent être justes ensemble.

![Courbes d'apprentissage](/research/assets/26-cover.png)

| Pas | Perte val. | Pièce | Porteuse | Son point | Mon point | Sens | Rotation | Glissement | **Accroche complète** |
|---|---|---|---|---|---|---|---|---|---|
| 500 | 2.150 | 14.9 % | 27.3 % | 30.7 % | 74.2 % | 79.9 % | 25.6 % | 70 % | **0.9 %** |
| 1000 | 1.817 | 27.7 % | 31.3 % | 34.8 % | 76.8 % | 83.5 % | 25 % | 75.3 % | **1.5 %** |
| 2000 | 1.585 | 32.5 % | 45.1 % | 40.5 % | 78.1 % | 83.7 % | 19.8 % | 80.1 % | **1.8 %** |
| 4000 | 1.485 | 34.1 % | 49.6 % | 44.2 % | 79.7 % | 84.3 % | 21 % | 82.8 % | **2.9 %** |
| 6000 | 1.456 | 34.8 % | 51.1 % | 44.4 % | 80.4 % | 85.2 % | 21.5 % | 83.4 % | **2.7 %** |
| 8000 | 1.446 | 34.7 % | 51.4 % | 44.8 % | 80.2 % | 85.2 % | 20.7 % | 83.5 % | **2.4 %** |

Ces mesures portent sur 4 096 questions de validation. L'entraînement a duré 28,5 min. En fin d'entraînement, la perte vaut 1,18 sur un lot d'entraînement et 1,45 sur la validation : l'écart reste modéré, et la perte de validation descend encore.

**Ce qui est appris.**
- La pièce à poser : 35 % du premier coup, sur 7 036 possibles.
- La porteuse : 51 %, parmi 48 voisines.
- Le sens (85 %), le point de la pièce posée (80 %) et le glissement (83 %).

**Ce qui ne l'est pas : la rotation (21 %).**
- Dans les vraies réponses, la rotation vaut 0° dans 24,6 % des cas, et 90°, 180° ou 270° dans environ 16 % des cas chacune.
- Le modèle fait à peine mieux que de toujours répondre « 0° ».
- C'est ce qui bloque l'accroche complète à **2,4 %**.

**Cause probable : la réponse n'est pas unique.** Une même pose s'écrit de plusieurs façons. Une brique 2×4 posée sur 8 tenons a 8 couples (son point, mon point) possibles, chacun avec sa propre rotation. `donnees.accroches` garde le premier couple trouvé, donc un choix arbitraire que le modèle ne peut pas deviner. Le point de la porteuse plafonne d'ailleurs à 45 %.

**Correction prévue :** rendre l'accroche canonique (toujours le même couple de points pour une même pose), ou demander directement l'orientation finale (24 valeurs) et le décalage par rapport à la porteuse.

## Ce qui ne marche pas, ou pas encore
- **La grille** : écartée. 46 % des poses de l'OMR tombent hors de la grille de tenons.
- **La recherche des accroches** prenait d'abord 131 s pour la Haunted House (53 millions de comparaisons). Un tri préalable, vectorisé, la ramène à 11,5 s, avec exactement les mêmes résultats.
- **La première version du jeu** était trop lente : une boucle Python, et 4 quarts de tour stockés. Elle a été réécrite vectorisée et en parallèle, avec la rotation appliquée pendant l'entraînement.
- **L'initialisation** : avec des plongements liés tirés selon N(0, 1), la perte de départ valait 85 au lieu de ≈ 8,9. Corrigé avec un écart type de 0,02.
- **13 % des questions sont écartées** parce que la porteuse n'est pas dans les 48 voisines (débuts de sous-ensembles, liaisons lointaines). Ce sont justement des cas intéressants.
- **Le modèle n'a pas de plan d'ensemble** : il ne sait pas ce qu'il construit. Seul, il dériverait. D'où l'usage en propositions pour Claude, et pas en génération autonome.
- **Le Mickey (41624)** est dans la validation : il n'est pas appris, mais il sert à choisir le meilleur point de sauvegarde. Pour un test parfaitement propre, il passera en test au prochain entraînement.
- **Licence** : la CCAL permet de réutiliser les fichiers avec attribution. La question des poids d'un modèle entraîné dessus, et celle de la marque, sont à voir avec un juriste avant tout usage commercial.

## Prochaine étape
0. **Rendre l'accroche canonique** et relancer (28 min) : c'est le verrou principal.
1. **Le test du Mickey par complétion** : on masque 10 à 20 % des pièces, et on regarde si la bonne accroche est dans les 5 premières propositions.
2. **Le brancher dans l'Atelier** (`suggest_placement`) : il propose ses 5 meilleures accroches, l'Atelier les essaie, et Claude choisit.
3. **Un deuxième entraînement** :
   - le sac de pièces dans le contexte (le cadre de la note 24) ;
   - de temps en temps, le contexte centré sur la porteuse, pour simuler Claude qui désigne la zone et récupérer les 13 % écartés ;
   - le Mickey passé en test.
4. **Mesurer l'accord du juge IA avec les humains** (note 25).
