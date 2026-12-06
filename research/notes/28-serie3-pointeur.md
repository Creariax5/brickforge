---
title: "Copilote spatial : série 3, le pointeur comme référence"
date: 2026-12-04
authors: Florian DEMARTINI, Claude (Anthropic)
status: terminé
summary: "Série 3 sur la base du pointeur : deux graines du même modèle diffèrent de 0,6 point (bruit), aucune variante ne bat la référence de façon sûre. 32 voisines font aussi bien en 1,4 fois moins de temps et apprennent mieux à pas égal ; 96 voisines, voisines retirées et « où » d'abord perdent. L'architecture plafonne vers 27 % : le prochain levier, ce sont les données."
cover: /research/assets/28-classement.png
tags: copilote spatial, architecture, comparaison, transformeur, voxels, graphe
metrics: variantes = 7 ; temps = 40 min chacune ; questions du test = 3 000 ; référence top 5 = 26.5 % ; meilleure = r3_32 (27.1 %, à égalité avec la seconde graine) ; bruit entre graines = 0.6 point
---

## Objectif
La note 27 a gardé deux gagnants : le pointeur sur la porteuse (v6) et les voisines retirées à l'entraînement (v12). On part du pointeur, places vides interdites, et on teste ce qui s'y ajoute, avec une deuxième graine pour mesurer le bruit.

## Protocole
- **Données** : le jeu de la note 26 refait avec 96 voisines, la porteuse de chaque voisine et la géométrie des points (562 474 questions d'entraînement).
- **Temps** : 40 min d'entraînement chacune sur le Mac Studio (le nombre de pas dépend de la vitesse de la variante).
- **Mesure** : 3 000 questions du test, les mêmes pour toutes. Pièce imposée : la bonne accroche est-elle dans les 5 premières ? Une question dont la porteuse est hors des voisines de la variante compte comme ratée.
- **Modèle mesuré** : celui qui a la plus petite perte de validation pendant l'entraînement (`modele.pt`).
- **Écart à la référence (r0_pointeur)** : apparié, avec un intervalle à 95 % par bootstrap sur les sets.

## Classement
![Classement](/research/assets/28-classement.png)

| Variante | Param. | Pas | Top 1 | **Top 5** | Top 10 | Complète top 5 | Écart top 5 vs référence [IC 95 %] | Gagnées / perdues |
|---|---|---|---|---|---|---|---|---|
| r0_pointeur | 17.2 M | 11099 | 11.3 % | **26.5 %** | 34.0 % | 14.9 % | — |  |
| r0b_graine | 17.2 M | 11088 | 12.0 % | **27.1 %** | 34.9 % | 15.6 % | +0.6 [-0.4 ; +1.6] | 151 / 132 |
| r1_pointeur_bruit | 17.2 M | 11074 | 10.9 % | **25.5 %** | 33.7 % | 14.2 % | -1.0 [-2.3 ; -0.0] | 124 / 155 |
| r2_plus_distances | 17.2 M | 10807 | 10.5 % | **26.2 %** | 33.8 % | 14.1 % | -0.3 [-1.6 ; +0.8] | 149 / 157 |
| r3_32 | 17.2 M | 15316 | 11.4 % | **27.1 %** | 35.5 % | 15.2 % | +0.6 [-0.4 ; +2.0] | 170 / 151 |
| r4_96 | 17.3 M | 5724 | 9.9 % | **22.3 %** | 29.9 % | 12.7 % | -4.2 [-6.0 ; -2.7] | 110 / 235 |
| r5_ou_dabord | 17.2 M | 11052 | 10.5 % | **24.8 %** | 32.4 % | 13.7 % | -1.7 [-2.9 ; -0.8] | 135 / 187 |

![Courbes](/research/assets/28-courbes.png)

![Champs et thèmes](/research/assets/28-champs-themes.png)

## Variante par variante
### r0_pointeur
- **Question** : Référence : v6 (pointeur sur la porteuse), places vides du pointeur désormais interdites.
- **Résultat** : top 5 = 26.5 %
- **Lecture** : **le pointeur se reproduit.** La note 27 donnait 27,4 % pour v6 ; on retrouve 26,5 % avec les places vides interdites, dans le bruit (voir r0b). Le verrou n'a pas bougé : porteuse 59 %, point de la porteuse 47 %, rotation 54 %, alors que sens, glissement et mon point sont à 81-86 %. La courbe monte encore à 37 min (perte 1,261 à 5 000 pas, 1,208 à 10 000).

### r0b_graine
- **Question** : Quel est le bruit d'un entraînement à l'autre ?
- **Changement** : r0 avec une autre graine
- **Résultat** : top 5 = 27.1 %, écart +0.6 points [-0.4 ; +1.6]

![r0b_graine](/research/assets/28-r0b.png)

- **Lecture** : **le résultat le plus important de la série : le bruit entre deux graines vaut environ 0,6 point de top 5** (+0,6 [-0,4 ; +1,6], 151 questions gagnées et 132 perdues), et environ 0,01 de perte de validation (1,252 contre 1,261 à 5 000 pas). L'intervalle par bootstrap ne mesure que le hasard des questions, pas celui de l'entraînement. Un écart de moins d'environ 1 point entre deux entraînements uniques ne prouve donc rien, et une partie des petits écarts de la note 27 (v4, v5, v11) relève sans doute de ce bruit. Une seule paire mesurée : c'est un ordre de grandeur, pas une valeur précise.

### r1_pointeur_bruit
- **Question** : Les deux gagnants de la série 2 s'additionnent-ils ?
- **Changement** : pointeur + 20 % des voisines retirées
- **Résultat** : top 5 = 25.5 %, écart -1.0 points [-2.3 ; -0.0]

![r1_pointeur_bruit](/research/assets/28-r1.png)

- **Lecture** : **les deux gagnants de la série 2 ne s'additionnent pas.** Retirer 20 % des voisines donnait +2,2 points sans le pointeur (note 27) ; avec le pointeur, on perd 1,0 [-2,3 ; -0,0], à la limite du bruit. La perte à pas égal est un peu moins bonne (1,268 contre 1,261 à 5 000 pas) et la pièce baisse (35,3 % contre 36,8 %). Explication probable : les deux corrigeaient le même défaut, la difficulté à choisir la porteuse parmi les places ; le pointeur le règle déjà, et la régularisation ne fait plus que retirer de l'information. À ne pas garder pour la scène ; peut rester utile au builder, qui travaille sur des scènes incomplètes.

### r2_plus_distances
- **Question** : Les distances 3D aident-elles en plus ?
- **Changement** : r1 + biais de distance dans l'attention
- **Résultat** : top 5 = 26.2 %, écart -0.3 points [-1.6 ; +0.8]

![r2_plus_distances](/research/assets/28-r2.png)

- **Lecture** : **les distances n'apportent rien.** À comparer à r1, sa base : +0,7 point, dans le bruit, et la perte ne bouge pas (1,271 contre 1,268 à 5 000 pas). Comme dans la note 27 : le modèle a déjà les positions et en déduit les distances seul. Abandonné.

### r3_32
- **Question** : Le pointeur préfère-t-il moins de voisines ?
- **Changement** : 32 voisines au lieu de 48
- **Résultat** : top 5 = 27.1 %, écart +0.6 points [-0.4 ; +2.0]

![r3_32](/research/assets/28-r3.png)

- **Lecture** : **voir moins ne coûte rien, et fait gagner du temps.** Top 5 +0,6 [-0,4 ; +2,0], dans le bruit, mais avec deux avantages nets : 1,4 fois plus de pas en 40 min (15 316 contre 11 099), et **une perte plus basse à pas égal** (1,243 contre 1,261 à 5 000 pas, 1,178 contre 1,208 à 10 000), un écart deux à trois fois plus grand que celui entre graines. La porteuse (61,4 %) et son point (48,7 %) progressent un peu. Les questions dont la porteuse sort des 32 voisines comptent comme ratées, et pourtant le score tient : ces porteuses lointaines ne servaient presque jamais. Prudence : la perte se calcule sur moins de candidates, donc une partie de l'écart vient d'un choix plus facile. **Base retenue pour la suite** : même score, moins cher.

### r4_96
- **Question** : Le pointeur sait-il profiter de plus de voisines ?
- **Changement** : 96 voisines au lieu de 48
- **Résultat** : top 5 = 22.3 %, écart -4.2 points [-6.0 ; -2.7]

![r4_96](/research/assets/28-r4.png)

- **Lecture** : **le seul écart net de la série, et il est négatif : -4,2 [-6,0 ; -2,7].** Avec 96 voisines, l'entraînement est deux fois plus lent (5 724 pas) et apprend aussi moins bien à pas égal (1,289 contre 1,261 à 5 000 pas). Tous les champs baissent, surtout la rotation (48,4 % contre 54,4 %) et la porteuse (55,1 % contre 58,6 %). Le pointeur ne règle pas le problème vu avec v2 : voir plus loin ne sert à rien et coûte cher. Question close : on ne monte plus le nombre de voisines.

### r5_ou_dabord
- **Question** : Avec le pointeur, vaut-il mieux choisir l'endroit avant la pièce ?
- **Changement** : r1, la réponse commence par la porteuse
- **Résultat** : top 5 = 24.8 %, écart -1.7 points [-2.9 ; -0.8]

![r5_ou_dabord](/research/assets/28-r5.png)

- **Lecture** : **même échange que v3, sans gain.** À comparer à r1, sa base : -0,7 point, dans le bruit. Choisir l'endroit d'abord fait gagner la pièce (41,3 % contre 35,3 %) et perdre la porteuse (49,7 % contre 58,4 %), comme dans la note 27. La perte totale ne bouge pas (1,268 à 5 000 pas pour les deux). Pas d'intérêt pour la mesure du copilote ; l'ordre reste une option pour le builder, qui veut pouvoir demander « qu'est-ce qui va ici ? » sur un point libre.

## Ce qu'on retient
- **Le bruit d'un entraînement à l'autre vaut environ 0,6 point de top 5** (une paire de graines). Sous environ 1 point, une seule comparaison ne prouve rien ; il faut au moins deux graines pour trancher.
- **Aucune variante ne bat la référence de façon sûre.** Ajouter des modules au pointeur (voisines retirées, distances, ordre « où » d'abord) ne rapporte rien ou coûte un peu. L'architecture plafonne vers 27 % de top 5 : **le prochain levier, ce sont les données**, pas l'architecture.
- **32 voisines suffisent** : même score, 1,4 fois plus de pas en 40 min et une perte plus basse à pas égal. **Nouvelle base.**
- **96 voisines perdent nettement** (-4,2) : plus lent et moins bon à pas égal. Question close.
- **Le verrou reste où accrocher sur la porteuse et comment tourner** : point de la porteuse 47-49 %, rotation 54-55 %, contre plus de 80 % pour la façon d'accrocher.
- Limites : 40 min par variante, une seule graine sauf pour r0, et une seule paire de graines pour estimer le bruit.

| Verdict | Variantes |
|---|---|
| ✅ Garder | r3 32 voisines (nouvelle base) |
| ⏸ Option pour le builder | r5 « où » d'abord, r1 voisines retirées (scènes incomplètes) |
| ❌ Abandonner | r2 distances, r4 96 voisines |

## Prochaine étape
Arrêter les variantes d'architecture et tester les **données**, sur la base r3, avec deux graines pour chaque essai décisif :
- **Pré-entraînement ProcBrick, puis OMR** (essai du 4 décembre sur 200 modèles convertis en LDraw : 98 % des accroches retrouvées par notre chaîne ; données présentées en note 30) contre l'OMR seul.
- **Ordre mélangé à l'intérieur de chaque étape** LEGO, sans trahir l'ordre officiel, plus le **miroir**.
- **Sous-modèles** (tête, jambe…) extraits comme modèles à part.
- **Taille du modèle** (17, 50, 100 M) seulement une fois qu'il y a plus de données.
- Pour le verrou restant : un pointeur sur les **points réels** de la porteuse.

---
*Erratum (2026-12-06) : le résumé dit « en 1,4 fois moins de temps ». C'est inexact : les deux variantes ont tourné 40 min chacune ; 32 voisines font 1,4 fois plus de pas dans le même temps (15 316 contre 11 099), comme l'indique la section « Lecture ».*
