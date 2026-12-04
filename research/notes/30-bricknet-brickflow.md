---
title: "BrickNet et BrickFlow : ce que fait l'équipe la plus proche de nous"
date: 2026-12-04
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "BrickNet (CVPR 2026) pose des pièces LDraw de milliers de types en décrivant chaque pièce par sa connexion à une autre, comme notre porteuse ; ça règle les connexions (94 pièces sur 100) mais pas les collisions (16 à 19). BrickFlow (NeurIPS 2026) passe d'une image à un modèle LEGO après un pré-entraînement sur 100 millions de modèles procéduraux, libres sous MIT : on les télécharge."
cover: /research/assets/30-donnees.png
tags: copilote spatial, état de l'art, BrickNet, BrickFlow, données, licences
metrics: BrickNet = 320 808 modèles (formulaire) ; ProcBrick = 100 000 000 modèles (MIT) ; pièces sans collision avant la première erreur = 16 à 19 sur 100
---

## Objectif
La note 29 a trouvé BrickNet, qui fait presque notre approche. On regarde en détail ce qu'ils font, ce qui marche chez eux, et quelles données on peut récupérer.

## Qui et quoi
| | BrickNet [arXiv](https://arxiv.org/abs/2604.22984) | BrickFlow [arXiv](https://arxiv.org/abs/2611.17321) |
|---|---|---|
| Équipe | P. Kulits, C. Schmid (Inria / ENS, Max Planck Tübingen) | même équipe |
| Conférence | CVPR 2026 | NeurIPS 2026 |
| Tâche | texte → séquence de pièces | **image + liste de pièces → modèle monté** |
| Modèle | Qwen 3 (0,6 à 14 B de paramètres) affiné, la séquence écrite en texte | transformeur de diffusion (flow matching) sur les poses de toutes les pièces à la fois |
| Données | 320 808 modèles LDraw dessinés par des humains | 100 M modèles procéduraux, puis 1 M images |
| Code | [MIT](https://github.com/kulits/BrickNet) | [MIT](https://github.com/kulits/BrickFlow), générateur [ProcBrick](https://github.com/kulits/ProcBrick) MIT |

## Leur idée : la connexion d'abord
- Chaque pièce LDraw est annotée de **connecteurs typés**, en 5 familles : tenon, charnière, axe (et clips/barres), rotule, fixe.
- Un coup = « pièce **b** se connecte par son connecteur **x** au connecteur **y** de la pièce **a** » + ce qui reste libre (rotation d'un quart, retournement, glissement sur l'axe).
- Un modèle devient un **graphe** ; un ordre de montage est un **arbre couvrant** de ce graphe, tiré au hasard sans collision. Ils ont donc **plusieurs ordres par modèle**.

C'est ce que fait notre copilote avec la porteuse et les points d'accroche. La différence : leur modèle reçoit le connecteur comme une lettre et doit **apprendre par cœur** où il se trouve sur la pièce (ils le disent eux-mêmes) ; le nôtre reçoit la géométrie des points.

## Ce qui marche chez eux, et ce qui ne marche pas
![Validité](/research/assets/30-validite.png)

- **Connexions** : avec le graphe, 94 à 97 pièces sur 100 restent accrochées, contre 32 à 50 en positions brutes.
- **Collisions** : la vraie limite. Après **16 à 19 pièces**, une pièce en traverse une autre, graphe ou pas.
- **Taille du modèle** : passer de 0,6 à 14 milliards de paramètres change peu. Ils concluent que la capacité n'est pas ce qui manque.
- **Pré-entraînement** sur tous les modèles, puis affinage : ça aide nettement.
- Leurs pistes pour la suite : guider le décodage à l'inférence, et mieux faire comprendre l'espace au modèle.

## BrickFlow : d'une image à un modèle
- **ProcBrick** génère des modèles au hasard : on part d'une pièce, on en accroche une autre sur un connecteur compatible, on refuse si ça entre en collision, cent fois. Les modèles ne ressemblent à rien, mais ils sont **tous valides**.
- Pré-entraînement sur 100 M de ces modèles : le réseau apprend **la grammaire des connexions**. Puis affinage avec images (DINOv3) sur 1 % de ces données.
- À l'inférence, un champ de « connectivité » tire les pièces vers des connexions valides, sans réentraîner.
- Limite pour nous : il faut **connaître la liste des pièces** à l'avance.

## Les données
![Données](/research/assets/30-donnees.png)

| Jeu | Taille | Accès | Pour nous |
|---|---|---|---|
| **ProcBrick (BrickFlow)** | 100 M modèles de 100 pièces, 19,4 Gio | ✅ libre, MIT | **Téléchargement en cours sur le Mac** (avec l'atlas et l'évaluation, environ 22 Gio) |
| ProcBrick, images | 1 M rendus, 100,5 Gio | ✅ libre, MIT | Plus tard, pour le copilote conditionné par image |
| Connecteurs annotés de BrickNet | toute la bibliothèque LDraw | ✅ MIT, dans leur code | Comparer avec nos points d'accroche |
| BrickNet (humains) | 320 808 modèles | ⚠️ formulaire : recherche académique, adresse institutionnelle, pas de redistribution | À demander nous-mêmes si on remplit les conditions |

## Ce qu'on retient
- **Notre approche par accroches est la bonne** : c'est celle qui tient les connexions chez eux.
- **Le problème suivant, ce sont les collisions**, pas les connexions. Notre buildcheck et le masque des accroches invalides (note 29) visent exactement ça.
- **Pré-entraîner sur ProcBrick, puis affiner sur l'OMR** : l'IA apprend d'abord comment les pièces s'accrochent (des millions d'exemples valides), puis à quoi ressemble un beau modèle (les sets officiels). Ça vise notre point dur, le choix de l'accroche.
- **Une mesure à reprendre** : le nombre de pièces posées avant la première erreur (connexion, puis collision), pour comparer notre constructeur au leur.

## Prochaine étape
1. Finir le téléchargement de ProcBrick et convertir ses arbres dans notre format (porteuse + accroche).
2. Comparer leurs connecteurs à nos points d'accroche sur les pièces les plus fréquentes.
3. Série 4 : pré-entraînement ProcBrick puis OMR, contre OMR seul, à temps égal.
4. Décider ensemble si on demande l'accès à BrickNet.
