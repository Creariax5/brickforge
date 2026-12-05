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

- **Connexions** : avec le graphe, 94 à 97 pièces sur 100 restent accrochées, contre 32 à 50 en positions brutes (échantillonnage nucleus).
- **Collisions** : la vraie limite. Après **16 à 19 pièces**, une pièce en traverse une autre. Sur ce point, le graphe ne fait **pas mieux que les positions brutes**, plutôt un peu moins bien (14B : 19,1 contre 22,4). Le graphe règle les connexions, pas l'espace.
- **Les collisions ne sont vérifiées qu'à l'évaluation**, jamais pendant la génération : le modèle tire ses pièces librement. Guider le décodage est leur premier travail futur.
- **En texte → modèle, 23 % des poses sont invalides**, même à 14B.
- **Taille du modèle** : de 0,6 à 14 milliards de paramètres, la perplexité s'améliore régulièrement, mais la qualité visuelle non (le 1,7B bat le 14B sur une mesure). Ils y voient un **décalage entre l'objectif d'entraînement et la tâche**, et citent le post-entraînement (récompense, préférences) comme « fort potentiel », non exploré.
- **Pré-entraînement** sur tous les modèles, puis affinage : ça aide, modestement (perplexité 1,266 contre 1,298 sans, pour le 14B). Diviser les données de pré-entraînement par deux coûte moins que de s'en passer.
- **Connecteurs appris par cœur** : le modèle reçoit le nom du connecteur et doit mémoriser sa position sur chaque pièce ; ils notent que ça ne se généralise pas à de nouvelles pièces.
- **Ce qu'ils ne font pas** : partir d'une image, imposer un style, tester la stabilité (seulement connexions et collisions), dépasser 100 pièces, imposer une liste de pièces, évaluer avec des humains (seulement VQAScore, PE et SigLIP 2 entre rendu et texte).
- Les ordres d'entraînement sont des **arbres couvrants tirés au hasard** (racine arbitraire), pas l'ordre officiel des notices.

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
| BrickNet (humains) | 320 808 modèles | ⚠️ formulaire : recherche académique, adresse institutionnelle, pas de redistribution | **Accès demandé le 4 décembre** |

## Où on peut faire mieux, sans refaire
| Leur limite | Notre réponse |
|---|---|
| Collisions vers la 19ᵉ pièce, rien pendant la génération | buildcheck à chaque pose : accroches en collision interdites, retour en arrière si bloqué |
| Pas de post-entraînement | récompense = buildcheck + juge appris sur les votes du calibrage + ressemblance à l'image |
| Connecteurs appris par cœur | pointeur sur les points réels de la porteuse, décrits par leur géométrie |
| Texte seul, pas de style | image de concept, style BrickHeadz, volume comparé à la vraie LEGO |
| Pas de stabilité | stabilité ajoutée à buildcheck |
| 0,6 à 14 milliards de paramètres | 17 M : des centaines d'essais possibles |

Notre point faible reste **les données** (1 536 modèles OMR contre 320 808) : ProcBrick puis OMR, et l'accès à BrickNet (demandé le 4 décembre).

## Ce qu'on retient
- **Notre approche par accroches est la bonne** : c'est celle qui tient les connexions chez eux.
- **Le problème suivant, ce sont les collisions**, pas les connexions. Notre buildcheck et le masque des accroches invalides (note 29) visent exactement ça.
- **Pré-entraîner sur ProcBrick, puis affiner sur l'OMR** : l'IA apprend d'abord comment les pièces s'accrochent (des millions d'exemples valides), puis à quoi ressemble un beau modèle (les sets officiels). Ça vise notre point dur, le choix de l'accroche.
- **Une mesure à reprendre** : le nombre de pièces posées avant la première erreur (connexion, puis collision), pour comparer notre constructeur au leur.

## Prochaine étape
1. Finir le téléchargement de ProcBrick et convertir ses arbres dans notre format (porteuse + accroche).
2. Comparer leurs connecteurs à nos points d'accroche sur les pièces les plus fréquentes.
3. Série 4 : pré-entraînement ProcBrick puis OMR, contre OMR seul, à temps égal.
4. Accès à BrickNet demandé le 4 décembre : préparer la conversion pour l'intégrer dès réception.
5. Mesurer comme eux le nombre de pièces posées avant la première collision, avec et sans buildcheck pendant la génération.
