---
title: "Atelier ou BrickAgent : même IA, deux environnements"
date: 2026-12-05
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "On a importé BrickAgent (MIT), l'environnement de BrickBench, et on a donné les mêmes tâches à la même IA dans les deux environnements. BrickAgent construit des modèles valides en ~8 min avec ~15 exécutions de code, l'Atelier en ~10 min avec ~160 appels d'outils ; les rendus se valent. Les deux contrôleurs se contredisent sur 4 modèles sur 6. Le jugement de la qualité attend le juge Gemma de lundi."
cover: /research/assets/31-chat.png
tags: atelier, BrickAgent, BrickBench, agents, contrôle, monorepo
metrics: constructions = 6 (4 BrickAgent, 2 Atelier) ; valides selon leur propre contrôle = 6 / 6 ; accord des deux contrôleurs = 2 / 6
---

## Objectif
Savoir s'il vaut mieux continuer l'Atelier (outils MCP, une pièce par appel) ou passer à BrickAgent (code Python libre, connecteurs BrickNet, gravité simulée), que BrickBench donne comme la clé des bons résultats des agents.

## Protocole
- Même IA (Claude Opus 5.5), même consigne, au plus 400 pièces, contrôle de l'environnement obligatoire, juges « comme un set publié ».
- Tâches : 2 BrickHeadz (chat porte-bonheur, Mickey), 2 tâches BrickBench (`model-043` chien-ballon, `model-011` voiture hamburger).
- Interdit à l'Atelier : ouvrir ou copier la BrickHeadz officielle du même sujet.
- Coupé faute de crédits : chien-ballon et hamburger côté Atelier.

![Chat porte-bonheur](/research/assets/31-chat.png)

## Résultats

| Tâche | Env. | Pièces | Temps | Appels | Son contrôle | BrickNet + gravité | buildcheck |
|---|---|---|---|---|---|---|---|
| Chat | Atelier | 111 | 9,9 min | ~164 outils | ✅ | ⚠️ 2 collisions | ✅ |
| Chat | BrickAgent | 85 | 8,2 min | ~14 Python | ✅ | ✅ | ✅ |
| Souris* | Atelier cassé | 77 | 8,4 min | ~156 outils | ✅ | ⚠️ 3 coll., 1 bloc tombe | ✅ |
| Souris* | BrickAgent | 86 | 6,6 min | ~11 Python | ✅ | ✅ | ✅ |
| Chien-ballon | BrickAgent | 127 | ~9 min** | ~27 Python | ✅ | ✅ (2 blocs posés) | ⚠️ 5 « volent » |
| Hamburger | BrickAgent | 194 | ~2 min** | ~26 Python | ✅ | ✅ | ❌ 193 « volent » |

\* Les deux agents ont refusé de copier Mickey (personnage déposé) et ont fait une souris originale ; côté Atelier, le serveur tournait encore sur l'ancien emplacement du code (prior_skeleton, mirror, cover, fill, export cassés).
\*\* Interrompus par la limite d'usage puis repris : temps partiel.

![Autres constructions](/research/assets/31-autres.png)

## Ce qu'on apprend
- **Même qualité apparente, dix fois moins d'allers-retours avec BrickAgent.** Le code (boucles, fonctions, sous-ensembles) remplace des dizaines d'appels. Les jetons consommés sont du même ordre (~120 000 à 230 000 par construction).
- **BrickAgent va là où l'Atelier ne va pas** : roues sur essieux, Technic coudé, rotules, charnières (hamburger, chien-ballon).
- **L'Atelier garde de vrais atouts** : repères en tenons et plates (les deux agents BrickAgent ont dû réécrire un petit outil de placement en grille), `cover`, a priori BrickHeadz, suivi en direct dans le Lab.
- **Les contrôleurs ne sont pas d'accord** (2 / 6) : `buildcheck` ne connaît pas les roues (le hamburger « vole » en entier), BrickNet voit des collisions que `buildcheck` tolère, et la gravité de BrickAgent refuse les pièces en miroir des fichiers officiels. Aucun des deux n'est une vérité ; il faut les calibrer sur les officielles.
- **Limite de l'Atelier** : un seul modèle courant par serveur, donc pas de constructions en parallèle.

## Décision proposée
Garder les deux, mais **BrickAgent comme moteur** : porter au-dessus les atouts de l'Atelier (grille tenons/plates, `cover`, a priori BrickHeadz, affichage dans le Lab).

## Prochaine étape
Lundi : juger ces constructions avec Gemma 4 31B, le juge de BrickBench, une fois calibré sur nos votes humains, au lieu du volume.

## Reproduire
Images : rendu photoréaliste BrickNet-Render (Blender Cycles, celui de la galerie BrickBench), `source scripts/brickagent_env.sh && python -m banc.rendre modele.ldr dossier/ --moteur blender`.
`source scripts/brickagent_env.sh && python -m banc.evaluer data/comparaison/*/*/model.*` (modèles hors dépôt, dans `data/comparaison/`).
