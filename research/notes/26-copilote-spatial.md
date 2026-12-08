---
title: "Copilote spatial : un petit modèle qui apprend où accrocher une pièce"
date: 2026-12-03
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Claude sait quelles pièces prendre, pas où les poser (note 24). On entraîne un transformeur de 17 M paramètres sur les 1 511 sets de l'OMR LDraw pour répondre « sur quelle pièce, et par quel point, accrocher celle-ci ? ». Il apprend la pièce (35 %) et la porteuse (51 %), mais pas la rotation : l'accroche complète n'est juste qu'à 2,4 %."
cover: /research/assets/26-question.png
tags: copilote spatial, apprentissage, transformeur, points d'accroche, OMR LDraw
metrics: sets = 1 511 ; poses = 861 604 ; entraînement = 28 min ; pièce juste = 35 % ; porteuse juste = 51 % ; rotation juste = 21 % ; accroche complète = 2,4 %
---

## Objectif
Claude garde le plan d'ensemble ; le copilote propose **où accrocher** chaque pièce ; l'Atelier vérifie.

![Une question](/research/assets/26-question.png)

## Méthode
![La chaîne](/research/assets/26-chaine.png)

- **Données** : tous les sets de l'OMR LDraw (licence CCAL 2.0), pas seulement les BrickHeadz.
- **Pas de grille, des points d'accroche** : une pose = porteuse, son point, mon point, sens, rotation, glissement.

![Grille ou accroche](/research/assets/26-grille-accroche.png)

- **Modèle** : transformeur de 17 M paramètres. Une pièce du contexte = un jeton. Réponse en 8 jetons.
- **Séparation par set.** 8 BrickHeadz toujours en test.
- Code : `brickforge/copilote/` (`donnees.py` → `jeu.py` → `modele.py`).

![Vitesse](/research/assets/26-vitesse.png)

## Résultats
![Ce qu'il a appris](/research/assets/26-champs.png)

![Courbes](/research/assets/26-courbes.png)

- ✅ **Pièce** : 35 % du premier coup, parmi 7 036 (4 % en répondant toujours la plus fréquente).
- ✅ **Porteuse** : 51 % parmi 48 voisines (27 % pour la dernière posée).
- ❌ **Rotation** : 21 %, moins bien que de toujours répondre 0° (25 %).
- **Accroche complète : 2,4 %.**
- Pas de surapprentissage : la perte de validation descend encore lentement.

## Ce qui ne marche pas
- **La rotation.** Une même pose s'écrit de plusieurs façons : une brique 2×4 posée sur 8 tenons donne 8 couples de points, chacun avec sa propre rotation. On en garde un au hasard, que le modèle ne peut pas deviner.
- **13 % des questions écartées** : la porteuse est hors des 48 voisines (débuts de sous-ensembles).
- **Pas de plan d'ensemble** : seul, il dériverait. D'où l'usage en propositions pour Claude.
- **Mickey (41624) en validation**, à passer en test.
- **Licence** : les poids d'un modèle entraîné sur la CCAL, avant tout usage commercial, sont à voir avec un juriste.

## Prochaine étape
1. **Rendre l'accroche unique** (toujours le même couple de points), puis relancer.
2. Test du Mickey par complétion (top 5).
3. Brancher le copilote dans l'Atelier (`suggest_placement`).

---
*Erratum (2026-12-06) : chemins mis à jour après le passage en monorepo : `brickforge/copilote/` est maintenant `projets/copilote/` (paquet `copilote`).*
