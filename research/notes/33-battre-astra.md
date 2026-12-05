---
title: "Battre Astra : cinq plans comparés"
date: 2026-12-05
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Astra construit les meilleurs LEGO (note 32) mais coûte 4 à 5 $ par construction. Cinq plans pour faire mieux et moins cher, comparés avec les chiffres de BrickBench, BrickWright, BrickGPT et BrickAnything. Retenus : un agent bon marché avec nos outils et un juge qui garde le meilleur de 4 essais (tout de suite, ~3,5 $ ou ~0 $ par abonnement), puis un hybride avec un réseau spécialisé (0,1 à 0,5 $). La victoire se prouve par des duels, pas d'avance."
cover: /research/assets/33-plans.png
tags: Astra, agents, entraînement, juge, BrickBench, BrickGPT, état de l'art, coût
metrics: plans comparés = 5 ; articles cités = 6 ; coût visé = 0,1 à 3,5 $ par construction contre 4 à 5 $ pour Astra ; critère de victoire = plus de 55 % de duels gagnés contre Astra
---

## Objectif
Un LEGO **meilleur que celui d'Astra**, pour **moins cher** que ses 4 à 5 $ par construction.

![Claude contre Astra](/research/assets/32-claude-gpt.png)

## 1. Ce que montrent les autres recherches
![État de l'art](/research/assets/33-etat-de-l-art.png)

| Recherche | Chiffre clé | Ce qu'on en tire |
|---|---|---|
| **BrickBench** (Stanford, arXiv:2610.12452) | Sol 6.1 : ELO 1293 pour 0,87 $ ; Astra : 1297 pour 4,06 $ | presque la même qualité pour 5× moins cher |
| **BrickBench** | humains reconnus dans 323 duels sur 360 | aucune IA n'égale encore un designer |
| **BrickWright** (CMU, arXiv:2610.31651) | 100 % valides avec outils, pour 2 % du prix | les **outils** font la validité, pas la taille du modèle |
| **BrickGPT** (CMU, ICCV 2025) | 1 Md de paramètres, 98,8 % stables | un petit réseau suffit… pour des briques simples |
| **BrickAnything** (NeurIPS 2026) | 83 % stables sur les formes difficiles | suit une forme, sans détails « culturels » |
| **VLM juges** (arXiv:2505.20793, 2509.15772) | un juge VLM entraîne mieux que CLIP | notre juge Gemma peut servir de récompense |

## 2. Les cinq plans
![Les cinq plans](/research/assets/33-plans.png)

- **A. Agent bon marché + nos outils + juge** : Sol 6.1 dans BrickAgent, avec la grille Brick Forge ; 4 essais, Gemma garde le meilleur.
- **B. LLM ouvert entraîné** : 30 à 70 milliards de paramètres, appris sur les officielles puis par essais notés par le juge.
- **C. Réseau LEGO spécialisé** : 50 à 300 millions de paramètres ; la culture vient d'un encodeur image-texte figé.
- **D. Hybride** : un petit LLM liste les détails, le réseau C fait la forme, un agent léger finit les détails.
- **E. Astra tel quel** : la référence.

Les données d'Astra ou de Claude ne peuvent pas servir à entraîner B, C ou D : leurs conditions d'usage l'interdisent.

## 3. Comment prouver qu'on bat Astra
1. **Juge calibré** : Gemma 4 31B, vérifié sur nos votes humains.
2. **30 sujets** identiques pour tous (BrickHeadz et objets), mêmes rendus BrickNet-Render.
3. **Victoire** : plus de 55 % de duels gagnés contre Astra, intervalle de confiance au-dessus de 50 %, confirmé par un vote humain à l'aveugle.
4. Un plan ne passe à l'étape suivante que s'il gagne des duels.

## 4. Décision proposée
1. **A tout de suite** : presque gratuit, résultat en 2 semaines, la meilleure chance de passer devant Astra.
2. **D ensuite**, en commençant par les BrickHeadz : même qualité, coût divisé par 10 à 50.
3. **B** seulement si D plafonne ; **C seul** ne suffira pas.

## 5. Coût estimé par construction
![Coût par construction](/research/assets/33-cout.png)

| Plan | Coût par construction | Source |
|---|---|---|
| Claude Opus 5.5 | 6,33 $ | BrickBench |
| **E. Astra** | **4,06 $** (notre essai : plus de 5 $, inachevé) | BrickBench, note 32 |
| **A. Sol, meilleur de 4 + juge** | **~3,5 $** à l'API, **~0 $** de plus par l'abonnement ChatGPT | 4 × 0,87 $ ; juge sur le Mac |
| **D. Hybride** | **0,1 à 0,5 $** | estimation |
| B. LLM ouvert entraîné | 0,05 à 0,2 $ | estimation, GPU loué ~2,5 $/h |
| C. Réseau spécialisé | moins d'un centime | estimation |

## Prochaine étape
Lundi : calibrer Gemma. Ensuite : Astra (1 essai) contre A (meilleur de 4) sur les 30 sujets.

## Sources
Les chiffres de BrickBench viennent d'un résumé (blog Pebblous) ; à vérifier dans le tableau 1 de l'article. B, C et D : ordres de grandeur, aucun prix vérifié en ligne.
