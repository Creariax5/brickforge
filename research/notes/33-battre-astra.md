---
title: "Battre Astra : cinq plans comparés"
date: 2026-12-05
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Cinq façons de faire mieux que GPT-6 Astra en LEGO, comparées sur la qualité visée, le coût, le temps et les données, chiffres de BrickBench, BrickWright, BrickGPT et BrickAnything à l'appui. Personne ne peut promettre d'avance de battre Astra : on le prouve par une mesure (juge calibré + votes humains). Plan retenu : agent bon marché + nos outils + choix du meilleur par le juge tout de suite, réseau spécialisé ensuite pour baisser le coût."
cover: /research/assets/33-etat-de-l-art.png
tags: Astra, agents, entraînement, juge, BrickBench, BrickGPT, état de l'art
metrics: plans comparés = 5 ; articles cités = 6 ; critère de victoire = > 55 % de duels gagnés contre Astra
---

## Objectif
Un LEGO final **meilleur que celui d'Astra**, à un coût bien plus bas que ses 4 à 5 $ par construction.

## Ce que dit l'état de l'art
![État de l'art](/research/assets/33-etat-de-l-art.png)

- **BrickBench** (Stanford, arXiv:2610.12452) : Astra est premier (ELO 1297, 4,06 $), mais **GPT-6.1 Sol fait presque pareil (1293) pour 0,87 $**. Claude Opus 5.5 : 1249 pour 6,33 $. Sans l'environnement BrickAgent, la validité chute à 40 %. Les humains restent devant : leurs créations sont reconnues dans 323 duels sur 360.
- **BrickWright** (CMU, arXiv:2610.31651) : avec de bons outils, même des agents légers atteignent 100 % de validité, **pour 2 % du prix** des meilleurs modèles (sans outils : de 9 % pour Luna à 69 % pour Astra).
- **BrickGPT** (CMU, ICCV 2025, arXiv:2505.05469) : un petit LLaMA de 1 milliard de paramètres, entraîné sur 47 000 structures, construit à 98,8 % stable, mais seulement avec des briques simples sur une grille de 20³.
- **BrickAnything** (NeurIPS 2026, arXiv:2605.26182) et **LEGO-Maker** (TOG 2025) : réseaux spécialisés qui suivent une forme (83 % stables sur les cas difficiles), mais pour peu de catégories et sans détails « culturels ».
- **Juges** : un VLM donne un bien meilleur signal d'entraînement que CLIP (rendu de graphismes vectoriels, arXiv:2505.20793 ; VLM3D, arXiv:2509.15772).

**À retenir :** l'environnement et les outils font la validité ; la *culture* (savoir qu'un maneki-neko tient un koban) vient des grands modèles ; aucun réseau spécialisé publié n'approche encore Astra sur les détails.

## Les cinq plans

| | A. Agent bon marché + nos outils + juge | B. LLM ouvert entraîné | C. Réseau LEGO spécialisé | D. Hybride | E. Astra tel quel |
|---|---|---|---|---|---|
| Principe | Sol 6.1 (ou autre) dans BrickAgent avec la grille Brick Forge ; N essais, **Gemma garde le meilleur** | modèle ouvert 30 à 70 Md, entraîné sur les officielles puis par essais notés par le juge | encodeur image-texte figé + générateur de 50 à 300 M, contraintes BrickNet | petit LLM fait le plan des détails → réseau C fait la forme → agent finit les détails | rien |
| Chance de battre Astra | **bonne** : Sol ≈ Astra seul, le meilleur de 4 devrait passer devant | moyenne | **faible** : aucun réseau publié n'a les détails | bonne à terme | 50 % (égalité) |
| Coût par construction | ~3,5 $ (4 essais) puis moins avec l'abonnement | quelques centimes | < 1 centime | ~0,1 à 0,5 $ | 4 à 5 $ |
| Coût de mise en place | ~0 € | 20 000 à 50 000 € | 500 à 3 000 € | 3 000 à 10 000 € | 0 |
| Temps | 1 à 2 semaines | 2 à 3 mois | 2 à 3 mois | 3 à 4 mois | 0 |
| Données | aucune | trajectoires (pas celles d'Astra ou Claude : conditions d'usage) + juge | officielles + objets 3D convertis en briques (Objaverse) + juge | celles de C + juge | — |
| Risque principal | le juge se trompe | coût, résultat incertain | pas de culture fine | complexité | coût |

## Comment être sûr qu'on bat Astra
On ne peut pas l'être d'avance ; on le **prouve** :
1. **Juge calibré** : Gemma 4 31B, accord vérifié sur nos votes humains (lundi).
2. **Banc** : 30 sujets (BrickHeadz + objets), les mêmes pour tous, rendus BrickNet-Render.
3. **Victoire** : plus de 55 % des duels gagnés contre Astra au juge, avec un intervalle de confiance qui ne passe pas sous 50 %, et confirmé par un vote humain à l'aveugle sur un échantillon.
4. Chaque plan n'avance d'une étape que s'il gagne des duels à l'étape précédente.

## Décision proposée
1. **Plan A maintenant** (presque gratuit, résultat en 2 semaines) : c'est le plus sûr de passer devant Astra.
2. **Plan D en parallèle**, réseau C d'abord sur les BrickHeadz : il reprend les victoires de A pour **diviser le coût par 10 à 50**.
3. B seulement si D plafonne.

## Prochaine étape
Lundi : calibrer Gemma. Puis le banc de 30 sujets : Astra (1 essai) contre Sol + outils (meilleur de 4).

## Sources
Chiffres de BrickBench tirés d'un résumé (blog Pebblous) : à vérifier dans le tableau 1 de l'article.
