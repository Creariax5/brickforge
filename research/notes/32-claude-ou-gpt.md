---
title: "Claude ou GPT-6.2 Astra : même environnement, même chat"
date: 2026-12-05
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Dans BrickAgent, avec la consigne de BrickBench, GPT-6.2 Astra construit un chat porte-bonheur nettement plus riche que Claude Opus 5.5 (146 pièces contre 85) : moustaches, tache calico, koban imprimé, vrai geste d'appel. Mais il met deux fois plus de temps, coûte 5 $ d'API et n'a pas fini. Un seul essai : à confirmer avec le juge Gemma."
cover: /research/assets/32-claude-gpt.png
tags: BrickAgent, BrickBench, agents, GPT, Codex, Claude
metrics: pièces = 85 (Claude) contre 146 (GPT) ; temps = 8,2 min contre 16 min (coupé) ; coût GPT = 5 $ d'API
---

## Objectif
Savoir si le modèle compte autant que l'environnement : BrickBench met en avant les constructions d'Astra.

## Protocole
- Même environnement (BrickAgent, conteneur Docker de BrickBench, sans recherche web), même consigne que le chat de la [note 31](/research/notes/31-atelier-ou-brickagent.md).
- GPT-6.2 Astra via Codex (`model_reasoning_effort=high`), Claude Opus 5.5 comme agent.
- Un seul essai par modèle. Rendu BrickNet-Render, mêmes vues.

![Claude contre GPT](/research/assets/32-claude-gpt.png)

## Résultats

| Chat | Pièces | Temps | BrickNet + gravité | buildcheck |
|---|---|---|---|---|
| Claude Opus 5.5 | 85 | 8,2 min | ✅ | ✅ |
| Claude + outils Brick Forge | 65 | 4,4 min | ✅ | ✅ |
| **GPT-6.2 Astra** | **146** | 16 min, coupé* | ✅ | ⚠️ 6 « volent » (non vérifié) |

\* Crédit API épuisé (5 $) pendant ses retouches : le modèle montré est sa dernière version enregistrée.

## Ce qu'on apprend
- **Le modèle compte beaucoup.** Astra pense au sujet : moustaches, tache calico, koban à caractères imprimés, coussinets, queue, patte qui appelle vraiment.
- **Claude s'arrête plus tôt** : moins de passes d'amélioration après les rendus, détails plus génériques (bandes noir/blanc, dessus de tête sans sens).
- **Astra n'est pas parfait** : deux paires d'yeux (ouverts + fermés en guise de bouche).
- **Le coût** : à l'API, 5 $ sans finir ; l'abonnement ChatGPT dans Codex devrait revenir bien moins cher.

## Prochaine étape
- Lundi : faire départager ces chats par Gemma, le juge de BrickBench.
- Relancer Astra par l'abonnement, sur plusieurs tâches, pour sortir d'un essai unique.
