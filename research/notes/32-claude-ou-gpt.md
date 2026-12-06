---
title: "Claude, GPT-6.2 Astra ou Gemini Neon : même environnement, même chat"
date: 2026-12-05
authors: Florian DEMARTINI, Claude (Anthropic), Gemini Neon (Google DeepMind)
status: en cours
summary: "Dans BrickAgent, avec la consigne de BrickBench, GPT-6.2 Astra (146 pièces) et Gemini Neon (160 pièces) construisent un chat porte-bonheur nettement plus riche que Claude Opus 5.5 (85 pièces) : koban imprimé 千万両, taches calico, moustaches, coussinet rose et queue. Astra a le geste d'appel le plus dynamique mais coûte 5 $ sans finir ; Gemini termine en 15,4 min avec un vrai noyau BrickHeadz 22885. Un seul essai chacun : à départager par le juge Gemma."
cover: /research/assets/32-claude-gpt.png
tags: BrickAgent, BrickBench, agents, GPT, Codex, Claude, Gemini
metrics: pièces = 85 (Claude) · 146 (GPT) · 160 (Gemini) ; temps = 8,2 min · 16 min (coupé) · 15,4 min ; coût GPT = 5 $ d'API
---

## Objectif
Savoir si le modèle compte autant que l'environnement : BrickBench met en avant les constructions d'Astra. Ajout le 2026-12-06 d'un troisième modèle, **Gemini Neon** (Google DeepMind), sur exactement la même tâche.

## Protocole
- Même environnement (BrickAgent, sans recherche web), même consigne que le chat de la [note 31](#/note/31-atelier-ou-brickagent).
- GPT-6.2 Astra via Codex (`model_reasoning_effort=high`, conteneur Docker BrickBench), Claude Opus 5.5 comme agent, Gemini Neon via Antigravity CLI (en aveugle : sans lire les autres constructions ni leurs rendus avant d'avoir terminé).
- Un seul essai par modèle. Rendu BrickNet-Render (Blender Cycles), mêmes vues.

![Claude contre GPT contre Gemini](/research/assets/32-claude-gpt.png)

## Résultats

| Chat | Pièces | Temps | BrickNet + gravité | buildcheck |
|---|---|---|---|---|
| Claude Opus 5.5 | 85 | 8,2 min | ✅ | ✅ |
| Claude + outils Brick Forge | 65 | 4,4 min | ✅ | ✅ |
| **GPT-6.2 Astra** | **146** | 16 min, coupé* | ✅ | ⚠️ 6 « volent » (non vérifié) |
| **Gemini Neon** | **160** | 15,4 min | ✅ | ⚠️ 1 « vole »** (0 collision) |

\* Crédit API épuisé (5 $) pendant ses retouches : le modèle montré est sa dernière version enregistrée.
\*\* `3069bp1d` (le koban) fixé par son trou central sur un tenon : valide dans BrickNet/PyBullet, non référencé dans la Shadow Library LDCad de `buildcheck`.

## Ce qu'on apprend
- **Le modèle compte beaucoup.** Astra et Gemini pensent au sujet : moustaches, taches calico, koban à caractères imprimés (`千万両`), coussinet rose, queue, socle noir BrickHeadz.
- **Claude s'arrête plus tôt** : moins de passes d'amélioration après les rendus, détails plus génériques (bandes noir/blanc, dessus de tête sans sens).
- **Astra vs Gemini Neon** :
  - **Astra** réussit mieux le geste d'appel (bras incliné en biais avec coussinet imprimé) et des moustaches plus fines, mais met deux paires d'yeux (ouverts + fermés en guise de bouche) et épuise son budget API (5 $) sans finir.
  - **Gemini Neon** va jusqu'au bout en 4 passes visuelles (15,4 min), emploie le vrai noyau BrickHeadz `22885` (cerveau rose compris), des taches calico continues du front aux oreilles et un museau propre sans faux yeux ; en revanche, sa patte levée reste plus verticale contre la joue et ses moustaches en barres sont plus épaisses.
- **Le coût** : à l'API, 5 $ pour Astra sans finir ; l'abonnement ChatGPT dans Codex devrait revenir bien moins cher.

## Prochaine étape
- Lundi : faire départager ces trois chats par Gemma, le juge de BrickBench.
- Relancer Astra et Gemini sur plusieurs tâches, pour sortir d'un essai unique.
