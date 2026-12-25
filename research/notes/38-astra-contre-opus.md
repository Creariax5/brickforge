---
title: "GPT-6.3 Astra contre Claude Opus 5.6 : quatre constructions dans BrickAgent"
date: 2026-12-25
authors: Florian DEMARTINI, Claude (Anthropic), GPT-6.3 Astra (OpenAI)
status: terminé
summary: "Même consigne et même environnement pour quatre sujets : Astra est plus rapide et plus détaillé sur la maison et le dragon, Opus paraît plus juste sur la tortue et le Kangoo ; un essai par modèle, jugé à l'œil par un modèle Claude."
cover: /research/assets/38-cover.jpg
tags: BrickAgent, BrickBench, agents, Codex, Claude, benchmark
metrics: Sujets=4 ; Essais=8 ; Valides verify.py=8/8 ; Validés buildcheck=0 sur 8
---

## Objectif

Comparer **GPT-6.3 Astra** et **Claude Opus 5.6** sur les mêmes constructions, dans le même environnement.
Suite des notes [32](#/note/32-claude-ou-gpt), [33](#/note/33-battre-astra), et de la tortue de Claude Sonnet 5.6 conçue avec l'Atelier (note locale « 37-tortue-benchmark-sonnet », pas encore publiée).

## Méthode

- **Environnement** : BrickAgent (`moteur/brickagent`) dans un conteneur Docker par essai, dossier de travail vide, sans accès au dépôt.
- **Consigne** : celle de BrickBench (`scripts/prompt.md`), sans modification ni outil Brick Forge. Seul le sujet change. Les sujets ont été écrits pour l'occasion, ils ne viennent pas des 300 tâches de BrickBench.
- **Agents** : Astra par Codex 0.180.0 (`gpt-6.3-astra`, effort `high`) ; Opus par Claude Code 2.1.358 (`claude-opus-5-6`, effort `high`). Recherche web désactivée ; le conteneur garde le réseau.
- **Sans image de référence** : tout est construit de mémoire.
- **Contrôles** : `scripts/verify.py` de BrickBench (collisions, stabilité, nombre de pièces) et notre `buildcheck`.
- **Images** : BrickNet-Render (Blender Cycles). Tortues en 64 échantillons, les autres en 32.
- **Un seul essai** par modèle et par sujet.

### Sujets

| Sujet | Pièces autorisées | Consigne |
|---|---|---|
| Tortue | 400 au plus | « The best possible LEGO sea turtle. » |
| Maison | 400 à 4000 | « A richly detailed Provençal country house (mas) with warm ochre stone walls, a low terracotta tile roof, pale blue wooden shutters, an arched front door, a shaded pergola with climbing vines, a lavender field, an olive tree, a tall cypress, a stone well, terracotta flower pots and a small outdoor table with chairs. » |
| Kangoo | 400 à 4000 | « A bright blue Renault Kangoo compact van, instantly recognisable: short sloping bonnet, tall roof, large windscreen, sliding side doors, rear doors, headlights, grille with a diamond badge, side mirrors, four wheels with hubcaps, and a detailed interior with seats and a steering wheel. » |
| Dragon | 400 à 4000 | « A majestic original dragon coiled around a ruined stone tower: long sinuous body with scales, spread wings, horned head with open jaws, clawed feet gripping the stones, a long curling tail, and a rocky base with fallen masonry, vegetation and a small treasure hoard. » |

## Résultats

| Sujet | Modèle | Pièces | Temps | verify.py | buildcheck (volantes / collisions) |
|---|---|---|---|---|---|
| Tortue | Astra | 400 | 18 min | valide | échec (217 / 2) |
| Tortue | Opus | 304 | 38 min | valide | échec (282 / 1) |
| Maison | Astra | 3800 | 17 min | valide | échec (474 / 0) |
| Maison | Opus | 2415 | 24 min | valide | échec (33 / 0) |
| Kangoo | Astra | 938 | 17 min | valide | échec (937 / 0) |
| Kangoo | Opus | 783 | 28 min | valide | échec (782 / 0) |
| Dragon | Astra | 3482 | 25 min, coupé* | valide | échec (1638 / 0) |
| Dragon | Opus | 2793 | 57 min | valide | échec (1450 / 0) |

\* Limite d'utilisation de l'abonnement ChatGPT atteinte : le modèle montré est le dernier enregistré.

### Consommation

| Sujet | Astra : jetons de sortie | Opus : jetons de sortie | Opus : coût équivalent API |
|---|---|---|---|
| Tortue | 28 229 | 123 106 | 7,76 $ |
| Maison | 26 825 | 93 000 | 4,81 $ |
| Kangoo | 28 601 | 129 516 | 6,44 $ |
| Dragon | non relevé (coupure) | 191 249 | 11,36 $ |

Astra a lu 11 à 13 millions de jetons d'entrée par essai terminé, à environ 99 % en cache. Les deux ont tourné sur abonnement : le coût d'Opus est l'estimation affichée par Claude Code, Codex n'en donne pas.

## Les constructions

Astra en haut, Opus en bas. Les modèles ne sont pas orientés pareil : une même colonne ne montre pas toujours le même côté.

### Tortue

![Tortues](/research/assets/38-tortues.jpg)

- **Astra** : tête expressive, couleurs vives ; la carapace ressemble à un couvercle posé sur un plateau et le cou est très fin.
- **Opus** : vraies écailles en dôme, nage mieux rendue ; tête petite et terne, vides entre les écailles.
- **Avis** : Opus.

### Maison provençale

![Maisons](/research/assets/38-maison.jpg)

- **Astra** : volets à lamelles, porte en bois et lanternes, table dressée, jardin plein.
- **Opus** : façade propre, porte bleue cintrée, un chat ; jardin assez vide.
- **Avis** : Astra, nettement.

### Renault Kangoo

![Kangoo](/research/assets/38-kangoo.jpg)

- **Astra** : face avant détaillée (losange, calandre, plaque) ; phares ronds qui font ancien.
- **Opus** : silhouette plus juste, porte coulissante ouverte, portes arrière, jantes.
- **Avis** : Opus, sur la ressemblance.

### Dragon

![Dragons](/research/assets/38-dragon.jpg)

- **Astra** : grandes ailes à membrane, tour habillée, trésor ; silhouette forte.
- **Opus** : corps à écailles et gueule ouverte réussis ; ailes en éventail maigres et mal rattachées.
- **Avis** : Astra, malgré la coupure.

## Ce qu'on apprend

- **Pas de vainqueur global** : deux sujets chacun à l'œil.
- **Astra est plus rapide** (17 à 18 min par essai terminé, 24 à 57 min pour Opus) et pose plus de pièces sur les quatre sujets.
- **Opus écrit 3 à 5 fois plus** de jetons de sortie, sur les trois sujets où les deux sont mesurés.
- **Les deux contrôleurs se contredisent** : les 8 modèles passent `verify.py` (un seul bloc relié, stable sous gravité), `buildcheck` les refuse tous. Le diagnostic ci-dessous montre que son verdict est en partie faux.

## Diagnostic de buildcheck

Pourquoi `buildcheck` refuse-t-il des modèles que le contrôle officiel de BrickBench accepte ? Pour chaque modèle : quelle pièce il prend pour sol, et combien de pièces restent hors du plus grand bloc relié selon son propre graphe de liaisons.

| Modèle | Sol choisi par buildcheck | Plus grand bloc | Hors du plus grand bloc | Volantes selon buildcheck |
|---|---|---|---|---|
| Tortue, Astra | plaque 6×6 à coin rond | 183 / 400 | 217 | 217 |
| Tortue, Opus | plaque 6×6 à coin rond | 46 / 304 | 258 | 282 |
| Maison, Astra | plaque 16×16 | 3326 / 3800 | 474 | 474 |
| Maison, Opus | plaque 16×16 | 2382 / 2415 | 33 | 33 |
| **Kangoo, Astra** | **pneu** | 857 / 938 | 81 | **937** |
| **Kangoo, Opus** | **pneu** | 760 / 783 | 23 | **782** |
| Dragon, Astra | plaque 6×12 | 1844 / 3482 | 1638 | 1638 |
| Dragon, Opus | plaque 4×12 | 1343 / 2793 | 1450 | 1450 |

Ces colonnes ont été mesurées avec la version de `buildcheck` du dépôt, avant la correction de la pull request n° 48.

- **Prouvé : le choix du sol.** `buildcheck` prend la pièce la plus basse et la plus large. Sur un Kangoo, c'est un pneu, relié à rien dans son modèle : les 937 et 782 autres pièces, pourtant reliées en un bloc de 857 et 760, sont comptées comme volantes. Avec le plus grand bloc comme référence, il resterait 81 et 23 pièces hors bloc. C'est un défaut du contrôleur, pas des modèles.
- **Prouvé aussi : des types de liaison absents.** Sur les quatre modèles officiels du set LEGO 31088 (montables sûrement), l'ancien `buildcheck` déclare volantes 114 pièces sur 135 (baleine), 43 sur 137 (baudroie), 57 sur 139 (calamar) et 200 sur 230 (requin). Avec la lecture des charnières et des rotules de la bibliothèque, il n'en reste que 73, 23, 37 et 145 : mieux, mais encore faux. Sur les constructions des agents : maison d'Astra de 474 à 0 pièce volante, dragon d'Astra de 1638 à 0, dragon d'Opus de 1450 à 7, Kangoo d'Opus de 782 à 9. Il reste à relier, entre autres, les volets, vitres et portes dans leurs cadres (maison d'Opus : 27 pièces). La correction est dans la [pull request n° 48](https://github.com/Creariax5/brickforge/pull/48), en brouillon, non relue ni fusionnée.
- **Ce que ça ne dit pas** : que les 8 modèles sont montables. Le contrôle officiel les accepte, `buildcheck` les refuse, et aucun des deux n'est une vérité (voir la note [31](#/note/31-atelier-ou-brickagent)).

## Ce qui ne marche pas

- **Juge non neutre** : les avis sont ceux d'un modèle Claude, qui compare un autre Claude à un concurrent. Ni vote à l'aveugle, ni juge Gemma.
- **Un essai par case** : l'écart entre deux essais d'un même modèle n'est pas connu.
- **Pas de mesure de volume** : aucun sujet n'a de vraie LEGO de référence. La mesure principale du dépôt manque donc.
- **Réussite au sens du dépôt** : `buildcheck` refuse les 8 modèles, donc aucun n'est présenté comme réussi. Son verdict étant en partie faux (voir le diagnostic), cela ne dit pas que les modèles sont montables ; aucun n'a été monté.
- **Aucun montage réel**, ni vérification de la disponibilité ou du prix des pièces.
- **`buildcheck` mesuré avec une recherche de voisins corrigée** : sur les deux maisons et le Kangoo d'Astra, la version du dépôt est tuée par le système (code 137). Son rayon de recherche vaut deux fois la plus longue pièce du modèle, ce qui retient presque toutes les paires de points d'accroche et fait exploser la mémoire. Ces trois modèles ont été mesurés avec un rayon borné pour chaque paire, qui donne les mêmes liaisons : mêmes nombres de pièces volantes et de collisions sur la tortue d'Astra, la tortue d'Opus et le Kangoo d'Opus, avec 170 Mo au lieu de plusieurs Go. Le code du dépôt n'est pas modifié ; la correction reste à faire.
- **Essais abandonnés** : un chien-ballon (`model-043`), arrêté avant tout résultat ; la voiture hamburger (`model-011`), écartée avant lancement parce qu'elle reproduit des personnages protégés.

## Reproduire

Conteneurs : `docker build -t brickagent moteur/brickagent`, puis ajout de `@openai/codex` ou `@anthropic-ai/claude-code` avec npm. La consigne vient de `scripts/prompt.py "<sujet>" --split model` (tortue) ou `--split set` (autres).

```bash
codex exec -m gpt-6.3-astra -c model_reasoning_effort=high -c web_search=disabled \
  --dangerously-bypass-approvals-and-sandbox "$(cat prompt.txt)"      # dans le conteneur

claude -p --model claude-opus-5-6 --effort high --dangerously-skip-permissions \
  --strict-mcp-config --disallowedTools "WebSearch,WebFetch" < prompt.txt   # dans le conteneur
```

Modèles, journaux et rendus complets : `data/comparaison/` sur le serveur, hors dépôt, avec les scripts `lancer.sh` et `enchainer.sh`.
Pièces LDraw (CC BY 4.0), points d'accroche LDCad Shadow Library (CC BY-SA 4.0).

## Prochaine étape

Départager par un vote à l'aveugle ou par le juge Gemma ; corriger `buildcheck` (sol = plus grand bloc, charnières, rotules, vitres dans leur cadre) dans une pull request relue, puis le relancer sur ces 8 modèles.
