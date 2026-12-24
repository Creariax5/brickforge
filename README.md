# Brick Forge — prototype

Photo → concept Gemini → vues → modèle en briques (`.ldr`).
Cahier des charges : `docs/cahier-des-charges-photo-to-brick.md`.

## Structure (monorepo)
| Dossier | Paquet | Rôle |
|---|---|---|
| `apps/lab/` | `lab` | Brick Forge Lab : cahier de recherche, annotation, bac à sable |
| `apps/calibrage/` | `calibrage` | calibrage du juge en ligne (calibrage.claudeforge.app), déployé par `deploy/calibrage/` |
| `apps/site/` | (Astro) | site de vente BuilDat, déployé à la main par `deploy/site/` |
| `apps/atelier/` | `atelier` | serveur MCP : Claude conçoit pièce par pièce, vérifié par le moteur |
| `projets/copilote/` | `copilote` | modèle qui apprend où accrocher la pièce suivante (notes 26 à 30) |
| `projets/designs/` | `designs` | premières conceptions pièce par pièce (tortue, chèvres) |
| `moteur/brickforge/` | `brickforge` | bibliothèque commune : LDraw, OMR, `buildcheck`, rendus, pipeline photo |
| `moteur/brickagent/` | `brickagent` | fork MIT de BrickAgent (BrickBench) : construction en Python, connecteurs BrickNet, gravité ; `pip install -e moteur/brickagent`, puis `source scripts/brickagent_env.sh` |
| `projets/banc/` | `banc` | banc d'essai : `banc.evaluer` (deux contrôleurs) et `banc.rendre` (rendu BrickAgent de tout .ldr/.mpd) |
| `research/` | | cahier de recherche (notes et figures) |
| `docs/`, `scripts/`, `imgs/`, `creations/` | | cahiers des charges, scripts, sujets, modèles du bac à sable |

Les données (`data/`) restent hors dépôt, à la racine.

## Installation
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .      # rend importables brickforge, lab, calibrage, atelier, copilote, designs, banc
```
Le premier lancement télécharge le modèle de détourage rembg (~180 Mo, dans `~/.rembg`).

## Données
Un dossier par sujet dans `imgs/`, avec des fichiers nommés par vue :
`concept`, `dessus`, `profil`, `face`, `dos`, `dessous` (`.jpeg`/`.jpg`/`.png`).
Minimum pour le pipeline : `dessus`, `profil`, `face`.
Conventions : dessus et dessous tête vers le haut de l'image, profil tête à droite
(sinon `--profil-tete gauche`), face = le sujet regarde l'objectif.

## Commandes
```
# Grille de tenons sur une vue de dessus (+ image de contrôle dans out/)
.venv/bin/python -m brickforge.grid imgs/lego_tortue/dessus.jpeg

# Pipeline complet : .ldr, nomenclature CSV, aperçus PNG, résumé JSON dans out/
.venv/bin/python -m brickforge.pipeline imgs/lego_tortue
```

## Brick Forge Lab (app locale)
```
.venv/bin/python -m lab.server      # puis http://127.0.0.1:8000
```
- **Annoter** : vérité terrain de la vue de dessus (`imgs/<sujet>/gt_dessus.json`), créée à partir d'un
  lancement puis corrigée pièce par pièce (référence, type, taille, couleur, sens ; fusion, suppression, dessin).
- **Mesures** : rappel, précision, F1, bonne référence / couleur / taille / sens, liste des erreurs cliquable.
- **Historique** : tous les lancements (`out/runs/<sujet>/<id>/`) et l'évolution des scores.
- **Modèle 3D** et **Vues**.
- Lancements en tâche de fond : MobileSAM sur ce PC (mémoire limitée à 3 Go) ou SAM complet sur le
  Mac Studio (adresse dans `.brickforge.local`, non versionné : `BRICKFORGE_REMOTE=utilisateur@hôte` ; clé SSH, dossier `~/brickforge`).

## L'Atelier (outils MCP pour que Claude conçoive en LEGO)
Cahier des charges : `docs/cahier-des-charges-atelier.md`. Le serveur MCP est déclaré dans `.mcp.json` : Claude Code le
propose au lancement dans ce dossier (accepter « brickforge-atelier »). Claude pose des pièces en coordonnées de grille
(tenons / plates) ou en accrochant une pièce sur un point libre (« p17.M3 »), et chaque modification est vérifiée par le
moteur réel (rien ne vole, aucune collision). Les modèles sont dans `data/atelier/<nom>/` (versions, journal) et se
suivent en direct dans l'app, onglet Bac à sable.
```
.venv/bin/python -m atelier.server      # serveur MCP (stdio), lancé par Claude Code
.venv/bin/python -m atelier.selftest    # auto-test
.venv/bin/python -m atelier.catalog --build   # reconstruit l'index des pièces (LDraw + Rebrickable)
.venv/bin/python -m atelier.priors.brickheadz --build   # index des 101 BrickHeadz (modules, squelettes)
```

## Modules du pipeline photo (`moteur/brickforge/`)
| Module | Rôle |
|---|---|
| `grid.py` | détourage (rembg), détection des tenons, grilles locales par sous-ensemble |
| `views.py` | chargement des vues, correction d'éclairage pour les couleurs |
| `voxels.py` | enveloppe visuelle dessus × profil × face, couleurs par vue, regroupement k-means |
| `colors.py` | palette LDraw, couleur la plus proche |
| `bricks.py` | pavage glouton des couches en plaques, joints croisés |
| `ldraw.py` | export `.ldr` et nomenclature |
| `render.py` | aperçus isométrique et vue de dessus |

## Cahier de recherche (app)
L'accueil de l'app (http://127.0.0.1:8000) est un cahier de recherche. Pour ajouter une recherche,
créer `research/notes/NN-titre.md` avec un en-tête :
```
---
title: …
date: AAAA-MM-JJ                       (date de création)
authors: Prénom Nom, Claude (Anthropic)
status: en cours | terminé | écarté | archivé
summary: une phrase
cover: /research/assets/NN-cover.jpg    (toujours une image de présentation)
tags: …
metrics: Libellé=valeur ; Autre=valeur
live: training | compare            (optionnel : suivi en direct intégré)
subject: lego_tortue                (pour live: compare)
---
```
Elle apparaît dans la navigation et sur l'accueil sans toucher au code. Images dans `research/assets/`.
Routes : `#/`, `#/note/<id>`, `#/sujet/<nom>/<modele|comparer|vues|annoter|mesures|historique>`.
