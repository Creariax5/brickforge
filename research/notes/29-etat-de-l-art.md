---
title: "Copilote spatial : ce que la 3D, les LLM et les travaux LEGO récents peuvent nous apprendre"
date: 2026-12-04
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "État de l'art en trois volets (génération 3D, LLM, LEGO). Ils découpent en étapes simples, simplifient chaque sous-tâche et apprennent avec un vérificateur ; BrickNet (2026) fait presque notre approche sur 100 000 modèles LDraw. Candidats pour la série 4 : pointeur sur les vrais points de la porteuse, positions 3D relatives, mélange de l'ordre dans une étape."
cover: /research/assets/29-carte-idees.png
tags: copilote spatial, état de l'art, architecture, données, licences
metrics: références citées = 21, toutes ouvertes sur arXiv ou Hugging Face ; modèles OMR découpés en étapes = 1 439 / 1 536
---

## Objectif
Les modèles image vers 3D (Hunyuan3D, TRELLIS) découpent le travail en étapes simples. On regarde ce qui diverge entre eux, les LLM, les travaux LEGO récents et notre copilote, et ce qu'on peut reprendre **sans règle écrite à la main**.

## Méthode
- Trois recherches en parallèle : génération 3D, techniques des LLM, travaux LEGO avec les jeux de données et leurs licences.
- Chaque référence citée ici a été ouverte sur arXiv ou Hugging Face (titre et date contrôlés).
- Le placement des idées sur la carte est **une estimation**, pas une mesure. Seule la série 4 dira ce qui marche.

## L'idée principale : des étapes simples
![Étapes](/research/assets/29-etapes.png)

| | Eux (3D, LLM) | Nous aujourd'hui |
|---|---|---|
| Découpage | forme grossière → détail → texture | un seul coup : 8 champs à la fois |
| Vue d'ensemble | tout l'objet | 48 voisines, pas de plan |
| Sous-tâches | chaque sortie choisie parmi ce qui existe (pointeurs, faces qui pointent vers des sommets) | le pointeur pour la porteuse ✅, encore un vocabulaire pour l'accroche |
| Positions | relatives (RoPE, delta par rapport au précédent) | coordonnées dans le repère de la porteuse |
| Données rares | curation, rendus multiples, auto-entraînement filtré | un seul ordre par modèle |
| Professeur | vérificateur + préférences humaines (RLVR, DPO) | aucun à l'entraînement |

## Le plus proche de nous
| Travail | Ce qu'il fait | Pour nous |
|---|---|---|
| **BrickNet** (2026) [arXiv](https://arxiv.org/abs/2604.22984) | LM qui pose des pièces LDraw de milliers de types ; **100 000 modèles** dessinés par des humains ; structure décrite par les connexions, pas par la pose | Presque notre approche (porteuse + accroche). Point de comparaison direct ; leurs données : licence à vérifier |
| **BrickGPT** (2025) [arXiv](https://arxiv.org/abs/2505.05469) | LLM qui pose des briques sur une grille, retour en arrière si instable | Le retour en arrière guidé par buildcheck |
| **BriConstrain** (2026) [arXiv](https://arxiv.org/abs/2611.33135) | Restreint les probabilités aux accroches valides **avant** de tirer | Masquer les accroches impossibles au décodage |
| **LegoACE** (2025) [HF](https://huggingface.co/VAST-AI/LegoACE) | Image (DINOv2) ou texte (CLIP) → briques, autorégressif, MIT | Même schéma que notre copilote conditionné (SigLIP) |
| **PolyGen** (2020) [arXiv](https://arxiv.org/abs/2002.10880), **BPT** (2024) [arXiv](https://arxiv.org/abs/2411.07025) | Maillages token par token ; faces qui pointent vers des sommets ; zone puis point fin | Accroche en deux temps : zone de la porteuse, puis tenon |
| **DeepMesh** (2025) [arXiv](https://arxiv.org/abs/2503.15265) | Maillages autorégressifs + préférences (humains + mesures) | Nos votes de beauté + buildcheck comme préférences |

Autres lectures : [Break and Make / LTRON](https://arxiv.org/abs/2207.13738), [MEPNet](https://arxiv.org/abs/2207.12572), [TreeSBA](https://arxiv.org/abs/2407.15648), [Image2Lego](https://arxiv.org/abs/2108.08477), [BrickBench](https://arxiv.org/abs/2610.12452), [JARVIS](https://arxiv.org/abs/2610.27618), [Meshtron](https://arxiv.org/abs/2412.09548), [MeshAnything](https://arxiv.org/abs/2406.10163), [TRELLIS](https://arxiv.org/abs/2412.01506), [Hunyuan3D 2.0](https://arxiv.org/abs/2501.12202), [σ-GPT](https://arxiv.org/abs/2404.09562), [RoFormer](https://arxiv.org/abs/2104.09864), [GRPO](https://arxiv.org/abs/2402.03300), [ReST-EM](https://arxiv.org/abs/2312.06585).

## Ce qu'on peut reprendre
![Carte des idées](/research/assets/29-carte-idees.png)

## Données : plus de modèles, ou en créer
| Source | Droit de s'entraîner ? |
|---|---|
| OMR LDraw (ce qu'on utilise) | ✅ CC BY, avec attribution |
| Catalogue Rebrickable (sets, inventaires) | ✅ avec mention, d'après la page de téléchargement (à confirmer) |
| ProcBrick (BrickFlow) : 100 M modèles procéduraux | ✅ MIT, voir la note 30 |
| Données de BrickNet (320 808 modèles) | ⚠️ sur formulaire, recherche académique seulement (note 30) |
| StableText2Brick (BrickGPT) | ⚠️ MIT, mais sur une grille de 8 briques : peu utile |
| MOC Rebrickable, BrickLink Studio, Mecabricks | ❌ par défaut : droits des auteurs, pas de licence d'entraînement |

**Créer à partir de l'existant** (licence propre, l'OMR) :
- **Mélanger l'ordre à l'intérieur d'une étape** : 1 439 des 1 536 modèles de l'OMR sont découpés en étapes de notice ; dans une étape, l'ordre est arbitraire. On garde l'ordre officiel entre les étapes.
- Miroir gauche-droite, autre palette de couleurs, sous-ensembles (une tête, une jambe) comme modèles à part.
- Plus tard : garder les créations du copilote qui passent buildcheck **et** le juge de beauté.

## Ce qu'on retient
- **Simplifier chaque sous-tâche** est la leçon commune. Le pointeur (note 27) en était déjà un exemple ; l'accroche est la suivante.
- **BrickNet** montre que l'approche par connexions est la bonne à grande échelle ; il faut le lire en détail.
- **buildcheck seul ne suffit pas comme professeur** : il juge la solidité, pas la beauté. Il faut le juge appris sur les votes du calibrage (note 25), une fois mesuré contre les humains.
- **La diffusion** ne sert que pour un plan grossier ; pour les pièces, elle ramènerait à une grille.

## Prochaine étape
Candidats pour la série 4, à valider avant de coder :
1. Pointeur sur les vrais points de la porteuse (avec ou sans zone puis tenon).
2. Positions 3D relatives dans l'attention (RoPE 3D).
3. Mélange de l'ordre dans une étape.

Ensuite : masque des accroches invalides au décodage, lecture détaillée de BrickNet, puis le plan grossier et le professeur (buildcheck + juge).
