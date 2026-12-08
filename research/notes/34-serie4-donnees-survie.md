---
title: "Copilote spatial : série 4, données élargies, survie et deux bugs qui faussent ProcBrick"
date: 2026-12-07
authors: Florian DEMARTINI, Claude (Anthropic), Gemini (Google DeepMind)
status: terminé
summary: "Série 4 du week-end (46 h, 27 entraînements, 17M à 92M) : deux bugs (checkpoint ProcBrick/BrickHeadz figé sur la perte OMR dès 2k-4k pas, et rotation quart.json inversée avant audit) rendent le pré-entraînement ProcBrick non concluant ; en revanche, le pointeur sur les vrais points est écarté (-1,2 à -2,3 pts), l'affinage BrickHeadz bondit de +11,4 pts (47,3 % top 5) même stoppé à 500 pas, et la survie montre que les collisions bloquent à 4 pièces en libre contre 97 % à 100 pièces avec buildcheck."
cover: /research/assets/34-classement.png
tags: copilote spatial, ProcBrick, données, passage à l'échelle, survie, collisions, BrickHeadz, post-mortem
metrics: entraînements = 27 (46 h Mac Studio) ; référence top 5 = 27,6 % (d0_omr_g0) ; meilleur top 10 = 36,4 % (d7b 42M sans PB) ; affinage BrickHeadz = +11,4 pts (47,3 % top 5) ; survie libre = 4 pièces (médiane) vs 97 pièces avec buildcheck
---

## Objectif
La note 28 a montré que l'architecture plafonne vers 27 % de top 5 sur 3 000 questions du test et a fixé la base (`r3_32`, 32 voisines, 17,2 M de paramètres). La série 4 teste les leviers annoncés sur un week-end complet sur le Mac Studio (`scripts/serie4_weekend.sh`) :
1. **Données élargies** : mélange intra-étape OMR (`2,29 M` questions), sous-modèles autonomes (`1,25 M` questions), et pré-entraînement sur **100 000 modèles ProcBrick** (`7,62 M` questions, présentés en note 30).
2. **Pointeur sur les vrais points de la porteuse** (`s4_pts`) pour attaquer le verrou `son_point` / `rotation`.
3. **Passage à l'échelle** : 17 M → 42 M (`s4_moyen`) → 92 M (`s4_gros`).
4. **Spécialisation BrickHeadz** (`65` modèles d'entraînement, `45 090` questions) sur le champion de fin de semaine.
5. **Mesure de survie / collisions** en génération libre vs guidée par `buildcheck` (`n = 30` constructions, cible 100 pièces).

## Protocole
- **Exécution** : du vendredi 4 décembre 2026 (16h37) au dimanche 6 décembre 2026 (14h49), soit **46 h** sans crash sur Mac Studio (MPS), dans `~/brickforge-copilote`.
- **Phase 0 (données)** :
  - OMR augmenté : `1 722` modèles d'entraînement → `2 292 373` questions intra-étapes (`k_perm = 4`), `17 710` sous-modèles → `1 254 268` questions (`k_perm = 2`), et `65` BrickHeadz → `45 090` questions (`16,8 s`).
  - Conversion ProcBrick : `100 000` modèles → `7 623 323` questions (`taux de garde = 77,1 %`, `77` erreurs, `3,57 Go`, `8 min`).
- **Mesure principale** : même protocole apparié que la note 28 — **3 000 questions du test OMR** (dont `402` questions BrickHeadz sur `11` sets), pièce imposée, bootstrap à 95 % **par set** contre `d0_omr_g0`.
- **Mesure de survie** : `30` amorces de test, génération jusqu'à `100` pièces avec `32` candidats par pas, en trois modes : `libre_ns` (arrêt à la 1ʳᵉ erreur : collision, point absent ou pièce non reliée), `libre_ns_points` (masquage des points inexistants), et `buildcheck` (filtrage des collisions et retours arrière avec notre moteur physique).

## Classement global (3 000 questions)

![Classement série 4](/research/assets/34-classement.png)

### Modèles sans pré-entraînement ProcBrick (`lr = 3e-4`)

| Modèle | Params | Pas sauvé / total | Perte val | Top 1 | **Top 5** | Top 10 | Complète top 5 | BrickHeadz top 5 | Écart top 5 vs `d0_omr_g0` [IC 95 %] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `d0_omr_g0` (réf. OMR) | 17,2 M | 14,0k / 15,3k | 1,188 | 12,3 % | **27,6 %** | 35,5 % | **14,9 %** | 44,5 % | — |
| `d0_omr_g1` (graine 1) | 17,2 M | 14,0k / 15,4k | 1,190 | **12,4 %** | **27,3 %** | 35,4 % | **14,9 %** | 43,5 % | -0,2 [-1,8 ; +0,9] |
| `d1_etapes_g0` | 17,2 M | 15,4k / 15,4k | 1,193 | 11,2 % | **26,8 %** | 35,2 % | 12,9 % | 41,5 % | -0,8 [-2,3 ; +0,4] |
| `d1_etapes_g1` | 17,2 M | 15,0k / 15,3k | 1,185 | 11,4 % | **26,0 %** | 33,8 % | 13,0 % | 42,3 % | -1,6 [-3,1 ; -0,3] |
| `d2_aug_g0` (étapes + sous) | 17,2 M | 15,4k / 15,4k | **1,178** | 11,4 % | **26,9 %** | 34,3 % | 14,2 % | 42,8 % | -0,7 [-2,1 ; +0,3] |
| `d2_aug_g1` (étapes + sous) | 17,2 M | 15,0k / 15,3k | 1,187 | 11,4 % | **26,5 %** | 34,9 % | 13,1 % | 42,5 % | -1,0 [-2,7 ; +0,4] |
| `d7b_moyen_omr_seul` (42M) | 42,0 M | 15,5k / 15,5k | 1,185 | 12,0 % | **27,3 %** | **36,4 %** | 13,4 % | 45,0 % | -0,3 [-1,6 ; +0,7] |
| `d5_pts_aug_g0` (`s4_pts`) | 17,7 M | 14,0k / 14,3k | 1,218 | 10,6 % | **24,6 %** | 31,9 % | 12,5 % | 35,6 % | -3,0 [-5,6 ; -1,3] |
| `d5_pts_aug_g1` (`s4_pts`) | 17,7 M | 14,4k / 14,4k | 1,184 | 11,4 % | **25,3 %** | 33,2 % | 13,3 % | 39,1 % | -2,2 [-4,2 ; -0,9] |

### Modèles initialisés depuis ProcBrick (biaisés par le bug de sauvegarde) et spécialisation BrickHeadz

| Modèle | Params | Pas sauvé / total | Perte val | Top 1 | **Top 5** | Top 10 | Complète top 5 | BrickHeadz top 5 | Écart top 5 vs `d0_omr_g0` [IC 95 %] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `d3_pb_omr_g0` | 17,2 M | 15,0k / 15,4k | 1,200 | 11,5 % | **25,8 %** | 33,5 % | 14,2 % | 37,8 % | -1,7 [-3,3 ; -0,4] |
| `d3_pb_omr_g1` | 17,2 M | 15,4k / 15,4k | 1,199 | 11,2 % | **25,4 %** | 33,6 % | 13,5 % | 35,8 % | -2,2 [-4,2 ; -0,7] |
| `d4_pb_aug_g0` | 17,2 M | 15,4k / 15,4k | 1,217 | 10,3 % | **24,3 %** | 32,1 % | 11,8 % | 38,6 % | -3,3 [-5,3 ; -1,9] |
| `d4_pb_aug_g1` | 17,2 M | 15,0k / 15,4k | 1,218 | 10,2 % | **24,4 %** | 32,4 % | 11,7 % | 39,1 % | -3,1 [-5,1 ; -1,8] |
| `d6_pb_pts_aug_g0` | 17,7 M | 14,0k / 14,3k | 1,213 | 10,6 % | **23,8 %** | 32,1 % | 11,8 % | 34,3 % | -3,8 [-6,4 ; -1,9] |
| `d6_pb_pts_aug_g1` | 17,7 M | 13,0k / 14,3k | 1,212 | 10,0 % | **24,4 %** | 32,0 % | 11,8 % | 35,3 % | -3,1 [-5,4 ; -1,6] |
| `d9_base_long_aug` (2h) | 17,2 M | 18,0k / 46,1k | 1,208 | 11,5 % | **25,8 %** | 34,5 % | 12,4 % | 41,3 % | -1,7 [-3,3 ; -0,6] |
| `d7_moyen_aug_g0` (42M) | 42,0 M | 15,5k / 15,5k | 1,212 | 10,7 % | **24,9 %** | 33,5 % | 12,2 % | 38,6 % | -2,7 [-4,6 ; -1,4] |
| `d7_moyen_aug_g1` (42M) | 42,0 M | 15,5k / 15,5k | 1,212 | 10,5 % | **24,6 %** | 33,1 % | 11,8 % | 38,1 % | -3,0 [-4,8 ; -1,8] |
| `d8_gros_aug` (92M, 3h) | 91,7 M | 30,0k / 30,2k | 1,214 | 11,5 % | **25,6 %** | 33,9 % | 13,4 % | 38,3 % | -2,0 [-3,8 ; -0,5] |
| `d10_champion_aug` (43M pts) | 42,8 M | 12,0k / 39,5k | 1,217 | 10,3 % | **24,7 %** | 32,5 % | 13,1 % | 35,8 % | -2,8 [-5,1 ; -1,2] |
| `d11_champion_bh` (BH) | 42,8 M | 0,5k / 3,3k | 1,331 | 9,9 % | **23,2 %** | 30,8 % | 11,7 % | **47,3 %** | -4,4 [-6,4 ; -3,0] |

## Ce qui n'a pas marché : deux bugs expérimentaux découverts à l'analyse

![Bug de sauvegarde ProcBrick et gain BrickHeadz](/research/assets/34-bug-procbrick.png)

### 1. Bug de sauvegarde pendant ProcBrick et BrickHeadz (~22 h de calcul jetées)
`variantes_s4.py` évalue la perte de validation uniquement sur `val.npy` (OMR global) et ne réécrit `modele.pt` que si cette perte baisse.

| Pré-entraînement | Params | Pas sauvé (`modele.pt`) | Pas effectués | Part jetée | Val OMR au pas sauvé → fin |
|---|---:|---:|---:|---:|---|
| `pb_base_17m` (2 h) | 17,2 M | 3 000 (7,3 min) | 46 124 | **93,5 %** | 2,395 → 3,121 |
| `pb_pts_17m` (2 h) | 17,7 M | 4 000 (10,4 min) | 42 904 | **90,7 %** | 2,291 → 2,533 |
| `pb_base_long` (4 h) | 17,2 M | 3 000 (7,3 min) | 92 105 | **96,7 %** | 2,420 → 3,016 |
| `pb_moyen_42m` (4 h) | 42,0 M | 3 000 (16,3 min) | 41 300 | **92,7 %** | 2,435 → 2,781 |
| `pb_gros_90m` (6 h) | 91,7 M | 3 000 (16,8 min) | 60 353 | **95,0 %** | 2,477 → 3,012 |
| `pb_champion` (6 h) | 42,8 M | 2 000 (11,4 min) | 59 155 | **96,6 %** | 2,340 → 3,416 (pic à 24,9 au pas 45k) |

Pendant tout le pré-entraînement, la perte sur ProcBrick continuait de baisser (`4,01 → 1,39`), mais la distribution des pièces ProcBrick (briques de base) s'éloigne de l'OMR (Technic, pièces spéciales), si bien que la perte val OMR remontait dès 7–17 min. Tous les affinages (`d3`, `d4`, `d6`, `d7`, `d8`, `d9`, `d10`) sont donc partis d'un checkpoint quasi-vierge, mais avec un taux d'apprentissage divisé par deux (`1.5e-4` ou `1e-4` au lieu de `3e-4`).

La comparaison directe à 42 M le confirme : **`d7b_moyen_omr_seul` (sans ProcBrick, `lr = 3e-4`) bat `d7_moyen_aug_g0` de +2,4 points [+1,1 ; +3,9]** (`27,3 %` contre `24,9 %`). **Conclusion honnête : le pré-entraînement ProcBrick n'est pas encore évalué.**

Le même bug a frappé `d11_champion_bh` : en se spécialisant sur les 65 BrickHeadz, sa perte val OMR globale est montée de `1,33` (pas 500) à `2,26` (pas 3 285), figeant `modele.pt` au bout de **2,9 min**.

### 2. Bug de rotation `quart.json` (corrigé depuis dans l'audit)
La série 4 a tourné sur l'ancien jeu `data/copilote/jeu2/quart.json`, avant le correctif d'audit du 6 décembre dans `projets/copilote/jeu.py` : `tables_quart` tournait les orientations `O:...` à l'envers de `(X, Z)`. Les 75 % d'exemples augmentés par rotation à 90°/180°/270° portaient donc une cible d'orientation incohérente.

## Ce que la série 4 établit tout de même solidement

### 1. Spécialisation BrickHeadz : signal massif (+11,4 points)
Sur les **402 questions BrickHeadz** (11 sets du test), les seuls **500 pas (2,9 min)** sauvés de `d11_champion_bh` font passer le top 5 de **`35,8 %` (`d10_champion_aug`) à `47,3 %`** :
- Écart apparié `d11_champion_bh` vs `d10_champion_aug` sur BrickHeadz : **+11,4 points [+7,2 ; +16,2]**.
- `d11_champion_bh` devient le **meilleur modèle de toute la série sur BrickHeadz**, devant `d0_omr_g0` (`44,5 %`, `+2,7 [-0,5 ; +6,1]`) et `d7b_moyen_omr_seul` (`45,0 %`), alors qu'il partait d'une base 8,7 points plus basse — au prix attendu d'un recul sur les autres thèmes (Technic `19,0 % → 14,5 %`, City/Town `34,4 % → 27,1 %`).

### 2. Pointeur sur les vrais points (`s4_pts`) : écarté
À données, durée et `lr` strictement identiques, sans ProcBrick (`d5_pts_aug` vs `d2_aug`) :
- Graine 0 : `24,6 %` vs `26,9 %` → **-2,3 points [-4,1 ; -1,0]**.
- Graine 1 : `25,3 %` vs `26,5 %` → **-1,2 points [-2,6 ; -0,1]**.

Les deux graines perdent de manière significative, en particulier sur `rotation` (`51,5 %` vs `56,8 %`) et `son_point` (`39,7 %` vs `41,3 %`). La sélection automatique de `s4_moyen_pts` pour la Phase 3 tenait uniquement à un bruit sur l'échantillon de 1 000 questions (`d6` devant `d4` de `1,2` point sur 1 000 q, inversé à `24,1 %` contre `24,4 %` sur les 3 000 questions).

![Champs et thèmes](/research/assets/34-champs-themes.png)

### 3. Mélange intra-étape et passage à 42 M sans ProcBrick
- **Bruit entre graines** : `d0_omr_g1` vs `d0_omr_g0` = `-0,2 [-1,8 ; +0,9]` (`27,3 %` vs `27,6 %`), cohérent avec la note 28.
- **Mélange intra-étape (`d1`, `d2`) à 17 M** : baisse légère de `0,7 à 1,6` point en top 5 sur le test dans l'ordre officiel des notices, parce que la prédiction de `pièce` perd 2,3 points (`39,0 % → 36,7 %`), même si la `rotation` gagne +1,4 point (`55,4 % → 56,8 %`).
- **42 M sans ProcBrick (`d7b_moyen_omr_seul`)** : compense cet écart et atteint **`27,3 %` top 5** (`-0,3 [-1,6 ; +0,7]` vs `d0_omr_g0`, `+0,4 [-0,5 ; +1,4]` vs `d2_aug_g0`), le **meilleur top 10 de toute la série (`36,4 %`)** et la meilleure `rotation` (`57,8 %`).

### 4. Survie et collisions (`n = 30`, cible 100 pièces) : diagnostic net du goulot

![Survie et collisions](/research/assets/34-survie.png)

| Modèle | Libre : survie moy / méd | Libre : connexion moy (pts) | Libre : causes d'arrêt (coll / non rel. / pt abs. / fini) | `buildcheck` : survie moy / taux 100p | Certifiés / coll. finales | Rejets moy / rang moy |
|---|---:|---:|---|---:|---:|---:|
| **`d0_omr_g0`** (17M) | **9,6** / 4,0 | 73,6 (**86,0**) | 14 / 10 / 5 / **1** | 97,0 / **96,7 %** | 96,7 % / 1 | **62,5** / **0,66** |
| `d2_aug_g0` (17M) | 5,2 / 3,0 | 66,6 (66,6) | 14 / 10 / 6 / 0 | 94,6 / 93,3 % | **100 % / 0** | 92,7 / 0,99 |
| `d4_pb_aug_g0` (17M) | 5,5 / 4,5 | **81,2** (72,4) | 18 / 6 / 6 / 0 | 93,9 / 93,3 % | **100 % / 0** | 119,5 / 1,31 |
| `d6_pb_pts_aug_g0` (18M) | 5,9 / 4,5 | 75,3 (79,8) | 20 / 6 / 4 / 0 | 93,9 / 93,3 % | **100 % / 0** | 121,7 / 1,37 |
| **`d7_moyen_aug_g0`** (42M) | 4,9 / 4,0 | 76,9 (84,8) | 19 / 6 / 5 / 0 | **97,2** / **96,7 %** | **100 % / 0** | 123,1 / 1,26 |
| `d8_gros_aug` (92M) | 5,4 / 4,0 | 72,7 (79,4) | 15 / 11 / 4 / 0 | 94,0 / 93,3 % | 96,7 % / 1 | 89,5 / 0,96 |
| `d10_champion_aug` (43M) | 5,4 / 4,0 | 66,3 (65,1) | 15 / 8 / 7 / 0 | 91,1 / 90,0 % | 90,0 % / 10 | 95,5 / 1,23 |

Deux enseignements majeurs :
- **En génération libre**, le copilote sait déjà enchaîner des connexions valides sur **66 à 86 pièces en moyenne**, mais s'arrête en médiane dès **3 à 5 pièces** : **le goulot n°1 est la collision** (14 à 20 arrêts sur 30), pas la mécanique d'accroche.
- **Avec `buildcheck` dans la boucle**, la survie passe à **91–97 pièces** et **90–97 % atteignent 100 pièces**, dont 100 % certifiés sans collision ni flottante pour `d2`, `d4`, `d6`, `d7`. Sur `d0_omr_g0`, le moteur physique n'écarte que `62,5` candidats en moyenne sur une construction de 100 pièces et choisit au **rang moyen `0,66`** (la 1ʳᵉ ou 2ᵉ proposition du réseau est presque toujours montable).

## Ce qu'on retient

| Verdict | Piste |
|---|---|
| ✅ Garder | Base `s4_base` (`r3_32`), couplage avec `buildcheck` (97 % à 100 pièces, rang moyen 0,66), spécialisation BrickHeadz (+11,4 pts dès 500 pas) |
| ⏸ À re-tester proprement | Pré-entraînement ProcBrick, affinage BrickHeadz complet, et impact réel de l'augmentation une fois les deux bugs corrigés |
| ❌ Écarter | Pointeur sur les vrais points (`s4_pts`, -1,2 à -2,3 pts sur les deux graines) |

## Prochaine étape
Avant toute série 5 sur le Copilote Spatial :
1. **Corriger la sauvegarde dans `projets/copilote/variantes.py`** : toujours écrire `dernier.pt` en fin d'entraînement (ou choisir le checkpoint sur une validation du domaine courant lors d'un pré-entraînement / d'une spécialisation thématique).
2. **Régénérer `data/copilote/jeu2/quart.json` et `points.npz`** avec le correctif de rotation déjà fusionné dans `projets/copilote/jeu.py` (audit `074a1f7`).
3. **Relancer un test ciblé court** (sans la file de 46 h) : (a) `d0_omr` et `d7b` 42 M sur `quart.json` corrigé, (b) un seul pré-entraînement ProcBrick sauvé en `dernier.pt`, et (c) spécialisation BrickHeadz évaluée sur une validation BrickHeadz dédiée.
