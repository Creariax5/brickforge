---
title: "Dataset BrickNet : réception, vérification et compatibilité avec Brick Forge"
date: 2026-12-07
authors: Florian DEMARTINI, Gemini (Google DeepMind)
status: terminé
summary: "Accès obtenu au dataset BrickNet (320 808 graphes humains, 40,5 M de pièces, 130 M d'arêtes, 336 k légendes, 5,9 M chemins SFT) : 100 % des pièces existent dans notre LDraw local, 98,7 % des occurrences de pt sont déjà dans notre vocabulaire Copilote, et le contrôle croisé sur les 512 modèles de val montre un accord de 98,4 % en collision (96 % en validation complète sur les modèles 100 % tenons). Le jeu contient aussi 1 023 BrickHeadz légendés dans sft et 1 094 candidats ≥4× 22885 (60–260 pièces) dans pt : 16 à 45 fois notre corpus OMR."
cover: /research/assets/35-exemples.png
tags: BrickNet, données, copilote spatial, BrickHeadz, buildcheck, LDraw, compatibilité
metrics: graphes = 321 320 (253 623 pt · 67 185 sft · 512 val) ; pièces totales = 40,56 M ; couverture vocabulaire Copilote = 98,7 % (pt) ; LDraw local = 100,0 % ; accord buildcheck vs PyBullet sur val 100 % tenons = 96,0 % vs 98,9 % ; BrickHeadz = 1 023 légendés (sft) + 1 094 candidats 60–260p (pt)
---

## Objectif
Suite à la demande d'accès déposée le 4 décembre (note 30), l'auteur de BrickNet (P. Kulits) nous a transmis l'accès au dataset traité (documentation publique : [DATA.md](https://github.com/kulits/BrickNet/blob/master/DATA.md)). On télécharge les fichiers clés hors dépôt (`data/bricknet/`), on vérifie leur intégrité par rapport à `DATA.md`, on mesure leur compatibilité réelle avec notre chaîne Brick Forge (`buildcheck`, vocabulaire du Copilote, LDraw local) et on recense ce qu'ils apportent pour nos deux objectifs (BrickHeadz et objets généraux).

> **Licence et confidentialité.** Le dataset BrickNet est soumis à un accès académique sans redistribution : tous les fichiers restent exclusivement en local dans `data/bricknet/` (ignoré par Git). Aucune donnée brute, légende ou lien privé n'est repris dans le dépôt ; cette note ne publie que des statistiques agrégées et une planche d'aperçus réduits.

## Exemples visuels du dataset

![Exemples de modèles BrickNet](/research/assets/35-exemples.png)

Huit graphes tirés de `val`, `sft` et `pt`, décodés par `bricknet.graph_to_ldr` et rendus avec `bricknet-render` (Blender Cycles) : on y retrouve toute la variété des constructions humaines (figurine, BrickHeadz, vaisseau avec pilote minifig, pick-up, animal SNOT, bâtiment pastel, sculpture `> 100` pièces et wagon ferroviaire de `275` pièces).

*Point technique observé au rendu* : `bricknet.decode_graph` ancre la pièce n° 0 à l'identité — si cette première pièce est une brique SNOT posée sur le côté, le modèle décodé sort couché sur le flanc (à réorienter selon l'axe vertical majoritaire des tenons avant tout rendu automatique ou entraînement dépendant de la gravité).

## Ce qui a été téléchargé et vérifié

| Fichier (local `data/bricknet/`) | Taille `.xz` | Décompressé | Contenu vérifié | Conforme à `DATA.md` |
|---|---:|---:|---|:-:|
| `val.npz.xz` → `val.npz` | 152 Ko | 1,7 Mo | **512** graphes, **13 397** pièces, **32 547** arêtes (chargé en `0,026 s`) | ✅ exact |
| `sft.npz.xz` → `sft.npz` | 18 Mo | 212 Mo | **67 185** graphes, **1 774 387** pièces, **4 124 165** arêtes (`0,21 s`) | ✅ exact |
| `pt.npz.xz` → `pt.npz` | 596 Mo | 6,2 Go | **253 623** graphes, **38 775 582** pièces, **125 816 010** arêtes (`8,0 s`) | ✅ exact |
| `captions_val.jsonl.xz` | 24 Ko | — | **512** légendes (`1` par modèle, médiane `31` mots) | ✅ exact |
| `captions_sft.jsonl.xz` | 20 Mo | — | **335 925** légendes (`5` styles par modèle, médiane `52` mots) | ✅ exact |
| `paths_val.jsonl.xz` | 5,2 Mo | — | **45 516** chemins pré-échantillonnés (`100,0 %` `complete_npz`) | ✅ exact |
| `paths_sft.jsonl.xz` | 710 Mo | — | **5 912 934** chemins (`100,0 %` `complete_npz`, scanné en `42,8 s`) | ✅ exact |

*Non téléchargé pour l'instant* : `paths_pt.jsonl.xz` (`11,15 Go`, `32,57 M` de séquences texte) — inutile tant qu'on travaille depuis les graphes `pt.npz` ou qu'on ne pré-entraîne pas un LLM texte, mais téléchargeable au besoin. Les maillages de collision (`cvx`, `14 464` pièces) et de rendu (`glb`, `21 172` pièces) étaient déjà en place dans `data/bricknet_data/`.

## Structure et saut d'échelle

![Vue d'ensemble et saut d'échelle](/research/assets/35-vue-ensemble.png)

| Split | Modèles | Pièces / modèle (min · méd · moy · p90 · max) | Pièces uniques (sur 14 583) | Arêtes / pièce | ≤ 10 p. | 11–100 p. | > 100 p. |
|---|---:|---|---:|---:|---:|---:|---:|
| `val` | 512 | 4 · 18 · 26,2 · 57 · 100 | 1 140 | 2,43 | 162 (31,6 %) | 350 (68,4 %) | 0 |
| `sft` | 67 185 | 4 · 17 · 26,4 · 64 · 100 | 6 457 | 2,32 | 22 830 (34,0 %) | 44 355 (66,0 %) | 0 |
| `pt` | 253 623 | 2 · 10 · 152,9 · 290 · 131 632 | 9 406 | 3,24 | 128 022 (50,5 %) | 65 911 (26,0 %) | **59 690 (23,5 %)** |

Trois observations immédiates :
1. **Un saut de ×186 en modèles humains** par rapport à notre jeu d'entraînement OMR (`1 722` modèles en note 34), avec de vraies pièces LEGO diversifiées (`9 406` types utilisés dans `pt`), à l'opposé de ProcBrick (briques basiques aléatoires).
2. **`sft` et `val` sont strictement bornés à 100 pièces**, ce qui exclut les gros modèles et une bonne part des BrickHeadz complets (`110–180` pièces).
3. **Attention au filtrage de `pt`** : la moitié exacte de `pt` (`128 022` modèles, `50,5 %`) fait **10 pièces ou moins** (minifigurines, accessoires, sous-ensembles). En contrepartie, `pt` renferme **`59 690` modèles de plus de 100 pièces** (`35 197` de 101–300 p., `17 201` de 301–1 000 p., `7 292` au-delà de 1 000 p.). Tout entraînement Copilote sur `pt` devra filtrer ou pondérer par taille.

## Compatibilité avec Brick Forge et contrôle croisé sur `val`

![Compatibilité BrickForge et contrôle croisé sur val](/research/assets/35-compatibilite-physique.png)

### Vocabulaire et types d'accroches
- **LDraw local (`data/ldraw/parts`, `24 985` pièces)** : **`100,0 %`** des occurrences de pièces dans `val`, `sft` et `pt` existent déjà localement (les `14 583` pièces du catalogue BrickNet sont toutes couvertes).
- **Vocabulaire Copilote actuel (`data/copilote/jeu2/vocab.json`, `5 073` pièces OMR)** : il couvre déjà **`98,69 %`** des `38,8 M` d'occurrences de `pt`, **`97,51 %`** de `sft` et **`96,62 %`** de `val`. Au niveau des modèles entiers, **`71,96 %`** des graphes de `pt` (`182 495` modèles) et **`73,13 %`** de `sft` (`49 135` modèles) n'utilisent **aucune pièce hors vocabulaire**.
- **Familles d'arêtes dans `pt` (`125,8 M`)** : **`92,1 %` tenons (`stud`)**, `7,0 %` axes/clips (`axle`), `0,6 %` charnières (`hinge`), `0,2 %` fixes (`fixed`), `0,07 %` rotules (`ball`). Dans `sft` : `89,9 %` `stud`, `6,3 %` `axle`, `1,8 %` `fixed`, `1,8 %` `hinge`, `0,2 %` `ball`.

### Test de bout en bout sur `val` (`n = 512`) et `paths_val`
- **Chemins texte (`paths_val.jsonl.xz`, 100 premiers chemins)** : `bricknet.parse_sample` = **100 / 100** sans erreur, et `bricknet.score_text(..., collision=True)` = **100 / 100** complets sans aucune collision (en `0,2 s`).
- **Décodage des graphes (`val.npz`, `n = 512`)** : `bricknet.decode_graph` réussit sur **512 / 512 (100 %)**.
- **Contrôle physique croisé `bricknet.collision` (PyBullet) vs notre `buildcheck.check` (`81,7 s` pour les 512 modèles)** :

| Sous-ensemble de `val` | Modèles | `bricknet` 0 collision | `buildcheck` 0 collision | `buildcheck` 0 flottante (`ok`) | Lecture |
|---|---:|---:|---:|---:|---|
| **Tous les modèles** | 512 | **504 (98,4 %)** | **504 (98,4 %)** | 391 (76,4 %) | `113` `float_only`, `8` `coll+float`, `0` `no_snap` ; `3` colliders `.cvx.obj` absents côté BrickNet (`41334`, `58135c01`, `57274`) |
| **100 % tenons (`stud` seul)** | 175 | **173 (98,9 %)** | — | **168 (96,0 %)** | Quasi-accord total dès qu'il n'y a que des tenons |

Ce croisement tranche une question importante du plan Note 33 : **sur les collisions, `buildcheck` et BrickNet sont au même niveau (`98,4 %` chacun)**, et **sur les assemblages 100 % tenons, ils s'accordent à `96–99 %`**. Les `117` cas acceptés par BrickNet mais rejetés en `floating` par `buildcheck` viennent presque entièrement des `337` modèles de `val` qui utilisent des articulations hors-tenons (mains/bras de minifigurines en `hinge`/`fixed`, axes Technic `axle`, rotules `ball`), que notre moteur de tenons/LDCad ne relie pas encore toutes.

## Contenu : vraies pièces et mine d'or BrickHeadz

![Top pièces de pt et thèmes des légendes](/research/assets/35-top-pieces-themes.png)

- **Distribution réelle des pièces** : le top 12 de `pt` est dominé par les plaques (`3024` `4,68 %`, `3023b` `4,37 %`, `6141` `2,55 %`), les briques (`3004`, `3005`), les tuiles lisses (`3069b`, `3070b`, `3068b`, `98138`), le pin Technic `2780` (`1,56 %`) et la pente `54200` (`1,30 %`) — exactement la distribution utile à nos constructions (et sans l'écart de domaine qui a pénalisé ProcBrick en note 34).
- **Légendes `sft`** : chaque modèle dispose de `5` légendes de styles variés (description courte ~40 mots, description structurée ~100–135 mots, description fonctionnelle). Sur la première légende (comparable à la légende unique de `val`), les véhicules (`26,1 %`), Technic (`16,7 %`), minifigs (`10,9 %`), personnages (`9,4 %`), bâtiments (`8,2 %`) et vaisseaux (`7,6 %`) dominent.
- **Mine d'or BrickHeadz (Objectif 1)** :
  - Dans `sft` (`≤ 100` pièces) : **`1 023` modèles** mentionnent explicitement `BrickHeadz` dans au moins une de leurs 5 légendes (contre **65** dans notre OMR d'entraînement, soit **×16**).
  - Dans `pt` (modèles de toutes tailles, donc les vrais BrickHeadz complets `100–200` pièces) : **`5 565` modèles** utilisent la brique SNOT signature `22885` (1×2×1⅔ à 4 tenons latéraux), dont **`2 947` avec au moins 4× `22885`** (le noyau standard de tête BrickHeadz) et **`1 094` modèles** à la fois `≥ 4× 22885` et de taille BrickHeadz (`60–260` pièces). Sur `sft`, le critère `≥ 4× 22885` a déjà `56,2 %` de précision vis-à-vis du seul mot-clé `BrickHeadz` dans les légendes (beaucoup de BrickHeadz étant décrits comme « blocky stylized character » sans le nom de la gamme).

## Ce qui ne marche pas / limites à anticiper
- **Pas de redistribution** : les données et poids entraînés uniquement dessus ne doivent pas être publiés librement sans vérifier les conditions d'usage académique.
- **Moitié de `pt` en micro-ensembles (`≤ 10` pièces)** : il faudra filtrer (`≥ 20` ou `≥ 30` pièces) avant de convertir en exemples pour le Copilote.
- **Arêtes non-tenons (`8–10 %`)** : notre convertisseur Copilote (`projets/copilote/procbrick_conv.py`) et `buildcheck` ne couvrent pleinement que les tenons (`stud`) ; convertir directement les graphes `stud`-only (ou les sous-composantes tenons) donne déjà des dizaines de millions d'accroches propres.
- **3 pièces de `val` sans collider `.cvx.obj`** (`41334`, `58135c01`, `57274`) dans notre cache `data/bricknet_data/cvx/`.

## Ce qu'on retient et prochaine étape
1. **Remplacer ProcBrick par BrickNet (`pt` + `sft`) pour le Copilote Spatial** : on dispose maintenant de **320 808 vrais modèles humains** dont `98,7 %` des pièces sont déjà dans notre vocabulaire. Après correction du bug de sauvegarde (`dernier.pt`) dans `projets/copilote/variantes.py` et régénération de `quart.json` (note 34), convertir `pt` (filtré `≥ 20` pièces) + `sft` dans notre format d'accroches devient le meilleur levier de la série 5.
2. **Spécialisation BrickHeadz à grande échelle** : la note 34 a montré `+11,4` points sur BrickHeadz avec seulement `65` modèles OMR. Avec les **`1 023` BrickHeadz légendés de `sft`** + les **`~1 094` candidats `≥ 4× 22885` (60–260 pièces) de `pt`**, on peut entraîner un copilote ou un fine-tuning BrickHeadz sur **~2 000 figurines humaines** (×30).
3. **Pour BrickAgent / Note 33** : les `67 185` paires `(légende, graphe)` de `sft` (et leurs `5,9 M` de chemins sans collision) fournissent une base prête à l'emploi pour le retrieval d'exemples ou le fine-tuning d'un modèle spécialisé (plans 3–5 de la note 33), et `val` (`512` modèles) donne un banc de test commun directement comparable à l'article BrickNet.
