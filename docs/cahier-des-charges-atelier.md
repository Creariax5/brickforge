# Cahier des charges : l'Atelier Brick Forge (outils pour que Claude conçoive en LEGO)

> Version : 0.2, 01/12/2026 (questions ouvertes tranchées, voir §11)
> Auteurs : Florian DEMARTINI, Claude (Anthropic)
> Liens : `research/notes/18-objectifs.md` (direction), `research/notes/17-defi-costume.md` (le meilleur résultat, fait à la main), `CONTRIBUTING.md` (règles)

---

## 1. Pourquoi

La note 18 tire un constat. Le remplissage automatique de volume plafonne entre 79 et 86 %, avec un rendu « voxel ». Les meilleurs modèles, comme la tortue (note 03) et le défi costume (note 17), sont ceux où **Claude conçoit pièce par pièce**, guidé par l'image. Mais aujourd'hui, Claude le fait avec du code Python écrit à la main (`projets/designs/kit.py`, `moteur/brickforge/defi_costume.py`). Ce code est lent, fragile et coûteux en contexte.

Ce qui coûte à Claude aujourd'hui, d'après les notes 03, 07 et 17 :

| Difficulté | Exemple réel | Conséquence |
|---|---|---|
| **Calculer les positions à la main** : LDU, matrices 3 × 3, Y vers le bas, origine propre à chaque pièce | la frange posée un demi-tenon trop en avant, qui volait (note 17) | des erreurs trouvées tard, et des allers-retours |
| **Trouver la bonne pièce** : référence, dimensions, sens d'une pente, où sont ses tenons | il faut lire `ldlib.describe` ou la géométrie pour savoir où est le haut d'une pente | du temps perdu, et des pièces mal orientées |
| **Vérifier** : il faut relancer tout le script, puis `buildcheck` | le contrôle arrive à la fin, pas au moment de poser la pièce | on corrige à l'aveugle |
| **Voir le résultat** : le rendu et la comparaison avec l'image sont des scripts séparés | la raie des cheveux oubliée (note 17), vue seulement après coup par Florian | des défauts visibles non détectés |
| **Réutiliser le savoir des sets officiels** : squelette BrickHeadz, sous-ensembles OMR | il a fallu choisir Marty McFly et extraire son squelette à la main | un travail répété pour chaque nouveau modèle |
| **Lire l'image** : zoomer, identifier les pièces et les couleurs | les zooms de la note 17 sont faits un par un | lent, et pas tracé |

**But de l'Atelier** : donner à Claude des outils de haut niveau pour **poser, vérifier, voir et comparer** sans écrire de géométrie, afin que la conception pièce par pièce soit rapide, fiable et vérifiable. C'est aussi la condition pour automatiser la boucle de la note 18 (étapes 4 à 6).

## 2. Objectifs et non-objectifs

### Objectifs
- **A1. Poser sans calculer.** Claude raisonne en tenons, en plates et en points d'accroche (« cette tuile sur le tenon de face n° 2 de cette brique »), jamais en LDU ni en matrices.
- **A2. Contrôle immédiat.** Chaque modification renvoie tout de suite ce qu'elle change : pièce qui vole, collision, accroche réalisée. Le moteur réel (`buildcheck`) reste la seule autorité.
- **A3. Voir et comparer.** Des rendus sous plusieurs angles et une comparaison avec l'image (silhouette, contours, couleurs, carte des écarts), sur demande, en quelques secondes.
- **A4. Le savoir des sets officiels à portée de main.** Squelettes, modules par zone, sous-ensembles et techniques tirés des 101 BrickHeadz et des sets OMR, que l'on cherche et insère en une commande.
- **A5. Universel.** Rien de propre aux BrickHeadz n'est codé en dur. Les a priori sont des **paquets** que l'on branche : BrickHeadz pour l'objectif 1, sets OMR pour l'objectif 2.
- **A6. Traçable.** Chaque modèle a un historique des versions et des actions, que l'on peut rejouer. Il est visible en direct dans Brick Forge Lab et publiable dans une note.
- **A7. Économe en contexte.** Les réponses sont courtes et structurées, les images petites, et les détails seulement sur demande.

### Non-objectifs (V1)
- Remplacer Claude par un algorithme de placement : l'Atelier **outille** Claude, il ne conçoit pas à sa place. Les outils automatiques (remplissage, recherche du plus proche) restent des aides qu'il appelle.
- Une interface pour l'utilisateur final. L'utilisateur regarde le travail dans Brick Forge Lab.
- Les notices de montage complètes et l'achat des pièces (prévus en V3, voir §9).
- Les mécanismes (Technic mobile), la stabilité mécanique fine (efforts, solidité des accroches) au-delà de « rien ne vole, aucune collision ».

## 3. Utilisateurs

| Utilisateur | Usage |
|---|---|
| **Claude**, dans Claude Code (cas principal) | conçoit un modèle à partir d'une image, en conversation avec Florian |
| **Claude, en boucle automatique** (V2) | même travail sans humain : la boucle image → conception → contrôle → corrections |
| **Florian** | suit en direct dans Brick Forge Lab, commente, reprend une version |
| **Scripts de recherche** | mesurent les méthodes sur l'échantillon fixe (12 formes de la note 15) avec la même API |

## 4. Architecture

### 4.1 Forme retenue : un serveur MCP au-dessus d'une bibliothèque Python

```
Claude Code ──MCP (stdio)──▶ apps/atelier/server.py   (outils MCP : fins, documentés, réponses compactes)
                                   │
                                   ▼
                        apps/atelier/  (bibliothèque : Modèle, Catalogue, Pose, Contrôle, Vues, A priori)
                                   │  réutilise
                                   ▼
     buildcheck · connect · ldlib · compare · colors · views · skeleton · retrieve_edit · omr · blender_render · fill
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
         Brick Forge Lab (bac à sable,      Mac Studio (calculs longs :
         affichage en direct)               image → 3D, rendus Cycles, recherche OMR)
```

- **Pourquoi MCP** : Claude Code appelle les outils directement, avec leurs descriptions et des images en retour. Pas de code à écrire ni de script à relancer. Le même serveur sert à la boucle automatique (Agent SDK).
- **Pourquoi une bibliothèque en dessous** : les scripts de recherche et l'app appellent les mêmes fonctions. Le serveur MCP n'est qu'une couche fine : validation des paramètres et mise en forme des réponses.
- **Transport** : stdio en local. Les tâches longues partent sur le Mac Studio par une file de tâches SSH, sans second serveur MCP (§11.1).
- **Langage** : Python 3, SDK MCP officiel (`mcp`), dans le `.venv` du dépôt.
- **État** : les modèles sont des fichiers dans `data/atelier/<nom>/` (modèle courant, versions, journal). Le serveur peut redémarrer sans rien perdre.

### 4.2 Lien avec Brick Forge Lab
- Chaque modèle de l'Atelier est **aussi un bac à sable** de l'app (`/api/sandbox/{name}`). Florian le voit se construire en direct.
- Les pièces ajoutées depuis l'app sont vues par l'Atelier au prochain appel (le fichier fait foi, avec un numéro de version pour détecter les conflits).

## 5. Le modèle de données

### 5.1 Repères
- **Grille exposée à Claude** (celle de `projets/designs/kit.py`) : `x`, `z` en tenons, `k` en plates depuis le sol. Une case `(x, z)` couvre `[x, x+1] × [z, z+1]`. Les demi-tenons sont permis (`x = 2.5`).
- **Avant du modèle vers −Z**, haut vers +k. Les noms d'orientation sont lisibles : `face: avant | arrière | gauche | droite | haut | bas` pour l'orientation des tenons, plus un quart de tour `yaw` autour de la verticale.
- Conversion LDraw interne seulement : `X = 20·x`, `Z = 20·z`, `Y = −8·k`. Claude ne voit jamais de matrice, sauf s'il la demande (`detail: true`).

### 5.2 Une pièce posée
```json
{ "id": "p42", "part": "15068", "color": 70, "pos": {"x": 1, "z": -2, "k": 31}, "face": "haut", "yaw": 90,
  "group": "cheveux", "tags": ["frange", "gauche"], "note": "rouleau gauche" }
```
- `id` stable pour toute la vie du modèle (les pièces enlevées ne libèrent pas leur id).
- `group` : sous-ensemble nommé (tête, corps, cheveux…), que l'on peut déplacer, tourner, copier ou refléter d'un bloc.
- Couleurs en codes LDraw, avec leur nom lisible dans les réponses (« 70 brun-roux »).

### 5.3 Un point d'accroche
Chaque pièce expose ses points d'accroche nommés, calculés depuis la LDCad Shadow Library (`buildcheck.part_snaps`) :
```json
{ "snap": "p17.M3", "kind": "tenon", "dir": "avant", "pos": {"x": 1.5, "z": -3, "k": 30.5}, "free": true }
```
`kind` : `tenon`, `creux`, `clip`, `barre`, `trou`. `free` : personne n'y est accroché.

### 5.4 Versions et journal
- Chaque appel qui modifie le modèle crée une **version** (`v12`) avec l'action, ses paramètres et le résultat du contrôle.
- `undo`, `goto(v)`, `diff(v_a, v_b)`. Les versions marquées (`mark("v3 — frange")`) correspondent aux versions d'une note.
- Le journal permet de **rejouer** une conception à partir de zéro, ce qui est utile pour la note et la mesure.

## 6. Les outils

**État (2026-12-06) : noms finaux.** Ce chapitre garde les noms du plan initial ; les noms qui font foi sont ceux du code (`apps/atelier/server.py`) : `color_find` au lieu de `color_match`, `copy` au lieu de `copy_group`, `attach(spin=…, slide=…)` au lieu de `attach(angle=…)` (voir aussi §9).

Règles communes :
- Chaque outil qui modifie le modèle renvoie le **contrôle incrémental** (§6.4) : `ok`, ou bien la liste des problèmes nouveaux, avec la cause et une piste de correction.
- Toutes les réponses sont du JSON compact plus une ligne de résumé en français. Les images sont des PNG de 512 px au plus, sauf demande contraire.
- Erreurs explicites : « la pièce 15068 n'a pas de tenon M5 ; tenons disponibles : M1 à M4 ».
- Option `dry_run` sur toute modification : on voit le résultat et le contrôle sans enregistrer.

### 6.1 Modèle
| Outil | Entrée | Sortie |
|---|---|---|
| `model_new` | `name`, `base` facultatif (`plaque 6x6 noire`, `vide`) | modèle créé, lien vers l'app |
| `model_open` | `source` : `atelier:<nom>`, `official:<set>-<fig>`, `ldr:<chemin>`, `omr:<set>` | résumé |
| `model_summary` | `name`, `detail` | nombre de pièces, boîte englobante, groupes, couleurs, état du contrôle, dernière version |
| `model_list_parts` | filtres : `group`, `part`, `color`, `zone` (boîte), `visible_only` | pièces (format §5.2) |
| `model_undo` / `model_goto` / `model_mark` / `model_diff` | version | nouvel état / différences |
| `model_export` | `format` : `ldr`, `mpd` (groupes en sous-modèles), `json` | chemin du fichier |

### 6.2 Catalogue
| Outil | Rôle |
|---|---|
| `part_search` | Recherche par **mots** (« pente courbe 2x2 », « brique tenon de face », « tuile ronde »), par **fonction** (`snot`, `arrondi`, `demi-tenon`, `clip`) et par **taille** (`w`, `d`, `h` en tenons et plates). Renvoie références, noms, tailles, nombre de sets où la pièce existe (pièce courante ou rare). |
| `part_info` | Pour une référence : nom, taille, **où est le haut et l'avant**, points d'accroche nommés (M1…, F1…), couleurs dans lesquelles elle existe, vignette sous 2 angles. |
| `part_alternatives` | Pièces de même emprise ou même rôle (« une tuile 1x2 en plus arrondi », « la même en version à tenon central »). |
| `color_match` | Couleur d'image (RVB, ou un point / une zone de l'image) → couleurs LDraw les plus proches **qui existent pour une pièce donnée**. |

Le catalogue couvre toute la bibliothèque LDraw, classée par usage réel dans les sets (inventaires Rebrickable). Par défaut, seules les pièces courantes sortent (§11.3).

### 6.3 Poser et modifier
| Outil | Rôle |
|---|---|
| `place` | Poser une pièce sur la grille : `part`, `color`, `pos`, `face`, `yaw`, `group`. Pour les cas simples (empilement). |
| `attach` | **L'outil central.** Accrocher une pièce par un de ses points d'accroche à un point libre d'une pièce posée : `part`, `color`, `my_snap` (ex. `F1`), `to` (ex. `p17.M3`), `yaw` facultatif. L'Atelier calcule la position et l'orientation. S'il y a plusieurs façons, il les liste. |
| `attach_options` | Pour une pièce à poser et une cible (pièce, zone ou face), toutes les positions **valides** (accrochée, sans collision), classées : nombre d'accroches, couverture de la zone visée. |
| `move` / `rotate` / `delete` / `recolor` | Sur des pièces ou un groupe. `delete` refuse (sauf `force`) s'il fait voler des pièces, et dit lesquelles. |
| `mirror` | Reflète un groupe gauche ↔ droite, en remplaçant les pièces asymétriques par leur version miroir (pentes gauche/droite, plaques biseautées). |
| `copy_group` | Duplique un groupe, avec décalage et rotation. |
| `fill` | Remplit une zone (boîte, ou volume cible) de briques et de plaques, avec l'optimiseur existant (`fill`). Pour l'intérieur caché. |
| `cover` | Couvre une face (haut, avant…) d'une zone de tuiles ou de plaques, au plus grand d'abord. Pour finir une surface lisse. |
| `replace` | Remplace une pièce par une autre en gardant son accroche (ex. tuile 1x1 → tuile ronde 1x1). |

### 6.4 Contrôle
| Outil | Rôle |
|---|---|
| `check` | Contrôle complet par `buildcheck` : pièces qui volent, collisions, pièces sans point d'accroche connu, pièces sous le socle. Chaque problème donne les pièces en cause et une **piste** (« p42 est à ½ tenon du tenon libre p17.M2 ; déplacer de x −0,5 ? »). |
| contrôle incrémental | Fait automatiquement après chaque modification : seulement la pièce touchée et ses voisines, en moins d'une seconde. Le contrôle complet reste obligatoire avant de présenter un modèle comme réussi. |
| `free_snaps` | Points d'accroche libres dans une zone ou sur une face (« tenons libres sur l'avant de la tête »). C'est la carte des endroits où l'on peut accrocher. |
| `fit` | Teste une pièce candidate sans la poser (comme `/api/sandbox-fit`) : accrochée à quoi, traverse quoi. |
| `stats` | Nombre de pièces, de références, pièces rares, pièces cachées (jamais visibles de l'extérieur), pièces de couleur inexistante. |

### 6.5 Voir
| Outil | Rôle |
|---|---|
| `render` | Rendu rapide (rastériseur de `compare`) sous des vues nommées (`face`, `profil_g`, `dos`, `dessus`, `3/4`) ou une caméra donnée. Options : `highlight` (pièces ou groupe en surbrillance, le reste estompé), `labels` (ids sur les pièces visibles), `section` (coupe à une hauteur k ou une profondeur z), `layer` (une couche de plates vue de dessus, en grille). |
| `render_hq` | Rendu Blender Cycles (`blender_render.py`), en tâche de fond, sur le Mac Studio si possible. Pour la note et la couverture. |
| `compare_image` | Compare le modèle à une image : calage de caméra, puis IoU de silhouette, écart de contour, écart de couleur par zone, et **carte des écarts** (rendu, superposition, zones en trop / en moins / mauvaise couleur). Option : comparer seulement une zone (« la tête »). |
| `compare_volume` | Volume commun avec une forme cible (vraie LEGO officielle, ou maillage Hunyuan / TRELLIS recalé), mesure de la note 14. Renvoie aussi les zones les plus en écart. |
| `side_by_side` | Image et rendu côte à côte, même angle, pour que Claude juge lui-même la ressemblance. |

La **mesure principale reste le volume** quand une vraie LEGO existe (`CONTRIBUTING.md` §2). `compare_image` donne une mesure en plus, jamais à la place. Les images Gemini sont une inspiration : on s'en sert pour guider Claude, pas pour noter un modèle.

### 6.6 Lire l'image
| Outil | Rôle |
|---|---|
| `image_load` | Enregistre une image pour le modèle, avec sa nature : `photo` (vraie photo), `reference` (vraie LEGO) ou `inspiration` (concept Gemini, jamais cible de mesure). |
| `concept_generate` | (V1) Concept Gemini selon le protocole de la note 00 : prompt de référence de Florian, une vue par conversation neuve, une seule chose changée à la fois. Le résultat est rangé comme `inspiration` (§11.2). |
| `image_zoom` | Agrandit une zone (boîte, ou nom de zone après découpage). Garde les zooms dans le journal pour la note. |
| `image_regions` | Découpe en zones (détourage `rembg`, segmentation SAM, note 02) avec la couleur médiane de chaque zone et sa couleur LDraw la plus proche. |
| `image_grid` | Superpose une grille de tenons à l'image (après calage d'échelle), pour compter « combien de tenons de large fait la tête ». |

### 6.7 A priori (paquets que l'on branche)
Un **paquet d'a priori** est un dossier de données et une petite interface commune : `search(query)`, `get(id)`, `insert(id, at)`. Deux paquets en V1.

**Paquet `brickheadz`** (objectif 1) :
| Outil | Rôle |
|---|---|
| `prior_nearest` | Officielles les plus proches d'une forme cible ou d'une image (volume, note 15), en excluant le même set. |
| `prior_skeleton` | Le squelette commun (note 16) à un seuil donné, ou le squelette d'une officielle (noyau de tête 22885, cadre du corps, socle). Il s'insère comme point de départ. |
| `prior_modules` | Modules par zone tirés des 101 officielles : cheveux, visage, torse, bras, socle, accessoires. Recherche par mots et par forme (« cheveux avec raie au milieu », « col en V »). Chaque module vient avec une vignette, ses pièces et ses points d'accroche sur le squelette. |
| `prior_insert` | Insère un module sur le modèle, recalé sur le squelette, avec contrôle. |

**Paquet `omr`** (objectif 2, à partir de V2) :
| Outil | Rôle |
|---|---|
| `technique_search` | « Comment les sets officiels font une oreille, un bec, une roue, une courbe douce » : sous-modèles des sets OMR (1 472 sets) trouvés par mots, par pièces utilisées, ou par forme. Vignette et liste des pièces. |
| `technique_insert` | Copie un sous-ensemble dans le modèle, à un point d'accroche donné. |

Les licences LDraw et OMR sont citées dans chaque note qui publie un dérivé.

### 6.8 Tâches longues
| Outil | Rôle |
|---|---|
| `job_start` | Lance une tâche longue : `image_to_3d` (Hunyuan3D / TRELLIS.2 sur le Mac Studio), `render_hq`, `fill_large`, `prior_index`. Rend la main tout de suite. |
| `job_status` / `job_result` | Avancement et résultat. L'app suit aussi l'avancement. |

Règle du dépôt : rien de long ne bloque la conversation.

### 6.9 Sorties
| Outil | Rôle |
|---|---|
| `bom` | Liste des pièces (référence, nom, couleur, nombre), triée comme dans la note 17. |
| `publish` | Copie une version vers `research/assets/NN-*` : vue 3D, rendu, `.ldr`, liste des pièces. Refuse si le contrôle complet n'est pas vert. |
| `steps` (V3) | Découpe en étapes de montage, du socle vers le haut, sous-ensembles à part. |
| `price` (V3) | Disponibilité et prix des pièces (BrickLink, Pick a Brick). |

## 7. Exemple de session

Le défi costume (note 17), refait avec l'Atelier :

1. `model_new("costume")`, `image_load("cible.jpeg")`.
2. `image_zoom` sur les cheveux, le visage, le corps et le socle ; `image_regions` → les couleurs LDraw.
3. `prior_nearest(image)` → Marty McFly. `prior_skeleton("41611-1:1")` → noyau de tête, cadre du corps, socle.
4. `recolor(group="veste", color=bleu marine)`, `delete(group="accessoire")`.
5. `prior_modules("col en V")` → deux modules officiels. `prior_insert`. Le contrôle signale qu'une pièce de la chemise d'origine fait collision ; Claude l'enlève.
6. `free_snaps(zone="dessus de tête")`, puis `attach("15068", brun, my_snap="F1", to="p88.M2")` pour un rouleau, et `mirror(group="frange")` pour l'autre.
7. `side_by_side(vue="concept")` : Claude voit que la raie au milieu manque, et la fait.
8. `check` complet : rien ne vole, aucune collision. `compare_image`, puis `model_mark("v3")`, `publish(note=17)`.

Ce qui a demandé environ 200 lignes de Python et plusieurs reprises (frange qui volait, collision des pentes) devient une trentaine d'appels, et chaque erreur est signalée au moment où elle se produit.

## 8. Exigences non fonctionnelles

| Exigence | Cible |
|---|---|
| Contrôle incrémental | < 1 s pour un modèle de 300 pièces |
| Contrôle complet | < 5 s pour 300 pièces, < 30 s pour 1 500 |
| `render` rapide | < 2 s, PNG ≤ 512 px |
| `compare_image` | < 10 s avec caméra déjà calée, < 60 s au premier calage |
| Taille des réponses | < 2 000 tokens par défaut ; détail seulement sur demande |
| Fiabilité | le serveur ne perd rien en cas d'arrêt (état sur disque, écriture atomique) |
| Déterminisme | mêmes appels → même modèle (le journal se rejoue à l'identique) |
| Vérité | une seule source pour la géométrie et les accroches : `buildcheck`, LDraw, Shadow Library. Pas de second moteur approximatif (`projets/designs/check.py`, à base de boîtes, est remplacé) |
| Sécurité | aucun secret dans le dépôt ; les accès (Gemini, Mac Studio) passent par l'environnement ou une clé SSH. Les données restent dans `data/`, hors du dépôt |
| Langue | réponses et descriptions d'outils en français ; noms d'outils en anglais court |

## 9. Lots et ordre de réalisation

| Lot | Contenu | Critère de fin |
|---|---|---|
| **V0, le socle** | modèle et versions (écritures avec version, §11.6), catalogue LDraw complet classé par usage, `place`, `attach`, `attach_options`, `free_snaps`, `delete/move/recolor`, contrôle incrémental et complet, `render` avec `labels` et `highlight`, `part_search`, `part_info`, `model_export`, lien en direct avec le bac à sable de l'app | Claude reconstruit la v1 du défi costume (squelette de Marty importé, recoloré) sans écrire de Python, et le contrôle est vert |
| **V1, voir et savoir** | `compare_image`, `side_by_side`, `compare_volume`, `image_zoom`, `image_regions`, `color_match`, `concept_generate`, `mirror`, `cover`, `fill`, paquet `brickheadz` (plus proche, squelette, index des modules), charnières et clips à angle libre dans le moteur | Le défi costume refait de zéro en une session ; au moins aussi bon que la v3, raie comprise |
| **V2, boucle et universel** | `job_*` (image → 3D sur le Mac Studio), paquet `omr` (`technique_search`), boucle automatique (Agent SDK : image → conception → contrôle → corrections) | une BrickHeadz neuve depuis une image sans intervention ; un premier objet de l'objectif 2 (un animal) |
| **V3, sortir du labo** | `steps`, `price`, `render_hq` systématique, publication dans une note en une commande | un modèle monté pour de vrai à partir de la liste et des étapes |

### État au 01/12/2026 : V0 livrée

- Code : `apps/atelier/` (geom, catalog, colors, engine, model, view, tools, server, selftest), 28 outils MCP, serveur
  déclaré dans `.mcp.json`. Auto-test : `python -m atelier.selftest`.
- **Critère de fin atteint** : la v1 du défi costume refaite en 13 appels d'outils, sans une ligne de Python.
  `model_open("official:41611-1:1")`, une suppression (accessoire), six recolorations, deux remplacements (yeux unis,
  chemise blanche). Résultat : 114 pièces (comme la v1 de la note 17), contrôle complet vert.
- Écart avec le moteur : `buildcheck` voit une brique comme une coque ouverte en dessous, si bien qu'une pièce posée
  **dans** une brique passait sans collision (trouvé par l'auto-test). L'Atelier comble la cavité au-delà de la
  profondeur d'un tenon (`engine.closed_solid`), seulement pour les briques, plaques et tuiles : le creux d'une parabole,
  d'une arche ou d'une pente courbe sert vraiment dans les sets. Calibration sur les 101 BrickHeadz officielles :
  21 collisions signalées, contre 15 avec les règles actuelles du bac à sable, soit 6 fausses alertes sur de vraies LEGO
  (surtout autour des briques 22885). En échange, une pièce posée dans une brique est vue (avant : aucune alerte).
  Pièces qui volent : 343, exactement comme `buildcheck` (mêmes 16 573 liaisons) ; ce sont des limites connues du
  moteur, pas de l'Atelier.
- Pas encore fait en V0 : `mirror`, `cover`, `fill`, `copy_group` (lot V1), et la vérification à l'œil du suivi en direct
  dans l'app.

### État au 01/12/2026 : V1 livrée

- 43 outils MCP. Nouveaux :
  - images : `image_load`, `image_zoom`, `image_regions` ;
  - comparaisons : `compare_image`, `side_by_side`, `compare_volume` ;
  - Gemini : `concept_generate` ;
  - construction : `mirror`, `cover`, `fill` ;
  - a priori BrickHeadz : `prior_nearest`, `prior_skeleton`, `prior_modules`, `prior_insert`.
- Angle libre : `attach(spin=…, slide=…)` pour les clips et charnières, et `rotate(about="p12.M3")` pour tourner autour d'une articulation. `attach(haut=…, avant=…)` choisit directement l'orientation.
- **Critère de fin atteint** : le défi costume refait de zéro (`data/atelier/costume-v1`, repère v47, 126 pièces, contrôle complet vert).
  - Méthode : le squelette de Marty, puis ses modules jambes, corps, visage et tête recolorés.
  - Retouches : une **raie au milieu** (deux pentes courbes 2 × 2 à l'avant, des pentes 2 × 1 qui descendent vers les côtés), un col en V net, une frange et des cheveux latéraux.
  - Comparaison avec l'image (inspiration, pas une mesure publiable) : silhouette 0,908 pour la v1 recolorée, 0,922 à la fin.
- Ce que la V1 a corrigé en chemin :
  - les zones de tête sont recalées sur le vrai bas de tête (étage de 22885 assez profond pour être une tête) ;
  - le squelette garde les pièces visibles qui portent la structure ;
  - la symétrie trouve le miroir d'une pièce sous ses 24 orientations, ou sa version Left/Right ;
  - la comparaison des couleurs corrige la luminosité de l'image et ignore les couleurs voisines.
- Pas encore vérifié : `concept_generate` (pas de clé Gemini sur cette machine).
- Index BrickHeadz (`data/atelier/brickheadz_index.json`) : construit au premier usage, environ 1 min 30.

## 10. Mesurer l'Atelier

L'Atelier se mesure comme une méthode : une note du cahier de recherche, sur un échantillon fixe.

- **Échantillon** : le défi costume, la tortue (note 03), et 4 des 12 formes de la note 15 dont la vraie LEGO existe.
- **Mesures** :
  - qualité : volume commun avec la vraie LEGO (mesure principale), puis comparaison avec l'image et avis de Florian (« on reconnaît le personnage : oui / non ») ;
  - constructibilité : `buildcheck` vert à la fin (obligatoire) ;
  - effort : nombre d'appels, tokens, durée, nombre d'erreurs trouvées tard (après la dernière modification de la zone).
- **Comparaison** : la même tâche avec les outils d'aujourd'hui (Python à la main) et avec l'Atelier.

## 11. Décisions

Les six questions de la version 0.1, tranchées le 01/12/2026 avec un seul critère : le meilleur outil possible pour Claude.

1. **Où tourne le serveur : en local, et un seul.**
   - Le serveur MCP tourne en stdio sur la machine de Florian, à côté de l'app et des fichiers. La boucle poser → contrôler → voir doit être instantanée, et un aller-retour réseau à chaque pose la ralentirait.
   - Le Mac Studio n'a **pas** de second serveur MCP. Il exécute les tâches longues (image → 3D, rendus Cycles, indexation des sets) via une **file de tâches par SSH** (clé uniquement, `nohup`), pilotée par les outils `job_*`. Claude n'a ainsi qu'un seul point d'entrée.
   - Si le Mac Studio est injoignable, `job_start` le dit, et les tâches qui le permettent tournent en local.
2. **Gemini dans l'Atelier : oui, en V1.**
   - Un outil `concept_generate(image, vue, variation)` suit le protocole de la note 00 : il part du prompt de référence de Florian, fait une vue par conversation neuve, en joignant toujours le concept, et ne change qu'une chose à la fois.
   - Les images produites sont rangées comme **inspiration** (`image_load(kind="inspiration")`). `compare_image` refuse de s'en servir comme cible d'une mesure publiée, et les signale comme telles dans ses réponses.
   - La clé vient de l'environnement (`GEMINI_API_KEY`), jamais du dépôt. Chaque appel est noté dans le journal, avec son coût.
3. **Le catalogue couvre tout LDraw dès la V0, classé par usage réel.**
   - La recherche porte sur toutes les pièces LDraw. Elle les classe d'après les inventaires Rebrickable (`data/rebrickable`) : nombre de sets où la pièce apparaît, et couleurs dans lesquelles elle existe vraiment.
   - Par défaut, seules les pièces **courantes** sortent (présentes dans au moins 20 sets). `rare: true` les montre toutes.
   - Les pièces des 101 BrickHeadz sont marquées, et remontent en premier quand le paquet `brickheadz` est branché.
   - `color_match` et `recolor` refusent une couleur qui n'existe pas pour la pièce, et proposent la plus proche qui existe.
4. **Modules BrickHeadz : sous-modèles quand ils existent, sinon découpe par zone et par accroche.**
   - Si le `.mpd` officiel a des sous-modèles (tête, cheveux, bras…), on les prend tels quels : c'est le découpage du concepteur.
   - Sinon, on découpe par les zones de la note 09 (cheveux, visage, torse, bras, socle, accessoires). Dans chaque zone, un module est un ensemble de pièces reliées entre elles. Il garde la liste de ses **points d'accroche sur le squelette** : c'est ce qui permet de l'insérer sur une autre figurine.
   - Chaque module est décrit par une vignette, ses pièces, sa boîte, et une légende écrite une fois par Claude en regardant la vignette (« cheveux, raie au milieu, deux rouleaux »). La recherche se fait sur ces légendes et sur la forme. L'index est construit une fois, en tâche de fond.
5. **Charnières et clips à angle libre : oui, ajoutés au moteur en V1.**
   - C'est nécessaire pour l'objectif 1 (revers en biais, col en V de la note 17, oreilles inclinées), et encore plus pour l'objectif 2 (cous, queues, ailes).
   - `buildcheck` apprend les liaisons qui tournent : barre dans un clip (rotation autour de la barre en plus du glissement), charnières de plaques et de briques, charnières à crans (angles permis seulement), rotules.
   - `attach` reçoit les paramètres `spin` et `slide` (rotation autour de l'axe et glissement). Le contrôle des collisions se fait à l'angle demandé.
6. **Accès simultané : chaque écriture porte la version qu'elle modifie.**
   - Si le modèle a changé entre-temps (par exemple, Florian a déplacé une pièce dans l'app), l'écriture est refusée. La réponse donne la nouvelle version et ce qui a changé. Claude relit et refait son action sur la bonne base.
   - Aucune écriture n'écrase une autre en silence.
