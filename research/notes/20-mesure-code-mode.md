---
title: "Mesure de l'Atelier en code mode"
date: 2026-12-01
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Premier passage du protocole de la note 19, condition « code mode » : 7 sujets construits avec les seuls outils de l'Atelier, enchaînés par des scripts, en 26 minutes. Contrôle vert partout. Sur les 4 officielles, le volume commun va de 67 à 85 %, sous la méthode retouchée de la note 15."
cover: /research/assets/20-cover.jpg
tags: atelier, mcp, code mode, mesure, brickheadz
metrics: Sujets = 7 (contrôle vert sur les 7) ; Scripts = 68 ; Appels Atelier = 1 415 (dont 1 063 pour la tortue) ; Durée = 26 min ; Volume Donald = 80,3 % ; Volume Robin = 85,3 % ; Volume 40412 = 75,7 % ; Volume 40466 = 67,1 % ; Erreurs trouvées tard = 4
---

## Objectif
Mesurer l'Atelier (note 19, `docs/cahier-des-charges-atelier.md`) dans la condition « code mode ». Claude n'appelle pas les outils un par un : il écrit des scripts qui les enchaînent (boucles, calculs de grille, filtres sur les réponses). Il n'écrit ni Python ni géométrie en LDU. Échantillon et règles : ceux de la note 19.

## Méthode
- **Un modèle par sujet** : `mesure-<sujet>` dans l'Atelier. Il se termine toujours par `check()` vert, `model_mark("mesure code mode")` et `model_export`.
- **Compteurs** : chaque appel d'outil passe par une petite fonction qui compte, par sujet, les appels à l'Atelier ; les scripts (appels REPL) sont comptés à la main. La durée va du premier au dernier script du sujet, temps de réflexion compris.
- **Erreur trouvée tard** : un défaut signalé après la dernière modification de la zone fautive.
- **Officielles, règles anti-triche** :
  - jamais ouvrir l'officielle visée ni un module de son set ;
  - `compare_volume` seulement une fois le modèle fini ;
  - les voisines utilisées (squelettes, modules) viennent toutes d'autres sets.
- **Écart au protocole : les photos.** `imgs/lego_bh_*/photo.jpg` n'existe que pour Donald. Pour Robin, 40412 et 40466, j'ai pris la vignette Rebrickable du set (`data/rebrickable/thumbs/<set>.jpg`, 360 px).
  - Les vignettes de 40412 et 40466 montrent plusieurs figurines : je les ai recadrées sur la figurine visée, avec ImageMagick, hors de l'Atelier.
  - Les rendus de la galerie (note 10), qui montrent le montage officiel, n'ont pas été utilisés.
- Les outils n'ont pas été modifiés pendant la mesure.

## Résultats

| Sujet | Départ | Scripts | Appels Atelier | Durée | Pièces (réf.) | Silhouette (compare_image) | Volume commun | Erreurs tardives | Contrôle |
|---|---|---|---|---|---|---|---|---|---|
| Défi costume | squelette + modules Han Solo (41608) | 14 | 68 | 2,2 min | 136 (31) | 0,908 (Gemini, indicatif) | n/a | 1 | vert, v17 |
| Mascotte Claude Code | rien | 5 | 63 | 1,6 min | 123 (15) | 0,897 (photo) | n/a | 0 | vert, v52 |
| Tortue | rien | 8 | 1 063 | 12,4 min | 246 (10) | dessus 0,796 ; face 0,74 ; profil 0,718 ; concept 0,716 (Gemini) | n/a | 1 | vert, v247 |
| Donald 40377-1:0 | Dr. Strange (41493) | 18¹ | 75 | 3,5 min | 103 (33) | 0,778 (caméra indiquée) | **80,3 %** | 1 | vert, v26 |
| Robin 41587-1:0 | Batgirl (41586) | 8 | 37 | 1,1 min | 89 (32) | 0,784 (caméra indiquée)² | **85,3 %** | 0 | vert, v15 |
| Hagrid 40412-1:0 | Chewbacca (41609) | 7 | 47 | 1,3 min | 144 (38) | 0,879 (vignette recadrée) | **75,7 %** | 1 | vert, v24 |
| Panda 40466-1:0 | Bear (40379) | 8 | 62 | 2,1 min | 147 (41) | 0,33 (calage raté, inutilisable) | **67,1 %** | 0 | vert, v29 |

¹ Dont 5 scripts pour chercher les photos manquantes. ² Le calage automatique donnait 0,837, mais vu de dos.

S'y ajoutent 4 scripts de mise en route (lecture des consignes, liste des outils). En tout : 72 scripts, 1 415 appels à l'Atelier, 26 minutes du premier au dernier modèle.

![Les 7 modèles](/research/assets/20-cover.jpg)

### Sujet par sujet
**Défi costume** (image Gemini : une inspiration, pas une cible).
- Squelette caché, modules tête, face, corps et jambes de Han Solo. On enlève le blaster et l'étui, la veste passe en bleu marine et la chemise devient un V en escalier : plaques bleu marine en bas, brique et plaque blanches en haut.
- Le dessus des cheveux de Han fait déjà une raie au milieu, avec ses pentes courbes qui descendent des deux côtés.
- Erreur tardive : une brique 1 × 1 imprimée de Han (3005pz2) était restée dans le torse ; je l'ai vue dans la liste des pièces, une fois le modèle fini.

![Défi costume](/research/assets/20-costume.png)
![Image cible et rendu sous la même caméra](/research/assets/20-costume-cible.png)

**Mascotte Claude Code** (photo d'une impression 3D, non publiée).
- Un seul script pose tout le modèle : 8 pattes, 3 couches de remplissage, bras, yeux `>` et `<` en 28 plaques calculées à partir d'un motif texte, dessus en tuiles.
- Limites : les yeux sont plus fins que sur la photo et 1 à 2 plates trop bas. La couleur conseillée par `color_find` (92) rend plus brun que la photo.

![Mascotte](/research/assets/20-mascotte.png)

**Tortue** (concept Gemini et 5 vues).
- Un script paramétré monte la tortue en 9 couches elliptiques de plaques et de briques 1 × N, rangées dans un sens puis dans l'autre d'une couche à la suivante pour croiser les joints. Bandes de couleur sur la carapace, nageoires sur deux plaques, tête 4 × 5 avec les yeux sur les côtés.
- Trois passes complètes (environ 245 poses chacune) :
  - v1 : silhouette de dessus 0,73 ;
  - v2 : nageoires avancées, tête raccourcie, dessus 0,796 ;
  - v3 : ventre en lentille, dessus 0,82 mais profil 0,67 et 30 pièces volantes.
- On garde la v2. Les pièces volantes de la v3 étaient signalées pose par pose, mais mon script ne filtrait que les collisions : c'est l'erreur tardive.
- Note 03 : 302 pièces, silhouette 77,8 % (autre calage, chiffres non comparables directement).

![Tortue](/research/assets/20-tortue.png)
![Vue de dessus, comparaison avec la vue Gemini](/research/assets/20-tortue-dessus.png)

**Donald.**
- Base : Dr. Strange, l'officielle la plus proche de la photo par la silhouette.
- Retouches :
  - on enlève la cape, le disque et la tuile du nom ;
  - la tête passe en blanc, le torse en bleu, le bas en blanc ;
  - bec en brique 1 × 4 jaune orangé, posée sur une plaque 1 × 4 SNOT à la place de la tuile de la bouche ;
  - chapeau : brique ronde 4 × 4 noire, plaque 4 × 4 et nœud bleus ;
  - pieds en plaques 2 × 2.
- La plus grosse zone en trop est le chapeau (231 cases au-dessus de la vraie). Erreur tardive : sur les côtés de la tête, des briques grises du squelette restent visibles depuis qu'on a enlevé la cape ; je ne l'ai vu que sur le rendu final.

![Donald](/research/assets/20-donald.png)

**Robin.**
- Base : Batgirl, même série de 2017.
- Retouches : cheveux brun-roux, masque noir, visage chair claire, gilet rouge, bras et jambes verts, cape jaune gardée. Deux équerres de la cape enlevées : les modules de Batgirl se heurtaient entre eux.
- Les oreilles de chauve-souris de Batgirl sont restées : recolorées, elles passent pour des mèches.

![Robin](/research/assets/20-robin.png)

**Hagrid (40412).**
- Base : Chewbacca (fourrure partout, donc cheveux et barbe faciles).
- Retouches : cheveux et barbe noirs, visage chair claire, manteau brun-roux, arbalète enlevée.
- Le modèle est trop petit (5 412 cases contre 6 586). La photo montrait que Hagrid est plus large qu'une BrickHeadz normale, mais je n'ai pas élargi.
- Erreur tardive : un reste de l'arbalète (une pièce à clip) tient encore la main gauche, vu sur le rendu final.

![Hagrid](/research/assets/20-hagrid.png)

**Panda (40466, la grande figurine).**
- Base : la Bear 40379, même série animaux, sur un socle large avec un accessoire de chaque côté, comme la cible.
- Retouches :
  - le corps passe en noir et blanc ;
  - la canne avec l'abeille devient un lampadaire avec sa lanterne rouge ;
  - les fleurs deviennent un arbre : tronc de 5 briques rondes, couronne verte, fruits orange.
- Il manque surtout le volume de l'arbre (406 cases) et le haut du lampadaire.

![Panda](/research/assets/20-panda.png)

## Comparaison avec les notes précédentes

**Note 19** (Atelier, un appel à la fois). Les nombres de la note 19 sont des actions du journal, c'est-à-dire des modifications seulement. Ici, chaque modèle se termine à la version indiquée, et une version = une modification.

| Modèle | Note 19 | Code mode |
|---|---|---|
| Défi costume (v1 recolorée) | 13 actions | n/a |
| Défi costume, de zéro | 47 actions, 126 pièces | 17 versions*, 136 pièces, 14 scripts |
| Mascotte | 43 actions, 168 pièces | 52 versions, 123 pièces, **5 scripts** |

\* Plus 5 versions perdues, sur un premier squelette effacé par `overwrite` (voir les défauts).

**Note 15** (volume commun avec la vraie BrickHeadz) :

| Officielle | Glouton (note 15) | Plus proche (note 15) | Retouchée (note 15) | **Code mode** |
|---|---|---|---|---|
| Donald 40377 | 78,9 % | 87,9 % | 88,9 % | **80,3 %** |
| Robin 41587 | 81,3 % | 92,1 % | 95,4 % | **85,3 %** |
| 40412 | 80,2 % | 75,3 % | 77,0 % | **75,7 %** |
| 40466 | 75,1 % | 43,7 % | 69,3 % | **67,1 %** |

Ces chiffres ne se comparent pas à conditions égales. La note 15 choisit la voisine **par le volume de la vraie cible** (exclue seulement par son set) ; ici, Claude n'a que la photo. Le code mode bat le glouton sur Donald et Robin, et la « plus proche » de la note 15 sur 40412 et 40466. Il reste sous la méthode retouchée sur les quatre.

**Note 17** (défi costume, script Python à la main) :
- 204 lignes de Python avec des matrices, 121 pièces ;
- deux erreurs vues seulement en relançant le script.

Ici, aucune géométrie à la main. Une erreur tardive, d'un autre genre : une pièce imprimée oubliée.

**Note 03** (tortue, script Python) : 302 pièces après de longues itérations. Ici : 246 pièces, 3 passes, 12 minutes.

## Ce que le code mode change, et ce qu'il ne change pas
**Ce qui change :**
- **Le répétitif ne coûte plus d'aller-retour.** Les 28 plaques des yeux, les 245 poses d'une tortue, les recolorations par lot : chaque fois, un seul script. La mascotte tient en 5 scripts (43 actions une à une dans la note 19).
- **On peut paramétrer et rejouer.** La tortue est une fonction (rayons, nageoires, tête) qu'on relance en 2 minutes, comme le script de la note 03, mais chaque pose est vérifiée par le moteur et il n'y a pas de LDU.
- **Vitesse** : tout l'échantillon prend 26 minutes, dont la moitié pour la tortue.

**Ce qui ne change pas :**
- Le résultat dépend du choix de la voisine et des modules : c'est là que se perd le volume (Hagrid trop petit, arbre du panda trop maigre).
- Les choix de technique restent à Claude.

**Ce qui empire :**
- **Un script long cache le contrôle incrémental.** Si le script ne lit pas lui-même chaque réponse, une pièce volante passe inaperçue jusqu'au `check` final : 30 pièces sur la tortue v3.
- **Le nombre d'appels explose quand on rejoue** : 1 063 appels pour la tortue. C'est peu cher en tours de conversation, mais ce n'est pas un bon indicateur.

## Défauts d'outils rencontrés, classés par impact
1. **Les modules ne se greffent pas proprement.**
   - `prior_insert(replace=true)` enlève des pièces cachées du squelette : 60 pièces volantes.
   - Les modules d'une autre figurine se heurtent au squelette.
   - Même ceux de la même figurine posent problème : 2 collisions pour Batgirl, 10 pièces volantes pour Goofy.
   - Les zones sont mal découpées : « tete » contient le torse, des pièces d'arme sont rangées dans « face ».

   Conséquence : on ne peut partir que d'une seule sœur, entière, ce qui limite le volume.
2. **Pas d'outil de couche ou de forme.**
   - `fill` ne prend qu'une boîte, avec une seule couleur et des joints non croisés.
   - La tortue a donc demandé environ 245 `place` par passe.
   - Il manque un `fill` sur masque (ellipse, liste de cases, couleur par case, sens alterné) ou un `place_many` avec un seul contrôle à la fin.
3. **Le calage de `compare_image` n'est pas fiable.**
   - Vue de dos prise pour la face : Robin à 0,837.
   - Vue miroir : Donald.
   - Échec quand le sujet touche le bord de l'image : panda à 0,33.

   L'indication `camera` aide, mais ne suffit pas sur une vignette de 360 px.
4. **`prior_nearest` à partir d'une image** :
   - ignore l'échelle (Hagrid est plus large) et les accessoires (pandas) ;
   - `exclude_set: "40377"` est ignoré sans prévenir (il faut écrire `40377-1`) : l'officielle visée est sortie dans la liste.
5. **Le contrôle incrémental compte les pièces volantes provisoires.** Une rangée en cours compte jusqu'à 22 pièces volantes, et on ne distingue pas un état intermédiaire d'un vrai problème. Il faudrait un mode « lot » : contrôle à la fin, et liste des problèmes restants.
6. **`overwrite=true` efface le journal** (`model_new`, `prior_skeleton`). Les essais précédents sont perdus pour l'annulation et pour le comptage des actions.
7. **Pièces imprimées d'un autre personnage** : brique 3005pz2 de Han, tuile du nom de Dr. Strange dans le socle. `recolor` ne prévient pas. C'est la cause de 1 erreur tardive.
8. **Squelette devenu visible** : quand on enlève des pièces de couverture, les briques grises du squelette apparaissent, et aucun contrôle ne le signale. C'est la cause de 1 erreur tardive (Donald).
9. Petits défauts :
   - `color_find` ne dit pas si la couleur existe pour la 3023 (référence ancienne) ;
   - la couleur conseillée pour la mascotte (92) rend trop brune ;
   - pas d'outil pour recadrer une image de référence.

## Corrections après la mesure
Une fois les chiffres pris, j'ai enlevé ce qui restait des figurines de départ. Les mesures ci-dessus restent celles de la version mesurée. Ces corrections sont des versions à part, marquées « corrigé après mesure ».
- **Donald** (v32, 93 pièces) : il gardait le **haut col et le dos de la cape de Dr. Strange**, recolorés en blanc au lieu d'être enlevés, plus les pentes des tempes et un reste de l'écharpe. Tout est enlevé. Le squelette gris qui apparaissait derrière est recoloré, et les tenons de la tête sont couverts de tuiles blanches.
- **Hagrid** (v25, 142 pièces) : le reste de l'arbalète de Chewbacca (une brique à tenons latéraux et une buse) est enlevé.
- **Robin** (v26, 92 pièces) : les oreilles de chauve-souris de Batgirl sont remplacées par des mèches en pentes courbes, et les côtés de la tête couverts.

Contrôle complet vert sur les trois.

| Donald | Robin | Hagrid |
|---|---|---|
| ![Donald corrigé](/research/assets/20-donald-corrige.png) | ![Robin corrigé](/research/assets/20-robin-corrige.png) | ![Hagrid corrigé](/research/assets/20-hagrid-corrige.png) |

## Avis de Florian
- **Le volume n'est pas une bonne mesure.** Un modèle peut être très stylé et reconnaissable sans avoir le même volume que l'officielle.
- **Partir d'une figurine existante laisse des attributs qui ne sont pas au sujet.** Exemple : la cape de Donald, qui vient de Dr. Strange.
- **Hagrid ressemble plus à Chewbacca qu'à Hagrid.** La base impose sa forme et son caractère.
- Piste : ne plus partir d'une base, ou alors d'une base très simplifiée (squelette nu, sans rien de visible).

## Coût de la session
À compléter avec `/cost`.

## Ce qui ne marche pas
- Le volume reste sous la méthode retouchée de la note 15 sur les 4 officielles. La sœur choisie à partir de la photo n'est pas la meilleure en volume, et les retouches ne changent presque pas la forme.
- Le défi costume (0,908) ne fait pas mieux que la v1 de la note 19 (0,908), et fait moins bien que sa version refaite (0,922).
- « On reconnaît le sujet » : non pour Hagrid (on voit Chewbacca). Donald et Robin gardaient des attributs de leur base (voir l'avis de Florian).

## Prochaine étape
1. Corriger les défauts 1 à 6. Les plus importants : greffe des modules, `fill` sur masque et pose en lot.
2. Lancer les deux autres conditions du protocole : Python à la main, et Atelier un appel à la fois.
3. Donner une échelle à `prior_nearest` (largeur en tenons lue sur l'image, ou saisie).

## Fichiers
- Modèles : `data/atelier/mesure-costume` (v17), `mesure-mascotte` (v52), `mesure-tortue` (v247), `mesure-donald` (v26), `mesure-robin` (v15), `mesure-40412` (v24), `mesure-40466` (v29). Chacun a son export LDraw dans `export/`.
- La photo de la mascotte, les photos et les vignettes officielles LEGO ne sont pas dans le dépôt.
- Données LDraw : licence CC BY 2.0 (LDraw.org).
