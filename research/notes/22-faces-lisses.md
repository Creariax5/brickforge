---
title: "Faces lisses : la technique des BrickHeadz dans le générateur"
date: 2026-12-02
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Suite de la note 21 : torse et tête creux en briques 22885 tournées vers l'extérieur, faces couvertes de tuiles selon une carte de couleurs, détails posés sur les tenons de côté (bec, yeux, lunettes, logo, barbe). Toujours sans base. Plus de joints visibles, deux fois moins de pièces, et silhouette et volume remontent pour les trois personnages."
cover: /research/assets/22-cover.jpg
tags: atelier, code mode, brickheadz, snot, sans base, générateur
metrics: Donald = silhouette 0,829, volume 75,9 %, 71 pièces ; Robin = silhouette 0,824, volume 71,4 %, 70 pièces ; Hagrid = silhouette 0,852, volume 67,4 %, 114 pièces ; contrôle = vert sur les trois
---

## Objectif
La note 21 a supprimé les attributs étrangers en partant de zéro, mais les modèles étaient **cubiques** : côtés en briques, joints visibles, aucun détail. On ajoute au générateur la technique des vraies BrickHeadz : **des faces lisses en pièces posées sur le côté (SNOT)**.

## Méthode
Toujours sans squelette ni module officiel. Le point de départ reste la photo.

- **Cadres creux.** Le torse et la tête sont des anneaux de briques **22885** (1 × 2 × 1⅔, deux tenons sur un côté) tournées vers l'extérieur : 4 × 4 tenons, ou 6 × 4 pour Hagrid. Les anneaux s'empilent sans plaque entre eux, donc les rangées de tenons de côté gardent un pas de 2,5 plates. Une plaque ferme le bas et le haut de chaque bloc.
- **Carte de couleurs.** Pour chaque face, une fonction donne la couleur de chaque tenon de côté. Les tenons d'une même rangée et d'une même couleur sont couverts par une tuile 1 × 4, 1 × 3, 1 × 2 ou 1 × 1.
  - La bonne pose de chaque tuile est choisie dans `attach_options`, d'après son emprise.
  - Les briques du cadre prennent la couleur de la face qu'elles portent (chair devant, cheveux sur les côtés), sinon leurs coins se voient.
- **Détails posés d'abord sur les tenons de côté**, puis la carte couvre le reste :
  - Donald : bec en plaque 2 × 6, plus large que la tête, et des tuiles ; yeux en tuiles rondes ; nœud papillon (2 tuiles rondes rouges) ; manches bleues et mains blanches ; chapeau en brique ronde 4 × 4 noire, plaque bleue et nœud en pentes courbes ;
  - Robin : **lunettes rondes** (tuiles rondes 2 × 2 noires à tenon creux, verres blancs) ; **logo** jaune sur la poitrine ; cape jaune dans le dos ; mèches en pentes ;
  - Hagrid : barbe en relief (plaque 2 × 4 et tuiles) qui continue en tuiles noires sur la poitrine ; gilet foncé avec boucle grise ; mains chair ; tête sur 3 étages ; **lanterne** et **parapluie rose** posés sur le socle.
- Dessus des pieds, des chapeaux et des cheveux couverts par `cover`. Contrôle complet vert, `model_mark("faces lisses v3")` et export pour les trois.

## Résultats
De gauche à droite : avec base (note 20, corrigée), sans base en briques (note 21), faces lisses (cette note).

![Trois versions](/research/assets/22-cover.jpg)

| | Avec base (n. 20) | En briques (n. 21) | **Faces lisses** |
|---|---|---|---|
| Donald : pièces (références) | 103 (33) | 134 (16) | **71 (16)** |
| Donald : silhouette | 0,778 | 0,792 | **0,829** |
| Donald : volume commun | 80,3 % | 63,2 % | 75,9 % |
| Robin : pièces (références) | 89 (32) | 137 (17) | **70 (13)** |
| Robin : silhouette | 0,784 | 0,835 | 0,824 |
| Robin : volume commun | 85,3 % | 61,0 % | 71,4 % |
| Hagrid : pièces (références) | 144 (38) | 129 (17) | **114 (15)** |
| Hagrid : silhouette | 0,879 | 0,833 | 0,852 |
| Hagrid : volume commun | 75,7 % | 66,8 % | 67,4 % |

**Coût.** 10 scripts en tout, dont 3 pour la mise au point (orientation de la 22885, pose des tuiles, aides). Une passe complète prend 15 à 45 s.

- Donald : 2 passes (on amincit le bec et on ajoute les mains).
- Robin : 2 passes (couleur du cadre visible aux coins).
- Hagrid : 2 passes (collision du parapluie avec la main, tête trop basse).

## Ce qui marche
- **Plus de joints sur les faces.** On voit des surfaces lisses, comme sur une vraie BrickHeadz.
- **Les détails se lisent** : bec, nœud papillon, lunettes rondes, logo, barbe en relief, lanterne, parapluie.
- **Deux fois moins de pièces** (70 au lieu de 134 à 137 pour Donald et Robin), toujours avec peu de références.
- **Le volume remonte** de 1 à 13 points par rapport à la note 21, parce que les cadres de 4 tenons ont les proportions des vraies BrickHeadz.
- **La méthode est générale** : un cadre de taille quelconque, une carte de couleurs par face et des détails sur les tenons de côté. Rien n'est propre à un personnage.

## Ce qui ne marche pas encore
- **Le rendu de l'Atelier ne dessine pas les impressions.** Les yeux 98138pz0 (disque noir à reflets blancs) apparaissent comme de simples disques noirs, et se perdent dans les cheveux de Hagrid. Ce défaut d'outil touche le jugement à l'œil.
- **Les formes restent carrées** : pas de pentes courbes sur les côtés de la tête, cheveux plats. Le bec de Donald est une plaque épaisse ; sur la photo, il est plus fin et arrondi.
- **Donald** : des tenons blancs restent visibles aux coins du dessus de la tête, autour du chapeau rond.
- **Robin** : le logo est une simple tuile ronde jaune, sans « R ».
- **Hagrid** : la lanterne, cachée derrière la jambe gauche, se voit mal. La lanterne et le parapluie sont posés sur le socle, pas tenus en main.
- La reconnaissance du sujet est à juger par Florian.

## Prochaine étape
1. Courbes : pentes courbes en bord de tête et pour les cheveux, bec arrondi.
2. Accessoires tenus en main : mains à clip (11476) et barres.
3. Rendu : dessiner les impressions des pièces imprimées (yeux) dans `render` et `compare_image`.

## Fichiers
- Modèles : `data/atelier/donald-v3` (v66), `robin-v3` (v68), `hagrid-v3` (v112). Chacun a son export LDraw dans `export/`.
- Les photos et les vignettes officielles LEGO ne sont pas dans le dépôt.
