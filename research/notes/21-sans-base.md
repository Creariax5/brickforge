---
title: "Sans base : Donald, Robin et Hagrid refaits de zéro"
date: 2026-12-02
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Suite à l'avis de Florian sur la note 20 : on ne part plus d'une BrickHeadz existante. Un seul générateur en couches, décrit d'après la photo. Plus aucun attribut étranger, et Hagrid ne ressemble plus à Chewbacca. Le volume baisse beaucoup, la silhouette monte pour Donald et Robin."
cover: /research/assets/21-cover.jpg
tags: atelier, code mode, brickheadz, sans base, générateur
metrics: Donald = silhouette 0,792, volume 63,2 % ; Robin = silhouette 0,835, volume 61,0 % ; Hagrid = silhouette 0,833, volume 66,8 % ; références = 16 à 17 par modèle ; contrôle = vert sur les trois
---

## Objectif
La note 20 partait d'une officielle voisine (squelette et modules). Florian a relevé deux défauts :
- **la base laisse des attributs qui ne sont pas au sujet** : la cape de Dr. Strange sur Donald ;
- **elle impose son caractère** : Hagrid, fait sur Chewbacca, ressemble à Chewbacca.

Il juge aussi que **le volume n'est pas une bonne mesure** : un modèle peut être stylé et reconnaissable sans le même volume.

Ici, on refait Donald, Robin et Hagrid **sans aucune base**.

## Méthode
- **Aucun squelette, aucun module, aucune officielle ouverte.** Le seul point de départ est la photo : celle de Donald, et les vignettes Rebrickable de Robin et de Hagrid (voir la note 20).
- **Un générateur unique**, le même pour les trois (et proche de celui de la tortue, note 20) :
  - un personnage est une liste de couches (plaque ou brique) ; chaque couche dit, case par case, la couleur ou le vide ;
  - le script pose des plaques et des briques 1 × N, dans un sens puis dans l'autre d'une couche à la suivante, pour croiser les joints ;
  - les yeux sont des tuiles rondes posées sur des briques à tenon de face (87087).
- **Ce que la photo donne au générateur :**
  - Donald : bec qui avance d'un rang, nœud rouge, chapeau noir et bleu ;
  - Robin : masque noir à verres blancs, ceinture jaune, cape dans le dos, mèches en pentes ;
  - Hagrid : socle 8 × 8, barbe qui avance et descend sur le torse, visage chair entre les cheveux, gilet foncé avec boucle grise.
- **Ce que le générateur ne sait pas faire.** Une couche de plusieurs couleurs se coupe en morceaux qui ne se tiennent pas ; il faut une couche d'une seule couleur (ceinture, épaule, plaque sous le bec) pour tout relier. Le moteur l'a signalé deux fois (bec de Donald, bras et cape de Robin), et une nouvelle passe l'a corrigé.
- Contrôle complet vert, `model_mark("sans base v2")` et export pour les trois. Le volume n'est pris qu'à la fin, et seulement en complément.

## Résultats
| | Note 20 (avec base) | **Sans base** |
|---|---|---|
| **Donald** : pièces (références) | 103 (33) | 134 (16) |
| Donald : silhouette | 0,778 | **0,792** |
| Donald : volume commun | 80,3 % | 63,2 % |
| **Robin** : pièces (références) | 89 (32) | 137 (17) |
| Robin : silhouette | 0,784 | **0,835** |
| Robin : volume commun | 85,3 % | 61,0 % |
| **Hagrid** : pièces (références) | 144 (38) | 129 (17) |
| Hagrid : silhouette | 0,879 | 0,833 |
| Hagrid : volume commun | 75,7 % | 66,8 % |
| Attributs étrangers | cape, oreilles de chauve-souris, arbalète | **aucun** |

À gauche, la version corrigée de la note 20 ; à droite, la version sans base.

![Avec base / sans base](/research/assets/21-cover.jpg)

**Coût.**
- Donald : 8 scripts, dont 2 pour le générateur partagé avec les autres, et 4 passes complètes.
- Robin : 3 scripts, 2 passes.
- Hagrid : 3 scripts, 2 passes.
- Chaque passe dure environ 20 s et pose 120 à 140 pièces. Les appels d'outils n'ont pas été comptés un par un cette fois.

## Ce qui marche
- **Plus rien de l'ancien personnage.** Chaque pièce visible vient de la description de la photo.
- **Hagrid est Hagrid** : barbe noire, visage chair, manteau brun. Il n'y a plus de fourrure de Chewbacca.
- **La silhouette monte pour Donald et Robin.** Elle baisse pour Hagrid, parce que la version sur base de Chewbacca avait une forme plus ronde.
- **La méthode est universelle.** C'est le même générateur que pour la tortue, sans rien de propre aux BrickHeadz, ce qui va dans le sens de l'objectif 2.
- **Peu de références** : 16 ou 17 par modèle, contre 32 à 38.

## Ce qui ne marche pas
- **C'est cubique.** Les côtés sont en briques, sans tuiles ni SNOT : on voit les joints, il n'y a pas de courbe, et les têtes sont des cubes de 6 × 5 (6 × 6 pour Hagrid).
- **Les vraies BrickHeadz ont des faces lisses, en plaques posées sur le côté.** C'est ce qui manque le plus pour que le modèle ait l'air « fini ».
- **Il manque des détails** :
  - Donald : le dessus du bec et les pieds ont des tenons ; le nœud est un simple bloc rouge ;
  - Robin : pas de « R » sur la poitrine, et le masque n'a pas la forme de lunettes rondes ;
  - Hagrid : ni la lanterne ni le parapluie rose.
- **Le volume baisse de 9 à 24 points.** Les têtes sont trop grosses (Donald : 5 903 cases contre 4 939), et il n'y a pas de demi-tenon ni de SNOT. Ce n'est plus la mesure principale (avis de Florian), mais l'écart est noté.
- **La reconnaissance** du sujet est à juger par Florian, sur l'image ci-dessus.

## Prochaine étape
1. **Faces lisses** : ajouter au générateur une option « face en plaques sur le côté », avec des briques à tenons latéraux et des tuiles. C'est la technique des vraies BrickHeadz, et elle sert aussi pour l'objectif 2.
2. **Détails en pièces dédiées** : tuiles sur les dessus visibles, pentes courbes pour le bec et les cheveux, accessoires (lanterne, parapluie).
3. **Revoir la mesure** avec Florian : la reconnaissance passe avant le volume. CONTRIBUTING §2 est à mettre à jour si on le décide.

## Fichiers
- Modèles : `data/atelier/donald-v2` (v126), `robin-v2` (v132), `hagrid-v2` (v122). Chacun a son export LDraw dans `export/`.
- Les photos et les vignettes officielles LEGO ne sont pas dans le dépôt.
