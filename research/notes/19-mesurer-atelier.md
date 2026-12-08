---
title: "L'Atelier : premiers chiffres, et comment le mesurer vraiment"
date: 2026-12-01
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
cover: /research/assets/19-cover.jpg
summary: Premier bilan de l'Atelier (outils MCP pour que Claude conçoive en LEGO) sur trois modèles construits avec lui : le défi costume (v1 recolorée, puis refait de zéro avec raie et col en V) et la mascotte Claude Code. Tout se monte, les erreurs sont vues au moment où elles se produisent, mais la mesure « avec ou sans Atelier » reste à faire.
tags: atelier, outils, mcp, méthode, mesure
metrics: défi costume v1 = 13 actions ; défi costume de zéro = 47 actions, 126 pièces ; mascotte = 43 actions, 168 pièces ; erreurs trouvées tard = 0 ; contrôle = vert sur les trois
---

## Objectif
Savoir si l'Atelier (cahier des charges : `docs/cahier-des-charges-atelier.md`) rend vraiment la conception pièce par pièce plus rapide et plus fiable que les scripts Python écrits à la main (notes 03 et 17). Cette note donne les premiers chiffres et pose le protocole de la vraie mesure.

## Ce qui a été construit avec l'Atelier

| Modèle | Point de départ | Actions | Pièces | Contrôle complet |
|---|---|---|---|---|
| Défi costume, v1 | Marty McFly (41611, 2ᵉ figurine), importé | 13 | 114 | vert |
| Défi costume, refait de zéro | squelette caché de Marty + 4 modules, puis retouches | 47 | 126 | vert |
| Mascotte Claude Code | rien (objectif 2 : aucun a priori BrickHeadz) | 43 | 168 | vert |

« Actions » = modifications enregistrées dans le journal du modèle (`data/atelier/<nom>/journal.jsonl`). Les lectures (rendus, comparaisons, recherches de pièces) n'y sont pas comptées.

**Défi costume, refait de zéro.** Les modules de Marty donnent 117 pièces justes en 5 appels. Ensuite, d'après l'image :
- une **raie au milieu** (deux pentes courbes 2 × 2 à l'avant, des pentes 2 × 1 qui descendent vers les côtés ; leurs arêtes forment la raie), qui manquait en v3 (note 17) ;
- un **col en V** (quarts de rond bleu marine sur briques à tenon de face) ;
- une frange et des cheveux sur les côtés.

![Défi costume refait de zéro](/research/assets/19-costume-v1.png)

Comparaison avec l'image cible (une image Gemini : c'est une inspiration, pas une mesure publiable). La silhouette commune passe de 0,908 (v1 recolorée) à 0,922.

![Image cible et rendu sous la même caméra](/research/assets/19-costume-v1-cible.png)

**Mascotte Claude Code** (à partir d'une photo d'une impression 3D) :
- 8 jambes ;
- un corps plein, avec des bras ;
- une face posée sur des briques à tenons latéraux (SNOT) ;
- des yeux `>` et `<` dessinés en pixels avec des tuiles noires ;
- la face, le dessus et le dessus des bras couverts automatiquement en tuiles.

![Mascotte Claude Code](/research/assets/19-claude-code.png)

## Ce qui est mieux
- **Les erreurs sont vues au moment où elles se produisent.** Chaque pose renvoie le contrôle. Dans la note 17, deux erreurs (une frange qui volait, une collision des pentes) n'avaient été vues qu'en relançant le script entier. Ici, toutes ont été signalées à l'action qui les causait :
  - une pente qui volait ;
  - une pose qui traversait une pièce ;
  - un décalage d'un demi-tenon ;
  - une plaque posée dans le mauvais sens ;
  - une pièce qui n'existe pas dans la couleur choisie (la 30414 en orange).
- **Pas de géométrie à la main.** Le script du défi faisait 204 lignes de Python avec des matrices. Ici, on écrit « accroche cette tuile sur p54.M5, face vers l'avant ».
- **Le savoir des officielles est réutilisé** : squelette, modules par zone, plus proche officielle.
- **Le rendu montre ce que les chiffres ne montrent pas** : règles graduées, numéros des pièces, comparaison avec l'image sous la même caméra.

## Ce qui ne marche pas encore
1. **Les orientations restent laborieuses.** Le quart de rond a demandé 4 essais. Trois fois, il a fallu revenir à Python pour retrouver un nom de point (`F72`, `p125.M62`) à partir d'une position. *Corrigé depuis :*
   - `place` cale la pièce sur la liaison valide la plus proche (`snap`) ;
   - `free_snaps(at=…)` trouve un point par sa position ;
   - `attach(haut=…, avant=…)` choisit directement l'orientation.
2. **Trop d'appels répétitifs, et des réponses trop longues.** Il a fallu 12 appels identiques pour les ancrages de la face. *Corrigé depuis :* l'outil `copy` pose une série de copies décalées, et les réponses sont courtes quand tout va bien. Le code mode de Claude Code devrait réduire encore le nombre d'appels.
3. **Le remplissage est naïf.** Il met des briques pleines (80 dans le corps de la mascotte), sans croiser les joints. Le moteur ne vérifie pas la solidité : « rien ne vole » ne veut pas dire « tient en main ».
4. **La caméra se trompe sur les formes ambiguës.** Sur la boîte de la mascotte, elle a pris une vue d'en haut. On peut maintenant lui indiquer l'angle approximatif (`compare_image(camera=…)`).
5. **Le moteur a des limites connues** :
   - trop tolérant entre deux pièces reliées ;
   - 6 fausses alertes sur les 101 officielles avec la règle « pièce posée dans une brique » ;
   - 343 pièces « qui volent » sur les officielles, comme `buildcheck`.
6. **L'outil ne propose pas de technique.** Le choix (face SNOT, yeux en pixels, rouleaux de cheveux) reste entièrement à Claude.

## Pas encore mesuré
Les chiffres ci-dessus ne disent pas si l'Atelier fait **mieux que sans lui**. Il manque une comparaison sur la même tâche, avec les mêmes mesures.

**Protocole de la vraie mesure**
- **Échantillon fixe** :
  - le défi costume ;
  - la tortue (note 03) ;
  - 4 des 12 formes de la note 15 dont la vraie LEGO existe (pour le volume commun) ;
  - un objet hors BrickHeadz (la mascotte).
- **Trois conditions** : scripts Python à la main (comme la note 17) ; Atelier, un appel d'outil à la fois ; Atelier en code mode (des scripts qui enchaînent les outils).
- **Mesures** :
  - volume commun avec la vraie LEGO (mesure principale), quand elle existe ;
  - contrôle complet vert à la fin (obligatoire) ;
  - nombre d'appels, contexte consommé, durée ;
  - erreurs trouvées tard (après la dernière modification de la zone fautive) ;
  - avis de Florian (« on reconnaît le sujet : oui / non »).

## Prochaine étape
1. Lancer la condition « code mode » dans une session neuve, sur le même échantillon.
2. Remplissage creux, joints croisés et score de solidité (point 3).
3. Bibliothèque de techniques tirées des sets officiels (paquet `omr`, lot V2 du cahier des charges).

## Fichiers
- Modèles : `data/atelier/costume-v1` (repère v47), `data/atelier/claude-code` (repère v43). Export LDraw : `data/atelier/claude-code/export/claude-code-v43.ldr`.
- Outils : `brickforge/atelier/` ; auto-test : `python -m brickforge.atelier.selftest`.
- La photo de la mascotte n'est pas dans le dépôt (droits inconnus).

---
*Erratum (2026-12-06) : chemins mis à jour après le passage en monorepo : `brickforge/atelier/` est maintenant `apps/atelier/`, et l'auto-test se lance avec `python -m atelier.selftest`.*
