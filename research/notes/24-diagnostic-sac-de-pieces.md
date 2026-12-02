---
title: "Diagnostic : reconstruire une officielle avec son sac de pièces"
date: 2026-12-02
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Le modèle de langage est-il le frein ? On donne à Claude la liste exacte des 109 pièces de Mickey (41624-1) et la photo de la boîte, sans le plan. En 3 passes, il obtient un Mickey reconnu à 85 %, mais laid, et il ne place que 57 pièces du sac. Le frein est surtout spatial, avec deux limites d'outil. Le juge à l'aveugle ne distingue pas cette version de l'officielle : il faut le calibrer contre des humains."
cover: /research/assets/24-cover.jpg
tags: atelier, code mode, brickheadz, diagnostic, juge visuel
metrics: Mickey reconstruit = reconnu à 85 % (officielle 85 %), beauté 5/10 selon le juge (officielle 6,5/10), 66 pièces dont 57 du sac (sac de 109), volume commun 56,1 % ; contrôle = vert
---

## Objectif
Florian se demande si le modèle de langage est le vrai frein (note 23). On fait un test qui tranche :
- Claude reçoit la **liste exacte des pièces** d'une officielle qu'il n'a jamais ouverte, et la photo de la boîte, mais **pas le plan**.
- **S'il n'y arrive pas**, le frein est le raisonnement dans l'espace : il ne sait pas où mettre les bonnes pièces.
- **S'il y arrive**, le frein est le choix des pièces et des idées.

## Méthode
- **Cible** : Mickey Mouse, set 41624-1, 109 pièces et 41 références. Le modèle a été ouvert en lecture seulement pour lire sa liste de pièces, jamais affiché ni rendu avant la fin.
- **Biais à signaler** : en listant les modules de tête pour choisir une cible, l'outil a renvoyé une planche de vignettes de toutes les têtes (308 × 2000 pixels), où figurait celle de Mickey. Elle était trop petite pour en lire la construction.
- **Ce que Claude a vu dans la liste**, avant de construire :
  - les oreilles sont des **assiettes de minifig** (6256) ;
  - les gants sont des **plaques à clip blanches** (11476) ;
  - la queue est un **fouet** (88704) ;
  - le short est une **brique imprimée de deux boutons** (3010pzt) ;
  - la bosse du haut du visage est faite de briques à dessus courbe (6091), et le nez est posé sur une plaque à tenon central (15573).
- **3 passes**, comme pour une construction normale ; `check` vert à la fin.
- **Juge** : le test à l'aveugle de la note 23, passé aussi sur le rendu de l'officielle, avec en plus une note de beauté sur 10.

## Résultats
En haut, la reconstruction ; en bas, l'officielle, sous le même rendu.

![Reconstruction / officielle](/research/assets/24-cover.jpg)

| | Reconstruction | Officielle |
|---|---|---|
| Reconnu comme Mickey (juge à l'aveugle) | 85 % | 85 % |
| Beauté et finition (juge) | 5/10 | 6,5/10 |
| Pièces | 66, dont 57 du sac | 109 |
| Références | 28 | 41 |
| Volume commun | 56,1 % | — |

- **Pièces hors du sac (9)** : 6 tuiles 1 × 2 noires et 1 tuile 2 × 2 posées par `cover`, et 2 briques à tenon latéral pour monter les oreilles.
- **Lignes du sac non utilisées (26)**, entre autres : les 4 plaques à 2 tenons sur le bord (33909), les 2 pentes courbes doubles (93273) et les plaques d'angle du dessus de la tête, les 2 plaques à tenons latéraux blanches (99206) des gants, le fouet, l'équerre, la goupille, et 4 des 6 plaques jaune-orangé des chaussures.

## Ce qui a coincé
**1. L'espace, d'abord.** Avec les bonnes pièces sous la main, Claude n'a pas su où mettre 40 % du sac.
- **La tête est trop étroite** : 4 tenons au lieu de 6. L'officielle a une tête **plus large que le corps**, et Claude a gardé le gabarit carré des notes 20 à 23.
- **Le museau manque.** L'officielle a un bandeau beige qui déborde sur toute la largeur, sous les yeux.
- **Les deux bosses beiges sont mal orientées.** Elles sont mises à plat sur la face, au lieu de dessiner les deux lobes arrondis du haut du masque.
- **Les chaussures** sont deux blocs orange collés. L'officielle a deux chaussures jaune-orangé séparées, plates et allongées.
- **Les gants** sont posés à plat sur les côtés. Sur l'officielle, ils pendent au bout de bras noirs.
- Les 4 plaques 33909 et les 2 pentes doubles 93273 servent sûrement au crâne arrondi. Claude n'a pas trouvé comment.

**2. Deux limites d'outil.**
- **L'assiette dans un clip** : l'officielle tient ses oreilles avec des clips verticaux (60897). L'Atelier ne connaît pas le bord de l'assiette comme une barre, donc l'accroche est refusée. Il a fallu poser l'assiette sur un tenon, avec deux pièces hors du sac.
- **Les impressions ne sont pas rendues** : les boutons du short sont invisibles. Le juge les a cherchés.

**3. Le juge n'est pas fiable pour la beauté.**
- La reconnaissance est la même (85 %), alors que l'écart saute aux yeux.
- La beauté est notée 5 contre 6,5 : l'écart est bien trop serré, et un humain mettrait l'officielle beaucoup plus haut.
- Le juge sait dire « c'est Mickey ». Il ne sait pas dire « c'est bien fait ».

## Conclusions
1. **Le modèle de langage est bien un frein, et c'est d'abord un frein spatial.** Même avec le sac exact et la photo, la reconstruction est reconnaissable mais n'a ni les proportions ni la finesse de l'officielle. Le problème n'est pas seulement de choisir les pièces : il faut savoir les orienter et les combiner en 3D, et c'est là que Claude échoue.
2. **La reconnaissance est facile, la qualité est difficile.** Les traits signature (oreilles, masque beige, short rouge, gants blancs) suffisent pour 85 %. Ce qui fait une belle officielle, ce sont les proportions et des dizaines de petites solutions (lobes, museau, crâne arrondi, chaussures). Claude ne les trouve pas seul.
3. **Les directions de la note 23 se confirment.**
   - **Assembler des sous-ensembles résolus**, classés par rôle (crâne arrondi, museau, chaussures, gants qui pendent), au lieu de faire inventer la géométrie à Claude.
   - **Chercher plutôt que deviner** : générer beaucoup de variantes par trait et les faire trier par un juge.
   - **À plus long terme, un modèle entraîné** sur des constructions LEGO : il apprendrait les solutions spatiales que le modèle de langage n'a pas.
4. **Le juge doit être calibré par des humains avant de servir à trier.** Il faut des comparaisons par paires faites par Florian et d'autres personnes, sur des officielles, nos modèles et des versions abîmées. Ensuite on mesure l'accord avec le juge, et on entraîne un modèle de préférence s'il le faut.

## Prochaine étape
1. **Calibrer le juge** : une trentaine de rendus, des comparaisons par paires faites par des humains, et l'accord avec le juge IA.
2. **Bibliothèque de sous-ensembles par rôle**, tirée des 101 officielles, et un essai où Claude assemble au lieu d'inventer.
3. **Outils** : clips qui tiennent le bord des assiettes et les poignées d'accessoires ; impressions dans le rendu.

## Fichiers
- Modèle : `data/atelier/diag-mickey` (v76, marqué « diagnostic : sac de pièces de 41624-1, 3 passes »), avec son export LDraw.
- Le rendu de l'officielle vient de sa reproduction LDraw, sous le rendu de l'Atelier. La photo de la boîte n'est pas dans le dépôt.
