---
title: "Copilote spatial : 15 architectures comparées à temps égal"
date: 2026-12-04
authors: Florian DEMARTINI, Claude (Anthropic)
status: terminé
summary: "15 architectures du copilote comparées à 40 min chacune : le pointeur sur la porteuse gagne nettement (+5,6 points, top 5 de 21,9 à 27,4 %), retirer des voisines à l'entraînement aide aussi (+2,2) ; tout ce qui ralentit perd, et les combinaisons ne s'additionnent pas d'elles-mêmes."
cover: /research/assets/27-classement.png
tags: copilote spatial, architecture, comparaison, transformeur, voxels, graphe
metrics: variantes = 15 ; temps = 40 min chacune (v14 : 90) ; questions du test = 3 000 ; référence top 5 = 21.9 % ; meilleure = v6_pointeur (27.4 %)
---

## Objectif
Le copilote (note 26) trouve la bonne accroche dans ses 5 premières propositions pour 23,7 % des questions du test. On cherche quelle architecture fait le mieux, à **données, temps et mesure identiques**.

## Protocole
- **Données** : le jeu de la note 26 refait avec 96 voisines, la porteuse de chaque voisine et la géométrie des points (562 474 questions d'entraînement).
- **Temps** : 40 min d'entraînement chacune sur le Mac Studio (le nombre de pas dépend de la vitesse de la variante).
- **Mesure** : 3 000 questions du test, les mêmes pour toutes. Pièce imposée : la bonne accroche est-elle dans les 5 premières ? Une question dont la porteuse est hors des voisines de la variante compte comme ratée.
- **Modèle mesuré** : celui qui a la plus petite perte de validation pendant l'entraînement (`modele.pt`), pour toutes les variantes.
- **Écart à la référence** : apparié, avec un intervalle à 95 % par bootstrap sur les sets.

## Classement
![Classement](/research/assets/27-classement.png)

| Variante | Param. | Pas | Top 1 | **Top 5** | Top 10 | Complète top 5 | Écart top 5 vs v0 [IC 95 %] | Gagnées / perdues |
|---|---|---|---|---|---|---|---|---|
| v0_reference | 16.9 M | 11189 | 9.2 % | **21.9 %** | 29.1 % | 11.5 % | — |  |
| v1_gros | 41.5 M | 4948 | 9.1 % | **19.8 %** | 26.4 % | 10.7 % | -2.0 [-3.5 ; -0.8] | 129 / 190 |
| v2_96 | 17.0 M | 5822 | 8.6 % | **19.3 %** | 26.0 % | 10.7 % | -2.5 [-3.9 ; -1.5] | 123 / 199 |
| v3_ou_dabord | 16.9 M | 11247 | 9.6 % | **22.8 %** | 29.6 % | 12.6 % | +1.0 [-0.1 ; +2.1] | 186 / 157 |
| v4_distances | 16.9 M | 10951 | 10.3 % | **23.0 %** | 29.6 % | 11.8 % | +1.2 [+0.2 ; +2.3] | 157 / 122 |
| v5_liens | 16.9 M | 10939 | 10.4 % | **22.4 %** | 29.6 % | 12.5 % | +0.6 [-0.4 ; +1.6] | 153 / 136 |
| v6_pointeur | 17.2 M | 10969 | 11.4 % | **27.4 %** | 34.9 % | 15.3 % | +5.6 [+4.4 ; +7.1] | 261 / 94 |
| v7_points_geo | 17.2 M | 10155 | 9.7 % | **21.5 %** | 27.9 % | 12.3 % | -0.4 [-1.3 ; +0.7] | 140 / 151 |
| v8_voxels | 18.7 M | 2509 | 6.7 % | **14.5 %** | 19.6 % | 7.3 % | -7.4 [-9.0 ; -5.9] | 96 / 317 |
| v9_graphe_pur | 16.9 M | 10932 | 8.8 % | **19.3 %** | 25.7 % | 9.5 % | -2.6 [-3.8 ; -1.5] | 120 / 198 |
| v10_profond_etroit | 14.5 M | 10866 | 9.5 % | **21.7 %** | 28.1 % | 11.8 % | -0.2 [-1.2 ; +0.8] | 141 / 146 |
| v11_aux_masque | 16.9 M | 9801 | 9.7 % | **22.6 %** | 29.9 % | 12.0 % | +0.8 [-0.2 ; +1.8] | 162 / 139 |
| v12_bruit | 16.9 M | 11205 | 10.3 % | **24.0 %** | 31.2 % | 12.8 % | +2.2 [+1.2 ; +3.5] | 185 / 120 |
| v13_combo | 19.3 M | 2386 | 6.8 % | **15.6 %** | 21.8 % | 7.5 % | -6.3 [-7.9 ; -5.0] | 114 / 302 |
| v14_combo_long | 19.3 M | 5364 | 9.1 % | **19.9 %** | 27.3 % | 10.7 % | -1.9 [-3.5 ; -0.3] | 161 / 219 |

![Courbes](/research/assets/27-courbes.png)

![Champs et thèmes](/research/assets/27-champs-themes.png)

## Variante par variante
### v0_reference
- **Question** : Référence : le modèle du deuxième entraînement, réentraîné 40 min dans les mêmes conditions.
- **Résultat** : top 5 = 21.9 %
- **Lecture** : référence **reproductible** : le deuxième entraînement donnait 23,7 % sur tout le test, on retrouve 23,1 % ici sur les questions où la porteuse est visible (94,8 %). Les intervalles font environ ±1 point : un écart de moins de 1 point ne veut rien dire. **Ce qui bloque, c'est trouver où accrocher** : porteuse 47 %, point de la porteuse 44 % ; une fois l'endroit trouvé, la façon d'accrocher est presque toujours juste (sens, glissement, mon point : 80 à 88 %). La rotation (61 %) est le deuxième point faible. **BrickHeadz est le thème le plus facile** (32 %), Technic le plus dur (16 %). La courbe monte encore à 37 min : les conclusions valent à 40 min d'entraînement.

### v1_gros
- **Question** : Manque-t-il simplement de taille ?
- **Changement** : largeur 512, 12 couches (au lieu de 384 et 8)
- **Résultat** : top 5 = 19.8 %, écart -2.0 points [-3.5 ; -0.8]

![v1_gros](/research/assets/27-v1.png)

- **Lecture** : **la taille n'est pas le frein, à 40 min.** À nombre de pas égal, v1 apprend un peu mieux que v0 (perte 1,304 contre 1,315 vers 5 000 pas), mais il est 2,25 fois plus lent : 4 948 pas seulement, et 2 points sous la référence. La rotation (-4,1) et la porteuse (-1,9), les champs qui demandent le plus d'entraînement, sont les plus touchés. Le modèle manque d'exemples vus, pas de capacité. Plus gros n'a de sens que pour un entraînement de plusieurs heures, et d'abord avec l'architecture gagnante.

### v2_96
- **Question** : Voir plus loin aide-t-il ?
- **Changement** : 96 voisines au lieu de 48
- **Résultat** : top 5 = 19.3 %, écart -2.5 points [-3.9 ; -1.5]

![v2_96](/research/assets/27-v2.png)

- **Lecture** : **voir plus loin n'aide pas : 48 voisines suffisent.** v2 récupère 157 questions dont la porteuse était hors de vue, mais n'en réussit **aucune** : ces porteuses lointaines sont rares et il ne va pas les chercher. Le reste ne fait que coûter : deux fois plus de candidates pour la porteuse (moins bon à nombre de pas égal : perte 1,351 contre 1,315 à 5 000 pas) et deux fois plus lent (5 822 pas). À questions comparables, il est sous la référence sur tous les champs (rotation 54,5 % contre 60,7 %). Les 5 % de porteuses hors de vue sont une limite sans importance pratique pour l'instant. **Question ouverte** : avec le pointeur (v6), le nombre de candidates ne coûte presque plus rien à apprendre ; reste la lenteur. À tester : v6 + 96 et v6 + 32 voisines.

### v3_ou_dabord
- **Question** : Choisir l'endroit avant la pièce aide-t-il ?
- **Changement** : la réponse commence par la porteuse et son point
- **Résultat** : top 5 = 22.8 %, écart +1.0 points [-0.1 ; +2.1]

![v3_ou_dabord](/research/assets/27-v3.png)

- **Lecture** : **l'ordre compte, mais aucun n'écrase l'autre à 40 min.** Choisir l'endroit d'abord fait gagner 4,9 points sur la pièce et en perdre 2 sur la porteuse ; la perte totale est plus basse (1,238 contre 1,261), mais le gain en top 5 (+1,0) n'est pas démontré. **Intérêt surtout pour le builder** : « où » d'abord permet de demander « qu'est-ce qui va ici ? » sur un point libre choisi. À garder en option, et à combiner avec le pointeur qui rend le choix de la porteuse plus facile.

### v4_distances
- **Question** : Lui donner les distances 3D directement aide-t-il ?
- **Changement** : biais de distance dans l'attention
- **Résultat** : top 5 = 23.0 %, écart +1.2 points [+0.2 ; +2.3]

![v4_distances](/research/assets/27-v4.png)

- **Lecture** : **effet faible et fragile.** Top 5 +1,2 avec un intervalle qui frôle zéro, mais la perte de validation (1,265 contre 1,260) et la précision par champ ne bougent pas : le modèle reçoit déjà les positions et en déduit les distances seul. Avec 14 variantes comparées, un écart de cette taille peut venir du hasard. Pas un gain établi : à confirmer en combinaison avec v6 (essai v6 + v12 + v4).

### v5_liens
- **Question** : Lui montrer le graphe (qui tient sur qui) aide-t-il ?
- **Changement** : biais de lien dans l'attention
- **Résultat** : top 5 = 22.4 %, écart +0.6 points [-0.4 ; +1.6]

![v5_liens](/research/assets/27-v5.png)

- **Lecture** : **pas d'effet démontré (+0,6 [-0,4 ; +1,6]).** Le graphe était déjà dans chaque jeton (porteuse de chaque voisine, 7e champ) : le biais de lien n'apporte pas d'information nouvelle, seulement une façon de la lire, que le modèle trouve seul. Seule trace : la porteuse +1,7 point, trop faible pour conclure. **Ce qui compte, c'est que l'information soit là, pas qu'on la lui mâche.** À vérifier avec v9 (le graphe sans les positions).

### v6_pointeur
- **Question** : Désigner la porteuse plutôt que donner son numéro aide-t-il ?
- **Changement** : pointeur sur le contexte
- **Résultat** : top 5 = 27.4 %, écart +5.6 points [+4.4 ; +7.1]

![v6_pointeur](/research/assets/27-v6.png)

- **Lecture** : **le gagnant net (+5,6 [+4,4 ; +7,1]), partout et pour une raison claire.** Le pointeur adapte la forme de la sortie au problème (choisir un élément de la scène plutôt que retrouver son numéro de place). Il apprend **deux fois plus vite** : la perte finale de v0 (1,261) est atteinte en 5 000 pas au lieu de 11 000. Le gain est concentré sur la porteuse (+8,1), sans effet de bord sur les autres champs ; tous les thèmes progressent (BrickHeadz +9,2) ; réponse complète top 5 de 11,5 à 15,3 %. Pas une règle : le modèle apprend seul quoi comparer. **v6 devient la nouvelle référence.** Prochains verrous : le point de la porteuse (46 %) et la rotation (61 %) ; même porteuse juste, la bonne accroche n'est dans le top 5 que 43 % du temps. Pistes : pointer aussi sur les points réels de la porteuse ; masquer les places vides du pointeur.

### v7_points_geo
- **Question** : Décrire un point par sa géométrie plutôt que par son nom aide-t-il ?
- **Changement** : points décrits par position, axe, type ; seuls les points existants sont permis
- **Résultat** : top 5 = 21.5 %, écart -0.4 points [-1.3 ; +0.7]

![v7_points_geo](/research/assets/27-v7.png)

- **Lecture** : **pas d'effet sur sa cible (-0,4 [-1,3 ; +0,7]), et un effet de bord sur la rotation (-4,5).** Les points visés ne bougent pas : le modèle connaissait déjà les points de chaque pièce. Contrairement au pointeur de v6, la géométrie passe par un petit réseau qui ne voit pas la scène, et le point choisi est relu par son nom. La baisse de rotation se retrouve dans v13 et v14 qui contiennent ce module : **suspect pour les combinaisons.** À retenter seulement comme vrai pointeur sur les points de la porteuse, représentés dans le contexte.

### v8_voxels
- **Question** : Voir l'espace en voxels aide-t-il ?
- **Changement** : grille 3D 16³ (plein / dessus libre) lue par une convolution 3D
- **Résultat** : top 5 = 14.5 %, écart -7.4 points [-9.0 ; -5.9]

![v8_voxels](/research/assets/27-v8.png)

- **Lecture** : **échec, pas seulement par lenteur.** 4,5 fois plus lent (2 509 pas), et moins bon même à nombre de pas égal (perte 1,470 contre 1,432 à 2 000 pas) : la grille redonne en grossier (cubes d'un tenon) ce que le modèle a déjà en exact (positions et boîtes). Tous les champs reculent, la rotation surtout (-9,6). **Les voxels ne serviront que comme entrée de cible** (« construis dans cette forme »), où ils apportent une information nouvelle, pas pour décrire la scène.

### v9_graphe_pur
- **Question** : La géométrie lui sert-elle vraiment ?
- **Changement** : aucune position, seulement les pièces et les liens
- **Résultat** : top 5 = 19.3 %, écart -2.6 points [-3.8 ; -1.5]

![v9_graphe_pur](/research/assets/27-v9.png)

- **Lecture** : **la géométrie sert, mais surtout pour choisir où.** Sans positions, seule la porteuse recule nettement (-4,3) ; le reste bouge à peine (point de la porteuse -1,2, rotation -0,7) car l'accroche s'exprime dans le repère de la porteuse, où le graphe suffit. Le graphe seul porte déjà beaucoup (19,3 % contre 21,9 %). Confirme le choix du repère de la porteuse, et que les positions sont l'information clé du « où ».

### v10_profond_etroit
- **Question** : Profondeur plutôt que largeur ?
- **Changement** : largeur 256, 16 couches
- **Résultat** : top 5 = 21.7 %, écart -0.2 points [-1.2 ; +0.8]

![v10_profond_etroit](/research/assets/27-v10.png)

- **Lecture** : **sans effet (-0,2 [-1,2 ; +0,8]).** Courbes, champs et thèmes identiques à v0, avec 2,4 M de paramètres en moins. Profondeur ou largeur, à budget égal, la forme du modèle n'est pas le levier.

### v11_aux_masque
- **Question** : Deviner des pièces cachées l'aide-t-il à comprendre la scène ?
- **Changement** : 15 % des voisines cachées, à deviner
- **Résultat** : top 5 = 22.6 %, écart +0.8 points [-0.2 ; +1.8]

![v11_aux_masque](/research/assets/27-v11.png)

- **Lecture** : **léger mieux, non démontré (+0,8 [-0,2 ; +1,8]), obtenu avec 12 % de pas en moins.** Perte de validation 1,257, la meilleure après v6 et v3 ; porteuse +2,5, rotation -2,2. Deviner les pièces cachées aide un peu à comprendre la scène. Tâche annexe qui paye plutôt sur des entraînements longs : en réserve pour l'entraînement long.

### v12_bruit
- **Question** : Est-il plus robuste s'il apprend avec des voisines manquantes ?
- **Changement** : 20 % des voisines retirées (jamais la porteuse)
- **Résultat** : top 5 = 24.0 %, écart +2.2 points [+1.2 ; +3.5]

![v12_bruit](/research/assets/27-v12.png)

- **Lecture** : **deuxième gain démontré (+2,2 [+1,2 ; +3,5]), gratuit.** Retirer 20 % des voisines agit comme une régularisation : même courbe que v0 jusqu'à 6 000 pas, puis v12 continue quand v0 stagne (perte 1,253 contre 1,260). Tous les thèmes progressent, la porteuse surtout (+2,4). Différence avec v11 : v11 cache seulement le nom (la position reste, et la position est l'information clé, cf. v9) et ajoute une tâche qui coûte 12 % de pas ; v12 efface la voisine entière, sans tâche en plus, ce qui force la robustesse, exactement la situation du builder (scène incomplète). Gain en partie distinct du pointeur : 73 des 185 questions gagnées ne le sont pas par v6 ; l'union des deux fait 31,2 %. **Candidat n°1 pour la combinaison avec v6.**

### v13_combo
- **Question** : Les améliorations structurelles s'additionnent-elles ?
- **Changement** : v4 + v5 + v6 + v7 + v8
- **Résultat** : top 5 = 15.6 %, écart -6.3 points [-7.9 ; -5.0]

![v13_combo](/research/assets/27-v13.png)

- **Lecture** : **les améliorations ne s'additionnent pas (-6,3 [-7,9 ; -5,0]).** À nombre de pas égal, le combo fait mieux que v0 grâce au pointeur (perte 1,417 contre 1,432 à 2 000 pas) mais moins bien que v6 seul (1,377) : les modules sans effet en solo (v7, v8) dégradent, la rotation surtout (51 % contre 61 %), et les voxels le ralentissent 4,5 fois (2 386 pas).

### v14_combo_long
- **Question** : La combinaison progresse-t-elle avec plus de temps ?
- **Changement** : v13 avec 90 min au lieu de 40
- **Résultat** : top 5 = 19.9 %, écart -1.9 points [-3.5 ; -0.3]

![v14_combo_long](/research/assets/27-v14.png)

- **Lecture** : **même 90 min ne suffisent pas (-1,9 [-3,5 ; -0,3]).** La porteuse progresse (51,1 %, le pointeur fonctionne), mais la rotation reste bloquée à 52 % : les deux suspects (points géométriques, voxels) sont présents. À 5 000 pas, perte 1,282 contre 1,261 pour v6 seul. **Combiner seulement les gains démontrés, un par un.**

## Ce qu'on retient
- **Un vrai gagnant : le pointeur (v6), +5,6 points** [+4,4 ; +7,1]. Désigner la porteuse dans la scène au lieu de donner son numéro : le modèle apprend deux fois plus vite, la porteuse passe de 47 à 55 %, tous les thèmes progressent (BrickHeadz +9). **Nouvelle référence.**
- **Un second gain, gratuit : retirer 20 % des voisines à l'entraînement (v12), +2,2 points** [+1,2 ; +3,5]. Régularisation, utile aussi au builder qui travaille sur des scènes incomplètes ; en partie distinct du pointeur (l'union des deux atteint 31,2 %).
- **À 40 min, le temps de calcul est la ressource rare.** Tout ce qui ralentit perd : plus gros (v1, -2,0), plus de voisines (v2, -2,5), voxels (v8, -7,4), combo (v13, -6,3). Plus gros n'est pas plus bête (v1 apprend un peu mieux à pas égal) : la taille attendra un entraînement long.
- **L'information compte, pas la façon de la mâcher.** Distances (v4, +1,2, fragile), liens (v5, +0,6), forme du modèle (v10, -0,2), points géométriques (v7, -0,4) : rien de net, parce que le modèle avait déjà l'information. À l'inverse, retirer les positions coûte (v9, -2,6), sur la porteuse.
- **Les gains ne s'additionnent pas d'eux-mêmes.** Le combo de tout (v13, v14) fait pire que le pointeur seul, même en 90 min ; les modules sans effet en solo dégradent la rotation (52 % contre 61 %).
- **Le verrou restant : où accrocher sur la porteuse et comment tourner.** Même porteuse juste, la bonne accroche n'est dans le top 5 que 43 % du temps ; point de la porteuse 46 %, rotation 61 %.
- Limites : 40 min par variante, un seul entraînement chacune (pas de répétition avec d'autres graines), 14 comparaisons au seuil de 95 % : les écarts proches de zéro (v3, v4, v5, v11) restent à confirmer.

| Verdict | Variantes |
|---|---|
| ✅ Garder | v6 pointeur, v12 bruit |
| 🔁 À confirmer en combinaison | v4 distances, v3 « où » d'abord, v11 masque (entraînement long) |
| ⏸ Plus tard (entraînement long) | v1 plus gros |
| ❌ Abandonner pour la scène | v2 96 voisines, v7 points géométriques, v8 voxels (à garder pour la cible), v9 sans positions, v10, combos |

## Prochaine étape
Essais retenus pendant la lecture (à lancer après accord) :
- **v6 + v12** : les deux gains démontrés s'additionnent-ils ? (avec et sans v4)
- **v6 + 96 voisines** et **v6 + 32 voisines** : avec le pointeur, voir plus loin aide-t-il, ou vaut-il mieux voir moins et faire plus de pas ?
- Corrections : masquer les places vides du pointeur ; mesurer le test de fin d'entraînement sur le modèle gardé.
- Piste pour le verrou restant : un pointeur sur les **points réels** de la porteuse, représentés dans le contexte.

Puis la meilleure combinaison devient la base du **copilote conditionné** (vecteur de cible) et d'un entraînement long.
