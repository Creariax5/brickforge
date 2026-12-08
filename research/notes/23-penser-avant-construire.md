---
title: "Penser avant de construire : checklist de conception et test à l'aveugle"
date: 2026-12-02
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "Florian juge qu'on est loin des officielles parce qu'on copie la photo au lieu de réfléchir à ce qui rend le sujet reconnaissable. On écrit une checklist de conception (identité, format, mouvement, surprise, pièces, contraintes, jugement) et on la teste sur un sujet neuf, un chef cuisinier, jugé par un test de reconnaissance à l'aveugle. Le chef est reconnu à 70 % ; ce test donne aussi 80 % pour Donald v3, 70 % pour Robin v3 et 0 % pour Hagrid v3."
cover: /research/assets/23-cover.jpg
tags: atelier, code mode, brickheadz, conception, caricature, reconnaissance
metrics: chef = reconnu à 70 % (v1 et v2), 91 pièces, 18 références ; test à l'aveugle des v3 = Donald 80 %, Robin 70 %, Hagrid 0 % (pris pour un ninja) ; contrôle = vert
---

## Objectif
Après la note 22, Florian trouve qu'on reste « à des milliers de km » des BrickHeadz officielles. Selon lui, il ne manque pas une technique : il manque la **créativité**, c'est-à-dire un processus de réflexion avant de poser une pièce. Qu'est-ce qui rend ce sujet unique ? Qu'est-ce qui le rend reconnaissable ? Comment un caricaturiste fait-il un portrait reconnaissable en trois traits ?

On fait deux choses :
1. **Une checklist de conception**, valable pour une BrickHeadz comme pour n'importe quel objet : [docs/checklist-conception.md](https://github.com/Creariax5/brickforge/blob/main/docs/checklist-conception.md).
2. **Un essai sur un sujet neuf.** Le processus de réflexion est écrit sous chaque image.

## Diagnostic : ce qu'on faisait mal
- **On copiait au lieu de choisir.** La chaîne des notes 20 à 22 va de la photo aux couleurs par face, puis aux pièces. Elle se demande « comment remplir ce volume ? » et jamais « qu'est-ce qui fait que c'est lui ? ».
- **Les mesures récompensaient la copie.** Silhouette et volume mesurent la fidélité littérale, pas la reconnaissance. Hagrid v3 a la meilleure silhouette des trois (0,852), et pourtant personne ne le reconnaît (voir plus bas).
- **On ne laissait rien tomber.** Tous les détails étaient au même niveau.
- **On n'avait pas de répertoire de solutions** : pas de pièce détournée, pas d'accessoire.
- **On ne jugeait jamais si le modèle se lit**, seulement s'il tient.

## La checklist en bref
La checklist complète est dans `docs/checklist-conception.md`. Elle a 7 rubriques :
1. **Identité** : traits signature classés, test de la silhouette, test des 3 couleurs, écart à la norme, ce qu'on laisse tomber.
2. **Format** : BrickHeadz standard, allongée, mini (animal de compagnie) ou duo ; hors BrickHeadz, l'échelle.
3. **Mouvement et jeu** : ce qui bouge (les pattes de la tortue ?), ce qu'on tient en main, ce qui s'ouvre.
4. **Surprise** : ce que « seul LEGO ferait », par exemple l'appartement meublé caché à l'arrière de la borne d'arcade, ou un détournement de pièce.
5. **Solutions en pièces**, trait par trait, d'après les 101 officielles, avec 2 ou 3 variantes.
6. **Contraintes** : solidité, montage, budget.
7. **Jugement** : test de reconnaissance à l'aveugle, puis l'avis de Florian.

## Le test de reconnaissance à l'aveugle
C'est une nouvelle mesure, plus proche de ce qu'on cherche que le volume.
- Un agent (Claude Sonnet) reçoit seulement le rendu, sous un nom de fichier neutre, sans aucun contexte.
- Il doit dire ce que le modèle représente, avec 3 hypothèses et une confiance, puis ce qui l'aide et ce qui le gêne.
- Sa liste de gênes est aussi utile que son score : elle dit quel trait corriger.

On l'a d'abord passé sur les modèles de la note 22, pour avoir un point de comparaison :

| Modèle (note 22) | Première hypothèse | Confiance |
|---|---|---|
| Donald v3 | Donald Duck | 80 % |
| Robin v3 | Robin | 70 % |
| Hagrid v3 | « un ninja ou un personnage cagoulé » | **0 %** : Hagrid n'est dans aucune des 3 hypothèses |

Pour Hagrid, la carte de couleurs a produit une tête presque toute noire avec une fente chair : une **cagoule**. Le parapluie rose a été pris pour « une arme ou une bouteille ». Aucune mesure précédente ne l'avait vu.

## Essai : un chef cuisinier
On choisit un sujet **générique**, sans personnage sous licence. Il n'existe pas d'officielle à copier, et la reconnaissance ne peut venir que des traits choisis.

![Chef v1](/research/assets/23-chef-v1.png)

### Processus de réflexion (v1)
**1. Identité.** Qu'est-ce qui fait qu'on dit « un chef » au premier coup d'œil ?
- Trait 1, la **toque** : on la reconnaît à la silhouette, même en ombre noire. On **l'exagère** : un bandeau rond, puis un chapeau plus large en champignon, fait de 9 dômes. C'est la caricature de la toque plissée.
- Trait 2, la **veste blanche croisée** avec deux rangées de boutons.
- Trait 3, l'**ustensile en main** : un fouet. Il dit « cuisine » sans ambiguïté.
- Trait 4, la **grosse moustache** du chef de dessin animé. On l'exagère : elle dépasse de la tête de chaque côté.
- Trait 5, le **foulard rouge** au cou, et le **pantalon à damier** noir et blanc.
- Test des 3 couleurs : blanc, noir, rouge.
- Laissés de côté : le tablier, les détails des mains et les chaussures.

**2. Format.** BrickHeadz standard (tête 4 × 4), avec une plaque 6 × 6 comme socle nu.

**3. Mouvement et jeu.** Les mains tiennent de vrais accessoires de minifig : le **fouet** 79808 et la **cuillère** 80179.

**4. Surprise.** Rien dans cette version (voir les conclusions).

**5. Solutions en pièces.**
- Toque : brique ronde 4 × 4 (87081), plaque 6 × 6 et 9 cylindres à dôme 2 × 2 (30367c). C'est un **détournement** : chaque dôme est un pli de la toque.
- Moustache : 2 pentes courbes 3 × 1 noires (50950), posées sur les tenons de côté du visage et tournées vers l'extérieur.
- Nez : pente courbe 2 × 1 (11477) qui avance.
- Joues roses : tuiles rondes 1 × 1.
- Accessoires : l'Atelier ne connaît pas la poignée du fouet comme une barre, donc une **main à clip est impossible**. On tourne autour : une brique 1 × 1 à tenon latéral (87087) sert de poing, son tenon de côté pointe vers le haut, et l'accessoire s'enfonce dessus.
- Faces lisses en tuiles, comme dans la note 22.

**Test à l'aveugle (v1)** : « chef cuisinier » à 70 %, puis « pâtissier » à 15 %.
- Ce qui l'aide : la toque, les boutons, le foulard, le fouet.
- Ce qui le gêne : pas de nez visible, dos tout uni, moustache confondue avec un nœud papillon.

![Chef v2](/research/assets/23-chef-v2.png)

### Processus de réflexion (v2)
On corrige seulement les trois gênes du test, un trait à la fois :
- **nez** : couleur chair foncée, pour qu'il se détache du visage ;
- **dos** : cheveux bruns à l'arrière et en haut des côtés, ce qui encadre aussi le visage ;
- **sourcils** noirs au-dessus des yeux, pour que la moustache se lise comme un poil du visage et pas comme un nœud.

Une première version des sourcils en tuiles 1 × 2 formait un bandeau continu, qu'on aurait pris pour une frange : on l'a remplacée par une tuile 1 × 1 par œil.

**Test à l'aveugle (v2)** : toujours « chef cuisinier » à 70 %. La toque reste le trait décisif. Le testeur voit maintenant les cheveux. Mais il lit **le nez brun comme un museau**, et les yeux ronds avec les joues roses comme ceux d'un animal ou d'une mascotte (« un chien ou un ours cuisinier ? »).

## Conclusions finales
1. **Le processus marche pour ce qu'on lui demande.** Le sujet est reconnu au premier coup d'œil, pour 91 pièces et sans aucune base. Les traits choisis sont exactement ceux que le testeur cite : la toque, la veste à boutons, le foulard, le fouet. La fiche d'identité a fait le travail de tri qu'aucun de nos générateurs ne faisait.
2. **Un trait exagéré pèse plus que dix détails.** C'est la toque en champignon, une invention et pas une copie, qui porte la reconnaissance. Ce sont les deux pièces détournées (dômes et pentes courbes) qui donnent le caractère.
3. **Le test à l'aveugle est la mesure qu'il nous manquait.** Il a démasqué Hagrid v3 (0 %), que la silhouette notait comme le meilleur des trois. Il dit aussi quoi corriger.
4. **Corriger un trait peut en abîmer un autre.** En voulant montrer le nez, on l'a fait lire comme un museau. Chaque passe doit être retestée, et on garde la meilleure, pas la dernière.
5. **La partie « seul LEGO ferait ça » manque encore.** Il n'y a ni secret, ni fonction, ni clin d'œil. La checklist le demande, mais le générateur ne propose rien. Il faudra une idée par sujet, écrite dans la fiche avant de construire : par exemple une toque qui s'ouvre sur un petit gâteau caché.
6. **Limites du test.** Un seul testeur et un seul essai par rendu. Les personnages célèbres (Donald, Robin) sont plus faciles à nommer qu'un sujet générique. Le score reste un indice, et le dernier mot revient à Florian.

## Avis de Florian
« C'est pas mal », mais **la toque est tellement exagérée que les proportions ne vont plus : ça fait moche.** Il faut trouver un juste milieu.

- La toque fait 6 × 6 tenons sur une tête de 4 × 4, et 8 plates de haut sur une tête de 10 : elle écrase le personnage.
- Le test à l'aveugle ne mesure que la reconnaissance, pas la beauté. Il a récompensé cette toque, et Florian l'a jugée laide.
- **Ce n'est pas de la caricature.** Florian corrige le point de départ de cette note : une BrickHeadz n'est pas une caricature, qui déforme pour faire rire. C'est une **stylisation** : on simplifie le sujet dans le style du gabarit, on choisit ses traits signature et on les traduit fidèlement en pièces. Le regard du caricaturiste reste utile pour **choisir** les traits, mais pas pour les **grossir**.
- **Règle retenue** : on met un trait en valeur, mais il déborde d'au plus 1 tenon de chaque côté et reste nettement plus petit que la tête. Par exemple, pour le chef : une toque de 4 × 4 ou 5 × 5, avec 4 dômes et pas 9.

## Ce qui ne marche pas encore
- **Outil** : la poignée des accessoires de minifig n'est pas une barre dans l'Atelier, donc les vraies mains à clip ne marchent pas.
- **Outil** : le rendu ne dessine pas les impressions, donc les yeux restent des disques noirs, et ils font « animal ».
- **Visage** : le visage reste schématique (pas de bouche) ; la tête est jugée haute et étroite sous la toque.
- **Couleur** : la veste blanche ressort en gris clair dans le rendu.

## Prochaine étape
1. Repasser Hagrid avec la checklist : la fiche d'identité doit éviter la « cagoule ».
2. Refaire la toque du chef avec des proportions plus justes (4 dômes, largeur 4 à 5 tenons), et demander au testeur de juger aussi la beauté et les proportions.
3. Ajouter à la fiche une case **surprise** obligatoire, et l'essayer sur le chef (toque qui s'ouvre).
4. Faire du test à l'aveugle une étape automatique de fin de construction, avec 3 testeurs par rendu.
5. Côté outils : poignées d'accessoires reconnues comme barres, impressions dans le rendu.

## Fichiers
- Checklist : `docs/checklist-conception.md`.
- Modèle : `data/atelier/chef` (v92, marqué « chef v2 — après test à l'aveugle »), avec son export LDraw.
- Les photos et les vignettes officielles LEGO ne sont pas dans le dépôt.
