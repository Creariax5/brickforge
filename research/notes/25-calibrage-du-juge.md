---
title: "Calibrage du juge : une page pour que des humains comparent des modèles"
date: 2026-12-02
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "La note 24 a montré que le juge IA ne distingue pas une reconstruction maladroite de l'officielle. Avant de s'en servir pour trier, on le calibre contre des humains. On construit une page de comparaisons par paires : plusieurs calibreurs, plusieurs avis par paire, contrôles de cohérence et d'attention, scores Bradley-Terry pondérés, accord IA / humains. Elle est pensée pour une mise en ligne. 72 modèles de départ ; en simulation, le classement retrouvé corrèle à 0,95 avec le vrai."
cover: /research/assets/25-cover.jpg
tags: calibrage, juge visuel, évaluation humaine, comparaisons par paires
metrics: modèles de départ = 72 (38 officielles, 14 des nôtres, 20 abîmées) ; simulation = corrélation de rang 0,95, poids du calibreur au hasard 0,16 ; votes humains = 0 pour l'instant
---

## Objectif
Le test à l'aveugle (notes 23 et 24) a donné 85 % de reconnaissance au Mickey reconstruit comme à l'officiel, et 5/10 contre 6,5/10 en beauté. L'écart est visible à l'œil nu, mais le juge l'écrase presque. On ne peut pas trier des variantes avec un juge qu'on n'a pas vérifié.

Florian propose une page de calibrage :
- **chacun l'utilise quand il veut** ;
- **plusieurs calibreurs**, chacun peut en faire des centaines ;
- **deux personnes peuvent juger les mêmes paires**, ce qui donne plus d'avis et réduit l'erreur humaine ;
- **les nouveaux modèles s'ajoutent et sont notés** ;
- et tout doit pouvoir **passer en ligne** pour beaucoup de calibreurs.

## Méthode
Le code est dans le dossier à part `calibrage/`. Le mode d'emploi et la mise en ligne sont décrits dans `calibrage/README.md`.

![Page de calibrage](/research/assets/25-page.png)

**Pourquoi des comparaisons par paires.** « Lequel est le plus beau ? » est bien plus facile et stable que « note sur 10 ». Chacun a sa propre échelle de notes, mais deux personnes s'accordent plus souvent sur un choix entre deux modèles. Les choix sont ensuite convertis en scores par le modèle de **Bradley-Terry** (le principe du classement Elo).

**Deux questions.**
- **Beauté** : « lequel est le plus beau, le mieux construit ? », pour n'importe quelle paire.
- **Ressemblance** : « lequel ressemble le plus à X ? », seulement entre modèles du même sujet : l'officielle, nos versions et ses versions abîmées.

**Contre l'erreur humaine.**
- **Recouvrement** : 30 % des paires servies sont déjà jugées par d'autres, jusqu'à 3 avis par paire.
- **Répétitions** : 8 % des paires sont déjà jugées par la même personne, côtés inversés. On mesure sa cohérence.
- **Paires « or »** : dans 7 % des cas, une officielle est opposée à sa version abîmée (20 % de pièces enlevées ou recolorées). La réponse attendue est connue, ce qui mesure l'attention.
- Un vote en moins de 0,4 s est marqué « trop rapide ».
- **Chaque calibreur reçoit un poids.** Il baisse en cas d'échec aux paires « or », d'incohérence, de désaccord avec la majorité ou de votes trop rapides.
- **Rien ne trahit l'origine d'un modèle** : côtés tirés au sort, images recadrées à la même taille sur fond blanc, type de contrôle jamais envoyé au navigateur.

**Choix des paires.** Hors contrôles, on prend l'élément le moins jugé, opposé à un élément de score proche, car une paire serrée apprend le plus. Un nouveau modèle est donc proposé en priorité et noté vite.

**Le juge IA sur les mêmes paires.** On exporte les paires où les humains ont une majorité nette, avec des images aux noms neutres. Un agent les juge, et la page des résultats affiche son taux d'accord avec la majorité humaine.

**Pensé pour la mise en ligne.**
- Calibreurs anonymes : un pseudo et un jeton, sans compte ni adresse.
- Administration par clé (ajout de modèles, votes IA, export).
- Données hors dépôt, dans un dossier réglable.
- SQLite en mode WAL, avec un schéma portable vers PostgreSQL.
- Ce qui manque avant une ouverture large est listé dans le README : limite de débit, page d'information, droits sur les rendus d'officielles.

## Premier jeu de modèles (72)
Tous sont rendus de la même façon : Atelier, vue de 3/4, 600 px.
- **38 officielles** : les figurines seules et les 5 sujets qu'on a déjà travaillés (Donald, Robin, Hagrid, le panda, Mickey).
- **14 des nôtres** : les versions des notes 20 à 24 (mesure, sans base, faces lisses), le chef, le Mickey du diagnostic, la mascotte et le costume.
- **20 abîmées** : 10 officielles, chacune avec 20 % de pièces enlevées et avec 20 % de pièces recolorées.

## Vérification sans humains
On simule 6 calibreurs de 250 votes, avec un « vrai » score caché par modèle. L'un des six répond au hasard.
- **Corrélation de rang de 0,954** entre le vrai classement et le classement retrouvé (beauté, 72 modèles, 1 500 votes).
- Le calibreur au hasard est repéré : 53 % aux paires « or », 47 % d'accord avec la majorité, **poids 0,16**. Les autres ont un poids entre 0,76 et 0,88.

## Limites connues
- **Biais du décor** : certaines officielles ont un décor ou des accessoires sur le socle (jardin, lanterne), et nos modèles presque jamais. Pour la beauté, ça avantage les officielles pour une raison autre que la construction.
- **Pas de rendu des impressions**, ce qui est pareil pour tous les modèles.
- **Droits** : les rendus d'officielles viennent de reproductions LDraw. À vérifier avant une mise en ligne publique.
- Il n'y a encore **aucun vote humain** : les conclusions sur le juge viendront avec les votes.

## Prochaine étape
1. Florian et d'autres font quelques centaines de comparaisons.
2. On fait juger les mêmes paires par l'IA et on mesure l'accord.
3. Si l'accord est faible, on entraîne un modèle de préférence sur les choix humains. Dès qu'il y a assez de votes, on regarde aussi quels traits font gagner un modèle.

## Fichiers
- Code : `calibrage/` (serveur, page, scores, choix des paires, ajout, juge, simulation).
- Données (hors dépôt) : `data/calibrage/` ; les images de départ et leur manifeste sont dans `data/calibrage/seed/`.

---
*Erratum (2026-12-06) : chemins mis à jour après le passage en monorepo : `calibrage/` (et `calibrage/README.md`) est maintenant `apps/calibrage/` (`apps/calibrage/README.md`).*
