# Règles du dépôt Brick Forge

Le projet : **photo → concept → modèle en briques montable**.
- Objectif 1 : une BrickHeadz depuis une image.
- Objectif 2 : n'importe quel objet.

Les méthodes de l'objectif 1 doivent rester **universelles**. Ce qui est propre à un format (squelette BrickHeadz, modules) est un a priori qu'on branche, jamais codé en dur dans la chaîne. Voir `research/notes/18-objectifs.md`.

## 1. Cahier de recherche

- **Une recherche = une note** : `research/notes/NN-titre-court.md`, numérotée à la suite. On ne réutilise jamais un numéro.
- **En-tête obligatoire** :
  ```
  ---
  title: …
  date: AAAA-MM-JJ                       (date de création)
  authors: Prénom Nom, Claude (Anthropic)
  status: en cours | terminé | écarté | archivé
  summary: une phrase
  cover: /research/assets/NN-cover.jpg    (toujours une image de présentation)
  tags: …
  metrics: Libellé=valeur ; Autre=valeur
  ---
  ```
- **Auteurs.** Toute personne ou IA qui a écrit une part réelle de la recherche (code, mesures, texte) est citée. L'humain qui dirige la recherche est cité en premier. Une IA est citée avec son éditeur, par exemple « Claude (Anthropic) ».
- **Structure du texte** : objectif, méthode, résultats chiffrés, ce qui ne marche pas, prochaine étape.
- **Honnêteté.**
  - Une méthode qui échoue reste dans le cahier, avec le statut `écarté` et la raison.
  - On ne réécrit pas un résultat après coup. Une correction devient une nouvelle version ou une nouvelle note.
  - Un « one shot » reste tel quel.
- **Visuel d'abord.** Chaque résultat important a sa vue (image, page 3D dans `research/assets/`). Les fichiers d'une note sont préfixés par son numéro (`17-defi.html`, `17-cover.jpg`). Exception historique : les notes 00 à 18, antérieures à la règle, gardent leurs fichiers d'origine (préfixe d'une autre note ou image `/thumb/imgs/…`).
- **Langue** : français.

## 2. Mesures

- **Référence.**
  - Quand elle existe, la référence est la **vraie LEGO** (le modèle officiel), pas un maillage généré.
  - Les images Gemini sont une **inspiration** : elles contiennent des pièces et des accroches impossibles. On ne les utilise jamais comme cible de mesure.
- **Mesure principale** : le volume (IoU au voxel, demi-tenon × plate, sans tolérance). Toute autre mesure est donnée en plus, jamais à la place.
- **Constructibilité.** Un modèle n'est présenté comme réussi que si le moteur (`moteur/brickforge/buildcheck.py`) confirme deux choses : rien ne vole, et aucune collision. Les pièces doivent être de vraies pièces LDraw.
- **Échantillon fixe.** Les comparaisons de méthodes se font sur le même échantillon (les 12 formes de la note 15), qu'on ne change pas en cours de route.

## 3. Code

- Monorepo : un dossier par app ou projet, un seul environnement (`pip install -e .` rend tous les paquets importables).
  - `apps/` : `lab` (Brick Forge Lab), `calibrage` (site en ligne), `atelier` (serveur MCP).
  - `projets/` : `copilote` (modèle qui apprend où accrocher), `designs` (conceptions pièce par pièce), `banc` (banc d'essai et rendus BrickAgent).
  - `moteur/` : `brickforge`, la bibliothèque commune (LDraw, OMR, `buildcheck`, rendus) ; `brickagent`, fork MIT de BrickAgent (installé à part : `pip install -e moteur/brickagent`).
  - Le chemin de la racine du dépôt vient de `brickforge.racine.RACINE`, jamais de `Path(__file__).parent.parent`.
- Chaque module a une docstring en tête : son rôle et la commande pour le lancer.
- Les calculs longs (entraînement, image → 3D) tournent en tâche de fond ou sur une machine distante. L'app suit leur avancement en direct.
- Les versions des fichiers statiques sont incrémentées dans `index.html` (`?v=N`) quand ils changent.

## 4. Ce qui ne va jamais dans le dépôt

- **Secrets.** Jamais de jeton, de clé d'API, de mot de passe ou de fichier `.env`. Les accès se font par clé SSH ou par un `login` de l'outil concerné. Un secret commité par erreur doit être **révoqué** : le retirer de l'historique ne suffit pas.
- **Données et poids** : `data/`, `out/`, `.venv/`, modèles `*.pt`, `*.safetensors` (voir `.gitignore`). Elles se téléchargent ou se régénèrent avec les scripts.
- **Contenus sous licence restrictive.**
  - Rien qui ne soit pas redistribuable : photos officielles LEGO, poids de modèles sous licence non commerciale (RMBG-2.0, DINOv3).
  - Les données LDraw et OMR sont citées avec leur licence quand on en publie des dérivés.
- **Fichiers lourds** (plus de 10 Mo) : seulement s'ils sont indispensables à une note.

## 5. Git et travail à plusieurs

- **Personne ne pousse sur `main`.** Tout passe par une branche et une pull request, même une note.
  `main` doit toujours se lancer : c'est elle qui est déployée.
- **Une branche = un sujet**, nommée `prenom/sujet-court` (`florian/note-26`, `lea/calibrage-limite-debit`).
  Une branche vit quelques jours, pas des semaines : on la met à jour depuis `main` (`git pull --rebase origin main`) avant d'ouvrir la PR.
- **Relecture.**
  - Code (`apps/`, `projets/`, `moteur/`, `deploy/`) : au moins une relecture par quelqu'un d'autre avant la fusion.
  - Note seule (`research/`) : l'auteur peut fusionner lui-même, une fois l'en-tête complet et la couverture présente.
- **Description de PR** : ce qui change, comment on l'a vérifié (commande lancée, capture), et ce qui reste à faire.
- **Numéros de note.** On prend le numéro suivant en ouvrant la PR. Si deux PR prennent le même, la dernière fusionnée renumérote
  avant la fusion. Une fois sur `main`, un numéro ne change plus.
- **Avant une PR qui touche le code concerné** :
  - `python -m calibrage.simuler --calibreurs 6 --votes 250` (calibrage) ;
  - `python -m atelier.selftest` (Atelier).
- **Messages de commit** : en français, à l'impératif, courts (« Ajoute la note 18 », « Corrige le recalage miroir »).
- Un commit écrit avec une IA porte la ligne `Co-Authored-By:` correspondante. Les agents suivent ces mêmes règles :
  branche, PR, pas de poussée sur `main`.
- **Nouvelle dépendance** : on l'ajoute à `requirements.txt` dans le même commit.

## 6. Serveur et calibrage en ligne

- **Calibrage du juge** : https://calibrage.claudeforge.app, déployé depuis `main` avec `deploy/calibrage/` (voir `apps/calibrage/README.md`).
- **Connexion Google**, le même client OAuth que nos autres apps. Trois rôles : testeur (juger), lecteur (résultats et export, l'équipe IA),
  admin. Pour donner un accès : demander à Florian, qui ajoute l'adresse dans `deploy/calibrage/.env` sur le serveur.
- **Fusionner sur `main`, c'est déployer** : le serveur met le calibrage à jour tout seul dans la minute
  (journal : `/home/deploy/brickforge-deploy.log`). Donc on ne fusionne qu'une PR relue et testée.
- Pas de modification à la main dans le conteneur ni dans la copie de production (`/home/deploy/brickforge-prod`) :
  tout passe par une PR.
- **Les votes sont des données de recherche.** On ne les supprime pas et on ne les modifie pas à la main. Un modèle à retirer est
  désactivé (`calibrage.ajouter --desactiver`) : ses votes restent.
- **Résultats** : `/stats` pour regarder, l'export JSON pour calculer. Une conclusion tirée des votes devient une note du cahier,
  avec le nombre de votes et la date de l'export.
- Les emails des calibreurs ne sortent jamais du serveur : ni dans une note, ni dans un export, ni dans le dépôt.
