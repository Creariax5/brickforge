# Calibrage du juge visuel

Des humains comparent des modèles LEGO **deux par deux**. Leurs choix servent à :
1. classer les modèles (score de beauté, score de ressemblance) ;
2. **mesurer si un juge IA est d'accord avec les humains**, avant de lui confier un tri automatique ;
3. plus tard, entraîner un modèle de préférence sur ces choix, si le juge IA ne suit pas.

Origine : la note 24 a montré que le juge à l'aveugle note presque pareil une reconstruction maladroite et
l'officielle. Voir `research/notes/25-calibrage-du-juge.md`.

## Lancer en local
**Depuis Brick Forge Lab** : entrée « Calibrage du juge » dans la navigation (`#/calibrage`). Le Lab sert la même
application sous `/calibrage/`, avec la même base.

Seule, par exemple sur un serveur en ligne :
```
.venv/bin/python -m calibrage.server            # http://127.0.0.1:8100  (résultats : /stats)
```
- En local, chaque personne choisit un pseudo (en ligne : connexion Google, voir plus bas). Son jeton reste dans son navigateur, et elle peut revenir quand elle veut.
- Pour continuer sur un autre appareil : `http://…/?jeton=<son jeton>`.
- Clavier : ← ou 1 (gauche), → ou 2 (droite), ↓ ou 0 (pareil ou je ne sais pas).

## Structure
```
apps/calibrage/   (paquet Python `calibrage`)
  config.py     réglages (questions, parts de contrôles, chemins) — surchargeables par variables d'environnement
  db.py         schéma SQLite : elements, vues, calibreurs, votes, votes_juge, servies
  scheduler.py  choix de la prochaine paire
  scoring.py    Bradley-Terry pondéré, fiabilité des calibreurs, accord entre humains, accord humains / IA
  server.py     API FastAPI et pages
  auth.py       connexion Google et droits (version en ligne seulement)
  ajouter.py    ajout de modèles (images normalisées)
  rendre_vues.py autres angles de chaque modèle, rendus depuis l'Atelier
  publier.py    envoie au calibrage en ligne ce qui manque (modèles, vues, désactivations)
  juge.py       export des paires pour un juge IA, import de ses votes
  simuler.py    test de bout en bout avec des calibreurs simulés
  static/       index.html (juger), stats.html (résultats), app.js, style.css
```
Données : `data/calibrage/` (hors dépôt) : `calibrage.sqlite` et `images/`. Le dossier change avec `CALIBRAGE_DATA`.

## Les questions
- **beaute** : « Lequel est le plus beau, le mieux construit ? », pour n'importe quelle paire.
- **ressemblance** : « Lequel ressemble le plus à {sujet} ? », seulement entre modèles **de même sujet**
  (l'officielle, nos versions, ses versions abîmées).
Une question de plus = une entrée dans `config.QUESTIONS`.

## Vues et familles
- **Vues.** Chaque modèle peut avoir plusieurs rendus : 3/4 (l'image d'origine), face, 3/4 gauche, profil, 3/4 dos.
  Les deux modèles d'une paire sont **toujours montrés sous la même vue**, tirée au sort parmi celles qu'ils ont tous
  les deux ; sinon c'est l'angle qui gagnerait, pas le modèle. Chaque vote garde sa vue (`votes.vue`, vide = 3/4).
  Une répétition reprend la vue du vote d'origine. Une version abîmée n'a que les vues où son dégât se voit.
- **Familles.** `elements.famille` (`brickheadz` par défaut, `objets`…) : une paire ne réunit que des modèles de la
  même famille. Une tortue contre une BrickHeadz ne se compare pas.
```
.venv/bin/python -m calibrage.rendre_vues --publier  # rend en local les vues manquantes et les met en ligne
```
Un même style de rendu partout : pour tester un autre style, on l'ajoute comme d'autres vues (`face_photo`…), jamais
mélangé dans une même paire.

## Comment on réduit l'erreur humaine
- **Plusieurs avis par paire.** 30 % des paires servies sont des paires déjà jugées par d'autres, jusqu'à 3 avis.
  Deux personnes qui jugent la même paire, c'est voulu.
- **Répétitions** (8 %) : une paire déjà jugée par la même personne revient, côtés inversés. On mesure sa cohérence.
- **Paires « or »** (7 %) : une officielle contre sa version abîmée (pièces recolorées).
  La bonne réponse est connue, ça mesure l'attention. Une version abîmée dont le dégât ne se voit pas (moins de 0,5 %
  des pixels) est refusée à l'ajout ; un contrôle sur un modèle désactivé ne compte plus.
- **Temps de réponse** : un vote en moins de 0,4 s est marqué « trop rapide ».
- **Poids par calibreur** : il baisse en cas d'échec aux paires « or », d'incohérence, de désaccord fréquent avec la
  majorité ou de votes trop rapides. Les scores sont calculés avec ces poids.
- Côté gauche ou droite tiré au sort ; le type d'un contrôle n'est jamais envoyé au navigateur.
- Images normalisées (cadrage, taille, fond) pour que rien d'autre que le modèle ne trahisse son origine.

## Ajouter de nouveaux modèles
Les nouveaux modèles ont le moins de comparaisons, donc **ils sont proposés en premier**. Ils sont notés vite, sans
rien changer d'autre.
```
# manifeste.json : [{"id": "notre-chef-v3", "fichier": "chef.png", "type": "notre", "sujet": null}]
.venv/bin/python -m calibrage.ajouter manifeste.json
.venv/bin/python -m calibrage.ajouter --desactiver notre-chef-v1     # le retirer des paires, ses votes restent
```
Convention de rendu : Atelier, `render(views="3/4", size=600)`.

### Mettre en ligne : une seule commande
La base locale est la source : on ajoute, on rend les vues et on désactive en local, puis :
```
.venv/bin/python -m calibrage.publier --essai   # ce qui partirait
.venv/bin/python -m calibrage.publier           # l'envoyer
```
(ou `--publier` à la fin de `ajouter` et de `rendre_vues`). Le script compare l'inventaire local et celui du serveur
(`GET /api/admin/inventaire`, empreintes sha256 des images) et n'envoie que la différence par l'API d'administration
(`/api/admin/elements`, `/api/admin/vues`). Pas de SSH, pas de copie de base :
- rien n'est supprimé en ligne et aucun vote n'est touché ; un élément qui n'existe qu'en ligne est laissé tel quel ;
- on peut le relancer sans risque : la deuxième fois, il n'y a rien à envoyer ;
- une image ou une vue **déjà jugée en ligne** n'est pas remplacée : ses votes portaient sur l'ancienne image. Pour un
  modèle retouché, on l'ajoute sous un nouvel id (`notre-chef-v3`) et on désactive l'ancien ; `--remplacer-image`
  force le remplacement (une retouche invisible, un défaut de rendu) ;
- une seule personne publie à la fois, depuis une base locale à jour : sinon la dernière à publier écrase les
  informations des modèles (sujet, famille…).

Réglages dans `.env` à la racine du dépôt (jamais commité) : `CALIBRAGE_CLE_DISTANTE` (la clé `CALIBRAGE_ADMIN` du
serveur) et, si besoin, `CALIBRAGE_DISTANT` (défaut : https://calibrage.claudeforge.app).


## Mesurer un juge IA
```
.venv/bin/python -m calibrage.juge exporter --n 100 > paires.json   # les paires où les humains ont une majorité nette
# … un agent juge chaque paire (images sous des noms neutres) …
.venv/bin/python -m calibrage.juge importer --juge sonnet-5.5-v1 votes.json
```
La page `/stats` affiche alors le taux d'accord de chaque juge avec la majorité humaine.

## Vérifier sans humains
```
.venv/bin/python -m calibrage.simuler --calibreurs 6 --votes 250
```
Il crée des calibreurs simulés avec un « vrai » score caché, dont un qui répond au hasard. Sur les 72 modèles de
départ : corrélation de rang de 0,95 entre le vrai classement et le classement estimé, et le calibreur au hasard
voit son poids tomber à 0,16. Il travaille sur une copie de la base.

## En ligne : https://calibrage.claudeforge.app
La version en ligne tourne sur le serveur de l'équipe (le même que le CRM, le Kanban et le Radar), dans un conteneur
derrière Traefik. Fichiers : `deploy/calibrage/` (Dockerfile, docker-compose.yml, `.env.example`).

**Connexion Google.** En ligne, on ne choisit plus de pseudo : on se connecte avec Google (le même client OAuth que nos
autres apps, identité seule : `openid email profile`). Le calibreur est retrouvé par son email, donc sa progression suit
son compte sur tous ses appareils. L'email n'est jamais affiché ni exporté : les résultats montrent le prénom.
Sans `CALIBRAGE_GOOGLE_CLIENT_ID`, rien ne change : mode local avec pseudo (c'est le cas dans Brick Forge Lab).

**Droits** (`deploy/calibrage/.env`, emails ou domaines `@exemple.fr`, `*` = tout compte Google) :

| Rôle | Variable | Peut |
|---|---|---|
| testeur | `CALIBRAGE_TESTEURS` | juger des paires |
| lecteur | `CALIBRAGE_LECTEURS` | + voir `/stats`, exporter les votes (`/api/admin/export`), récupérer les paires pour un juge IA et importer ses votes |
| admin | `CALIBRAGE_ADMINS` | + ajouter des modèles |

Les droits sont relus à chaque requête : retirer une adresse coupe l'accès tout de suite (après redémarrage du conteneur).
Les scripts passent par la clé `CALIBRAGE_ADMIN` (en-tête `X-Cle-Admin`).

**Déploiement automatique.** Chaque fusion sur `main` part en ligne en moins d'une minute : sur le serveur, une tâche cron
lance `deploy/calibrage/auto-deploy.sh` chaque minute. Si `main` a avancé, le script met à jour la copie de production
(`/home/deploy/brickforge-prod`, à ne pas modifier à la main) et reconstruit le conteneur. Si la construction échoue,
l'ancien conteneur reste en ligne et ce commit n'est pas réessayé : il faut corriger par une nouvelle PR.
Journal : `/home/deploy/brickforge-deploy.log`.

Installation (une fois, sur le serveur) :
```
mkdir -p /home/deploy/brickforge-data/calibrage
git clone https://github.com/Creariax5/brickforge.git /home/deploy/brickforge-prod
cd /home/deploy/brickforge-prod/deploy/calibrage
cp .env.example .env && chmod 600 .env      # remplir
docker compose up -d --build
( crontab -l; echo '* * * * * /home/deploy/brickforge-prod/deploy/calibrage/auto-deploy.sh' ) | crontab -
```
Après une modification des droits dans `.env` : `docker compose up -d` dans ce même dossier.
Dans la console Google, le client OAuth doit autoriser l'URI `https://calibrage.claudeforge.app/auth/google/callback`.

**Données** : `/home/deploy/brickforge-data/calibrage/` sur le serveur (`calibrage.sqlite` + `images/`), hors dépôt.
Ce sont des données de recherche : on ne supprime pas de votes, on désactive un modèle (`--desactiver`).
Le code se déploie seul à la fusion, mais pas les images (hors dépôt) : nouveaux modèles, vues et désactivations
partent avec `python -m calibrage.publier` (voir « Mettre en ligne : une seule commande »). Pas de rsync ni de SSH.
Sauvegarde : `sqlite3 calibrage.sqlite ".backup calibrage-AAAA-MM-JJ.sqlite"`.

**Lire les résultats (équipe IA)** : se connecter avec un compte lecteur, puis `/stats`, ou télécharger tout :
```
curl -H "X-Cle-Admin: $CLE" https://calibrage.claudeforge.app/api/admin/export > calibrage.json
```
(depuis un navigateur connecté, le lien « exporter les votes » de `/stats` fait la même chose.)

**Encore à faire avant une ouverture large** :
- limite de débit par adresse IP ;
- jeu d'entraînement de quelques paires au début ;
- mise à l'écart automatique des calibreurs dont le poids reste bas ;
- **droits** : les rendus d'officielles viennent de reproductions LDraw. Tant que ce n'est pas vérifié, l'accès reste
  derrière la connexion Google et la page n'est pas indexée (`X-Robots-Tag: noindex`).
- Plus tard : recruter des calibreurs payés (Prolific, par exemple), avec le même serveur et les mêmes contrôles « or ».
