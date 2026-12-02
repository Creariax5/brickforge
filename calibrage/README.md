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
- Chaque personne choisit un pseudo. Son jeton reste dans son navigateur, et elle peut revenir quand elle veut.
- Pour continuer sur un autre appareil : `http://…/?jeton=<son jeton>`.
- Clavier : ← ou 1 (gauche), → ou 2 (droite), ↓ ou 0 (pareil ou je ne sais pas).

## Structure
```
calibrage/
  config.py     réglages (questions, parts de contrôles, chemins) — surchargeables par variables d'environnement
  db.py         schéma SQLite : elements, calibreurs, votes, votes_juge
  scheduler.py  choix de la prochaine paire
  scoring.py    Bradley-Terry pondéré, fiabilité des calibreurs, accord entre humains, accord humains / IA
  server.py     API FastAPI et pages
  ajouter.py    ajout de modèles (images normalisées)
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

## Comment on réduit l'erreur humaine
- **Plusieurs avis par paire.** 30 % des paires servies sont des paires déjà jugées par d'autres, jusqu'à 3 avis.
  Deux personnes qui jugent la même paire, c'est voulu.
- **Répétitions** (8 %) : une paire déjà jugée par la même personne revient, côtés inversés. On mesure sa cohérence.
- **Paires « or »** (7 %) : une officielle contre sa version abîmée (20 % de pièces enlevées ou recolorées).
  La bonne réponse est connue, ça mesure l'attention.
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
En ligne, la même chose passe par `POST /api/admin/elements` (images en base64, en-tête `X-Cle-Admin`).
Convention de rendu : Atelier, `render(views="3/4", size=600)`.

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

## Mettre en ligne (plus tard)
Rien n'est propre à une machine. Pour ouvrir la page à beaucoup de calibreurs :
1. **Héberger** `calibrage.server` derrière un proxy HTTPS (Caddy ou nginx) :
   `CALIBRAGE_HOTE=0.0.0.0`, `CALIBRAGE_DATA=/srv/calibrage`, `CALIBRAGE_ADMIN=<clé longue>`.
2. **Images** : elles sont servies avec un cache d'un jour ; on peut les mettre sur un CDN sans toucher au reste.
3. **Base** : SQLite en mode WAL tient sans peine quelques votes par seconde. Au-delà, passer à PostgreSQL :
   le schéma est portable et ne tient qu'en quatre tables.
4. **À ajouter avant d'ouvrir largement** :
   - limite de débit par adresse IP ;
   - page d'information sur les données (on garde un pseudo et des choix, rien d'autre) ;
   - jeu d'entraînement de quelques paires au début ;
   - mise à l'écart automatique des calibreurs dont le poids reste bas.
5. **Droits** : les rendus d'officielles viennent de reproductions LDraw. Avant une mise en ligne publique, vérifier
   qu'on peut les montrer, ou ne garder que nos modèles et des références sous licence libre.
6. **Plateformes** : on peut aussi recruter des calibreurs payés (Prolific, par exemple), avec le même serveur et les
   mêmes contrôles « or ».
