"""Réglages du calibrage. Tout est surchargeable par variables d'environnement,
pour pouvoir passer d'un PC local à un serveur en ligne sans toucher au code."""
import os
from pathlib import Path


def _racine() -> Path:
    """Racine du dépôt (dossier de CONTRIBUTING.md) ; dans le conteneur, le dossier au-dessus de calibrage/."""
    ici = Path(__file__).resolve()
    return next((p for p in ici.parents if (p / "CONTRIBUTING.md").is_file()), ici.parent.parent)


RACINE = _racine()
# Données hors dépôt (data/ est ignoré par git) : base SQLite et images des éléments.
DOSSIER = Path(os.environ.get("CALIBRAGE_DATA", RACINE / "data" / "calibrage"))
BASE = DOSSIER / "calibrage.sqlite"
IMAGES = DOSSIER / "images"
# Clé d'administration (ajout d'éléments, votes du juge IA, export). Vide = admin refusé.
CLE_ADMIN = os.environ.get("CALIBRAGE_ADMIN", "")


def _liste(nom):
    return [x.strip().lower() for x in os.environ.get(nom, "").split(",") if x.strip()]


# Connexion Google (le même client OAuth que nos autres apps). Sans CALIBRAGE_GOOGLE_CLIENT_ID, pas de connexion :
# mode local avec un simple pseudo (Brick Forge Lab, tests).
# Variables préfixées CALIBRAGE_ pour ne pas hériter de celles d'une autre app sur la même machine.
GOOGLE_CLIENT_ID = os.environ.get("CALIBRAGE_GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("CALIBRAGE_GOOGLE_CLIENT_SECRET", "")
URL_PUBLIQUE = os.environ.get("CALIBRAGE_URL", "").rstrip("/")   # ex. https://calibrage.claudeforge.app
SECRET_SESSION = os.environ.get("CALIBRAGE_SECRET_SESSION", "")   # openssl rand -base64 32
# Qui a le droit de quoi : emails ou domaines (« @exemple.fr »), séparés par des virgules. « * » = tout compte Google.
TESTEURS = _liste("CALIBRAGE_TESTEURS")   # juger des paires
LECTEURS = _liste("CALIBRAGE_LECTEURS")   # voir les résultats et exporter les votes (équipe IA)
ADMINS = _liste("CALIBRAGE_ADMINS")       # tout, y compris ajouter des modèles depuis la page

# Vues : chaque modèle peut avoir plusieurs rendus. Les deux modèles d'une paire sont toujours montrés sous la MÊME vue,
# tirée au sort parmi celles qu'ils ont tous les deux. La vue par défaut est l'image d'origine de l'élément.
VUE_DEFAUT = "3/4"
# Famille : on ne compare que des modèles de la même famille (une tortue contre une BrickHeadz n'a pas de sens).
FAMILLE_DEFAUT = "brickheadz"

# Les questions posées. « paires » dit quelles paires sont permises.
QUESTIONS = {
    "beaute": {
        "texte": "Lequel est le plus beau, le mieux construit ?",
        "paires": "toutes",
        "poids": 0.6,
    },
    "ressemblance": {
        "texte": "Lequel ressemble le plus à {sujet} ?",
        "paires": "meme_sujet",
        "poids": 0.4,
    },
}

# Planificateur
PART_CONTROLE_REPETITION = 0.08   # paire déjà vue par ce calibreur, côtés inversés (cohérence)
PART_CONTROLE_OR = 0.07           # paire « or » : officielle contre sa version abîmée (attention)
PART_RECOUVREMENT = 0.30          # paire déjà jugée par d'autres, pour croiser les avis
VOTES_CIBLE_PAR_PAIRE = 3         # au-delà, une paire n'est plus proposée pour recouvrement
MIN_VOTES_AVANT_REPETITION = 20
TEMPS_MIN_MS = 400                # un vote plus rapide est marqué « trop rapide »
