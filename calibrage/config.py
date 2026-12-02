"""Réglages du calibrage. Tout est surchargeable par variables d'environnement,
pour pouvoir passer d'un PC local à un serveur en ligne sans toucher au code."""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
# Données hors dépôt (data/ est ignoré par git) : base SQLite et images des éléments.
DOSSIER = Path(os.environ.get("CALIBRAGE_DATA", RACINE / "data" / "calibrage"))
BASE = DOSSIER / "calibrage.sqlite"
IMAGES = DOSSIER / "images"
# Clé d'administration (ajout d'éléments, votes du juge IA, export). Vide = admin refusé.
CLE_ADMIN = os.environ.get("CALIBRAGE_ADMIN", "")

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
