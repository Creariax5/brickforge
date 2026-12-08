"""Racine du dépôt, d'où partent data/, imgs/, research/, creations/.

Le code vit à des profondeurs différentes (apps/, projets/, moteur/) : on remonte jusqu'au dossier qui contient
CONTRIBUTING.md. Sur une copie partielle sans ce fichier (machine de calcul), BRICKFORGE_RACINE doit la donner :
on ne devine pas, on s'arrête avec une erreur claire.

Bibliothèque, sans commande : importée par les modules du moteur (from brickforge.racine import RACINE).
"""

import os
from pathlib import Path


def trouver(depuis: Path) -> Path:
    if os.environ.get("BRICKFORGE_RACINE"):
        return Path(os.environ["BRICKFORGE_RACINE"]).resolve()
    p0 = Path(depuis).resolve()
    for p in (p0, *p0.parents):
        if (p / "CONTRIBUTING.md").is_file():
            return p
    raise RuntimeError(f"racine du dépôt introuvable depuis {depuis} (pas de CONTRIBUTING.md au-dessus) : "
                       "définir BRICKFORGE_RACINE=/chemin/vers/le/dépôt")


RACINE = trouver(Path(__file__))
