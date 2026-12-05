"""Racine du dépôt, d'où partent data/, imgs/, research/, creations/.

Le code vit à des profondeurs différentes (apps/, projets/, moteur/) : on remonte jusqu'au dossier qui contient
CONTRIBUTING.md. Sur une copie partielle sans ce fichier (machine de calcul), BRICKFORGE_RACINE la donne, sinon
on prend le premier parent qui a un dossier data/.
"""

import os
from pathlib import Path


def trouver(depuis: Path) -> Path:
    if os.environ.get("BRICKFORGE_RACINE"):
        return Path(os.environ["BRICKFORGE_RACINE"]).resolve()
    parents = Path(depuis).resolve().parents
    for p in parents:
        if (p / "CONTRIBUTING.md").is_file():
            return p
    for p in parents:
        if (p / "data").is_dir():
            return p
    return parents[1]


RACINE = trouver(Path(__file__))
