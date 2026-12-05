"""Rend n'importe quel .ldr / .mpd avec le moteur de rendu de BrickAgent (three.js, Mesa), aux mêmes angles pour tous.

    source scripts/brickagent_env.sh && .venv/bin/python -m banc.rendre modele.ldr sortie/ [--vues face,3/4,dos]

Sert aussi pour l'Atelier, le Lab et les notes : un seul rendu propre pour toutes les constructions.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import brickagent
from brickagent.catalog import _DATA

VIEWER = Path(brickagent.__file__).with_name("viewer")
# az, el en degrés (convention BrickAgent : az=30 ≈ trois-quarts avant)
VUES = {"3/4": (30, 25), "face": (0, 10), "dos": (180, 10), "droite": (90, 10), "gauche": (-90, 10), "3/4_dos": (210, 25)}


def rendre(modele: Path, sortie: Path, az: float, el: float, largeur: int = 1000, hauteur: int = 1000) -> Path:
    sortie.parent.mkdir(parents=True, exist_ok=True)
    texte = Path(modele).read_text(errors="replace")
    if "0 FILE " not in texte:  # le lecteur de BrickAgent veut un MPD : un .ldr simple devient un MPD d'un seul fichier
        tmp = tempfile.NamedTemporaryFile("w", suffix=".mpd", delete=False)
        tmp.write("0 FILE model.ldr\n" + texte)
        tmp.close()
        modele = Path(tmp.name)
    subprocess.run([os.environ.get("BRICKAGENT_VIEWER", "node"), str(VIEWER / "view.mjs"), str(modele), str(sortie),
                    str(az), str(el), str(largeur), str(hauteur), str(_DATA / "colors.json"),
                    str(Path(os.environ["BRICKAGENT_LDRAW"]).resolve())], check=True)
    return sortie


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("modele", type=Path)
    p.add_argument("dossier", type=Path)
    p.add_argument("--vues", default="3/4,face,dos")
    a = p.parse_args()
    for v in a.vues.split(","):
        az, el = VUES[v]
        print(rendre(a.modele, a.dossier / f"{v.replace('/', '-')}.png", az, el))


if __name__ == "__main__":
    main()
