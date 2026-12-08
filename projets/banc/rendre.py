"""Rend n'importe quel .ldr / .mpd avec le moteur de rendu de BrickAgent (three.js, Mesa), aux mêmes angles pour tous.

    source scripts/brickagent_env.sh && .venv/bin/python -m banc.rendre modele.ldr sortie/ [--vues face,3/4,dos]

Sert aussi pour l'Atelier, le Lab et les notes : un seul rendu propre pour toutes les constructions.

--moteur blender : rendu photoréaliste de BrickNet-Render (Blender Cycles, celui de la galerie BrickBench), environ
20 s par vue sur CPU. Il demande un environnement Python 3.13 à part (data/outils/rendu313, voir scripts/brickagent_env.sh).
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import brickagent
from brickagent.catalog import _DATA
from brickforge.racine import RACINE

VIEWER = Path(brickagent.__file__).with_name("viewer")
# az, el en degrés (convention BrickAgent : az=30 ≈ trois-quarts avant)
VUES = {"3/4": (30, 25), "face": (0, 10), "dos": (180, 10), "droite": (90, 10), "gauche": (-90, 10), "3/4_dos": (210, 25)}


def rendre(modele: Path, sortie: Path, az: float, el: float, largeur: int = 1000, hauteur: int = 1000) -> Path:
    sortie.parent.mkdir(parents=True, exist_ok=True)
    texte = Path(modele).read_text(errors="replace")
    tmp_path: Path | None = None
    try:
        if "0 FILE " not in texte:  # le lecteur de BrickAgent veut un MPD : un .ldr simple devient un MPD d'un seul fichier
            with tempfile.NamedTemporaryFile("w", suffix=".mpd", delete=False) as tmp:
                tmp.write("0 FILE model.ldr\n" + texte)
                tmp_path = Path(tmp.name)
            modele = tmp_path
        ldraw_dir = Path(os.environ.get("BRICKAGENT_LDRAW", RACINE / "data" / "ldraw")).resolve()
        subprocess.run([os.environ.get("BRICKAGENT_VIEWER", "node"), str(VIEWER / "view.mjs"), str(modele), str(sortie),
                        str(az), str(el), str(largeur), str(hauteur), str(_DATA / "colors.json"),
                        str(ldraw_dir)], check=True)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return sortie


RENDU313 = RACINE / "data" / "outils" / "rendu313" / "bin" / "bricknet-render"


def rendre_blender(modele: Path, dossier: Path, vues: int = 4, resolution: str = "1024x1024", echantillons: int = 64,
                   appareil: str = "CPU") -> list[Path]:
    """Vues tout autour (la première de face, puis tous les 360/vues degrés), comme la galerie BrickBench."""
    import sys
    scripts_dir = RACINE / "moteur" / "brickagent" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from flatten import flat  # MPD -> LDR plat, comme le fait BrickBench avant le rendu
    dossier.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        plat = Path(tmpdir) / f"{modele.stem}.ldr"
        plat.write_text(flat(modele.read_text(errors="replace"), modele.stem))
        subprocess.run([str(RENDU313), str(plat), str(dossier), "--device", appareil, "--views", str(vues),
                        "--resolution", resolution, "--samples", str(echantillons)], check=True)
    return sorted(dossier.glob(f"{modele.stem}*.png"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("modele", type=Path)
    p.add_argument("dossier", type=Path)
    p.add_argument("--vues", default="3/4,face,dos")
    p.add_argument("--moteur", choices=["threejs", "blender"], default="threejs")
    p.add_argument("--nb-vues", type=int, default=4, help="blender : nombre de vues autour du modèle")
    p.add_argument("--appareil", default="CPU", help="blender : CPU ou GPU (Mac : GPU = Metal)")
    a = p.parse_args()
    if a.moteur == "blender":
        for f in rendre_blender(a.modele, a.dossier, a.nb_vues, appareil=a.appareil):
            print(f)
        return
    for v in a.vues.split(","):
        az, el = VUES[v]
        print(rendre(a.modele, a.dossier / f"{v.replace('/', '-')}.png", az, el))


if __name__ == "__main__":
    main()
