"""Les atouts de l'Atelier, en fonctions pour le code BrickAgent.

    from brickagent import Assembly
    from brickforge.outils_ba import poser, verifier

    A = Assembly("chat")
    poser(A, "3001", x=0, z=-1, k=0, couleur="white")        # brique 2x4 posée sur la table
    poser(A, "3023", x=0.5, z=0, k=3, couleur="red", rot=90)  # plate 1x2 tournée, sur la brique
    verifier(A, "chat")    # check() de BrickAgent + le modèle s'affiche en direct dans le Lab (écrit creations/chat.json)

Repères, comme dans l'Atelier : x et z en tenons, au centre de l'empreinte (une pièce de largeur impaire a ses tenons
sur les entiers, une de largeur paire sur les demi-entiers), k en plates depuis la table (une brique = 3 plates). Avant = vers le spectateur (−z), droite = +x.
Rien n'est imposé : attach() de BrickAgent reste le moyen le plus sûr d'accrocher une pièce à une autre.

Bibliothèque, sans commande : importée depuis le code BrickAgent (exemple ci-dessus).
"""

import json
import re
from datetime import datetime
from functools import lru_cache

from brickagent import ID, PLATE, STUD, UP, Assembly, check, connectors, measure, move, parts, spin

from brickforge.racine import RACINE

BAC = RACINE / "creations"  # le bac à sable de l'app : le Lab affiche ces fichiers en direct


def _verticaux(piece: str, sorte: str):
    return [c.at for c in connectors(piece) if c.kind == sorte and abs(abs(c.axis[1]) - 1) < 1e-6]


@lru_cache(maxsize=None)
def _boite(piece: str, rot: float):
    """Centre de l'empreinte (x, z) et dessous (y) de la pièce tournée de rot degrés.

    L'empreinte se lit sur les creux du dessous (à défaut, sur les tenons du dessus) : un tenon ou un clip sur le côté
    (87087, 11211…) ne doit pas décaler la pièce. Sans aucun des deux, on prend la boîte englobante.
    """
    a = Assembly("_mesure")
    pose = spin(UP, rot) if rot else ID
    a.add(piece, pose=pose)
    (x0, y0, z0), (x1, y1, z1) = measure(a)  # y1 : le dessous de la pièce (en LDraw, y pointe vers le bas)
    holes = _verticaux(piece, "hole")
    points = holes or _verticaux(piece, "stud")
    if not points:
        return (x0 + x1) / 2, (z0 + z1) / 2, y1
    r = pose.rot
    xs = [r[0] * p[0] + r[1] * p[1] + r[2] * p[2] for p in points]
    zs = [r[6] * p[0] + r[7] * p[1] + r[8] * p[2] for p in points]
    dessous = max(r[3] * p[0] + r[4] * p[1] + r[5] * p[2] for p in holes) if holes else y1
    return (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2, dessous


def pose_grille(piece: str, x: float, z: float, k: float, rot: float = 0):
    """La Pose qui met le centre de l'empreinte de `piece` en (x, z) tenons et son dessous à k plates de la table."""
    cx, cz, dessous = _boite(piece, float(rot))
    p = move(x * STUD - cx, -PLATE * k - dessous, z * STUD - cz)
    return p @ spin(UP, rot) if rot else p


def poser(A: Assembly, piece: str, x: float, z: float, k: float, couleur, rot: float = 0):
    """Ajoute `piece` à la grille tenons/plates ; rot = rotation autour de la verticale, en degrés."""
    return A.add(piece, pose=pose_grille(piece, x, z, k, rot), color=couleur)


def montrer(A: Assembly, nom: str, mauvaises: set[int] = frozenset()) -> int:
    """Écrit le modèle dans le bac à sable (creations/<nom>.json) : il apparaît dans le Lab. Renvoie le nombre de pièces."""
    plat = parts(A)
    doc = {"name": nom, "brickagent": {"pièces": len(plat)},
           "parts": [{"id": f"p{i + 1}", "part": p.stem, "color": p.color, "m": [*p.pos, *p.rot], "src": "brickagent",
                      "status": "bad" if i in mauvaises else "ok"} for i, p in enumerate(plat)],
           "updated": datetime.now().isoformat(timespec="milliseconds")}
    BAC.mkdir(exist_ok=True)
    (BAC / f"{nom}.json").write_text(json.dumps(doc, ensure_ascii=False))
    return len(plat)


def verifier(A: Assembly, nom: str, **options):
    """check() de BrickAgent, puis affichage dans le Lab avec les pièces fautives en rouge. Relance l'erreur s'il y en a."""
    try:
        resultat = check(A, **options)
    except ValueError as e:
        msg = re.sub(r"(?:set by|resting on)\s+#\d+", "", str(e))
        montrer(A, nom, {int(i) for i in re.findall(r"#(\d+)\b", msg)})
        raise
    montrer(A, nom)
    return resultat
