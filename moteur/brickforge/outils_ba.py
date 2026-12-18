"""Les atouts de l'Atelier, en fonctions pour le code BrickAgent (Notes 22, 31, 32).

    from brickagent import Assembly
    from brickforge.outils_ba import poser, boite, miroir_x, couvrir_haut, cadre_snot_22885, verifier

    A = Assembly("chat")
    poser(A, "3001", x=0, z=-1, k=0, couleur="white")        # brique 2x4 posée sur la table
    poser(A, "3023", x=0.5, z=0, k=3, couleur="red", rot=90)  # plate 1x2 tournée, sur la brique
    verifier(A, "chat")    # check() de BrickAgent + le modèle s'affiche en direct dans le Lab

Repères, comme dans l'Atelier :
  - x et z en tenons, au centre de l'empreinte (une pièce de largeur impaire a ses tenons
    sur les entiers, une de largeur paire sur les demi-entiers).
  - k en plates depuis la table (une brique = 3 plates, k=0 = table).
  - Avant = vers le spectateur (−z), droite = +x.
  - `boite` / `couvrir_haut` utilisent les bornes min (x0, z0, k0) + dimensions (w, d, h) en tenons/plates,
    avec joints croisés alternés et mode `anti_clash=True` (zéro collision garantie).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from functools import lru_cache

import brickagent as ba
from brickagent import (
    ID,
    PLATE,
    STUD,
    UP,
    Assembly,
    Occurrence,
    check,
    clashes,
    connectors,
    find,
    measure,
    move,
    name,
    parts,
    spin,
)

from brickforge.racine import RACINE

BAC = RACINE / "creations"  # le bac à sable de l'app : le Lab affiche ces fichiers en direct

PART_ALIASES: dict[str, str] = {
    "brick 1x1": "3005",
    "brick 1x2": "3004",
    "brick 1x3": "3622",
    "brick 1x4": "3010",
    "brick 2x2": "3003",
    "brick 2x3": "3002",
    "brick 2x4": "3001",
    "brick 1x1 round": "3062b",
    "brick 2x2 round": "3941",
    "plate 1x1": "3024",
    "plate 1x2": "3023",
    "plate 1x3": "3623",
    "plate 1x4": "3710",
    "plate 1x6": "3666",
    "plate 2x2": "3022",
    "plate 2x3": "3021",
    "plate 2x4": "3020",
    "plate 2x6": "3795",
    "plate 4x4": "3031",
    "plate 4x6": "3032",
    "plate 6x6": "3958",
    "plate 1x1 round": "4073",
    "plate 2x2 round": "4032",
    "tile 1x1": "3070b",
    "tile 1x2": "3069b",
    "tile 1x3": "63864",
    "tile 1x4": "2431",
    "tile 2x2": "3068b",
    "tile 2x4": "87079",
    "tile 1x1 round": "98138",
    "tile 2x2 round": "14769",
    "eye": "98138pz0",
    "eye round": "98138pz0",
    "slope brick 45 2x1": "3040b",
    "slope brick 45 2x2": "3039",
    "slope brick 33 3x1": "4286",
    "slope brick 33 3x2": "3298",
    "slope brick curved 2x1": "11477",
    "slope brick curved 2x2": "15068",
    "slope brick curved 4x1": "93273",
    "slope brick 31 1x2x0.667": "85984",
    "cheese slope": "54200",
    "slope 1x1": "54200",
    "snot 1x1": "87087",
    "snot 1x2": "11211",
    "snot 22885": "22885",
    "horn": "53451",
    "bar 4l": "30374",
    "wheel": "4624",
    "tyre": "3641",
}

COLOR_ALIASES: dict[str, str] = {
    "bright blue": "blue",
    "bright-blue": "blue",
    "royal blue": "blue",
    "navy": "dark blue",
    "navy blue": "dark blue",
    "ivory": "white",
    "cream": "tan",
    "beige": "tan",
    "gold": "pearl gold",
    "shiny gold": "pearl gold",
    "metallic gold": "pearl gold",
    "silver": "flat silver",
    "grey": "light bluish gray",
    "gray": "light bluish gray",
    "light gray": "light bluish gray",
    "light grey": "light bluish gray",
    "dark gray": "dark bluish gray",
    "dark grey": "dark bluish gray",
    "bright green": "green",
    "olive": "olive green",
    "lime green": "lime",
    "dark brown": "reddish brown",
    "brown": "reddish brown",
    "trans-yellow": "trans yellow",
    "trans-clear": "trans clear",
    "trans-blue": "trans light blue",
    "clear": "trans clear",
}

_TILES = {(2, 4): "87079", (2, 2): "3068b", (1, 4): "2431", (1, 3): "63864", (1, 2): "3069b", (1, 1): "3070b"}
_PLATES = {
    (6, 6): "3958",
    (4, 6): "3032",
    (4, 4): "3031",
    (2, 6): "3795",
    (2, 4): "3020",
    (2, 3): "3021",
    (2, 2): "3022",
    (1, 6): "3666",
    (1, 4): "3710",
    (1, 3): "3623",
    (1, 2): "3023",
    (1, 1): "3024",
}
_BRICKS = {(2, 4): "3001", (2, 3): "3002", (2, 2): "3003", (1, 4): "3010", (1, 3): "3622", (1, 2): "3004", (1, 1): "3005"}


def resoudre_piece(ref: str) -> str:
    """Résout un nom/code de pièce sans jamais planter sur une ambiguïté courante."""
    s = str(ref).strip()
    low = s.lower()
    if low in PART_ALIASES:
        return PART_ALIASES[low]
    try:
        ba.resolve(s)
        return s
    except Exception:
        hits = find(s)
        return hits[0] if hits else "3005"


def resoudre_couleur(col) -> str | int:
    """Résout un nom de couleur courant vers une couleur LDraw valide."""
    if isinstance(col, int):
        return col
    low = str(col or "light bluish gray").strip().lower()
    if low in COLOR_ALIASES:
        return COLOR_ALIASES[low]
    try:
        ba.color(low)
        return low
    except Exception:
        for k, v in COLOR_ALIASES.items():
            if k in low:
                return v
        return "light bluish gray"


def chercher_piece(requete: str, n: int = 6) -> list[tuple[str, str]]:
    """Renvoie les `n` meilleures pièces LDraw `(stem, nom)` pour une requête (ex. 'curved slope', 'eye', 'wheel')."""
    return [(s, name(s)) for s in find(requete)[:n]]


def _verticaux(piece: str, sorte: str):
    return [c.at for c in connectors(piece) if c.kind == sorte and abs(abs(c.axis[1]) - 1) < 1e-6]


@lru_cache(maxsize=None)
def _boite(piece: str, rot: float):
    """Centre de l'empreinte (x, z) et dessous (y) de la pièce tournée de rot degrés.

    L'empreinte se lit sur les creux du dessous (à défaut, sur les tenons du dessus) : un tenon ou un clip sur le côté
    (87087, 11211, 22885…) ne doit pas décaler la pièce. Sans aucun des deux, on prend la boîte englobante.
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
    stem = resoudre_piece(piece)
    cx, cz, dessous = _boite(stem, float(rot) % 360)
    p = move(x * STUD - cx, -PLATE * k - dessous, z * STUD - cz)
    return p @ spin(UP, float(rot) % 360) if rot else p


def _try_add(A: Assembly, stem: str, pose, couleur, anti_clash: bool = False) -> Occurrence | None:
    occ = A.add(stem, pose=pose, color=resoudre_couleur(couleur))
    if anti_clash:
        n_before = len(A._children) - 1
        if n_before > 0 and clashes(A):
            A._children.pop()
            return None
    return occ


def poser(
    A: Assembly,
    piece: str,
    x: float,
    z: float,
    k: float,
    couleur="light bluish gray",
    rot: float = 0,
    anti_clash: bool = False,
) -> Occurrence | None:
    """Ajoute `piece` à la grille tenons/plates (centre x, z ; dessous k plates).

    Si `anti_clash=True`, annule la pose si elle crée une collision avec le modèle existant et renvoie `None`.
    """
    stem = resoudre_piece(piece)
    return _try_add(A, stem, pose_grille(stem, x, z, k, rot), couleur, anti_clash=anti_clash)


def poser_coin(
    A: Assembly,
    piece: str,
    x0: float,
    z0: float,
    k: float,
    couleur="light bluish gray",
    rot: float = 0,
    anti_clash: bool = False,
) -> Occurrence | None:
    """Pose `piece` par son coin min (x0, z0) en tenons entiers et son dessous à k plates."""
    stem = resoudre_piece(piece)
    a = Assembly("_tmp_c")
    pose0 = spin(UP, float(rot) % 360) if rot else ID
    a.add(stem, pose=pose0)
    (bx0, _, bz0), (bx1, by1, bz1) = measure(a)
    w_studs = max(1, round((bx1 - bx0) / STUD))
    d_studs = max(1, round((bz1 - bz0) / STUD))
    cx = x0 + (w_studs - 1) / 2.0
    cz = z0 + (d_studs - 1) / 2.0
    return poser(A, stem, cx, cz, k, couleur=couleur, rot=rot, anti_clash=anti_clash)


def boite(
    A: Assembly,
    x0: int,
    z0: int,
    k0: int,
    w: int,
    d: int,
    h_plates: int,
    couleur="light bluish gray",
    briques: bool = True,
    anti_clash: bool = True,
) -> list[Occurrence]:
    """Remplit un bloc solide `[x0..x0+w)` × `[z0..z0+d)` × `[k0..k0+h_plates)` avec joints croisés alternés (0 collision)."""
    col = resoudre_couleur(couleur)
    added: list[Occurrence] = []
    w, d, rem_h = max(1, int(w)), max(1, int(d)), max(1, int(h_plates))
    k = int(k0)
    layer_idx = 0
    while rem_h > 0:
        if briques and rem_h >= 3:
            lib, step_h = _BRICKS, 3
        else:
            lib, step_h = _PLATES, 1
        # Si une plaque unique couvre exactement (w, d), l'utiliser directement (1 seule pièce solide!)
        if not (briques and rem_h >= 3) and ((d, w) in lib or (w, d) in lib):
            if (d, w) in lib:
                stem, rot = lib[(d, w)], 0
            else:
                stem, rot = lib[(w, d)], 90
            cx = int(x0) + (w - 1) / 2.0
            cz = int(z0) + (d - 1) / 2.0
            occ = poser(A, stem, cx, cz, k, couleur=col, rot=rot, anti_clash=anti_clash)
            if occ is not None:
                added.append(occ)
            k += step_h
            rem_h -= step_h
            layer_idx += 1
            continue
        # Alterne l'orientation (X vs Z) à chaque couche pour croiser les joints (solidité LEGO)
        along_x = (layer_idx % 2 == 0)
        if along_x:
            zz = int(z0)
            while zz < int(z0) + d:
                rem_z = int(z0) + d - zz
                zd = 4 if (not (briques and rem_h >= 3) and rem_z >= 4 and w >= 4) else (2 if rem_z >= 2 else 1)
                xx = int(x0)
                while xx < int(x0) + w:
                    rem_x = int(x0) + w - xx
                    xw = next(s for s in (6, 4, 3, 2, 1) if rem_x >= s and ((zd, s) in lib or (s, zd) in lib))
                    if (zd, xw) in lib:
                        stem, rot = lib[(zd, xw)], 0
                    else:
                        stem, rot = lib[(xw, zd)], 90
                    cx = xx + (xw - 1) / 2.0
                    cz = zz + (zd - 1) / 2.0
                    occ = poser(A, stem, cx, cz, k, couleur=col, rot=rot, anti_clash=anti_clash)
                    if occ is not None:
                        added.append(occ)
                    xx += xw
                zz += zd
        else:
            xx = int(x0)
            while xx < int(x0) + w:
                rem_x = int(x0) + w - xx
                xw = 4 if (not (briques and rem_h >= 3) and rem_x >= 4 and d >= 4) else (2 if rem_x >= 2 else 1)
                zz = int(z0)
                while zz < int(z0) + d:
                    rem_z = int(z0) + d - zz
                    zd = next(s for s in (6, 4, 3, 2, 1) if rem_z >= s and ((xw, s) in lib or (s, xw) in lib))
                    if (xw, zd) in lib:
                        stem, rot = lib[(xw, zd)], 90
                    else:
                        stem, rot = lib[(zd, xw)], 0
                    cx = xx + (xw - 1) / 2.0
                    cz = zz + (zd - 1) / 2.0
                    occ = poser(A, stem, cx, cz, k, couleur=col, rot=rot, anti_clash=anti_clash)
                    if occ is not None:
                        added.append(occ)
                    zz += zd
                xx += xw
        k += step_h
        rem_h -= step_h
        layer_idx += 1
    return added


def couvrir_haut(
    A: Assembly,
    x0: int,
    z0: int,
    k: int,
    w: int,
    d: int,
    couleur="light bluish gray",
    tuiles: bool = True,
    anti_clash: bool = True,
) -> list[Occurrence]:
    """Finition lisse automatique (studless) sur une surface horizontale `[x0..x0+w)` × `[z0..z0+d)` à hauteur `k` plates."""
    lib = _TILES if tuiles else _PLATES
    col = resoudre_couleur(couleur)
    added: list[Occurrence] = []
    zz = int(z0)
    while zz < int(z0) + int(d):
        zd = 2 if (int(z0) + int(d) - zz) >= 2 else 1
        xx = int(x0)
        while xx < int(x0) + int(w):
            rem_x = int(x0) + int(w) - xx
            xw = next(s for s in (4, 3, 2, 1) if rem_x >= s and ((zd, s) in lib or (s, zd) in lib))
            if (zd, xw) in lib:
                stem, rot = lib[(zd, xw)], 0
            else:
                stem, rot = lib[(xw, zd)], 90
            cx = xx + (xw - 1) / 2.0
            cz = zz + (zd - 1) / 2.0
            occ = poser(A, stem, cx, cz, k, couleur=col, rot=rot, anti_clash=anti_clash)
            if occ is not None:
                added.append(occ)
            xx += xw
        zz += zd
    return added


def miroir_x(
    A: Assembly,
    piece_ou_occ: str | Occurrence,
    x: float | None = None,
    z: float | None = None,
    k: float | None = None,
    couleur="light bluish gray",
    rot: float = 0,
    plan_x: float = 0.0,
    anti_clash: bool = True,
) -> list[Occurrence]:
    """Symétrie exacte gauche-droite autour de `x = plan_x`.

    - Si `piece_ou_occ` est une `Occurrence` BrickAgent, utilise `occ.mirror('x')` (substitue auto Left/Right).
    - Si `piece_ou_occ` est un nom de pièce avec `(x, z, k)`, pose la pièce et son miroir exact.
    """
    if isinstance(piece_ou_occ, Occurrence):
        mir = piece_ou_occ.mirror("x")
        occ2 = A.add(mir)
        if anti_clash and clashes(A):
            A._children.pop()
            return []
        return [occ2]
    assert x is not None and z is not None and k is not None, "Fournir (x, z, k) pour miroir_x(A, piece, x, z, k, ...)"
    out: list[Occurrence] = []
    p1 = poser(A, piece_ou_occ, x, z, k, couleur=couleur, rot=rot, anti_clash=anti_clash)
    if p1 is not None:
        out.append(p1)
    mx = 2.0 * float(plan_x) - float(x)
    if abs(mx - float(x)) > 1e-4:
        mrot = (180.0 - float(rot)) % 360.0 if (int(round(rot)) % 180 == 90) else float(rot)
        p2 = poser(A, piece_ou_occ, mx, z, k, couleur=couleur, rot=mrot, anti_clash=anti_clash)
        if p2 is not None:
            out.append(p2)
    return out


def cadre_snot_22885(
    A: Assembly,
    cx: float,
    cz: float,
    k_base: int,
    couleur_coeur: str = "light bluish gray",
    couleur_plaque: str = "white",
    anti_clash: bool = True,
) -> dict[str, Occurrence | None]:
    """Construit un noyau BrickHeadz/tête 4×4×6 plates avec 4 briques SNOT `22885` orientées sur les 4 faces (Note 22).

    Retourne les 4 occurrences `front`, `back`, `left`, `right` (leurs connecteurs `.open` servent à `A.attach(...)`
    des tuiles lisses, yeux imprimés `98138pz0` ou visières sur les 4 faces!).
    """
    # Plaque de base 4x4 (k_base .. k_base+1)
    poser(A, "3031", cx, cz, k_base, couleur=couleur_plaque, anti_clash=anti_clash)
    # 4 briques 22885 (1x2x1.667 = 5 plates de haut) en couronne périphérique (k_base+1 .. k_base+6)
    front = poser(A, "22885", cx, cz - 1.5, k_base + 1, couleur=couleur_coeur, rot=0, anti_clash=anti_clash)
    back = poser(A, "22885", cx, cz + 1.5, k_base + 1, couleur=couleur_coeur, rot=180, anti_clash=anti_clash)
    left = poser(A, "22885", cx - 1.5, cz, k_base + 1, couleur=couleur_coeur, rot=90, anti_clash=anti_clash)
    right = poser(A, "22885", cx + 1.5, cz, k_base + 1, couleur=couleur_coeur, rot=270, anti_clash=anti_clash)
    # Cœur interne 2x2 (1 brique + 2 plates = 5 plates) + plaque supérieure 4x4 (k_base+6 .. k_base+7)
    boite(A, int(round(cx - 0.5)), int(round(cz - 0.5)), k_base + 1, 2, 2, 5, couleur=couleur_coeur, anti_clash=anti_clash)
    top = poser(A, "3031", cx, cz, k_base + 6, couleur=couleur_plaque, anti_clash=anti_clash)
    return {"front": front, "back": back, "left": left, "right": right, "top": top}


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
