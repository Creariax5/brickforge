"""Repères de l'Atelier.

Grille exposée à Claude (celle de projets/designs/kit.py) :
  x, z en tenons, k en plates depuis le sol (k = 0 : dessus de la table / dessous du socle).
  LDraw : X = 20·x, Z = 20·z, Y = −8·k (Y vers le bas).

Directions nommées, vues par quelqu'un qui regarde la FACE du modèle (l'avant du modèle est vers −Z) :
  haut = −Y, bas = +Y, avant = −Z (vers le spectateur), arrière = +Z,
  droite = +X (à droite pour le spectateur), gauche = −X.

Orientation d'une pièce : où pointe son propre « haut » (côté tenons, −Y local) et son propre « avant » (−Z local ;
pour une pente : le côté bas de la pente). Par défaut haut = haut, avant = avant.

Bibliothèque, sans commande : importée par tous les modules de l'Atelier.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from brickforge.racine import RACINE

import numpy as np

from brickforge.ldlib import _find

STUD, PLATE = 20.0, 8.0

DIRS = {
    "haut": (0.0, -1.0, 0.0), "bas": (0.0, 1.0, 0.0),
    "avant": (0.0, 0.0, -1.0), "arriere": (0.0, 0.0, 1.0),
    "droite": (1.0, 0.0, 0.0), "gauche": (-1.0, 0.0, 0.0),
}
_ALIAS = {"dessus": "haut", "up": "haut", "top": "haut", "dessous": "bas", "down": "bas", "bottom": "bas",
          "face": "avant", "front": "avant", "devant": "avant", "back": "arriere", "dos": "arriere", "derriere": "arriere",
          "right": "droite", "left": "gauche"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return re.sub(r"[\s_\-]+", " ", s)


def dir_vec(name) -> np.ndarray:
    if isinstance(name, (list, tuple, np.ndarray)):
        v = np.asarray(name, float)
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            raise ValueError("vecteur de direction nul")
        return v / n
    n = norm(name).replace(" ", "")
    n = _ALIAS.get(n, n)
    if n not in DIRS:
        raise ValueError(f"direction inconnue « {name} » : haut, bas, avant, arrière, gauche, droite")
    return np.array(DIRS[n])


def dir_name(v) -> str:
    """Direction nommée la plus proche d'un vecteur LDraw (avec « ~ » si elle n'est pas exacte)."""
    v = np.asarray(v, float)
    v = v / (np.linalg.norm(v) or 1)
    best = max(DIRS, key=lambda k: v @ np.array(DIRS[k]))
    nm = {"arriere": "arrière"}.get(best, best)
    return nm if v @ np.array(DIRS[best]) > 0.999 else "~" + nm


def orient(haut="haut", avant="avant") -> np.ndarray:
    """Matrice LDraw (local → monde) qui envoie le haut de la pièce vers `haut` et son avant vers `avant`."""
    H, A = dir_vec(haut), dir_vec(avant)
    if abs(H @ A) > 1e-6:
        raise ValueError(f"haut ({haut}) et avant ({avant}) doivent être perpendiculaires")
    return clean(np.stack([np.cross(H, A), -H, -A], axis=1))


def orient_names(R) -> dict:
    R = np.asarray(R, float).reshape(3, 3)
    return {"haut": dir_name(R @ np.array([0, -1.0, 0])), "avant": dir_name(R @ np.array([0, 0, -1.0]))}


def clean(R) -> np.ndarray:
    R = np.asarray(R, float)
    r = np.round(R)
    return np.where(np.abs(R - r) < 1e-6, r, np.round(R, 9)) + 0.0


def rot_axis(axis, deg) -> np.ndarray:
    a = dir_vec(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return clean(np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K)


def align(u, v) -> np.ndarray:
    """Une rotation qui envoie le vecteur unitaire u sur v."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    c = float(u @ v)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        p = np.cross(u, [1.0, 0, 0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(u, [0, 1.0, 0])
        return rot_axis(p / np.linalg.norm(p), 180)
    w = np.cross(u, v)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return clean(np.eye(3) + K + K @ K / (1 + c))


# ------------------------------------------------------------------ grille

def to_grid(p) -> dict:
    p = np.asarray(p, float)
    return {"x": r2(p[0] / STUD), "z": r2(p[2] / STUD), "k": r2(-p[1] / PLATE)}


def r2(v: float) -> float:
    v = round(float(v), 2)
    return int(v) if v == int(v) else v


def m_of(R, t) -> list:
    return [float(round(v, 4)) for v in list(np.asarray(t, float)) + list(clean(R).flatten())]


def Rt(m):
    return np.array(m[3:], float).reshape(3, 3), np.array(m[:3], float)


# ------------------------------------------------------------------ corps des pièces (sans les tenons)

_STUD_RX = re.compile(r"^stu")       # primitives de tenons LDraw : stud*.dat, stug*.dat (groupes de tenons)


@lru_cache(maxsize=None)
def _body_tris(name: str) -> np.ndarray:
    path = _find(name)
    if path is None:
        return np.zeros((0, 3, 3))
    tris = []
    for line in path.read_text(errors="ignore").splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "1" and len(tok) >= 15:
            sub = " ".join(tok[14:]).replace("\\", "/").lower()
            if _STUD_RX.match(sub.split("/")[-1]):
                continue
            m = np.array(list(map(float, tok[5:14]))).reshape(3, 3)
            s = _body_tris(sub)
            if len(s):
                tris.append(s @ m.T + np.array(list(map(float, tok[2:5]))))
        elif tok[0] == "3" and len(tok) >= 11:
            tris.append(np.array(list(map(float, tok[2:11]))).reshape(1, 3, 3))
        elif tok[0] == "4" and len(tok) >= 14:
            q = np.array(list(map(float, tok[2:14]))).reshape(4, 3)
            tris.append(np.stack([q[[0, 1, 2]], q[[0, 2, 3]]]))
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


@lru_cache(maxsize=None)
def body_box(part: str):
    """Boîte du corps de la pièce (tenons exclus), repère de la pièce, en LDU : (lo, hi)."""
    t = _body_tris(part if part.endswith(".dat") else part + ".dat").reshape(-1, 3)
    if not len(t):
        raise ValueError(f"pièce LDraw inconnue : {part}")
    return t.min(0), t.max(0)


def world_body_box(part, R, t):
    lo, hi = body_box(part)
    c = np.array([[a, b, d] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for d in (lo[2], hi[2])])
    w = c @ np.asarray(R).T + np.asarray(t)
    return w.min(0), w.max(0)


def grid_box(lo, hi) -> dict:
    """Boîte LDraw → emprise sur la grille : x, z en tenons, k en plates (bas, haut)."""
    return {"x": [r2(lo[0] / STUD), r2(hi[0] / STUD)], "z": [r2(lo[2] / STUD), r2(hi[2] / STUD)],
            "k": [r2(-hi[1] / PLATE), r2(-lo[1] / PLATE)]}


def pose_at(part, x, z, k, R):
    """Translation qui pose le corps de la pièce (orientée par R) avec son coin bas (x min, z min) en (x, z) et son
    dessous à la hauteur k."""
    lo, hi = world_body_box(part, R, np.zeros(3))
    return np.array([x * STUD - lo[0], -k * PLATE - hi[1], z * STUD - lo[2]])


def part_title(part: str, _seen: frozenset[str] = frozenset()) -> str:
    stem = part[:-4] if part.lower().endswith(".dat") else part
    if stem in _seen:
        return stem
    p = _find(stem + ".dat")
    if p is None:
        return "?"
    lines = p.read_text(errors="ignore").splitlines()
    if not lines:
        return "?"
    title = " ".join(lines[0][2:].split())
    if title.startswith("~Moved to "):                       # ancienne référence : nom de la nouvelle
        new = title[len("~Moved to "):].strip()
        if new != stem:
            return f"{part_title(new, _seen | {stem})} (ancienne réf. de {new})"
    return title


def ldraw_exists(part: str) -> bool:
    return _find(part + ".dat") is not None or _find(part) is not None


ROOT = RACINE
