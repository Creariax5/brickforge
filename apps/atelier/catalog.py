"""Catalogue de l'Atelier : toutes les pièces LDraw, classées par usage réel dans les sets officiels.

Sources :
  - data/ldraw/parts      nom et catégorie de chaque pièce (LDraw, CC BY 4.0) ;
  - data/rebrickable      inventaires des sets : dans combien de sets la pièce apparaît, et dans quelles couleurs.
Index mis en cache dans data/atelier/catalog.json (reconstruit s'il manque).

    .venv/bin/python -m atelier.catalog "pente courbe 2x2"     # essai de recherche
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
from functools import lru_cache

from atelier.geom import ROOT, norm
from brickforge.ldlib import LDRAW

CACHE = ROOT / "data" / "atelier" / "catalog.json"
COMMON_MIN = 20          # une pièce « courante » apparaît dans au moins 20 sets

# Mots français → mots des noms LDraw (anglais)
FR = {
    "brique": "brick", "briques": "brick", "plaque": "plate", "plaques": "plate", "tuile": "tile", "tuiles": "tile",
    "pente": "slope", "pentes": "slope", "courbe": "curved", "courbee": "curved", "ronde": "round", "rond": "round",
    "inversee": "inverted", "inverse": "inverted", "biseau": "wedge", "biseautee": "wedge", "coin": "corner",
    "angle": "corner", "equerre": "bracket", "charniere": "hinge", "pince": "clip", "clip": "clip", "barre": "bar",
    "tenon": "stud", "tenons": "studs", "cote": "side", "cotes": "sides", "face": "side", "lateral": "side",
    "lateraux": "side", "quart": "corner", "dome": "dome", "cone": "cone", "oeil": "eye", "yeux": "eye",
    "cylindre": "cylinder", "arche": "arch", "arc": "arch", "grille": "grille", "creux": "hollow", "centre": "center",
    "centrale": "center", "central": "center", "double": "double", "rotule": "ball", "axe": "axle", "trou": "hole",
    "trous": "holes", "poignee": "handle", "main": "hand", "socle": "plate", "jumper": "jumper", "decalage": "jumper",
    "lisse": "tile", "bord": "edge", "plat": "flat", "large": "wide", "fleur": "flower", "feuille": "leaf",
    "dent": "tooth", "griffe": "claw", "corne": "horn", "queue": "tail", "aile": "wing", "macaroni": "macaroni",
    "minifig": "minifig", "cheveux": "hair", "tete": "head", "roue": "wheel", "pneu": "tire", "vitre": "glass",
    "triangulaire": "triangular", "triangle": "triangular", "fenetre": "window", "porte": "door", "escalier": "stairs", "colonne": "column", "support": "support",
}
STOP = {"de", "du", "la", "le", "les", "a", "avec", "en", "un", "une", "et", "sur", "x"}


def _dims(q: str) -> list[tuple[str, str]]:
    """« 2x2 », « 1 x 4 », « 4×2 » → paires (a, b) pour tester « a x b » ou « b x a »."""
    return [(a, b) for a, b in re.findall(r"(\d+)\s*[x×]\s*(\d+)", q)]


def _color_map(con) -> dict:
    """Couleur Rebrickable → code LDraw (par le nom, sinon par le même numéro)."""
    from atelier.colors import LD
    by_name = {norm(v["name"]).replace("gray", "grey"): c for c, v in LD.items()}
    out = {}
    for rid, name, _rgb, _t in con.execute("select id, name, rgb, trans from colors"):
        key = norm(name).replace("gray", "grey")
        if key in by_name:
            out[rid] = by_name[key]
        elif rid in LD:
            out[rid] = rid
    return out


def build() -> dict:
    con = sqlite3.connect(ROOT / "data" / "rebrickable" / "rb.sqlite")
    try:
        cmap = _color_map(con)
        nsets, cols = {}, {}
        # une ligne d'inventaire par (inventaire, pièce, couleur) ; on compte les inventaires distincts
        for part, n in con.execute("select part, count(distinct inv) from inv where spare = 0 group by part"):
            nsets[part] = n
        for part, color, n in con.execute("select part, color, count(distinct inv) from inv where spare = 0 group by part, color"):
            if color in cmap:
                cols.setdefault(part, []).append((cmap[color], n))
    finally:
        con.close()
    parts = {}
    for f in (LDRAW / "parts").glob("*.dat"):
        head = f.read_text(errors="ignore").splitlines()[:12]
        if not head:
            continue
        title = " ".join(head[0][2:].split())
        if title.startswith(("~Moved", "~Obsolete")) or title.startswith("="):
            continue
        cat = next((ln.split(None, 2)[2].strip() for ln in head if ln.startswith("0 !CATEGORY") and len(ln.split()) > 2),
                   title.lstrip("~_").split(" ")[0])
        pid = f.stem
        base = re.sub(r"(p[a-z0-9]{2,4}|c\d\d)$", "", pid)      # impressions / assemblages → pièce de base
        n = nsets.get(pid) or 0
        parts[pid] = {"name": title, "cat": cat, "sets": n, "printed": base != pid and pid not in nsets,
                      "colors": [c for c, _ in sorted(cols.get(pid, []), key=lambda t: -t[1])]}
    data = {"parts": parts}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data, ensure_ascii=False))
    return data


@lru_cache(maxsize=1)
def index() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    return build()


def info(part: str) -> dict | None:
    return index()["parts"].get(part)


def search(query: str = "", w: int | None = None, d: int | None = None, rare: bool = False,
           prefer: set | None = None, limit: int = 15) -> list[dict]:
    """Pièces dont le nom contient les mots de la requête (français ou anglais), les plus utilisées d'abord.
    `prefer` : références à faire remonter (ex. pièces des BrickHeadz)."""
    q = norm(query)
    dims = _dims(q)
    q = re.sub(r"(\d+)\s*[x×]\s*(\d+)", " ", q)
    words = [FR.get(t, t) for t in re.findall(r"[a-z0-9]+", q) if t not in STOP]
    if w and d:
        dims.append((str(w), str(d)))
    single_dim = str(w or d) if bool(w) ^ bool(d) else None
    out = []
    for pid, p in index()["parts"].items():
        name = p["name"].lower()
        if not rare and p["sets"] < COMMON_MIN and not (prefer and pid in prefer):
            continue
        if p["printed"] and not rare:
            continue
        if any(f"{a} x {b}" not in name and f"{b} x {a}" not in name for a, b in dims):
            continue
        if single_dim and not re.search(rf"(?:^|\s){re.escape(single_dim)}\s*x\s*\d+|\d+\s*x\s*{re.escape(single_dim)}(?:\s|$)", name):
            continue
        hits = sum(1 for t in words if re.search(r"\b" + re.escape(t), name) or t == pid)
        if words and hits < len(words) - (len(words) >= 3):
            continue
        score = hits * 10 + math.log1p(p["sets"]) + (8 if prefer and pid in prefer else 0)
        score -= 0.02 * len(name)                       # à égalité, le nom le plus simple (la pièce de base)
        out.append((score, pid, p))
    out.sort(key=lambda t: -t[0])
    return [{"part": pid, "name": p["name"], "sets": p["sets"]} for _, pid, p in out[:limit]]


if __name__ == "__main__":
    if "--build" in sys.argv:
        d = build()
        print(len(d["parts"]), "pièces")
    else:
        for r in search(" ".join(sys.argv[1:])):
            print(r)
