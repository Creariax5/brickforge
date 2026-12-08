"""Outils de construction de l'Atelier : symétrie, couverture d'une face en tuiles ou plaques, remplissage d'un volume.

Toutes les poses passent par le moteur (engine) : une pièce n'est gardée que si elle est reliée et sans collision.

Bibliothèque, sans commande : importée par atelier.tools (outils mirror, cover, fill).
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from atelier import catalog, engine, geom

TILES = {(2, 4): "87079", (2, 2): "3068b", (1, 4): "2431", (1, 3): "63864", (1, 2): "3069b", (1, 1): "3070b"}
PLATES = {(2, 4): "3020", (2, 3): "3021", (2, 2): "3022", (1, 4): "3710", (1, 3): "3623", (1, 2): "3023", (1, 1): "3024"}
BRICKS = {(2, 4): "3001", (2, 3): "3002", (2, 2): "3003", (1, 4): "3010", (1, 3): "3622", (1, 2): "3004", (1, 1): "3005"}


# ---------------------------------------------------------------- symétrie

@lru_cache(maxsize=None)
def _vset(part):
    from brickforge.ldlib import part_triangles
    v = part_triangles(part).reshape(-1, 3)
    return v


def _same_shape(va, vb, tol=0.6) -> bool:
    if len(va) == 0 or len(vb) == 0:
        return False
    from scipy.spatial import cKDTree
    d1, _ = cKDTree(vb).query(va[:: max(1, len(va) // 3000)])
    d2, _ = cKDTree(va).query(vb[:: max(1, len(vb) // 3000)])
    return float(max(d1.max(), d2.max())) < tol


def _rotations():
    out = []
    for h in geom.DIRS:
        for a in geom.DIRS:
            if abs(np.dot(geom.DIRS[h], geom.DIRS[a])) < 1e-9:
                out.append(geom.orient(h, a))
    return out


def _match_shape(va, vb):
    """Q, c tels que {va} = {Q vb + c} (Q parmi les 24 rotations du cube), ou None."""
    if len(va) == 0 or len(vb) == 0:
        return None
    ca = (va.min(0) + va.max(0)) / 2
    for Q in _rotations():
        w = vb @ Q.T
        c = ca - (w.min(0) + w.max(0)) / 2
        if _same_shape(va, w + c):
            return Q, c
    return None


@lru_cache(maxsize=None)
def mirror_of(part: str):
    """Comment refléter une pièce : (pièce à utiliser, M, c) avec {S v} = {M' v' + c} (S : réflexion x → −x du repère de
    la pièce). On cherche la pièce elle-même sous les 24 orientations (brique, quart de rond…), sinon sa version miroir
    (« Left » ↔ « Right ») ; None si aucune ne convient."""
    v = _vset(part)
    S = np.diag([-1.0, 1, 1])
    vs = v @ S.T
    r = _match_shape(vs, v)
    if r:
        return part, r[0], r[1]
    name = (catalog.info(part) or {}).get("name") or re.sub(r" \(ancienne réf\. de .*\)$", "", geom.part_title(part))
    for a, b in (("Left", "Right"), ("Right", "Left")):
        if a in name:
            target = name.replace(a, b)
            for pid, p in catalog.index()["parts"].items():
                if p["name"] == target:
                    r = _match_shape(vs, _vset(pid))
                    if r:
                        return pid, r[0], r[1]
    return None


def mirror_pose(p, plane_x: float):
    """Pose reflétée par le plan x = plane_x (en tenons) : nouvelle pièce, nouvelle matrice ; None si impossible.
    Si {S V} = {Q V' + c}, alors W R V = (W R S Q) V' + W R S c : rotation propre (det = +1)."""
    mo = mirror_of(p["part"])
    if mo is None:
        return None
    part, Q, c = mo
    S = np.diag([-1.0, 1, 1])
    W = np.diag([-1.0, 1, 1])
    R, t = geom.Rt(p["m"])
    P = np.array([plane_x * 20, 0, 0])
    R2 = W @ R @ S @ Q
    t2 = W @ (t - P) + P + W @ R @ S @ c
    return {**p, "part": part, "m": geom.m_of(R2, t2)}


# ---------------------------------------------------------------- couvrir une face

def cover(scene: engine.Scene, ids_scope, direction: str, kind: str, color: int, new_id, max_size=(2, 4)):
    """Couvre les tenons libres tournés vers `direction` (sur les pièces de ids_scope) avec des tuiles ou des plaques, les
    plus grandes d'abord. Renvoie (pièces ajoutées, tenons restés libres)."""
    lib = TILES if kind == "tuiles" else PLATES
    dn = geom.dir_name(geom.dir_vec(direction))
    _, used = scene.connections()
    idxs = [scene.index[i] for i in ids_scope]
    studs = [f for f in scene.free_snaps(idxs, used, accessible=True) if f["kind"] == "tenon" and f["dir"] == dn]
    D = geom.dir_vec(direction)
    ax = int(np.argmax(np.abs(D)))
    others = [a for a in (0, 1, 2) if a != ax]
    planes = {}
    for f in studs:
        P = np.array([f["at"]["x"] * 20, -f["at"]["k"] * 8, f["at"]["z"] * 20])
        key = round(P[ax], 1)
        cell = tuple(int(round(P[a] / 20.0 * 2)) for a in others)          # en demi-tenons (pas d'un tenon = 2)
        planes.setdefault(key, {})[cell] = f["snap"]
    if len(max_size) != 2:
        raise ValueError("max_size doit contenir 2 entiers [largeur, longueur]")
    mw, mh = sorted((int(max_size[0]), int(max_size[1])))
    sizes = sorted({(a, b) for (a, b) in lib if a <= mw and b <= mh} |
                   {(b, a) for (a, b) in lib if a <= mw and b <= mh}, key=lambda s: -s[0] * s[1])
    added, parts = [], list(scene.parts)
    for key, cells in planes.items():
        free = dict(cells)
        for cell in sorted(cells):
            if cell not in free:
                continue
            for (w, h) in sizes:
                rect = [(cell[0] + 2 * i, cell[1] + 2 * j) for i in range(w) for j in range(h)]
                if not all(c in free for c in rect):
                    continue
                want = {free[c] for c in rect}
                part = lib.get((min(w, h), max(w, h)))
                sc = engine.Scene(parts)
                cands = engine.attach_candidates(sc, part, color, free[cell], want=1,
                                                 accept=lambda links: {f"{sc.parts[i]['id']}.{t}" for i, _, t in links} >= want)
                ok = [c for c in cands if c["ok"]]
                if not ok:
                    continue
                c = ok[0]
                p = {"id": new_id(), "part": part, "color": color, "m": c["m"]}
                parts.append(p)
                added.append(p)
                for cc in rect:
                    free.pop(cc, None)
                break
    sc = engine.Scene(parts)
    _, used2 = sc.connections()
    still = [f["snap"] for f in sc.free_snaps([sc.index[i] for i in ids_scope], used2, accessible=True)
             if f["kind"] == "tenon" and f["dir"] == dn]
    return added, still


# ---------------------------------------------------------------- remplir un volume

def fill_box(scene: engine.Scene, box: dict, color: int, new_id, bricks=True):
    """Remplit les cases libres d'une boîte {x: [a, b], z: [a, b], k: [a, b]} (tenons, plates ; bornes entières) de
    briques et de plaques, couche par couche, les plus grandes d'abord. Pour l'intérieur caché d'un volume."""
    x0, x1 = (int(round(v)) for v in box["x"])
    z0, z1 = (int(round(v)) for v in box["z"])
    k0, k1 = (int(round(v)) for v in box["k"])
    nx, nz, nk = x1 - x0, z1 - z0, k1 - k0
    if min(nx, nz, nk) <= 0:
        raise ValueError("boîte vide")
    occ = np.zeros((nx, nz, nk), bool)
    for p in scene.parts:
        R, t = geom.Rt(p["m"])
        lo, hi = geom.world_body_box(p["part"], R, t)
        gx0, gx1 = lo[0] / 20 - x0, hi[0] / 20 - x0
        gz0, gz1 = lo[2] / 20 - z0, hi[2] / 20 - z0
        gk0, gk1 = -hi[1] / 8 - k0, -lo[1] / 8 - k0
        a = (max(0, int(np.floor(gx0 + 0.25))), min(nx, int(np.ceil(gx1 - 0.25))))
        b = (max(0, int(np.floor(gz0 + 0.25))), min(nz, int(np.ceil(gz1 - 0.25))))
        c = (max(0, int(np.floor(gk0 + 0.25))), min(nk, int(np.ceil(gk1 - 0.25))))
        if a[0] < a[1] and b[0] < b[1] and c[0] < c[1]:
            occ[a[0]:a[1], b[0]:b[1], c[0]:c[1]] = True
    added = []
    cur_parts = list(scene.parts)
    sizes = sorted({(a, b) for (a, b) in PLATES} | {(b, a) for (a, b) in PLATES}, key=lambda s: -s[0] * s[1])
    k = 0
    while k < nk:
        for i in range(nx):
            for j in range(nz):
                if occ[i, j, k]:
                    continue
                for (w, h) in sizes:
                    if i + w > nx or j + h > nz:
                        continue
                    tall = bricks and k + 3 <= nk and not occ[i:i + w, j:j + h, k:k + 3].any()
                    if occ[i:i + w, j:j + h, k].any():
                        continue
                    key = (min(w, h), max(w, h))
                    lib = BRICKS if tall else PLATES
                    if key not in lib:
                        continue
                    part = lib[key]
                    Rr = geom.orient() if _fits(part, w, h, geom.orient()) else geom.orient(avant="droite")
                    t = geom.pose_at(part, x0 + i, z0 + j, k0 + k, Rr)
                    cand = {"part": part, "color": color, "m": geom.m_of(Rr, t)}
                    bx = engine._bbox_world(cand)
                    if bx is not None:
                        near = scene.near(bx)
                        linked = {l[0] for l in scene.links_with(cand, near)}
                        if any(engine.clash(cand, scene.parts[idx], idx in linked) for idx in near):
                            continue
                    p = {"id": new_id(), **cand}
                    added.append(p)
                    cur_parts.append(p)
                    occ[i:i + w, j:j + h, k:k + (3 if tall else 1)] = True
                    break
        k += 1
    return added


def _fits(part, w, h, R):
    lo, hi = geom.world_body_box(part, R, np.zeros(3))
    return round((hi[0] - lo[0]) / 20) == w and round((hi[2] - lo[2]) / 20) == h
