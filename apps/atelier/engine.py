"""Moteur de l'Atelier : points d'accroche nommés, contrôle, accroche d'une pièce sur une autre.

Tout repose sur le moteur réel (moteur/brickforge/buildcheck.py) : points d'accroche de la LDCad Shadow Library, test de
liaison `_match`, volume plein des pièces au voxel. Les règles sont celles du bac à sable (apps/lab/sandbox_api.py) :
  - une pièce est « au sol » si son dessous touche la table (y = 0) ; elle vole si aucune chaîne de liaisons ne la
    relie à une pièce au sol ;
  - collision : la matière d'une pièce entre dans celle d'une autre (seuil du moteur, relatif pour les petites pièces).

Points d'accroche : chaque pièce a ses mâles M1, M2… (tenons, barres) et ses femelles F1, F2… (creux, tubes, clips),
numérotés dans l'ordre de la Shadow Library, doublons retirés. Un point d'accroche d'un modèle s'écrit « p17.M3 ».
Direction d'un point : celle vers laquelle il s'ouvre (un tenon sur le dessus : « haut » ; un creux dessous : « bas »).

Bibliothèque, sans commande : importée par atelier.model, atelier.tools et atelier.build.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from atelier import geom
from brickforge.buildcheck import COLL_MIN, PEN_LDU, POS_TOL, _bbox_world, _match, part_snaps, solid

KIND_FR = {("M", "cyl"): "tenon", ("F", "cyl"): "creux", ("F", "clp"): "clip", ("M", "clp"): "clip"}


@lru_cache(maxsize=None)
def named_snaps(part: str) -> tuple:
    """Points d'accroche de la pièce, nommés et sans doublons (repère de la pièce)."""
    out, seen, n = [], set(), {"M": 0, "F": 0}
    for s in part_snaps(part):
        if s["g"] not in ("M", "F"):
            continue
        key = (s["g"], tuple(np.round(s["pos"], 1)), tuple(np.round(s["axis"], 2)))
        if key in seen:
            continue
        seen.add(key)
        n[s["g"]] += 1
        kind = "barre" if s["g"] == "M" and s["slide"] else KIND_FR.get((s["g"], s["kind"]), s["kind"])
        out.append({"name": f"{s['g']}{n[s['g']]}", "g": s["g"], "kind": kind, "pos": np.asarray(s["pos"], float),
                    "axis": np.asarray(s["axis"], float), "raw": s})
    return tuple(out)


def opening(s, R=np.eye(3)) -> np.ndarray:
    """Direction vers laquelle le point s'ouvre : un tenon pointe vers −axe, un creux s'ouvre vers +axe (LDCad)."""
    a = R @ s["axis"]
    return -a if s["g"] == "M" else a


def snap_by_name(part: str, name: str):
    for s in named_snaps(part):
        if s["name"].lower() == name.lower():
            return s
    names = [s["name"] for s in named_snaps(part)]
    raise ValueError(f"la pièce {part} n'a pas de point {name} ; points : {', '.join(names) or 'aucun'}")


class Scene:
    """Pièces posées (liste de dicts {id, part, color, m}) et leurs points d'accroche dans le monde, en cache."""

    _wcache: dict = {}

    def __init__(self, parts: list[dict]):
        self.parts = parts
        self.index = {p["id"]: i for i, p in enumerate(parts)}
        self._boxes = None

    # ---------------------------------------------------------------- géométrie
    @staticmethod
    def wsnaps(p) -> list:
        key = (p["part"], tuple(np.round(p["m"], 3)))
        ws = Scene._wcache.get(key)
        if ws is None:
            R, t = geom.Rt(p["m"])
            ws = []
            for j, s in enumerate(named_snaps(p["part"])):
                a = R @ s["axis"]
                ws.append((j, R @ s["pos"] + t, a / (np.linalg.norm(a) or 1), s["raw"]))
            if len(Scene._wcache) > 50000:
                Scene._wcache.clear()
            Scene._wcache[key] = ws
        return ws

    def boxes(self):
        if self._boxes is None:
            self._boxes = [_bbox_world(p) for p in self.parts]
        return self._boxes

    # ---------------------------------------------------------------- liaisons
    def connections(self):
        """(liaisons entre pièces {(i, j)}, points d'accroche utilisés {(i, n° du point)})."""
        flat = [(i, j, pos, ax, raw) for i, p in enumerate(self.parts) for j, pos, ax, raw in self.wsnaps(p)]
        edges, used = set(), set()
        if not flat:
            return edges, used
        P = np.array([f[2] for f in flat])
        reach = max(f[4]["len"] for f in flat) * 2 + POS_TOL
        for a, b in cKDTree(P).query_pairs(reach):
            ia, ja, pa, xa, sa = flat[a]
            ib, jb, pb, xb, sb = flat[b]
            if ia != ib and _match(pa, xa, sa, pb, xb, sb):
                edges.add((min(ia, ib), max(ia, ib)))
                used.add((ia, ja))
                used.add((ib, jb))
        return edges, used

    def links_with(self, cand: dict, near: list[int]):
        """Liaisons d'une pièce candidate avec des pièces voisines : [(i_voisin, nom du point candidat, nom du point voisin)]."""
        wc = self.wsnaps(cand)
        out = []
        if not wc:
            return out
        names_c = named_snaps(cand["part"])
        for i in near:
            p = self.parts[i]
            wn = self.wsnaps(p)
            if not wn:
                continue
            names_n = named_snaps(p["part"])
            for jc, pc, xc, sc in wc:
                for jn, pn, xn, sn in wn:
                    reach = sc["len"] + sn["len"] + POS_TOL
                    if np.abs(pc - pn).max() > max(45.0, reach):
                        continue
                    if _match(pc, xc, sc, pn, xn, sn):
                        out.append((i, names_c[jc]["name"], names_n[jn]["name"]))
        return out

    def near(self, box, margin=4.0, exclude=()) -> list[int]:
        if not hasattr(self, "_lo"):
            bx = self.boxes()
            self._ok = np.array([b is not None for b in bx], bool)
            self._lo = np.array([b[0] if b is not None else np.zeros(3) for b in bx]).reshape(-1, 3)
            self._hi = np.array([b[1] if b is not None else np.zeros(3) for b in bx]).reshape(-1, 3)
        if not len(self._lo):
            return []
        lo, hi = np.asarray(box[0]), np.asarray(box[1])
        hit = self._ok & ((np.minimum(hi, self._hi) - np.maximum(lo, self._lo)) > -margin).all(1)
        return [int(i) for i in np.flatnonzero(hit) if int(i) not in exclude]

    # ---------------------------------------------------------------- contrôle
    def grounded_roots(self, edges):
        n = len(self.parts)
        par = list(range(n))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for a, b in edges:
            par[find(a)] = find(b)
        roots = {find(i) for i, b in enumerate(self.boxes()) if b is not None and abs(b[1][1]) < 1.0}
        return [i for i in range(n) if find(i) not in roots]

    def collisions_of(self, idxs, linked) -> list[tuple]:
        """Collisions des pièces `idxs` avec toutes les autres : [(i, j, voxels)] avec i < j."""
        out, seen = [], set()
        boxes = self.boxes()
        for i in idxs:
            if boxes[i] is None:
                continue
            for j in self.near(boxes[i], margin=-PEN_LDU, exclude={i}):
                key = (min(i, j), max(i, j))
                if key in seen:
                    continue
                seen.add(key)
                n = clash(self.parts[i], self.parts[j], key in linked)
                if n:
                    out.append((key[0], key[1], n))
        return out

    def check(self, touched=None) -> dict:
        """Contrôle : pièces qui volent (toujours sur tout le modèle) et collisions (des pièces `touched`, ou de toutes)."""
        edges, used = self.connections()
        floating = self.grounded_roots(edges)
        idxs = range(len(self.parts)) if touched is None else [self.index[t] for t in touched if t in self.index]
        coll = self.collisions_of(idxs, edges)
        no_snap = sorted({p["part"] for p in self.parts if not named_snaps(p["part"])})
        ids = [p["id"] for p in self.parts]
        return {"floating": [ids[i] for i in floating],
                "collisions": [[ids[a], ids[b], n] for a, b, n in coll],
                "no_snap": no_snap, "links": len(edges), "used": used}

    # ---------------------------------------------------------------- points libres
    def free_snaps(self, idxs, used, accessible=True) -> list[dict]:
        """Points libres. accessible : place pour une plaque devant le point (sondes à 3 et 7 LDU), ni table ni matière.
        « dehors » : en partant du point dans sa direction, on sort du modèle sans traverser de matière (point visible de
        l'extérieur, utile pour décorer ; les autres sont dans des creux du modèle)."""
        out = []
        for i in idxs:
            p = self.parts[i]
            R, _ = geom.Rt(p["m"])
            names = named_snaps(p["part"])
            for j, pos, _ax, raw in self.wsnaps(p):
                if (i, j) in used:
                    continue
                s = names[j]
                d = opening(s, R)
                qs = (pos + d * 3.0, pos + d * 7.0)
                if accessible and any(q[1] > 0.5 or self._blocked(q, i) for q in qs):
                    continue
                out.append({"snap": f"{p['id']}.{s['name']}", "kind": s["kind"], "dir": geom.dir_name(d),
                            "at": geom.to_grid(pos), "dehors": self._outside(pos, d, i)})
        return out

    def _outside(self, pos, d, own) -> bool:
        if not hasattr(self, "_lo"):
            self.near((pos, pos))
        if not self._ok.any():
            return True
        lo, hi = self._lo[self._ok].min(0) - 2, self._hi[self._ok].max(0) + 2
        q = pos + d * 3.0
        while (q >= lo).all() and (q <= hi).all():
            if q[1] > 0.5 or self._blocked(q, own):
                return False
            q = q + d * 2.5
        return True

    def _blocked(self, q, own) -> bool:
        for i in self.near((q, q), margin=0.5, exclude={own}):
            p = self.parts[i]
            sb = closed_solid(p["part"])
            if sb is None:
                continue
            g, lo, depth = sb
            R, t = geom.Rt(p["m"])
            ix = np.floor(np.linalg.solve(R, q - t) - lo).astype(int)
            if (ix >= 0).all() and (ix < np.array(g.shape)).all() and depth[tuple(ix)] > 0.5:
                return True
        return False


BOXY = {"Brick", "Plate", "Tile"}      # catégories LDraw dont la cavité du dessous ne sert qu'aux tenons (calibré sur les 101 BrickHeadz)


@lru_cache(maxsize=None)
def closed_solid(part):
    """Volume plein d'une pièce, cavité du dessous comblée au-delà de la profondeur d'un tenon.

    Le moteur (buildcheck.solid) voit une brique comme une coque ouverte en dessous : une pièce posée DANS une brique
    ne touche presque pas de matière, et passe. Or rien ne peut occuper la cavité d'une brique, sauf les tenons de la
    pièce du dessous (4 LDU). On comble donc la cavité à partir de 5 LDU au-dessus du dessous de la pièce : on
    remplit ce qui est enfermé. En pratique : chaque tranche horizontale au-dessus de ce niveau est comblée là où les
    parois l'entourent. Les ouvertures latérales (arches, dessous d'une équerre, trous Technic) restent ouvertes."""
    from scipy import ndimage
    from atelier import catalog
    sb = solid(part)
    if sb is None:
        return None
    cat = (catalog.info(part) or {}).get("cat", "")
    if cat not in BOXY:                       # paraboles, dômes, arches, cônes… : leur creux peut servir (chapeau sur une tête)
        return sb
    g, lo, _ = sb
    ys = np.flatnonzero(g.any(axis=(0, 2)))
    if not len(ys):
        return sb
    cap = int(ys.max()) - 5                                   # 5 LDU au-dessus du dessous : au-delà des tenons
    if cap <= int(ys.min()) + 1:
        return sb
    f = g.copy()
    roof = np.logical_or.accumulate(g, axis=1)                # de la matière au-dessus (y plus petit) dans la colonne
    for y in range(int(ys.min()), cap + 1):                    # tranche horizontale : combler ce que les parois entourent,
        f[:, y, :] |= ndimage.binary_fill_holes(g[:, y, :]) & roof[:, y, :]      # sous un toit (pas un creux ouvert)
    return f, lo, ndimage.distance_transform_edt(f)


def penetration(pa, pb) -> int:
    """Voxels pleins de A (volume fermé) situés à plus de PEN_LDU à l'intérieur de B (volume fermé)."""
    sa, sb = closed_solid(pa["part"]), closed_solid(pb["part"])
    if sa is None or sb is None:
        return 0
    ga, loa, _ = sa
    gb, lob, db = sb
    va = np.argwhere(ga)[::2] + loa + 0.5
    Ma, oa = geom.Rt(pa["m"])
    Mb, ob = geom.Rt(pb["m"])
    lb = (va @ Ma.T + oa - ob) @ np.linalg.inv(Mb).T
    ix = np.floor(lb - lob).astype(int)
    ok = (ix >= 0).all(1) & (ix < np.array(gb.shape)).all(1)
    ix = ix[ok]
    return int((db[ix[:, 0], ix[:, 1], ix[:, 2]] > PEN_LDU).sum()) * 2


@lru_cache(maxsize=None)
def _vol(part):
    s = closed_solid(part)
    return int(s[0].sum()) if s is not None else 0


def same(a, b) -> bool:
    return (a["part"] == b["part"]
            and all(abs(x - y) < 1.0 for x, y in zip(a["m"][:3], b["m"][:3]))
            and all(abs(x - y) < 0.02 for x, y in zip(a["m"][3:], b["m"][3:])))


def clash(a, b, linked=False) -> int:
    """Voxels en collision (0 si pas de collision). Règle du bac à sable : seuil du moteur (30 voxels, réglé sur les vraies
    LEGO), relatif pour les petites pièces ; deux pièces reliées ne se traversent que de beaucoup."""
    if same(a, b):
        return max(1, _vol(a["part"]))
    n = penetration(a, b) + penetration(b, a)
    small = max(1, min(_vol(a["part"]), _vol(b["part"])))
    if linked:
        return n if n >= 0.5 * small else 0
    return n if (n >= COLL_MIN or (n >= 4 and n >= 0.15 * small)) else 0


# -------------------------------------------------------------------- accroche

def signature(part, R, t) -> tuple:
    """Empreinte géométrique d'une pose : sommets de la pièce et points d'accroche dans le monde (arrondis). Deux poses
    d'une pièce symétrique (brique 2 × 4 tournée d'un demi-tour) ont la même empreinte ; un quart de rond, non."""
    v = _verts(part) @ np.asarray(R).T + t
    pts = sorted((s["g"], *np.round(R @ s["pos"] + t, 0).tolist(), *np.round(opening(s, R), 1).tolist())
                 for s in named_snaps(part))
    return (hash(np.unique(np.round(v) + 0.0, axis=0).tobytes()), tuple(pts))


@lru_cache(maxsize=None)
def _verts(part):
    from brickforge.ldlib import part_triangles
    return np.unique(np.round(part_triangles(part).reshape(-1, 3), 1), axis=0)


def attach_candidates(scene: Scene, part: str, color: int, target: str, my_snap: str | None = None,
                      spin: float | None = None, want: int = 12, accept=None, slide: float = 0.0) -> list[dict]:
    """Toutes les façons d'accrocher `part` sur le point `target` (« p17.M3 ») : orientation, position, liaisons, collisions.
    Les options valides (reliée, sans collision) d'abord, les plus de liaisons d'abord, puis la pièce debout.
    spin : rotation autour de l'axe du point, quelconque (charnière, clip sur une barre : angle libre).
    slide : glissement le long de l'axe, en tenons (barre dans un clip).
    accept(links) : filtre appliqué avant le contrôle des collisions (ex. couvrir exactement ces tenons)."""
    pid, _, sname = target.partition(".")
    if pid not in scene.index:
        raise ValueError(f"pièce inconnue : {pid}")
    tp = scene.parts[scene.index[pid]]
    ts = snap_by_name(tp["part"], sname)
    Rt_, tt = geom.Rt(tp["m"])
    T_pos, T_ax = Rt_ @ ts["pos"] + tt, Rt_ @ ts["axis"]
    T_ax = T_ax / (np.linalg.norm(T_ax) or 1.0)
    T_raw = ts["raw"]
    mine = [s for s in named_snaps(part) if s["g"] != ts["g"]]
    if my_snap:
        mine = [snap_by_name(part, my_snap)]
        if mine[0]["g"] == ts["g"]:
            raise ValueError(f"{part}.{my_snap} et {target} sont de même genre ({'mâles' if ts['g'] == 'M' else 'femelles'})")
    if not mine:
        raise ValueError(f"la pièce {part} n'a aucun point qui puisse s'accrocher sur {target} ({ts['kind']})")
    spins = [spin] if spin is not None else [0, 90, 180, 270]
    cands, seen = [], set()
    for s in mine:
        for sign in (1.0, -1.0):
            R0 = geom.align(s["axis"], sign * T_ax)
            for sp in spins:
                R = geom.clean(geom.rot_axis(T_ax, sp) @ R0)
                t = T_pos - R @ s["pos"] + T_ax * slide * 20.0
                a = R @ s["axis"]
                if not _match(T_pos, T_ax, T_raw, R @ s["pos"] + t, a / np.linalg.norm(a), s["raw"]):
                    continue
                m = geom.m_of(R, t)
                key = signature(part, R, t)          # pièces symétriques : deux matrices, une seule pose réelle
                if key in seen:
                    continue
                seen.add(key)
                cands.append({"m": m, "my_snap": s["name"], "R": R})
    if not cands:
        return []
    near_box = lambda c: _bbox_world({"part": part, "m": c["m"]})
    for c in cands:
        cand = {"part": part, "color": color, "m": c["m"]}
        box = near_box(c)
        c["near"] = scene.near(box) if box is not None else []
        c["links"] = scene.links_with(cand, c["near"])
        c["upright"] = bool((c["R"] @ np.array([0, -1.0, 0]))[1] < -0.999)
        c["box"] = box
    if accept is not None:
        cands = [c for c in cands if accept(c["links"])]
    cands.sort(key=lambda c: (-len({l[0] for l in c["links"]}), not c["upright"], -len(c["links"])))
    out = []
    for c in cands:
        cand = {"part": part, "color": color, "m": c["m"]}
        linked = {l[0] for l in c["links"]}
        coll = []
        for i in c["near"]:
            n = clash(cand, scene.parts[i], i in linked)
            if n:
                coll.append([scene.parts[i]["id"], n])
        ground = bool(c["box"] is not None and abs(c["box"][1][1]) < 1.0)
        c.update({"collisions": coll, "ok": bool(not coll and (bool(linked) or ground))})
        out.append(c)
        if sum(o["ok"] for o in out) >= want:
            break
    out.sort(key=lambda c: (not c["ok"], -len({l[0] for l in c["links"]}), not c["upright"], -len(c["links"])))
    return out


# -------------------------------------------------------------------- caler une pose sur la liaison la plus proche

def snap_pose(scene: Scene, part: str, color: int, R, t, max_shift: float = 12.0):
    """La pose (R, t) demandée, déplacée de la plus petite translation (≤ max_shift LDU, orientation inchangée) qui la
    relie à au moins une pièce sans collision. Si la pose demandée est déjà reliée et sans collision, elle est gardée.
    Renvoie (t, décalage en LDU, liaisons) ou None si rien ne convient."""
    R = np.asarray(R, float)
    t = np.asarray(t, float)

    def evaluate(tt):
        cand = {"part": part, "color": color, "m": geom.m_of(R, tt)}
        box = _bbox_world(cand)
        if box is None:
            return None
        near = scene.near(box)
        links = scene.links_with(cand, near)
        linked = {l[0] for l in links}
        for i in near:
            if clash(cand, scene.parts[i], i in linked):
                return None
        ground = abs(box[1][1]) < 1.0
        return links if (links or ground) else None

    base = evaluate(t)
    if base is not None:
        return t, np.zeros(3), base
    mine = [(R @ s["pos"] + t, R @ s["axis"], s) for s in named_snaps(part)]
    if not mine:
        return None
    box = _bbox_world({"part": part, "m": geom.m_of(R, t)})
    if box is None:
        return None
    deltas = {}
    for i in scene.near((box[0] - max_shift, box[1] + max_shift), margin=0):
        for _, pos, ax, raw in scene.wsnaps(scene.parts[i]):
            for mp, ma, s in mine:
                if s["g"] == raw["g"] or abs(float(ma @ ax)) < 0.9:
                    continue
                d = pos - mp
                n = float(np.linalg.norm(d))
                if n <= max_shift:
                    deltas[tuple(np.round(d, 2))] = n
    for d, _ in sorted(deltas.items(), key=lambda kv: kv[1]):
        links = evaluate(t + np.array(d))
        if links:
            return t + np.array(d), np.array(d), links
    return None
