"""Paquet d'a priori « BrickHeadz » : les 101 figurines officielles (data/brickheadz/figures.json, repère : face vers −Z,
origine = axe de la tête, dessous du socle).

  index      pour chaque figurine : pièces visibles / cachées (rendus sous 7 angles), silhouette de face, palette visible,
             bas de la tête (premier étage de briques 22885), modules par zone (zones de la note 09)
  nearest    officielles les plus proches d'une image (silhouette + couleurs) ou d'un modèle (volume commun, note 15)
  skeleton   la structure cachée d'une officielle (plus son socle) : point de départ, tout ce qui se voit est à refaire
  modules    recherche de modules (cheveux, visage, corps…) par mots, zone, couleur ; vignettes
  insert     greffe d'un module sur le modèle : la tête recalée sur le bas de tête du modèle, le corps sur le socle

Index en cache : data/atelier/brickheadz_index.json (+ .npz pour les silhouettes). Reconstruction :
    .venv/bin/python -m atelier.priors.brickheadz --build
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np

from atelier import catalog, colors, geom, view
from atelier.geom import ROOT

FIGS = ROOT / "data" / "brickheadz" / "figures.json"
CACHE = ROOT / "data" / "atelier" / "brickheadz_index.json"
SIL = ROOT / "data" / "atelier" / "brickheadz_sil.npz"
VIEWS7 = ("face", "dos", "droite", "gauche", "dessus", "3/4", "3/4_dos")
SIL_W, SIL_H = 48, 72
ZONES_FR = {"socle": "socle", "jambes": "jambes / pieds", "corps": "corps / tenue", "bras": "bras et mains", "face": "visage",
            "tete": "tête (côtés, arrière)", "dessus": "dessus de la tête (cheveux, chapeau, oreilles)", "hors": "accessoires, hors gabarit"}
HEAD_ZONES = {"face", "tete", "dessus"}


def _figs():
    return json.loads(FIGS.read_text())


def _parts_of(f):
    return [{"id": f"p{i + 1}", "part": p["part"], "color": int(p.get("color", 71)), "m": [float(v) for v in p["m"]]}
            for i, p in enumerate(f["placed"])]


def visible_ids(parts, size=256) -> set:
    vis = set()
    for v in VIEWS7:
        _, ids = view.render(parts, v, size=size, ruler=False)
        vis |= set(ids)
    return vis


def head_base_y(parts):
    """y LDraw du bas de la tête : le plus bas étage de briques 22885 (noyau de tête) où le modèle est aussi profond qu'une
    tête (≥ 5,5 tenons d'avant en arrière) ; certaines figurines ont aussi des 22885 dans le corps, moins profond."""
    lev = {}
    for p in parts:
        lo, hi = geom.world_body_box(p["part"], *geom.Rt(p["m"]))
        k0, k1 = int(round(-hi[1] / 8)), int(round(-lo[1] / 8))
        for k in range(k0, max(k0 + 1, k1)):
            a = lev.setdefault(k, [float("inf"), float("-inf")])
            a[0], a[1] = min(a[0], lo[2] / 20), max(a[1], hi[2] / 20)
    cands = sorted({int(round(-geom.world_body_box(p["part"], *geom.Rt(p["m"]))[1][1] / 8))
                    for p in parts if p["part"].startswith("22885")})
    for k in cands:
        if k in lev and lev[k][1] - lev[k][0] >= 5.5:
            return -8.0 * k
    return -8.0 * cands[0] if cands else None


def zone_of_piece(p, head_y=None):
    """Zone du gabarit (note 09) d'une pièce. Les zones de tête supposent un bas de tête à 12 plates : la partie au-dessus
    du bas de tête réel (head_y, y LDraw) est recalée d'autant, pour que « dessus » soit bien le dessus de CETTE tête."""
    from brickforge.brickheadz_zones import zone_of
    lo, hi = geom.world_body_box(p["part"], *geom.Rt(p["m"]))
    c = (lo + hi) / 2
    y = -c[1] / 8
    if head_y is not None:
        hb = -head_y / 8
        if y >= hb - 0.5:
            y = y - hb + 12
        else:
            y = min(y, 11.9)
    return zone_of(c[0] / 20, y, c[2] / 20)


def _silhouette(parts):
    img, _, pid = view.render(parts, "face", size=160, ruler=False, return_pid=True)
    mk = pid >= 0
    return _norm_mask(mk), img, pid


def _norm_mask(mk):
    ys, xs = np.nonzero(mk)
    if not len(xs):
        return np.zeros((SIL_H, SIL_W), bool)
    crop = mk[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    return cv2.resize(crop, (SIL_W, SIL_H), interpolation=cv2.INTER_AREA) > 0


def build():
    figs = _figs()
    out, sils = [], []
    for f in figs:
        parts = _parts_of(f)
        vis = visible_ids(parts)
        sil, img, pid = _silhouette(parts)
        sils.append(sil)
        cnt = Counter()
        for i in np.unique(pid[pid >= 0]):
            cnt[parts[i]["color"]] += int((pid == i).sum())
        tot = sum(cnt.values()) or 1
        mods = {}
        hy = head_base_y(parts)
        for p in parts:
            if p["id"] not in vis:
                continue
            mods.setdefault(zone_of_piece(p, hy), []).append(p["id"])
        modules = []
        for z, ids in mods.items():
            ps = [p for p in parts if p["id"] in ids]
            names = Counter(re.sub(r"\s+", " ", geom.part_title(p["part"])) for p in ps)
            modules.append({"id": f"{f['num']}:{f['fig']}:{z}", "zone": z, "ids": ids,
                            "couleurs": [colors.label(c) for c, _ in Counter(p["color"] for p in ps).most_common(4)],
                            "pièces": [f"{n} ×{k}" for n, k in names.most_common(6)], "n": len(ps)})
        out.append({"id": f"{f['num']}:{f['fig']}", "set": f["set"], "fig": f["fig"], "nfigs": f.get("nfigs", 1),
                    "visible": sorted(vis, key=lambda s: int(s[1:])), "head_y": head_base_y(parts),
                    "palette": {str(c): round(n / tot, 3) for c, n in cnt.most_common(8)}, "modules": modules})
        print(f["num"], f["fig"], len(parts), "visibles", len(vis), "modules", len(modules), file=sys.stderr, flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out, ensure_ascii=False))
    np.savez_compressed(SIL, sil=np.array(sils))
    index.cache_clear()
    return out


@lru_cache(maxsize=1)
def index():
    if not CACHE.exists() or not SIL.exists():
        build()
    with np.load(SIL) as d:
        sils = d["sil"].copy()
    return json.loads(CACHE.read_text()), sils


def fig(fid: str):
    f = next((x for x in _figs() if f"{x['num']}:{x['fig']}" == fid), None)
    if f is None:
        raise ValueError(f"officielle inconnue : {fid} (official_search)")
    return f


# ---------------------------------------------------------------- plus proche

def nearest_image(img, mask, k=5, exclude_set=None):
    """Officielles dont la silhouette de face et les couleurs ressemblent le plus à l'image (vue de face ou de 3/4)."""
    if not np.any(mask):
        raise ValueError("détourage vide : aucun sujet trouvé dans l'image")
    idx, sils = index()
    sil = _norm_mask(mask)
    # palette de l'image : couleur LDraw la plus proche de chaque pixel du sujet (échantillon)
    px = img[mask]
    rng = np.random.default_rng(0)
    px = px[rng.choice(len(px), min(len(px), 4000), replace=False)]
    pool = sorted({int(c) for e in idx for c in e["palette"]})
    cnt = Counter(colors.nearest_hex("#%02X%02X%02X" % (int(b[2]), int(b[1]), int(b[0])), pool) for b in px)
    tot = sum(cnt.values())
    pal = {c: n / tot for c, n in cnt.items()}
    res = []
    for e, s in zip(idx, sils):
        if exclude_set and e["id"].split(":")[0] == exclude_set:
            continue
        iou = float((s & sil).sum() / max(1, (s | sil).sum()))
        col = sum(min(pal.get(int(c), 0), v) for c, v in e["palette"].items())
        res.append({"id": e["id"], "set": e["set"], "figurine": f"{e['fig'] + 1}/{e['nfigs']}",
                    "score": round(0.6 * iou + 0.4 * col, 3), "silhouette": round(iou, 3), "couleurs": round(col, 3)})
    res.sort(key=lambda r: -r["score"])
    return res[:k]


def nearest_model(parts, k=5, exclude_set=None):
    """Officielles dont la vraie forme a le plus grand volume commun avec le modèle (note 15)."""
    from brickforge.fill_learn import real_vox, targets
    from brickforge.retrieve_edit import nearest
    names, Ts, _ = targets()
    T = real_vox(parts)
    best = nearest(T, names, Ts, exclude_set=exclude_set, k=k)
    idx = {e["id"]: e for e in index()[0]}
    return [{"id": n, "set": idx[n]["set"], "figurine": f"{idx[n]['fig'] + 1}/{idx[n]['nfigs']}", "volume_commun": round(v, 3),
             "décalage_demi_tenons": {"x": dx, "z": dz}} for v, n, dx, dz in best]


# ---------------------------------------------------------------- squelette et modules

def skeleton(fid: str, keep_base=True):
    """Structure d'une officielle : ses pièces cachées et son socle, plus les pièces visibles strictement nécessaires
    pour que tout soit relié au socle (chemins les plus courts dans le graphe des liaisons, les pièces cachées ne
    coûtant rien). Renvoie (pièces, figurine, ids des pièces visibles gardées pour la structure)."""
    from collections import deque
    from atelier.engine import Scene
    f = fig(fid)
    parts = _parts_of(f)
    e = next(x for x in index()[0] if x["id"] == fid)
    vis = set(e["visible"])
    keep = {p["id"] for p in parts if p["id"] not in vis or (keep_base and zone_of_piece(p, e.get("head_y")) == "socle")}
    sc = Scene(parts)
    edges, _ = sc.connections()
    adj = {i: [] for i in range(len(parts))}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    ground = [i for i, bx in enumerate(sc.boxes()) if bx is not None and abs(bx[1][1]) < 1.0]
    cost = lambda i: 0 if parts[i]["id"] in keep else 1
    dist, par = {i: 0 for i in ground}, {i: None for i in ground}
    dq = deque(ground)
    while dq:                                             # parcours 0-1 depuis le sol
        u = dq.popleft()
        for v in adj[u]:
            nd = dist[u] + cost(v)
            if v not in dist or nd < dist[v]:
                dist[v], par[v] = nd, u
                (dq.appendleft if cost(v) == 0 else dq.append)(v)
    added = set()
    for i, p in enumerate(parts):
        if p["id"] in keep and i in par:
            j = par[i]
            while j is not None:
                if parts[j]["id"] not in keep:
                    added.add(parts[j]["id"])
                j = par[j]
    keep |= added
    return [p for p in parts if p["id"] in keep], f, sorted(added, key=lambda s: int(s[1:]))


def module_parts(mid: str):
    bits = mid.split(":")
    if len(bits) != 3:
        raise ValueError(f"id de module invalide : {mid} (attendu « set:figurine:zone », ex. 41490-1:0:dessus)")
    num, fg, zone = bits
    fid = f"{num}:{fg}"
    e = next((x for x in index()[0] if x["id"] == fid), None)
    if e is None:
        raise ValueError(f"module inconnu : {mid}")
    mod = next((m for m in e["modules"] if m["zone"] == zone), None)
    if mod is None:
        raise ValueError(f"la figurine {fid} n'a pas de module « {zone} » (zones : {', '.join(m['zone'] for m in e['modules'])})")
    parts = _parts_of(fig(fid))
    return [p for p in parts if p["id"] in set(mod["ids"])], e, mod


def search_modules(query="", zone=None, color=None, limit=8):
    q = geom.norm(query)
    words = [(t, catalog.FR.get(t, t)) for t in re.findall(r"[a-z0-9]+", q) if t not in catalog.STOP]
    code = colors.resolve(color) if (color is not None and color != "") else None
    res = []
    for e in index()[0]:
        for mod in e["modules"]:
            if zone and mod["zone"] != zone:
                continue
            if code is not None and not any(c.startswith(f"{code} ") for c in mod["couleurs"]):
                continue
            text = geom.norm(" ".join([e["set"], mod["zone"], ZONES_FR.get(mod["zone"], ""), " ".join(mod["couleurs"]),
                                       " ".join(mod["pièces"])]))
            hits = sum(1 for orig, tr in words if orig in text or tr in text)
            if words and hits == 0:
                continue
            res.append((hits, mod["n"], e, mod))
    res.sort(key=lambda t: (-t[0], -t[1]))
    return [(e, mod) for _, _, e, mod in res[:limit]]


def thumbs(mods, size=220):
    ims = []
    for e, mod in mods:
        ps, _, _ = module_parts(mod["id"])
        im, _ = view.render(ps, "3/4", size=size, ruler=False)
        cv2.putText(im, mod["id"], (4, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1, cv2.LINE_AA)
        ims.append(im)
    return view.montage(ims, 4) if ims else None


def aligned_module(mid: str, target_parts, dx=0.0, dz=0.0, dk=0.0, target_head_y=None):
    """Pièces d'un module, recalées : zones de tête sur le bas de tête du modèle (s'il a un noyau 22885), le reste tel quel
    (même socle), plus un décalage (dx, dz en tenons, dk en plates)."""
    ps, e, mod = module_parts(mid)
    dy = 0.0
    if mod["zone"] in HEAD_ZONES and e.get("head_y") is not None:
        ty = target_head_y if target_head_y is not None else head_base_y(target_parts)
        if ty is not None:
            dy = ty - e["head_y"]
    off = np.array([dx * 20, dy - dk * 8, dz * 20])
    return [{**p, "m": [p["m"][0] + off[0], p["m"][1] + off[1], p["m"][2] + off[2]] + p["m"][3:]} for p in ps], mod, dy


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
