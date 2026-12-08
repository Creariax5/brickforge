"""Comparaisons de l'Atelier : le modèle contre une image (silhouette, contours, couleurs, zones en trop ou manquantes),
et contre une vraie LEGO (volume commun, mesure principale du cahier).

Image : on cherche la caméra (azimut, élévation, cadrage) qui fait coïncider la silhouette du rendu avec celle de l'image
(détourage rembg), par une recherche en grille puis un affinage ; la caméra est gardée pour les comparaisons suivantes.
Les scores sont donnés en plus du volume, jamais à la place ; une image « inspiration » (Gemini) n'est jamais une cible de
mesure publiée.

Bibliothèque, sans commande : importée par atelier.tools (compare_image, side_by_side, compare_volume).
"""

from __future__ import annotations

import cv2
import numpy as np

from atelier import colors, geom, images, view

FIT = 160            # taille des rendus pendant le calage
# familles de couleurs que l'éclairage d'une image ne permet pas de distinguer
FAM = {70: 1, 6: 1, 308: 1, 19: 2, 28: 2, 78: 3, 92: 3, 84: 3, 71: 4, 72: 4, 0: 5, 272: 6, 1: 7, 73: 7, 15: 8}


def _bbox(mk):
    ys, xs = np.nonzero(mk)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _need_subject(pmask, name):
    if not pmask.any():
        raise ValueError(f"détourage vide : aucun sujet trouvé dans l'image « {name} » (essayer une autre image)")


def _iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def _frame_for(parts, sc, az, el, pmask):
    """Cadrage {s, cu, cv, W, H} qui pose la silhouette du rendu (az, el) sur celle de l'image (boîtes alignées)."""
    f, d, r = view.camera_basis(az, el)
    verts = sc[0].reshape(-1, 3)
    s0, cu0, cv0 = view.auto_frame(verts, f, d, r, FIT, FIT, 6)
    _, pid = view.rasterize(sc, parts, f, d, r, FIT, FIT, s0, cu0, cv0)
    rm = pid >= 0
    if not rm.any():
        return None
    H, W = pmask.shape
    rx0, ry0, rx1, ry1 = _bbox(rm)
    px0, py0, px1, py1 = _bbox(pmask)
    k = ((px1 - px0) / (rx1 - rx0) + (py1 - py0) / (ry1 - ry0)) / 2
    s = s0 * k
    # centre de la boîte du rendu, en coordonnées monde (u, v) ; il doit tomber au centre de la boîte de l'image
    u0 = cu0 + ((rx0 + rx1) / 2 - FIT / 2) / s0
    v0 = cv0 + ((ry0 + ry1) / 2 - FIT / 2) / s0
    cu = u0 - ((px0 + px1) / 2 - W / 2) / s
    cv_ = v0 - ((py0 + py1) / 2 - H / 2) / s
    return {"s": float(s), "cu": float(cu), "cv": float(cv_), "W": int(W), "H": int(H)}


def _score(parts, sc, cam, frame, pmask_small, scale):
    fr = {"s": frame["s"] * scale, "cu": frame["cu"], "cv": frame["cv"], "W": pmask_small.shape[1], "H": pmask_small.shape[0]}
    f, d, r = view.camera_basis(cam["az"], cam["el"])
    _, pid = view.rasterize(sc, parts, f, d, r, fr["W"], fr["H"], fr["s"], fr["cu"], fr["cv"])
    return _iou(pid >= 0, pmask_small)


def fit_camera(parts, pmask, init=None, hint=None):
    """Caméra {az, el} et cadrage qui maximisent l'IoU des silhouettes. hint = {az, el} : recherche limitée autour de cet
    angle (± 30° en azimut, ± 15° en élévation) — utile quand la forme est ambiguë (une boîte vue de face ou d'en haut)."""
    sc = view._scene(parts)
    if sc is None:
        raise ValueError("modèle vide ou sans géométrie affichable")
    H, W = pmask.shape
    scale = 200 / max(H, W)
    small = cv2.resize(pmask.astype(np.uint8), (max(8, int(W * scale)), max(8, int(H * scale))),
                       interpolation=cv2.INTER_NEAREST) > 0
    best = (-1, None, None)

    def ev(az, el):
        nonlocal best
        if hint is not None:
            da = (az - hint["az"] + 180) % 360 - 180
            if abs(da) > 30 or abs(el - hint["el"]) > 15:
                return -1
        fr = _frame_for(parts, sc, az, el, pmask)
        if fr is None:
            return -1
        v = _score(parts, sc, {"az": az, "el": el}, fr, small, scale)
        if v > best[0]:
            best = (v, {"az": float(az % 360), "el": float(el)}, fr)
        return v
    if init is not None:
        grid = [(init["az"] + da, init["el"] + de) for da in (-10, 0, 10) for de in (-8, 0, 8)]
    elif hint is not None:
        grid = [(hint["az"] + da, hint["el"] + de) for da in (-30, -15, 0, 15, 30) for de in (-12, -6, 0, 6, 12)]
    else:
        grid = [(a, e) for a in range(0, 360, 15) for e in (0, 12, 25, 40)]
    for a, e in grid:
        ev(a, e)
    if best[1] is None:
        raise ValueError("impossible de caler la caméra (silhouette de rendu vide)")
    step = 6.0
    while step >= 1.0:                               # affinage par coordonnées
        a0, e0 = best[1]["az"], best[1]["el"]
        for da, de in ((step, 0), (-step, 0), (0, step), (0, -step)):
            ev(a0 + da, float(np.clip(e0 + de, -30, 80)))
        if (best[1]["az"], best[1]["el"]) == (a0, e0):
            step /= 2
    return best[1], best[2], best[0]


def _contour_dist(a, b):
    ca, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cb, _ = cv2.findContours(b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not ca or not cb:
        return None
    pa = np.vstack([c.reshape(-1, 2) for c in ca]).astype(np.float32)
    pb = np.vstack([c.reshape(-1, 2) for c in cb]).astype(np.float32)
    edge_b = np.ones(b.shape, np.uint8)
    edge_b[pb[:, 1].astype(int), pb[:, 0].astype(int)] = 0
    edge_a = np.ones(a.shape, np.uint8)
    edge_a[pa[:, 1].astype(int), pa[:, 0].astype(int)] = 0
    da = cv2.distanceTransform(edge_b, cv2.DIST_L2, 3)[pa[:, 1].astype(int), pa[:, 0].astype(int)]
    db = cv2.distanceTransform(edge_a, cv2.DIST_L2, 3)[pb[:, 1].astype(int), pb[:, 0].astype(int)]
    return float((da.mean() + db.mean()) / 2)


def _grid_of(cam, frame, x0, y0, x1, y1):
    """Zone de l'image → emprise approchée sur la grille, si la caméra est presque une vue d'axe (sinon None)."""
    f, d, r = view.camera_basis(cam["az"], cam["el"])
    u = [frame["cu"] + (x - frame["W"] / 2) / frame["s"] for x in (x0, x1)]
    v = [frame["cv"] + (y - frame["H"] / 2) / frame["s"] for y in (y0, y1)]
    ax_r = int(np.argmax(np.abs(r)))
    if abs(r[ax_r]) < 0.9 or abs(d[1]) < 0.9:
        return None
    name = "x" if ax_r == 0 else "z"
    hs = sorted(np.sign(r[ax_r]) * np.array(u) / 20)
    ks = sorted(-np.array(v) / 8)
    return {name: [geom.r2(round(hs[0] * 2) / 2), geom.r2(round(hs[1] * 2) / 2)], "k": [geom.r2(round(ks[0])), geom.r2(round(ks[1]))]}


def compare_image(m, name, refit=False, out_dir=None, hint=None):
    img, info = images.get(m, name)
    pmask = images.mask(m, name)
    _need_subject(pmask, name)
    parts = m.parts
    if not parts:
        raise ValueError("modèle vide")
    cams = m.state.setdefault("cameras", {})
    prev = cams.get(name)
    if hint is not None:
        cam, frame, _ = fit_camera(parts, pmask, hint=hint)
    elif prev and not refit:
        cam, frame, _ = fit_camera(parts, pmask, init=prev["cam"], hint=prev.get("hint"))
    else:
        cam, frame, _ = fit_camera(parts, pmask)
    cams[name] = {"cam": cam, "frame": frame, "hint": hint if (hint is not None or refit) else (prev or {}).get("hint")}
    m.save_state()
    rimg, _, pid = view.render(parts, camera=cam, frame=frame, ruler=False, return_pid=True)
    rmask = pid >= 0
    H, W = pmask.shape
    iou = _iou(rmask, pmask)
    size = max(_bbox(pmask)[2] - _bbox(pmask)[0], _bbox(pmask)[3] - _bbox(pmask)[1])
    cd = _contour_dist(rmask, pmask)
    # couleurs, pièce par pièce : couleur médiane de l'image sous chaque pièce visible. L'éclairage de l'image change
    # toutes les couleurs à la fois : on estime un gain par canal (médiane, sur toutes les pièces, du rapport image /
    # couleur LDraw de la pièce) et on corrige l'image avant de chercher la couleur LDraw la plus proche.
    both = rmask & pmask
    rows = []
    for i in np.unique(pid[both]):
        sel = (pid == i) & pmask
        if sel.sum() < max(30, 0.002 * pmask.sum()):
            continue
        rows.append((i, np.median(img[sel], axis=0), int(sel.sum())))
    pool = sorted(set(colors.COMMON) | {p["color"] for p in parts})
    plab = {c: _lab(colors.bgr(c)) for c in pool}
    gain = 1.0
    if rows:                                            # luminosité seule : l'éclairage éclaircit ou assombrit tout
        rs = [_lab(med)[0] / max(plab[parts[i]["color"]][0], 10) for i, med, _ in rows if 25 < plab[parts[i]["color"]][0] < 90]
        gain = float(np.clip(np.median(rs), 0.5, 2.0)) if rs else 1.0
    bad, checked = [], 0
    for i, med, npx in rows:
        checked += 1
        p = parts[i]
        L = _lab(med)
        L[0] = L[0] / gain
        d = {c: _labd(L, plab[c]) for c in pool}
        seen = min(d, key=d.get)
        own = d.get(p["color"], _labd(L, _lab(colors.bgr(p["color"]))))
        if seen != p["color"] and FAM.get(seen, -seen) != FAM.get(p["color"], -p["color"]) and own > 2.0 * d[seen] + 12:
            raw = "#%02X%02X%02X" % (int(med[2]), int(med[1]), int(med[0]))
            bad.append({"id": p["id"], "pièce": p["part"], "couleur": colors.label(p["color"]),
                        "image": f"{raw} ≈ {colors.label(seen)}", "pixels": npx})
    bad.sort(key=lambda b: -b["pixels"])
    # zones en trop / manquantes
    zones = []
    for kind, mk in (("manque dans le modèle", pmask & ~rmask), ("en trop dans le modèle", rmask & ~pmask)):
        mk8 = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(mk8)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] < 0.01 * pmask.sum():
                continue
            x0, y0, w, h = st[j, :4]
            z = {"type": kind, "part_de_la_silhouette": round(st[j, cv2.CC_STAT_AREA] / pmask.sum(), 3),
                 "boîte_image": [round(x0 / W, 3), round(y0 / H, 3), round((x0 + w) / W, 3), round((y0 + h) / H, 3)]}
            g = _grid_of(cam, frame, x0, y0, x0 + w, y0 + h)
            if g:
                z["grille_approx"] = g
            zones.append(z)
    zones.sort(key=lambda z: -z["part_de_la_silhouette"])
    # image : image | rendu (même caméra) | écarts
    diff = (img * 0.35 + 165).astype(np.uint8)
    diff[pmask & ~rmask] = (230, 120, 40)        # manque : bleu
    diff[rmask & ~pmask] = (40, 40, 230)         # en trop : rouge
    for b in bad[:12]:
        sel = (pid == parts.index(next(p for p in parts if p["id"] == b["id"]))).astype(np.uint8)
        cnt, _ = cv2.findContours(sel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(diff, cnt, -1, (0, 200, 255), 2)
    k = 420 / max(H, W)
    fr = {"s": frame["s"] * k, "cu": frame["cu"], "cv": frame["cv"], "W": int(W * k), "H": int(H * k)}
    lab_img, _ = view.render(parts, camera=cam, frame=fr, ruler=False, labels={b["id"] for b in bad[:12]} or None)
    tiles = [cv2.resize(x, (fr["W"], fr["H"]), interpolation=cv2.INTER_AREA) for x in (img, diff)]
    tiles.insert(1, lab_img)
    for t, txt in zip(tiles, ("image", "rendu, meme camera", "bleu: manque  rouge: en trop  orange: couleur")):
        cv2.putText(t, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    out = np.hstack(tiles)
    res = {"image_de_référence": name, "nature": info["kind"], "version": m.version, "caméra": {k2: round(v, 1) for k2, v in cam.items()},
           "silhouette_iou": round(iou, 3), "écart_contour_pct": round(100 * cd / size, 2) if cd is not None else None,
           "couleurs": {"pièces_vérifiées": checked, "gain_luminosité": round(gain, 2),
                        "différentes": bad[:15]}, "zones": zones[:8]}
    if info["kind"] == "inspiration":
        res["attention"] = ("image d'inspiration (IA) : ces scores guident la conception, ce n'est pas une mesure publiable ; "
                            "la mesure principale reste le volume contre une vraie LEGO (compare_volume)")
    return out, res


def _lab(bgr):
    """Couleur BGR → Lab (L 0 à 100, a, b)."""
    px = np.uint8([[np.clip(np.asarray(bgr, float), 0, 255)]])
    L, a, b = cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return np.array([L * 100 / 255, a - 128, b - 128])


def _labd(a, b):
    """Écart de couleur, la clarté pesant moins que la teinte (l'éclairage la change)."""
    return float(np.sqrt((0.4 * (a[0] - b[0])) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def side_by_side(m, name, views=None):
    """L'image et le rendu sous la même caméra (calée par compare_image)."""
    if not m.parts:
        raise ValueError("modèle vide")
    img, info = images.get(m, name)
    cams = m.state.get("cameras", {})
    if name not in cams:
        pm = images.mask(m, name)
        _need_subject(pm, name)
        cam, frame, _ = fit_camera(m.parts, pm)
        cams[name] = {"cam": cam, "frame": frame}
        m.state["cameras"] = cams
        m.save_state()
    c = cams[name]
    H, W = img.shape[:2]
    k = 520 / max(H, W)
    fr = {"s": c["frame"]["s"] * k, "cu": c["frame"]["cu"], "cv": c["frame"]["cv"], "W": int(W * k), "H": int(H * k)}
    rimg, _ = view.render(m.parts, camera=c["cam"], frame=fr, ruler=False, labels=True)
    tiles = [cv2.resize(img, (fr["W"], fr["H"]), interpolation=cv2.INTER_AREA), rimg]
    return np.hstack(tiles), {"caméra": c["cam"], "nature": info["kind"]}


# ---------------------------------------------------------------- volume

def compare_volume(parts, ref_parts, shifts=2):
    """Volume commun (IoU) entre la vraie forme du modèle et celle de la référence (cases ½ tenon × ½ plate, règle « plus
    de la moitié », note 14), au meilleur décalage d'un nombre entier de ½ tenons ; et les plus grosses zones d'écart."""
    from scipy import ndimage
    from brickforge import fill as F
    from brickforge.fill_learn import real_vox
    A, B = real_vox(parts), real_vox(ref_parts)
    best = (-1.0, 0, 0)
    for dx in range(-shifts, shifts + 1):
        for dz in range(-shifts, shifts + 1):
            X = np.roll(A, (dx, dz), (0, 2))
            v = float((X & B).sum() / max(1, (X | B).sum()))
            if v > best[0]:
                best = (v, dx, dz)
    v, dx, dz = best
    A = np.roll(A, (dx, dz), (0, 2))
    zones = []
    for kind, mk in (("manque dans le modèle", B & ~A), ("en trop dans le modèle", A & ~B)):
        lbl, n = ndimage.label(ndimage.binary_opening(mk))
        if not n:
            continue
        sizes = ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1))
        for j in np.argsort(-sizes)[:4]:
            if sizes[j] < 20:
                continue
            idx = np.argwhere(lbl == j + 1)
            lo, hi = idx.min(0), idx.max(0) + 1
            zones.append({"type": kind, "cases": int(sizes[j]),
                          "x": [geom.r2((lo[0] - F.C0) * F.CX / 20 - dx * F.CX / 20), geom.r2((hi[0] - F.C0) * F.CX / 20 - dx * F.CX / 20)],
                          "z": [geom.r2((lo[2] - F.C0) * F.CX / 20 - dz * F.CX / 20), geom.r2((hi[2] - F.C0) * F.CX / 20 - dz * F.CX / 20)],
                          "k": [geom.r2(lo[1] * F.CY / 8), geom.r2(hi[1] * F.CY / 8)]})
    return {"volume_commun": round(v, 4), "décalage_demi_tenons": {"x": dx, "z": dz}, "cases_modèle": int(A.sum()),
            "cases_référence": int(B.sum()), "zones": zones}
