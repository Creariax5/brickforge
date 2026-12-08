"""Rendus rapides de l'Atelier (sans Blender) : projection orthogonale, tampon de profondeur, contours des pièces,
règles graduées en tenons et en plates, numéros des pièces, surbrillance, coupe.

Vues (repère de geom.py : on regarde la face du modèle depuis l'avant, −Z) :
  face, dos, droite (côté +X), gauche (côté −X), dessus (l'avant en bas de l'image), dessous, 3/4 (avant droit, d'en haut),
  3/4_dos (arrière gauche, d'en haut). Ou une caméra libre {az, el} (camera_basis).

Bibliothèque, sans commande : importée par atelier.tools, atelier.compare et les a priori.
"""

from __future__ import annotations

import cv2
import numpy as np

from atelier import colors
from brickforge.ldlib import part_triangles
from brickforge.zraster import raster

# vue : (direction du regard f, « bas » de l'image) en LDraw (Y vers le bas)
VIEWS = {
    "face": ((0, 0, 1), (0, 1, 0)), "dos": ((0, 0, -1), (0, 1, 0)),
    "droite": ((-1, 0, 0), (0, 1, 0)), "gauche": ((1, 0, 0), (0, 1, 0)),
    "dessus": ((0, 1, 0), (0, 0, -1)), "dessous": ((0, -1, 0), (0, 0, -1)),
    "3/4": ((-0.55, 0.45, 0.70), (0, 1, 0)), "3/4_dos": ((0.55, 0.45, -0.70), (0, 1, 0)),
}
ALIASES = {"profil_droit": "droite", "profil_gauche": "gauche", "profil": "droite", "avant": "face", "arriere": "dos",
           "arrière": "dos", "top": "dessus", "front": "face", "back": "dos", "iso": "3/4"}


def _basis(view):
    v = ALIASES.get(view, view)
    if v not in VIEWS:
        raise ValueError(f"vue inconnue « {view} » : {', '.join(VIEWS)}")
    f, d = (np.array(a, float) for a in VIEWS[v])
    f /= np.linalg.norm(f)
    d = d - (d @ f) * f
    d /= np.linalg.norm(d)
    return v, f, d, np.cross(d, f)


def _scene(parts):
    tris, cols, owner = [], [], []
    for i, p in enumerate(parts):
        t = part_triangles(p["part"])
        if not len(t):
            continue
        R = np.array(p["m"][3:], float).reshape(3, 3)
        tris.append(t @ R.T + np.array(p["m"][:3], float))
        cols.append(np.repeat([colors.bgr(p["color"])], len(t), 0))
        owner.append(np.full(len(t), i))
    if not tris:
        return None
    tris = np.concatenate(tris)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return tris, np.concatenate(cols).astype(np.float32), np.concatenate(owner), n


def camera_basis(az: float, el: float):
    """Caméra libre : az = 0 face (caméra devant, côté −Z), 90 = côté droit (+X), 180 = dos ; el > 0 : vue d'en haut."""
    a, e = np.radians(az), np.radians(el)
    c = np.array([np.sin(a) * np.cos(e), -np.sin(e), -np.cos(a) * np.cos(e)])      # position de la caméra (direction)
    f = -c
    d = np.array([0.0, 1.0, 0.0]) if abs(el) < 89 else np.array([0.0, 0.0, -np.sign(el)])
    d = d - (d @ f) * f
    d /= np.linalg.norm(d)
    return f, d, np.cross(d, f)


def rasterize(sc, parts, f, d, r, W, H, s, cu, cv_, highlight=None):
    """Image BGR, indice de pièce par pixel (−1 = fond), avec contours. Écran = (W/2 + s(P·r − cu), H/2 + s(P·d − cv))."""
    tris, cols, owner, normals = sc
    vv = tris.reshape(-1, 3)
    x = W / 2 + s * (vv @ r - cu)
    y = H / 2 + s * (vv @ d - cv_)
    z = vv @ f + 1e5
    tid = raster(x.reshape(-1, 3), y.reshape(-1, 3), z.reshape(-1, 3), W, H)
    fg = tid >= 0
    img = np.full((H, W, 3), 255, np.uint8)
    light = -f * 0.7 - d * 0.55 + r * 0.25
    light /= np.linalg.norm(light)
    shade = 0.58 + 0.42 * np.abs(normals @ light)
    pid = np.where(fg, owner[np.maximum(tid, 0)], -1)
    col = cols[np.maximum(tid, 0)] * shade[np.maximum(tid, 0), None]
    if highlight:
        hl = np.array([p["id"] in highlight for p in parts])
        dim = fg & ~hl[np.maximum(pid, 0)]
        col[dim] = col[dim] * 0.3 + 255 * 0.7
    img[fg] = np.clip(col[fg], 0, 255).astype(np.uint8)
    # contours : frontière entre deux pièces (trait sombre), arêtes vives d'une même pièce (trait clair)
    nrm = np.where(fg[..., None], normals[np.maximum(tid, 0)], 0)
    edge_p = np.zeros((H, W), bool)
    edge_c = np.zeros((H, W), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = pid[: H - dy, : W - dx], pid[dy:, dx:]
        e = a != b
        edge_p[: H - dy, : W - dx] |= e
        na, nb = nrm[: H - dy, : W - dx], nrm[dy:, dx:]
        edge_c[: H - dy, : W - dx] |= (~e) & (a >= 0) & ((na * nb).sum(-1) < 0.75)
    img[edge_c] = (img[edge_c] * 0.72).astype(np.uint8)
    img[edge_p] = (img[edge_p] * 0.35).astype(np.uint8)
    return img, pid


def auto_frame(verts, f, d, r, W, H, margin=10):
    pu, pv = verts @ r, verts @ d
    cu, cv_ = (pu.min() + pu.max()) / 2, (pv.min() + pv.max()) / 2
    s = (min(W, H) - 2 * margin) / max(pu.max() - pu.min(), pv.max() - pv.min(), 20)
    return s, cu, cv_


def render(parts, view="face", size=448, highlight=None, labels=None, frame_parts=None, ruler=True, title=None,
           camera=None, frame=None, return_pid=False):
    """Image BGR d'une vue (nommée, ou camera={az, el}). highlight : ids mis en valeur (les autres pâlis) ; labels : ids
    dont on écrit le numéro (True = toutes les pièces assez visibles) ; frame_parts : pièces qui fixent le cadrage ;
    frame = {s, cu, cv, W, H} : cadrage imposé (superposition à une image)."""
    if camera is not None:
        v = None
        f, d, r = camera_basis(camera["az"], camera["el"])
    else:
        v, f, d, r = _basis(view)
    W, H = (frame["W"], frame["H"]) if frame else (size, size)
    sc = _scene(parts)
    fr = _scene(frame_parts) if frame_parts else sc
    if sc is None or fr is None:
        img = np.full((H, W, 3), 255, np.uint8)
        cv2.putText(img, "(aucune piece)", (20, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
        return (img, [], -np.ones((H, W), int)) if return_pid else (img, [])
    if frame:
        s, cu, cv_ = frame["s"], frame["cu"], frame["cv"]
    else:
        s, cu, cv_ = auto_frame(fr[0].reshape(-1, 3), f, d, r, W, H, 34 if ruler else 10)
    img, pid = rasterize(sc, parts, f, d, r, W, H, s, cu, cv_, highlight)
    if ruler and v is not None:
        _rulers(img, v, r, d, cu, cv_, s, fr[0].reshape(-1, 3))
    visible = [parts[i]["id"] for i in np.unique(pid[pid >= 0])]
    if labels:
        want = set(visible) if labels is True else set(labels)
        _labels(img, pid, parts, want)
    if title:
        cv2.putText(img, title, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    return (img, visible, pid) if return_pid else (img, visible)


def _labels(img, pid, parts, want):
    H, W = pid.shape
    for i, p in enumerate(parts):
        if p["id"] not in want:
            continue
        m = (pid == i).astype(np.uint8)
        if m.sum() < 25:
            continue
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        yy, xx = np.unravel_index(int(dist.argmax()), dist.shape)
        txt = p["id"][1:] if p["id"].startswith("p") else p["id"]
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        org = (int(min(max(xx - tw / 2, 1), W - tw - 1)), int(min(max(yy + th / 2, th + 1), H - 2)))
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 170), 1, cv2.LINE_AA)


def _axis_of(vec):
    """Axe du monde porté par un vecteur d'image : ('x'|'z'|'k', signe), ou None pour une vue oblique."""
    a = np.argmax(np.abs(vec))
    if abs(vec[a]) < 0.999:
        return None
    return ("x", "k", "z")[a], float(np.sign(vec[a]))


def _rulers(img, view, r, d, cu, cv_, s, verts):
    H, W = img.shape[:2]
    gray = (110, 110, 110)
    for vec, horiz in ((r, True), (d, False)):
        ax = _axis_of(vec)
        if ax is None:
            continue
        name, sign = ax
        unit = 8.0 if name == "k" else 20.0
        step = 3 if name == "k" else 1
        world = verts @ np.array([1.0, 0, 0] if name == "x" else [0, 1.0, 0] if name == "k" else [0, 0, 1.0])
        lo, hi = world.min(), world.max()
        if name == "k":
            g0, g1 = int(np.floor(-hi / unit)), int(np.ceil(-lo / unit))
        else:
            g0, g1 = int(np.floor(lo / unit)), int(np.ceil(hi / unit))
        g0 -= g0 % step
        for g in range(g0, g1 + 1, step):
            wv = -g * unit if name == "k" else g * unit
            c = (cu if horiz else cv_)
            px = (W / 2 if horiz else H / 2) + s * (sign * wv - c)
            if not (0 <= px < (W if horiz else H)):
                continue
            px = int(round(px))
            span = (g1 - g0) / step
            big = (g % (6 if name == "k" else 2) == 0) or span <= 10
            if horiz:
                cv2.line(img, (px, H - 22), (px, H - (14 if big else 18)), gray, 1)
                if big:
                    cv2.putText(img, str(g), (px - 6, H - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, gray, 1, cv2.LINE_AA)
            else:
                cv2.line(img, (22, px), ((14 if big else 18), px), gray, 1)
                if big:
                    cv2.putText(img, str(g), (1, px + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, gray, 1, cv2.LINE_AA)
        lab = {"x": "x (tenons)", "z": "z (tenons)", "k": "k (plates)"}[name]
        if horiz:
            cv2.putText(img, lab + (" ->" if sign > 0 else " <-"), (W - 92, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.32, gray, 1,
                        cv2.LINE_AA)
        else:
            cv2.putText(img, lab, (24, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.32, gray, 1, cv2.LINE_AA)


def montage(images, cols=2):
    if not images:
        raise ValueError("aucune image à assembler")
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    out = np.full((rows * h, min(cols, len(images)) * w, 3), 255, np.uint8)
    for i, im in enumerate(images):
        y, x = divmod(i, cols)
        out[y * h:(y + 1) * h, x * w:(x + 1) * w] = im
        cv2.rectangle(out, (x * w, y * h), ((x + 1) * w - 1, (y + 1) * h - 1), (225, 225, 225), 1)
    return out
