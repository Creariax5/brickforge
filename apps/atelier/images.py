"""Images de référence d'un modèle de l'Atelier : enregistrer, zoomer, découper en zones de couleur, détourer.

Chaque image a une nature :
  photo        vraie photo (de l'objet ou du personnage) ;
  reference    vraie LEGO (photo ou rendu d'un set officiel) : peut servir de cible de mesure ;
  inspiration  concept Gemini (ou autre IA) : guide la conception, jamais cible d'une mesure publiée (CONTRIBUTING §2).

Fichiers : data/atelier/<modèle>/images/<nom>.<ext>, son masque <nom>.mask.png, et l'index dans model.json["images"].

Bibliothèque, sans commande : importée par atelier.tools et atelier.compare.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from atelier import colors

KINDS = ("photo", "reference", "inspiration")


def safe_name(name: str) -> str:
    """Nom d'image utilisable comme nom de fichier : « 3/4 » → « 3-4 » (ni dossier, ni chemin)."""
    return re.sub(r"[^\w.-]+", "-", str(name)).strip("-.") or "image"


def register(m, path: str, name: str | None = None, kind: str = "inspiration") -> dict:
    src = Path(path).expanduser()
    if not src.exists():
        raise ValueError(f"image introuvable : {path}")
    if kind not in KINDS:
        raise ValueError(f"nature inconnue « {kind} » : {', '.join(KINDS)}")
    img = cv2.imread(str(src))
    if img is None:
        raise ValueError(f"image illisible : {path}")
    name = safe_name(name or src.stem.lower())
    d = m.dir / "images"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{name}{src.suffix.lower()}"
    old = m.state.get("images", {}).get(name)
    if old and old.get("file") and old["file"] != dst.name:
        (d / old["file"]).unlink(missing_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
    (d / f"{name}.mask.png").unlink(missing_ok=True)
    m.state.get("cameras", {}).pop(name, None)
    m.state.setdefault("images", {})[name] = {"file": dst.name, "kind": kind, "size": [img.shape[1], img.shape[0]],
                                             "source": str(src)}
    m.save_state()
    return {"nom": name, "nature": kind, "taille": [img.shape[1], img.shape[0]]}


def get(m, name: str):
    imgs = m.state.get("images", {})
    if name not in imgs:
        raise ValueError(f"image inconnue « {name} » ; images du modèle : {', '.join(imgs) or 'aucune'} (image_load d'abord)")
    info = imgs[name]
    img = cv2.imread(str(m.dir / "images" / info["file"]))
    if img is None:
        raise ValueError(f"fichier image introuvable ou illisible : {info['file']}")
    return img, info


def mask(m, name: str) -> np.ndarray:
    """Silhouette du sujet (rembg), mise en cache."""
    f = m.dir / "images" / f"{name}.mask.png"
    if f.exists():
        cached = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if cached is not None:
            return cached > 127
    from brickforge.grid import subject_mask
    img, _ = get(m, name)
    mk = subject_mask(img)
    cv2.imwrite(str(f), mk)
    return mk > 127


def _box_px(box, W, H):
    """Boîte en fractions de l'image [x0, y0, x1, y1] (0 à 1) ou en pixels."""
    x0, y0, x1, y1 = [float(v) for v in box]
    if max(x0, y0, x1, y1) <= 1.0:
        x0, x1, y0, y1 = x0 * W, x1 * W, y0 * H, y1 * H
    x0, x1 = sorted((int(max(0, x0)), int(min(W, x1))))
    y0, y1 = sorted((int(max(0, y0)), int(min(H, y1))))
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("zone trop petite")
    return x0, y0, x1, y1


def zoom(m, name: str, box=None, out_size: int = 640) -> tuple[np.ndarray, dict]:
    """Agrandit une zone (box en fractions de l'image, ou en pixels), avec un quadrillage tous les 10 % de la zone et
    ses coordonnées, pour lire les pièces et compter les tenons."""
    img, info = get(m, name)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = _box_px(box or [0, 0, 1, 1], W, H)
    crop = img[y0:y1, x0:x1]
    k = out_size / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    h, w = big.shape[:2]
    for i in range(1, 10):
        cv2.line(big, (int(w * i / 10), 0), (int(w * i / 10), h), (255, 255, 255), 1)
        cv2.line(big, (0, int(h * i / 10)), (w, int(h * i / 10)), (255, 255, 255), 1)
        fx = (x0 + (x1 - x0) * i / 10) / W
        fy = (y0 + (y1 - y0) * i / 10) / H
        cv2.putText(big, f"{fx:.2f}", (int(w * i / 10) + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(big, f"{fx:.2f}", (int(w * i / 10) + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(big, f"{fy:.2f}", (2, int(h * i / 10) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(big, f"{fy:.2f}", (2, int(h * i / 10) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return big, {"zone_px": [x0, y0, x1, y1], "zone": [round(x0 / W, 3), round(y0 / H, 3), round(x1 / W, 3), round(y1 / H, 3)],
                 "lecture": "quadrillage tous les 10 % de la zone ; les nombres sont les positions en fractions de l'image entière"}


def regions(m, name: str, n: int = 8, box=None) -> tuple[np.ndarray, dict]:
    """Découpe le sujet en zones de couleur (k-moyennes en Lab, dans la silhouette) : pour chaque zone, la couleur médiane,
    la couleur LDraw la plus proche, la part du sujet et sa boîte (fractions de l'image)."""
    img, info = get(m, name)
    H, W = img.shape[:2]
    mk = mask(m, name)
    if box:
        x0, y0, x1, y1 = _box_px(box, W, H)
        sub = np.zeros_like(mk)
        sub[y0:y1, x0:x1] = True
        mk = mk & sub
    pts = np.argwhere(mk)
    if len(pts) < 50:
        raise ValueError("silhouette vide (détourage raté ?)")
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    X = lab[mk]
    rng = np.random.default_rng(0)
    samp = X[rng.choice(len(X), min(len(X), 20000), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    k = max(1, min(int(n), len(samp)))
    _, _, centers = cv2.kmeans(samp, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    d = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
    lab_id = d.argmin(1)
    lbl = -np.ones((H, W), int)
    lbl[mk] = lab_id
    out = img.copy()
    out[~mk] = (out[~mk] * 0.25 + 190).astype(np.uint8)
    res = []
    order = np.argsort(-np.bincount(lab_id, minlength=len(centers)))
    for rank, c in enumerate(order):
        sel = lbl == c
        nb = int(sel.sum())
        if nb < 0.005 * len(X):
            continue
        bgr = np.median(img[sel], axis=0).astype(int)
        hexs = "#%02X%02X%02X" % (bgr[2], bgr[1], bgr[0])
        code = colors.nearest_hex(hexs, colors.COMMON)
        ys, xs = np.nonzero(sel)
        num = len(res) + 1
        cnt, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnt, -1, (255, 255, 255), 1)
        big = max(cnt, key=cv2.contourArea)
        M = cv2.moments(big)
        if M["m00"] > 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            cv2.putText(out, str(num), (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(num), (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        res.append({"zone": num, "couleur_image": hexs, "ldraw": colors.label(code), "part_du_sujet": round(nb / len(X), 3),
                    "boîte": [round(xs.min() / W, 3), round(ys.min() / H, 3), round(xs.max() / W, 3), round(ys.max() / H, 3)]})
    return out, {"zones": res, "nature": info["kind"]}
