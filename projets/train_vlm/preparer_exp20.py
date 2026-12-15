"""Prépare les datasets appariés Texte seul vs VLM Hybride (60 % image / 40 % texte) pour #20.

Sur les mêmes 10 000 modèles uniques BrickNet `sft` (15–80 pièces) + 120 `val` (0 fuite `bench_v1`) :
  - Réoriente automatiquement chaque modèle selon l'axe vertical majoritaire des pièces (fix Note 35).
  - Rend 2 vues complémentaires (35° et 215°) en 320x320 -> planche 640x320 via ModernGL GPU (~3 ms/modèle),
    avec légère augmentation robuste (luminosité/contraste/douceur sur 50 % des images) pour
    apprendre la silhouette 3D et les blocs de couleurs plutôt que la copie brute des tenons.
  - Écrit deux dossiers strictement appariés pour `mlx_vlm.train` :
      * `<out>/data_text/{train,valid}.jsonl`
      * `<out>/data_vlm/{train,valid}.jsonl` + `<out>/data_vlm/imgs/*.jpg`
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import bricknet
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from projets.train_vlm.rendu_rapide import FastBrickRenderer


def auto_upright_mats(mats: list[np.ndarray]) -> list[np.ndarray]:
    """Aligne l'axe vertical majoritaire des pièces sur l'axe Y LDraw (corrige les racines SNOT couchées)."""
    if not mats:
        return mats
    # L'axe local Y (colonne 1) pointe dans la direction des tenons pour la grande majorité des pièces
    y_axes = np.array([m[:3, 1] for m in mats], dtype=np.float64)
    # Choisir l'axe cardinal (X, Y, Z) ayant le plus grand alignement moyen |dot|
    scores = np.abs(y_axes).sum(axis=0)  # [sum|x|, sum|y|, sum|z|]
    dom = int(np.argmax(scores))
    if dom == 1:
        # Déjà aligné sur Y ; vérifier le signe majoritaire (LDraw Y-down => +Y majoritaire)
        if y_axes[:, 1].sum() < 0:
            R = np.diag([1.0, -1.0, -1.0, 1.0])
            return [R @ m for m in mats]
        return mats
    if dom == 0:
        # X -> Y : rotation Z(+90° ou -90°) de det=+1
        sgn = 1.0 if y_axes[:, 0].sum() >= 0 else -1.0
        R = np.array([
            [0.0, -sgn, 0.0, 0.0],
            [sgn, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        return [R @ m for m in mats]
    # dom == 2: Z -> Y : rotation X(-90° ou +90°) de det=+1
    sgn = 1.0 if y_axes[:, 2].sum() >= 0 else -1.0
    R = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, sgn, 0.0],
        [0.0, -sgn, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return [R @ m for m in mats]


def domain_augment(im: Image.Image, rng: random.Random) -> Image.Image:
    """Légère variation visuelle (50 % du temps) pour généraliser aux photos / concepts imparfaits."""
    if rng.random() < 0.50:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.90, 1.12))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.90, 1.12))
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.88, 1.14))
        if rng.random() < 0.50:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))
    return im


def load_raw_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_split(
    rows: list[dict],
    split_name: str,
    text_dir: Path,
    vlm_dir: Path,
    renderer: FastBrickRenderer,
    img_prob: float = 0.60,
    seed: int = 42,
) -> tuple[int, int]:
    rng = random.Random(seed)
    img_dir = vlm_dir / "imgs" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)

    text_out = []
    vlm_out = []
    n_img = 0
    t0 = time.perf_counter()

    for i, r in enumerate(rows):
        cap = r["caption"]
        path_txt = r["path"]
        src = r["source"]

        user_txt = (
            "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
            f"Description: {cap}"
        )
        text_out.append({
            "messages": [
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": path_txt},
            ],
            "images": [],
        })

        use_img = rng.random() < img_prob
        img_rel = []
        if use_img:
            try:
                res = bricknet.parse_sample(path_txt)
                g = bricknet.tree_to_graph(res.tree)
                mats = auto_upright_mats(bricknet.decode_graph(g))
                az0 = rng.choice((30.0, 40.0, 50.0))
                views = renderer.render_graph(g.part_ids, g.colors, mats, azimuths=(az0, az0 + 180.0))
                pair = Image.new("RGB", (views[0].width * 2, views[0].height), (242, 245, 247))
                pair.paste(views[0], (0, 0))
                pair.paste(views[1], (views[0].width, 0))
                if split_name == "train":
                    pair = domain_augment(pair, rng)
                rel = f"imgs/{split_name}/m_{src:06d}.jpg"
                pair.save(vlm_dir / rel, quality=86)
                img_rel = [rel]
                n_img += 1
            except Exception:
                img_rel = []

        vlm_user = (
            "Build a LEGO model matching this description and reference concept views. Output the BrickNet connector graph.\n"
            f"Description: {cap}"
            if img_rel
            else user_txt
        )
        vlm_out.append({
            "messages": [
                {"role": "user", "content": vlm_user},
                {"role": "assistant", "content": path_txt},
            ],
            "images": img_rel,
        })

        if (i + 1) % 1000 == 0 or (i + 1) == len(rows):
            dt = time.perf_counter() - t0
            print(f"[{split_name}] {i+1}/{len(rows)} traités ({n_img} images rendues) en {dt:.1f} s ({(i+1)/max(dt,1e-6):.1f} mod/s)", flush=True)

    (text_dir / f"{split_name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in text_out) + "\n")
    (vlm_dir / f"{split_name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in vlm_out) + "\n")
    return len(rows), n_img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-raw", type=Path, required=True)
    ap.add_argument("--val-raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--img-prob", type=float, default=0.60)
    ap.add_argument("--size", type=int, default=320)
    args = ap.parse_args()

    text_dir = args.out / "data_text"
    vlm_dir = args.out / "data_vlm"
    text_dir.mkdir(parents=True, exist_ok=True)
    vlm_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_raw_rows(args.train_raw)
    val_rows = load_raw_rows(args.val_raw)
    print(f"Préparation #20 : {len(train_rows)} train + {len(val_rows)} val (img_prob={args.img_prob}, size={args.size})", flush=True)

    with FastBrickRenderer(size=args.size, cache_limit=3000) as rend:
        build_split(train_rows, "train", text_dir, vlm_dir, rend, img_prob=args.img_prob, seed=42)
        build_split(val_rows, "valid", text_dir, vlm_dir, rend, img_prob=args.img_prob, seed=142)

    print("✅ Datasets #20 prêts dans", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
