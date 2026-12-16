"""Préparation GPU des datasets hybrides VLM Phase 3 (Stage 1 + Stage 2 + Valid) (Issue #27).

Consomme `corpus_phase3/{stage1_raw,stage2_raw,valid_raw}.jsonl.gz` (produit par `#26`/`#28`),
génère les vues de référence 2×(320×320) via `FastBrickRenderer` (ModernGL GPU ~480 mod/s sur
Mac Studio M4 Max) avec augmentation de domaine (`domain_augment`) et dropout d'image (40 %)
sur les exemples textuels, tout en forçant `100 % image` quand `require_image=True` (modèles
`pt` / BrickHeadz sans caption).

Les images sont mutualisées dans `<out>/imgs/` avec lien symbolique dans `stage1/` et `stage2/`
pour éviter toute duplication SSD (~900 Mo au total).

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.preparer_phase3_vlm \
      --corpus-dir ~/brickforge_train/corpus_phase3 \
      --out-dir ~/brickforge_train/phase3_vlm \
      --img-prob 0.60
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time
from pathlib import Path

import bricknet
from PIL import Image

from projets.train_vlm.preparer_exp20 import auto_upright_mats, domain_augment
from projets.train_vlm.rendu_rapide import FastBrickRenderer


def _load_gz_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _safe_img_key(row: dict, idx: int) -> str:
    origin = str(row.get("origin", "sft"))
    src = row.get("source", idx)
    return f"{origin}_{src}".replace("/", "_")


def _build_split(
    rows: list[dict],
    split_tag: str,
    shared_img_root: Path,
    out_jsonl: Path,
    renderer: FastBrickRenderer,
    *,
    img_prob: float = 0.60,
    augment: bool = True,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    sub_img_dir = shared_img_root / split_tag
    sub_img_dir.mkdir(parents=True, exist_ok=True)

    out_lines: list[str] = []
    n_img = 0
    n_img_reused = 0
    n_req_img = 0
    n_text_only = 0
    n_render_err = 0
    t0 = time.perf_counter()

    for i, r in enumerate(rows):
        cap = (r.get("caption") or "").strip()
        path_txt = r["path"]
        req_img = bool(r.get("require_image", False))
        use_img = req_img or (rng.random() < img_prob)

        img_rel: list[str] = []
        if use_img:
            if req_img:
                n_req_img += 1
            key = _safe_img_key(r, i)
            rel = f"imgs/{split_tag}/{key}.jpg"
            abs_img = shared_img_root.parent / rel
            if abs_img.exists():
                img_rel = [rel]
                n_img += 1
                n_img_reused += 1
            else:
                try:
                    res = bricknet.parse_sample(path_txt)
                    g = bricknet.tree_to_graph(res.tree)
                    mats = auto_upright_mats(bricknet.decode_graph(g))
                    az0 = rng.choice((30.0, 40.0, 50.0))
                    views = renderer.render_graph(g.part_ids, g.colors, mats, azimuths=(az0, az0 + 180.0))
                    pair = Image.new("RGB", (views[0].width * 2, views[0].height), (242, 245, 247))
                    pair.paste(views[0], (0, 0))
                    pair.paste(views[1], (views[0].width, 0))
                    if augment:
                        pair = domain_augment(pair, rng)
                    pair.save(abs_img, quality=85)
                    img_rel = [rel]
                    n_img += 1
                except Exception:
                    n_render_err += 1
                    img_rel = []

        if img_rel:
            if cap:
                user_txt = (
                    "Build a LEGO model matching this description and reference concept views. Output the BrickNet connector graph.\n"
                    f"Description: {cap}"
                )
            else:
                user_txt = (
                    "Build a LEGO model matching these reference concept views. Output the BrickNet connector graph."
                )
        else:
            n_text_only += 1
            if not cap:
                # Ne pas émettre d'exemple vide (ni texte ni image)
                continue
            user_txt = (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {cap}"
            )

        rec = {
            "messages": [
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": path_txt},
            ],
            "images": img_rel,
        }
        out_lines.append(json.dumps(rec, ensure_ascii=False))

        if (i + 1) % 2500 == 0 or (i + 1) == len(rows):
            dt = time.perf_counter() - t0
            print(
                f"  [{split_tag}] {i+1:5d}/{len(rows)} | img={n_img} (reused={n_img_reused}, err={n_render_err}) | "
                f"txt={n_text_only} | {dt:.1f}s ({(i+1)/max(dt, 1e-6):.0f} mod/s)",
                flush=True,
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "split": split_tag,
        "total_out": len(out_lines),
        "n_img": n_img,
        "n_img_reused": n_img_reused,
        "n_require_image": n_req_img,
        "n_text_only": n_text_only,
        "n_render_err": n_render_err,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _link_shared_imgs(stage_dir: Path, shared_img_root: Path) -> None:
    link = stage_dir / "imgs"
    if link.is_symlink() or link.exists():
        return
    os.symlink(os.path.relpath(shared_img_root, stage_dir), link)


def main() -> int:
    ap = argparse.ArgumentParser(description="Rendu GPU Phase 3 VLM hybride Stage 1 + Stage 2 (#27)")
    ap.add_argument("--corpus-dir", type=Path, default=Path.home() / "brickforge_train" / "corpus_phase3")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "brickforge_train" / "phase3_vlm")
    ap.add_argument("--img-prob", type=float, default=0.60)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = args.out_dir
    shared_imgs = out / "imgs"
    stage1_dir = out / "stage1"
    stage2_dir = out / "stage2"
    for d in (shared_imgs, stage1_dir, stage2_dir):
        d.mkdir(parents=True, exist_ok=True)
    _link_shared_imgs(stage1_dir, shared_imgs)
    _link_shared_imgs(stage2_dir, shared_imgs)

    s1_rows = _load_gz_jsonl(args.corpus_dir / "stage1_raw.jsonl.gz")
    s2_rows = _load_gz_jsonl(args.corpus_dir / "stage2_raw.jsonl.gz")
    val_rows = _load_gz_jsonl(args.corpus_dir / "valid_raw.jsonl.gz")
    print(f"Chargé corpus Phase 3 : stage1={len(s1_rows)}, stage2={len(s2_rows)}, valid={len(val_rows)}", flush=True)

    t_all = time.perf_counter()
    stats = {}
    with FastBrickRenderer(size=args.size) as rend:
        stats["valid"] = _build_split(
            val_rows, "valid", shared_imgs, stage1_dir / "valid.jsonl", rend,
            img_prob=args.img_prob, augment=False, seed=args.seed,
        )
        # Même valid.jsonl partagé entre stage1 et stage2
        (stage2_dir / "valid.jsonl").write_text((stage1_dir / "valid.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

        stats["stage1"] = _build_split(
            s1_rows, "train", shared_imgs, stage1_dir / "train.jsonl", rend,
            img_prob=args.img_prob, augment=True, seed=args.seed + 1,
        )
        # Réutilise les rendus déjà générés dans imgs/train/ pour les modèles sft rappelés en stage2 !
        stats["stage2"] = _build_split(
            s2_rows, "train", shared_imgs, stage2_dir / "train.jsonl", rend,
            img_prob=args.img_prob, augment=True, seed=args.seed + 2,
        )

    total_jpgs = sum(1 for _ in shared_imgs.rglob("*.jpg"))
    total_mb = sum(p.stat().st_size for p in shared_imgs.rglob("*.jpg")) / (1024 * 1024)
    summary = {
        "img_prob": args.img_prob,
        "tile_size": args.size,
        "total_jpgs": total_jpgs,
        "total_images_mb": round(total_mb, 1),
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        "splits": stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n✅ Phase 3 VLM prête :", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
