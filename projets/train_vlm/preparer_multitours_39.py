"""Générateur de dataset Multi-Tours Visuel (3 ms) + Planification <think> (Issue #39 — V2 anti-Astra).

Transforme les grands modèles BrickNet de la Phase 3 (`>= 45` pièces, déjà filtrés 0 collision
et anti-fuite) en trajectoires d'entraînement multi-tours « Construis -> Regarde (3 ms) -> Continue » :

  - Tour 1 (0 % -> ~35 %)  : Prompt (+ optionnel `<think>` plan court dérivé de la vraie géométrie
                             3D : dimensions, palette, articulations `hinge`/`ball`/`axle`)
                             -> génère le cœur / la base du modèle.
  - Tour 2 (~35 % -> ~70 %): Prompt + **image 2-vues ModernGL (3 ms) de l'état courant à 35 %**
                             + graphe partiel exact -> ajoute le volume principal / membres.
  - Tour 3 (~70 % -> 100 %): Prompt + **image 2-vues ModernGL (3 ms) de l'état courant à 70 %**
                             + graphe partiel exact -> ajoute tête, détails et finitions.

Zéro token `UNDO` polluant dans le texte : le modèle n'apprend QUE des continuations 100 % propres,
et le retour arrière s'opère proprement côté orchestrateur via `beam_visuel_39.py` !

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.preparer_multitours_39 \\
      --corpus-gz ~/brickforge_train/corpus_phase3/stage2_raw.jsonl.gz \\
      --out-dir ~/brickforge_train/phase5_multitours \\
      --min-parts 45 --max-models 6000 --with-think
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import bricknet
from bricknet import collision as bn_col, graph as bn_graph
from bricknet.core import AxleEdge, BallEdge, HingeEdge
import numpy as np
from PIL import Image

from projets.train_vlm.recompense_rl import _auto_upright as auto_upright_mats


def split_bricknet_into_stages(
    path_txt: str,
    stage_fracs: tuple[float, ...] = (0.35, 0.70, 1.0),
) -> list[dict[str, Any]]:
    """Découpe un graphe texte BrickNet en étapes valides sur des frontières exactes de pièces."""
    lines = [l.strip() for l in path_txt.splitlines() if l.strip()]
    if len(lines) < 3:
        return []
    # Ligne 0 = racine (pièce 1), puis paires (node_line, edge_line) pour pièces 2..N
    n_parts = 1 + (len(lines) - 1) // 2
    if n_parts < 6:
        return []

    cuts: list[int] = []
    for f in stage_fracs:
        c = max(2, min(n_parts, int(round(n_parts * f))))
        if not cuts or c > cuts[-1]:
            cuts.append(c)
    if cuts[-1] != n_parts:
        cuts[-1] = n_parts

    def _lines_for_parts(k: int) -> list[str]:
        return lines[: 1 + 2 * (k - 1)]

    stages = []
    prev_k = 0
    for s_idx, cur_k in enumerate(cuts):
        pref_lines = _lines_for_parts(prev_k) if prev_k > 0 else []
        full_lines = _lines_for_parts(cur_k)
        delta_lines = full_lines[len(pref_lines):]
        if not delta_lines:
            continue
        stages.append({
            "stage_idx": s_idx,
            "n_stages": len(cuts),
            "prev_parts": prev_k,
            "target_parts": cur_k,
            "total_parts": n_parts,
            "prefix_text": ("\n".join(pref_lines) + "\n") if pref_lines else "",
            "delta_text": "\n".join(delta_lines) + "\n",
            "full_text_after": "\n".join(full_lines) + "\n",
        })
        prev_k = cur_k
    return stages


def synthesize_think_plan(path_txt: str) -> str:
    """Synthétise un mini-plan `<think>` factuel (40–60 tokens) depuis la géométrie réelle du modèle."""
    res = bricknet.parse_sample(path_txt.strip() + "\n")
    tree = res.tree
    n_parts = len(tree.parts)
    if n_parts < 2:
        return ""
    cat = bricknet.load_catalog()
    g = bn_graph.tree_to_graph(tree)
    mats = auto_upright_mats(bn_graph.decode_graph(g))

    lo_all, hi_all = [], []
    for pid, m in zip(g.part_ids, mats):
        try:
            llo, lhi = bn_col._bounds(int(pid))
            wlo, whi = bn_col._world_aabb(llo, lhi, m)
        except FileNotFoundError:
            pos = m[:3, 3]
            wlo, whi = tuple(pos - 10.0), tuple(pos + 10.0)
        lo_all.append(wlo)
        hi_all.append(whi)
    ext_ldu = np.asarray(hi_all).max(axis=0) - np.asarray(lo_all).min(axis=0)
    # 1 stud = 20 LDU horizontal, 1 brick = 24 LDU vertical
    w_studs = max(1, int(round(ext_ldu[0] / 20.0)))
    h_bricks = max(1, int(round(ext_ldu[1] / 24.0)))
    d_studs = max(1, int(round(ext_ldu[2] / 20.0)))

    top_cols = [
        cat.code_to_color.get(col, str(col))
        for col, _ in Counter(int(c) for c in g.colors).most_common(4)
    ]
    joints = []
    if any(isinstance(e, HingeEdge) for e in tree.edges):
        joints.append("hinge")
    if any(isinstance(e, BallEdge) for e in tree.edges):
        joints.append("ball")
    if any(isinstance(e, AxleEdge) for e in tree.edges):
        joints.append("axle")
    joint_txt = f" Articulations: {', '.join(joints)}." if joints else ""

    n_uniq = len(set(int(p) for p in g.part_ids))
    return (
        f"<think>\n"
        f"Plan: ~{n_parts} parts ({n_uniq} distinct), footprint ~{w_studs}x{d_studs} studs x {h_bricks} bricks tall. "
        f"Palette: {', '.join(top_cols)}.{joint_txt} "
        f"Build core/base first, maintain symmetry, then add limbs/details and finishing tiles/slopes.\n"
        f"</think>\n"
    )


def format_stage_user_prompt(
    description: str,
    stage: dict[str, Any],
    *,
    has_progress_image: bool,
) -> str:
    """Formate le prompt utilisateur exact pour l'étape `stage_idx` (cohérent avec `beam_visuel_39.py`)."""
    s_i = stage["stage_idx"] + 1
    s_tot = stage["n_stages"]
    desc_block = f"Description: {description}\n" if description else ""

    if stage["prev_parts"] == 0:
        return (
            f"Build a LEGO model in {s_tot} visual stages. Output Stage {s_i}/{s_tot} "
            f"(initial core/base, ~{stage['target_parts']} parts) as a BrickNet connector graph.\n"
            f"{desc_block}"
        ).strip()

    img_note = "The attached image shows 2 views of the current partial build. " if has_progress_image else ""
    return (
        f"Continue this LEGO model — Stage {s_i}/{s_tot} (currently {stage['prev_parts']} parts, "
        f"target ~{stage['target_parts']}/{stage['total_parts']} parts). {img_note}"
        f"Check symmetry and proportions, then output ONLY the next BrickNet parts and edges to attach.\n"
        f"{desc_block}"
        f"Current BrickNet graph:\n{stage['prefix_text']}"
    ).strip()


def build_multiturn_examples_from_rows(
    rows: list[dict],
    out_dir: Path,
    *,
    min_parts: int = 45,
    max_models: int = 6000,
    with_think: bool = True,
    render_images: bool = True,
    tile_size: int = 320,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Construit `train.jsonl` + `valid.jsonl` multi-tours visuels (+ rendus ModernGL si `render_images`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "imgs"
    if render_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    eligible = [r for r in rows if int(r.get("nodes", 0)) >= min_parts and r.get("path")]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    eligible = eligible[:max_models]

    renderer = None
    if render_images:
        from projets.train_vlm.rendu_rapide import FastBrickRenderer
        renderer = FastBrickRenderer(size=tile_size)
        renderer.__enter__()

    records: list[dict] = []
    n_models_ok = 0
    n_imgs = 0
    t0 = time.perf_counter()

    try:
        for m_idx, r in enumerate(eligible):
            path_txt = r["path"]
            cap = (r.get("caption") or "").strip()
            src = str(r.get("source", m_idx))
            stages = split_bricknet_into_stages(path_txt)
            if len(stages) < 2:
                continue

            think_block = synthesize_think_plan(path_txt) if with_think else ""
            m_recs = []
            ok_model = True
            for st in stages:
                img_rel: list[str] = []
                if st["prev_parts"] > 0 and renderer is not None:
                    try:
                        res = bricknet.parse_sample(st["prefix_text"])
                        g = bricknet.tree_to_graph(res.tree)
                        mats = auto_upright_mats(bricknet.decode_graph(g))
                        views = renderer.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 215.0))
                        pair = Image.new("RGB", (views[0].width * 2, views[0].height), (242, 245, 247))
                        pair.paste(views[0], (0, 0))
                        pair.paste(views[1], (views[0].width, 0))
                        rel = f"imgs/m_{src}_s{st['stage_idx']}.jpg"
                        pair.save(out_dir / rel, quality=85)
                        img_rel = [rel]
                        n_imgs += 1
                    except Exception:
                        ok_model = False
                        break

                user_txt = format_stage_user_prompt(cap, st, has_progress_image=bool(img_rel))
                assistant_txt = (think_block + st["delta_text"]) if (st["stage_idx"] == 0 and think_block) else st["delta_text"]
                m_recs.append({
                    "messages": [
                        {"role": "user", "content": user_txt},
                        {"role": "assistant", "content": assistant_txt},
                    ],
                    "images": img_rel,
                })

            if ok_model and m_recs:
                records.extend(m_recs)
                n_models_ok += 1

            if (m_idx + 1) % 500 == 0 or (m_idx + 1) == len(eligible):
                dt = time.perf_counter() - t0
                print(
                    f"  [MULTITOURS] {m_idx+1:4d}/{len(eligible)} modèles | ex={len(records)} | "
                    f"imgs={n_imgs} | {dt:.1f}s",
                    flush=True,
                )
    finally:
        if renderer is not None:
            renderer.__exit__(None, None, None)

    n_val = max(1, round(len(records) * val_ratio)) if len(records) >= 10 else min(1, len(records))
    val_recs = records[:n_val]
    tr_recs = records[n_val:] if len(records) > n_val else records

    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tr_recs) + ("\n" if tr_recs else ""), encoding="utf-8")
    (out_dir / "valid.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_recs) + ("\n" if val_recs else ""), encoding="utf-8")

    summary = {
        "n_eligible": len(eligible),
        "n_models_ok": n_models_ok,
        "n_examples_total": len(records),
        "n_train": len(tr_recs),
        "n_valid": len(val_recs),
        "n_progress_images": n_imgs,
        "with_think": with_think,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Dataset Multi-Tours Visuel 3 ms + <think> (#39)")
    ap.add_argument("--corpus-gz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-parts", type=int, default=45)
    ap.add_argument("--max-models", type=int, default=6000)
    ap.add_argument("--with-think", action="store_true", default=True)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--tile-size", type=int, default=320)
    ap.add_argument("--dry-run", action="store_true", help="Teste sur 5 modèles sans rendu GPU ModernGL")
    args = ap.parse_args()

    with gzip.open(args.corpus_gz, "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    summary = build_multiturn_examples_from_rows(
        rows,
        args.out_dir,
        min_parts=args.min_parts,
        max_models=5 if args.dry_run else args.max_models,
        with_think=(args.with_think and not args.no_think),
        render_images=not args.dry_run,
        tile_size=args.tile_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
