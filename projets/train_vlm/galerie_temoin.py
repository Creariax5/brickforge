"""Galerie visuelle témoin automatique (Issue #24).

Génère les mêmes 4 prompts témoins fixes (avec graine fixe et décodeur contraint physique),
les rend via FastBrickRenderer (ModernGL GPU ~3 ms/modèle), crée une planche 2x2 horodatée
`gallery/step_XXXXXX.png` et met à jour `gallery/index.json` pour affichage chronologique
dans le dashboard live (`J1 -> J3 -> J7 -> J15 -> J30`).

Usage :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \
      python -m projets.train_vlm.galerie_temoin --run-dir ~/brickforge_train/runs/mon_run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import bricknet
from mlx_vlm import apply_chat_template, load
from PIL import Image, ImageDraw

from projets.train_vlm.decodeur_contraint import generate_constrained
from projets.train_vlm.rendu_rapide import FastBrickRenderer

WITNESS_PROMPTS = [
    {
        "id": "bf-green-sea-turtle",
        "label": "Tortue verte",
        "prompt": "A realistic green sea turtle (Chelonia mydas) with a domed olive-and-brown patterned carapace, a tan plastron underneath, a sculpted head with dark eyes, two long swept-back front flippers, and two shorter rear flippers.",
    },
    {
        "id": "model-028",
        "label": "Locomotive bleue",
        "prompt": "A small blue steam engine has gold-colored trim, a tall chimney, and a large golden crest on its front. It pulls a small matching coal tender on black wheels.",
    },
    {
        "id": "model-051",
        "label": "Maison colline",
        "prompt": "A small underground home is built into a grassy hill. A round green door sits beneath an arched brick surround, flanked by two round windows and topped with a small chimney.",
    },
    {
        "id": "bf-bh-astronaut",
        "label": "BrickHeadz Astronaute",
        "prompt": "A LEGO BrickHeadz-style white space astronaut standing on a small black display base, wearing a helmet with a shiny gold visor, a blue-and-red chest control panel, and a white oxygen backpack.",
    },
]


def _read_last_step(run_dir: Path) -> int:
    prog = run_dir / "progress.jsonl"
    if not prog.exists():
        return 0
    step = 0
    for line in prog.read_text(errors="ignore").splitlines():
        try:
            ev = json.loads(line)
            if "iteration" in ev:
                step = max(step, int(ev["iteration"]))
        except Exception:
            pass
    return step


def capture_gallery(
    run_dir: Path,
    *,
    model_id: str | None = None,
    adapter_dir: Path | None = None,
    step: int | None = None,
    max_parts: int = 45,
    max_tokens: int = 1100,
    temperature: float = 0.65,
    seed: int = 42,
) -> dict:
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    model_id = model_id or cfg.get("model", "mlx-community/Qwen3.5-4B-MLX-4bit")
    adapter_dir = adapter_dir or (run_dir / "checkpoints" / "latest")
    if not (adapter_dir / "adapters.safetensors").exists():
        adapter_dir = run_dir / "out"
    if step is None:
        step = _read_last_step(run_dir)

    gal_dir = run_dir / "gallery"
    gal_dir.mkdir(parents=True, exist_ok=True)
    snap_name = f"step_{step:06d}"

    t0 = time.perf_counter()
    adapter_arg = str(adapter_dir) if (adapter_dir / "adapters.safetensors").exists() else None
    model, proc = load(model_id, adapter_path=adapter_arg)

    cards: list[Image.Image] = []
    item_stats: list[dict] = []

    with FastBrickRenderer(size=360) as rend:
        for idx, wp in enumerate(WITNESS_PROMPTS):
            user_txt = (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {wp['prompt']}"
            )
            chat = apply_chat_template(proc, model.config, user_txt, num_images=0, enable_thinking=False)
            path_txt, st = generate_constrained(
                model,
                proc,
                chat,
                max_parts=max_parts,
                max_tokens=max_tokens,
                temperature=temperature,
                constrained=True,
                seed=seed + idx,
            )

            card = Image.new("RGB", (720, 412), (246, 248, 250))
            draw = ImageDraw.Draw(card)
            draw.rectangle([0, 0, 720, 52], fill=(22, 27, 36))
            if path_txt.strip():
                res = bricknet.parse_sample(path_txt)
                g = bricknet.tree_to_graph(res.tree)
                mats = bricknet.decode_graph(g)
                views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 215.0))
                card.paste(views[0], (0, 52))
                card.paste(views[1], (360, 52))
                n_act, inv, colls = bricknet.score_text(path_txt, collision=True)
                ok = (n_act >= 2) and (inv is None) and (colls == [])
            else:
                n_act, ok = 0, False
                draw.text((280, 210), "0 pieces", fill=(180, 60, 60))

            status_badge = "OK 0 coll" if ok else "INVALIDE"
            draw.text((14, 9), f"{wp['label']} ({wp['id']}) — {n_act} p. · {status_badge}", fill=(255, 255, 255))
            draw.text((14, 30), f"step {step} · {st.total_ms:.0f} ms · rej_syn={st.rejected_node_syntax+st.rejected_edge_syntax} rej_col={st.rejected_collision}", fill=(170, 185, 205))
            cards.append(card)
            item_stats.append({
                "id": wp["id"],
                "label": wp["label"],
                "n_parts": n_act,
                "valid": ok,
                "total_ms": st.total_ms,
                "physics_ms": st.physics_ms,
                "rejected_syntax": st.rejected_node_syntax + st.rejected_edge_syntax,
                "rejected_collision": st.rejected_collision,
            })

    # Combine 4 witness cards into 2x2 plate
    plate = Image.new("RGB", (1460, 844), (222, 226, 232))
    for i, c in enumerate(cards):
        plate.paste(c, (10 + (i % 2) * 730, 10 + (i // 2) * 422))

    plate_file = f"{snap_name}.png"
    tmp_png = gal_dir / f".{plate_file}.tmp.png"
    plate.save(tmp_png)
    os.replace(tmp_png, gal_dir / plate_file)

    entry = {
        "snapshot": snap_name,
        "step": step,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "image": plate_file,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "items": item_stats,
    }

    idx_path = gal_dir / "index.json"
    history = json.loads(idx_path.read_text()) if idx_path.exists() else []
    history = [h for h in history if h.get("snapshot") != snap_name]
    history.append(entry)
    history.sort(key=lambda h: h.get("step", 0))
    tmp_idx = gal_dir / ".index.json.tmp"
    tmp_idx.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp_idx, idx_path)

    print(f"✅ Galerie témoin capturée : {gal_dir / plate_file} ({entry['elapsed_s']} s)", flush=True)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--max-parts", type=int, default=45)
    args = ap.parse_args()
    capture_gallery(args.run_dir, model_id=args.model, adapter_dir=args.adapter, step=args.step, max_parts=args.max_parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
