"""Audit 3D complet d'un checkpoint BF16 RunPod (exécuté sur Mac Studio MLX à coût $0).

Mesure deux choses impossibles à voir sur une simple `val_loss` :
  1. **Précision 3D découpée en 4 axes** sur `valid.jsonl` (`part`, `color`, `conn`, `syntax` + `3d` global).
  2. **Erreurs 3D réelles en génération** sur les 4 prompts témoins (`Tortue`, `Locomotive`, `Maison`,
     `BrickHeadz Astronaute`) : collisions 3D détectées, erreurs syntaxe, boucles bloquées, pièces
     valides + planche visuelle 2×2 ModernGL GPU (`gallery_bf16.png`).

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.audit_3d_checkpoint \\
      --mlx-adapter ~/brickforge_train/audits/step_2400_mlx \\
      --valid-jsonl ~/brickforge_train/phase3_vlm/stage1/valid.jsonl \\
      --step 2400 --out-dir ~/brickforge_train/audits/step_2400
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import bricknet
import mlx.core as mx
import numpy as np
from mlx_vlm import apply_chat_template, load
from PIL import Image, ImageDraw

from projets.train_vlm.decodeur_contraint import generate_constrained
from projets.train_vlm.galerie_temoin import WITNESS_PROMPTS
from projets.train_vlm.metriques_3d import aggregate_3d_token_metrics, classify_token_ids
from projets.train_vlm.recompense_rl import _auto_upright, evaluate_all_rewards
from projets.train_vlm.rendu_rapide import FastBrickRenderer


def eval_4axis_val_mlx(model, proc, valid_jsonl: Path, max_samples: int = 40, max_tokens: int = 1200) -> dict[str, float]:
    """Calcule les 4 accuracies 3D (`part`, `color`, `conn`, `syntax`, `3d`) en teacher-forcing MLX."""
    tok = proc.tokenizer
    rows = [json.loads(l) for l in valid_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Prend des exemples texte seul (rapide & zéro biais visuel)
    text_rows = [r for r in rows if not (r.get("images") or [])][:max_samples]
    if not text_rows:
        text_rows = rows[:max_samples]

    all_cats: list[str] = []
    all_corr: list[bool] = []
    t0 = time.perf_counter()

    for idx, r in enumerate(text_rows):
        user_txt = r["messages"][0]["content"]
        asst_txt = r["messages"][1]["content"]
        prompt_str = apply_chat_template(proc, model.config, user_txt, num_images=0, enable_thinking=False)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        a_ids = tok.encode(asst_txt, add_special_tokens=False)
        if not a_ids:
            continue
        full_ids = (p_ids + a_ids)[:max_tokens]
        plen = len(p_ids)
        if len(full_ids) <= plen + 2:
            continue

        x = mx.array([full_ids[:-1]], dtype=mx.int32)
        out = model.language_model(x)
        logits = out.logits if hasattr(out, "logits") else out
        preds = mx.argmax(logits[0], axis=-1)
        mx.eval(preds)

        pred_list = preds.tolist()
        target_asst = full_ids[plen:]
        pred_asst = pred_list[plen - 1 : plen - 1 + len(target_asst)]
        if len(pred_asst) != len(target_asst):
            continue

        cats = classify_token_ids(tok, target_asst)
        flags = [int(p) == int(y) for p, y in zip(pred_asst, target_asst)]
        all_cats.extend(cats)
        all_corr.extend(flags)

    m = aggregate_3d_token_metrics(all_cats, all_corr)
    m["n_val_models"] = len(text_rows)
    m["n_val_tokens"] = len(all_corr)
    m["eval_s"] = round(time.perf_counter() - t0, 1)
    return m


def run_generation_3d_audit(
    model,
    proc,
    out_dir: Path,
    *,
    step: int,
    max_parts: int = 60,
    max_tokens: int = 1200,
    temperature: float = 0.65,
    seed: int = 42,
) -> dict:
    """Génère les 4 modèles témoins, mesure les erreurs 3D réelles et rend la planche 2×2."""
    cards: list[Image.Image] = []
    items: list[dict] = []
    t0 = time.perf_counter()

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
            draw.rectangle([0, 0, 720, 52], fill=(26, 24, 21))

            n_act, ok, phys_score = 0, False, 0.0
            if path_txt.strip():
                res = bricknet.parse_sample(path_txt)
                g = bricknet.tree_to_graph(res.tree)
                mats = _auto_upright(bricknet.decode_graph(g))
                views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 215.0))
                card.paste(views[0], (0, 52))
                card.paste(views[1], (360, 52))
                n_act, inv, colls = bricknet.score_text(path_txt, collision=True)
                ok = (n_act >= 4) and (inv is None) and (colls == [])
                if ok:
                    rew = evaluate_all_rewards(wp["prompt"], path_txt)
                    phys_score = float(rew.get("weighted_total", 0.0))
            else:
                draw.text((280, 210), "0 pieces", fill=(192, 57, 43))

            rej_syn = int(st.rejected_node_syntax + st.rejected_edge_syntax)
            rej_col = int(st.rejected_collision)
            rej_rep = int(getattr(st, "rejected_loop", 0))
            ft_col = int(getattr(st, "first_try_collisions", 0))
            rep_e = int(getattr(st, "repaired_edges", 0))
            badge = "OK · 0 coll" if ok else "INVALIDE"
            draw.text((14, 9), f"{wp['label']} — {n_act} p. · {badge} · score={phys_score:.2f}", fill=(245, 242, 236))
            draw.text(
                (14, 30),
                f"BF16 step {step} · {st.total_ms:.0f} ms · coll1={ft_col} (rep={rep_e}) · syn={rej_syn} · {st.stop_reason}",
                fill=(180, 174, 164),
            )
            cards.append(card)
            (out_dir / f"{wp['id']}.txt").write_text(path_txt, encoding="utf-8")
            items.append({
                "id": wp["id"],
                "label": wp["label"],
                "n_parts": int(n_act),
                "valid": bool(ok),
                "phys_score": round(phys_score, 3),
                "first_try_collisions": ft_col,
                "repaired_edges": rep_e,
                "rejected_collision": rej_col,
                "rejected_syntax": rej_syn,
                "rejected_repeat": rej_rep,
                "stop_reason": st.stop_reason,
                "total_ms": round(st.total_ms, 1),
            })

    plate = Image.new("RGB", (1460, 844), (226, 223, 216))
    for i, c in enumerate(cards):
        plate.paste(c, (10 + (i % 2) * 730, 10 + (i // 2) * 422))
    gal_path = out_dir / f"step_{step:06d}.png"
    plate.save(gal_path)

    tot_parts = sum(x["n_parts"] for x in items)
    tot_col = sum(x["rejected_collision"] for x in items)
    tot_ft_col = sum(x["first_try_collisions"] for x in items)
    tot_repaired = sum(x["repaired_edges"] for x in items)
    tot_syn = sum(x["rejected_syntax"] for x in items)
    tot_rep = sum(x["rejected_repeat"] for x in items)
    tot_attempts = max(1, tot_parts + tot_col + tot_syn + tot_rep)

    return {
        "gallery_file": gal_path.name,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "avg_parts": round(tot_parts / max(len(items), 1), 1),
        "valid_rate": round(sum(1 for x in items if x["valid"]) / max(len(items), 1), 3),
        "first_try_collision_rate": round(tot_ft_col / max(1, tot_parts), 4),
        "collision_attempt_rate": round(tot_col / tot_attempts, 4),
        "syntax_error_rate": round(tot_syn / tot_attempts, 4),
        "loop_block_rate": round(tot_rep / tot_attempts, 4),
        "total_first_try_collisions": tot_ft_col,
        "total_repaired_edges": tot_repaired,
        "total_collisions_caught": tot_col,
        "total_syntax_caught": tot_syn,
        "total_loops_caught": tot_rep,
        "items": items,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit 3D complet d'un checkpoint RunPod BF16 via MLX")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--mlx-adapter", type=Path, required=True)
    ap.add_argument("--valid-jsonl", type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-samples", type=int, default=40)
    ap.add_argument("--max-parts", type=int, default=60)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"🔎 Chargement {args.model} + adapter {args.mlx_adapter}...", flush=True)
    model, proc = load(args.model, adapter_path=str(args.mlx_adapter))

    print(f"📐 Audit A : 4 axes 3D sur {args.val_samples} modèles de validation...", flush=True)
    tok_3d = eval_4axis_val_mlx(model, proc, args.valid_jsonl, max_samples=args.val_samples)
    print(
        f"  ✅ 3D={tok_3d['val_acc_3d']*100:.2f}% | Pièce={tok_3d['val_acc_part']*100:.2f}% "
        f"| Couleur={tok_3d['val_acc_color']*100:.2f}% | Branchement={tok_3d['val_acc_conn']*100:.2f}% "
        f"| Syntaxe={tok_3d['val_acc_syntax']*100:.2f}% (part 3D={tok_3d['val_share_3d']*100:.1f}%)",
        flush=True,
    )

    print("🧱 Audit B : Génération 3D témoin (4 modèles) + erreurs collisions/syntaxe...", flush=True)
    gen_3d = run_generation_3d_audit(model, proc, args.out_dir, step=args.step, max_parts=args.max_parts)
    print(
        f"  ✅ Moy={gen_3d['avg_parts']}p | Collisions 1er essai={gen_3d['total_first_try_collisions']} "
        f"({gen_3d['first_try_collision_rate']*100:.1f}%) | Réparées={gen_3d['total_repaired_edges']} "
        f"| Retries coll={gen_3d['total_collisions_caught']} ({gen_3d['collision_attempt_rate']*100:.1f}%) "
        f"| Syntaxe={gen_3d['total_syntax_caught']} | Boucles={gen_3d['total_loops_caught']} | {gen_3d['elapsed_s']}s",
        flush=True,
    )

    report = {
        "step": args.step,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_s": round(time.perf_counter() - t0, 1),
        "token_3d": tok_3d,
        "gen_3d": gen_3d,
    }
    (args.out_dir / "audit_3d.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"💾 Rapport écrit : {args.out_dir / 'audit_3d.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
