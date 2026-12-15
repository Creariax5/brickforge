"""Calibration du proxy de récompense rapide pour le RL (Issue #21).

Compare 3 signaux rapides (<0,5 s/modèle) contre :
  1. Les 7 tortues vertes avec ELO officiel Gemma 4 31B (`out/brickbench_tortues/elo.json`).
  2. Les 139 votes humains réels de Florian (`data/calibrage/calibrage.sqlite`).

Proxies testés :
  - SigLIP2 (`google/siglip2-base-patch16-384` / `so400m`) : alignement texte + contraste esthétique LEGO.
  - Qwen3.5-4B-MLX-4bit en mode 1-forward logit expectation (`E[1..9]` sans génération, ~0,2 s).
  - Combinaison linéaire simple (SigLIP2 + Qwen3.5-4B 1-forward).

Critère GO/NO-GO (#21) : Spearman > 0,75 sur les classements de référence.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr


def load_calibrage_data(cal_dir: Path):
    con = sqlite3.connect(str(cal_dir / "calibrage.sqlite"))
    cur = con.cursor()
    elems = {}
    for row in cur.execute("SELECT id, image, type, sujet, famille FROM elements WHERE actif=1"):
        elems[row[0]] = {"id": row[0], "image": row[1], "type": row[2], "sujet": row[3], "famille": row[4]}
    votes = []
    for row in cur.execute("SELECT question, a, b, choix FROM votes WHERE trop_rapide=0 AND choix IN ('a','b')"):
        if row[1] in elems and row[2] in elems:
            votes.append({"question": row[0], "a": row[1], "b": row[2], "choix": row[3]})
    con.close()

    # Compute win-rate / Bradley-Terry empirical score per element (for elements with >= 3 votes)
    wins = defaultdict(float)
    total = defaultdict(float)
    for v in votes:
        total[v["a"]] += 1
        total[v["b"]] += 1
        if v["choix"] == "a":
            wins[v["a"]] += 1
        else:
            wins[v["b"]] += 1
    bt_scores = {eid: (wins[eid] + 0.5) / (total[eid] + 1.0) for eid in total if total[eid] >= 3}
    return elems, votes, bt_scores


def score_with_siglip(items: list[dict], model_name: str = "google/siglip2-base-patch16-384") -> tuple[dict, float]:
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n=== Loading SigLIP: {model_name} on {device} ===", flush=True)
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    pos_prompts = [
        "an official, cleanly designed, polished LEGO display set with smooth slopes, accurate proportions, and cohesive colors",
        "a high quality custom LEGO MOC sculpture designed by an expert builder with neat brick connections",
    ]
    neg_prompts = [
        "a messy, ugly, broken, crude, blocky pile of mismatched LEGO bricks with holes and wrong colors",
        "a low quality amateur blocky toy model with missing pieces and poor proportions",
    ]

    def text_embs(texts: list[str]) -> np.ndarray:
        inp = proc(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_text_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()

    pos_e = text_embs(pos_prompts).mean(axis=0)
    pos_e /= np.linalg.norm(pos_e)
    neg_e = text_embs(neg_prompts).mean(axis=0)
    neg_e /= np.linalg.norm(neg_e)

    # Cache prompt embeddings
    unique_prompts = sorted({it["prompt"] for it in items})
    p_embs = {p: e for p, e in zip(unique_prompts, text_embs(unique_prompts))}

    scores = {}
    t0 = time.perf_counter()
    for it in items:
        imgs = [Image.open(p).convert("RGB") for p in it["images"]]
        inp = proc(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            im_f = model.get_image_features(**inp)
            if not isinstance(im_f, torch.Tensor):
                im_f = im_f.pooler_output
            im_f = im_f / im_f.norm(dim=-1, keepdim=True)
        im_np = im_f.cpu().numpy()
        align = float((im_np @ p_embs[it["prompt"]]).mean())
        design = float((im_np @ pos_e - im_np @ neg_e).mean())
        scores[it["id"]] = {"align": align, "design": design, "combo": align + design}
    ms_per_item = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)
    del model
    return scores, ms_per_item


def score_with_qwen_1fwd(items: list[dict], model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit") -> tuple[dict, float]:
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, load
    from mlx_vlm.utils import prepare_inputs

    print(f"\n=== Loading 1-Forward VLM Scorer: {model_id} ===", flush=True)
    model, proc = load(model_id)
    tok = proc.tokenizer
    # Digit tokens '1'..'9'
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 10)]
    digits_arr = mx.array(digit_ids, dtype=mx.int32)
    weights = np.arange(1, 10, dtype=np.float64)

    def eval_one(img_path: str, question_text: str) -> float:
        chat = apply_chat_template(proc, model.config, question_text, num_images=1, enable_thinking=False)
        inputs = prepare_inputs(
            processor=proc,
            images=[img_path],
            prompts=chat,
            image_token_index=getattr(model.config, "image_token_index", None) or getattr(model.config, "image_token_id", None),
        )
        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        mask = inputs.get("attention_mask")
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        logits = model(input_ids, pixel_values=pixel_values, mask=mask, **extra).logits[0, -1, :]
        d_logits = logits[digits_arr].astype(mx.float32)
        probs = mx.softmax(d_logits, axis=-1)
        mx.eval(probs)
        return float(np.dot(np.asarray(probs, dtype=np.float64), weights))

    scores = {}
    t0 = time.perf_counter()
    for it in items:
        img_path = it["mosaic"]
        q_design = (
            "You are a strict LEGO Master Builder evaluating this LEGO build by official retail LEGO set standards. "
            "Penalize blocky voxel shapes, missing pieces/holes, messy colors, or awkward proportions. "
            "Reward clean SNOT shaping, smooth tiles/slopes, accurate anatomy/silhouette, and polish.\n"
            f"Target subject: {it['prompt']}\n"
            "Rate the overall LEGO design quality from 1 (terrible/broken) to 9 (official LEGO set quality). "
            "Respond with a single digit 1-9 only:"
        )
        q_align = (
            "You are a strict evaluator checking how faithfully this LEGO build matches the requested subject.\n"
            f"Target subject: {it['prompt']}\n"
            "Rate the visual resemblance and subject alignment from 1 (unrecognizable) to 9 (spot-on). "
            "Respond with a single digit 1-9 only:"
        )
        s_des = eval_one(img_path, q_design)
        s_aln = eval_one(img_path, q_align)
        scores[it["id"]] = {"design": s_des, "align": s_aln, "combo": 0.5 * (s_des + s_aln)}
    ms_per_item = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)
    return scores, ms_per_item


def eval_correlations(name: str, scores: dict, tortues_elo: dict, cal_votes: list[dict], cal_bt: dict, ms_per_item: float):
    # 1. Tortues (n=7) vs official Gemma 4 31B ELO
    t_ids = [tid for tid in tortues_elo if tid in scores]
    r_combo, p_combo = spearmanr([scores[i]["combo"] for i in t_ids], [tortues_elo[i]["elo"] for i in t_ids])
    r_des, _ = spearmanr([scores[i]["design"] for i in t_ids], [tortues_elo[i]["design_elo"] for i in t_ids])
    r_aln, _ = spearmanr([scores[i]["align"] for i in t_ids], [tortues_elo[i]["align_elo"] for i in t_ids])

    # Pairwise accuracy on tortues (21 pairs)
    t_correct, t_total = 0, 0
    for i in range(len(t_ids)):
        for j in range(i + 1, len(t_ids)):
            a, b = t_ids[i], t_ids[j]
            if (scores[a]["combo"] > scores[b]["combo"]) == (tortues_elo[a]["elo"] > tortues_elo[b]["elo"]):
                t_correct += 1
            t_total += 1

    # 2. Calibrage human votes (pairwise agreement + Spearman on elements with >=3 votes)
    c_correct, c_total = 0, 0
    for v in cal_votes:
        a, b = f"cal:{v['a']}", f"cal:{v['b']}"
        if a not in scores or b not in scores:
            continue
        key = "design" if v["question"] == "beaute" else "align"
        pred = "a" if scores[a][key] >= scores[b][key] else "b"
        if pred == v["choix"]:
            c_correct += 1
        c_total += 1

    bt_ids = [eid for eid in cal_bt if f"cal:{eid}" in scores]
    r_cal, _ = spearmanr([scores[f"cal:{i}"]["combo"] for i in bt_ids], [cal_bt[i] for i in bt_ids]) if len(bt_ids) >= 5 else (float("nan"), 1.0)

    out = {
        "proxy": name,
        "ms_per_item": round(ms_per_item, 1),
        "tortues_spearman_elo": round(float(r_combo), 4),
        "tortues_spearman_design": round(float(r_des), 4),
        "tortues_spearman_align": round(float(r_aln), 4),
        "tortues_pairwise_acc": round(t_correct / max(t_total, 1), 4),
        "calibrage_human_pairwise_acc": round(c_correct / max(c_total, 1), 4),
        "calibrage_n_votes": c_total,
        "calibrage_spearman_bt": round(float(r_cal), 4),
    }
    print(f"RESULT [{name}]:", json.dumps(out, indent=2), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tortues-dir", type=Path, required=True)
    ap.add_argument("--calibrage-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mosaics_dir = args.out / "mosaics"
    mosaics_dir.mkdir(exist_ok=True)

    # Load tortues
    elo_rows = json.loads((args.tortues_dir / "elo.json").read_text())
    tortues_elo = {f"tortue:{r['system']}": r for r in elo_rows}

    items = []
    for r in elo_rows:
        sys_name = r["system"]
        vdir = args.tortues_dir / "renders" / sys_name / "green_sea_turtle"
        vpaths = sorted(str(p) for p in vdir.glob("view_*.png"))[:4]
        # Build 2x2 mosaic resized to 384x384 per tile -> 768x768 (or 256x256 -> 512x512 for fast VLM)
        mos = Image.new("RGB", (512, 512), (245, 245, 245))
        for k, vp in enumerate(vpaths):
            im = Image.open(vp).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
            mos.paste(im, ((k % 2) * 256, (k // 2) * 256))
        mpath = mosaics_dir / f"tortue_{sys_name}.jpg"
        mos.save(mpath, quality=92)
        items.append({
            "id": f"tortue:{sys_name}",
            "prompt": "A realistic LEGO green sea turtle (Chelonia mydas) with a domed olive-brown carapace, tan underside, head, and four flippers.",
            "images": vpaths,
            "mosaic": str(mpath),
        })

    # Load calibrage human votes
    elems, cal_votes, cal_bt = load_calibrage_data(args.calibrage_dir)
    used_eids = {v["a"] for v in cal_votes} | {v["b"] for v in cal_votes}
    for eid in sorted(used_eids):
        el = elems[eid]
        img_p = args.calibrage_dir / "images" / el["image"]
        if not img_p.exists():
            continue
        # Resize cleanly to 512x512 for VLM
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
        mpath = mosaics_dir / f"cal_{eid}.jpg"
        im.save(mpath, quality=92)
        items.append({
            "id": f"cal:{eid}",
            "prompt": f"A LEGO {el['famille']} model of {el['sujet']}.",
            "images": [str(img_p)],
            "mosaic": str(mpath),
        })

    print(f"Loaded {len(tortues_elo)} tortues + {len(items)-len(tortues_elo)} calibrage items ({len(cal_votes)} human votes)", flush=True)

    summary = []
    sig_scores, sig_ms = score_with_siglip(items, "google/siglip2-base-patch16-384")
    summary.append(eval_correlations("siglip2-base-384", sig_scores, tortues_elo, cal_votes, cal_bt, sig_ms))

    qwen_scores, qwen_ms = score_with_qwen_1fwd(items, "mlx-community/Qwen3.5-4B-MLX-4bit")
    summary.append(eval_correlations("qwen3.5-4b-1fwd", qwen_scores, tortues_elo, cal_votes, cal_bt, qwen_ms))

    # Z-score blend of SigLIP2 + Qwen3.5-4B 1-forward
    def znorm(d: dict, key: str) -> dict:
        vals = np.array([v[key] for v in d.values()], dtype=np.float64)
        mu, sd = vals.mean(), max(vals.std(), 1e-8)
        return {k: (v[key] - mu) / sd for k, v in d.items()}

    s_des, s_aln = znorm(sig_scores, "design"), znorm(sig_scores, "align")
    q_des, q_aln = znorm(qwen_scores, "design"), znorm(qwen_scores, "align")
    blend = {}
    for k in sig_scores:
        d = 0.35 * s_des[k] + 0.65 * q_des[k]
        a = 0.35 * s_aln[k] + 0.65 * q_aln[k]
        blend[k] = {"design": d, "align": a, "combo": 0.5 * (d + a)}
    summary.append(eval_correlations("blend_siglip35_qwen65", blend, tortues_elo, cal_votes, cal_bt, sig_ms + qwen_ms))

    (args.out / "calibration_results.json").write_text(
        json.dumps({"summary": summary, "siglip": sig_scores, "qwen_1fwd": qwen_scores}, indent=2)
    )
    print("\n✅ CALIBRATION #21 DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
