"""Phase 5 RL CUDA (A100 80 Go) — 100 % Gemma 4 31B Direct Iterative ORPO (#32/#33/#34).

Zéro proxy esthétique approximatif : le **vrai juge officiel BrickBench** (`google/gemma-4-31B-it`,
duels bidirectionnels DESIGN + ALIGN sur 4 vues) juge directement les générations de notre
`Qwen3.5-9B` BF16 et met à jour ses poids LoRA via **ORPO** (Odds Ratio Preference Optimization,
Hong et al. 2024, sans modèle de référence) directement sur le GPU A100 80 Go RunPod.

Architecture d'un round `k` (reprise atomique via `rl_state.json`, arrêt propre via `<rl-dir>/stop`) :
  1. **Génération rapide batchée (`Qwen3.5-9B` BF16)** : génère `N` candidats par prompt (ex. 4
     températures `0.55..0.95`) en batch GPU, puis passe chaque candidat dans le validateur physique
     incrémental (`IncrementalBrickValidator` : 0 collision, réparation légère d'arêtes, anti-boucle
     yaw-agnostique) et sélectionne la paire valide la plus contrastée `(A, B)`.
  2. **Rendu 4 vues headless** : ModernGL EGL (~3 ms/modèle) avec repli CPU z-buffer garanti
     (0 dépendance X11/display).
  3. **Arbitrage officiel (`google/gemma-4-31B-it`)** : duels bidirectionnels `(A, B)` et `(B, A)`
     sur `DESIGN_PROMPT` + `ALIGN_PROMPT` (prompts exacts BrickBench). Seules les victoires nettes
     sans biais de position produisent des paires `(chosen, rejected)`.
  4. **Mise à jour ORPO BF16 (`L_SFT(chosen) + beta * L_OR(chosen, rejected)`)** : mélange paires
     fraîches + tampon de relecture anti-oubli (`replay_ratio=0.35`), perte chunkée sans jamais
     matérialiser `[B, T, 248320]`, sauvegarde atomique `checkpoints/latest` et `checkpoints/round_XXX`.

Usage (RunPod A100 80 Go) :
    BRICKNET_DATA=/workspace/bricknet_data PYTHONPATH=/workspace \\
      python3 -u -m projets.train_vlm.rl_gemma_direct_cuda \\
      --rl-dir /workspace/runs/p5_rl_gemma_a100 \\
      --init-adapter /workspace/runs/p4_stage2_bf16/checkpoints/best_val \\
      --prompts /workspace/rl_prompts.jsonl \\
      --rounds 30 --prompts-per-round 48 --n-candidates 4 --judge-4bit
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from projets.train_vlm.relais_gemma import ALIGN_PROMPT, DESIGN_PROMPT, PREFACE, _parse_winner
from projets.train_vlm.rl_gemma_direct import (
    DEFAULT_TEMPS,
    _atomic_write_json,
    _build_horizontal_mosaic,
    build_replay_mix,
    load_rl_prompts,
    select_duel_pair_from_candidates,
)

DEFAULT_GEN_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_JUDGE_MODEL = "google/gemma-4-31B-it"


# ---------------------------------------------------------------------------
# 1. Validation & réparation physique d'une génération brute (0 collision)
# ---------------------------------------------------------------------------

def sanitize_and_validate_path(raw_text: str, max_parts: int = 120) -> tuple[str, int, bool]:
    """Passe une génération BrickNet brute dans `IncrementalBrickValidator` (0 collision + anti-tube).

    Répare les collisions mineures d'arête (`try_repair_edge`) et tronque proprement au premier
    blocage irrécupérable pour garantir 100 % de pièces valides et 0 collision.
    """
    import bricknet
    from projets.train_vlm.decodeur_contraint import IncrementalBrickValidator

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return "", 0, False

    val = IncrementalBrickValidator(max_identical_chain=6)
    ok_root, _ = val.try_commit_root(lines[0])
    if not ok_root:
        return "", 0, False

    i = 1
    while i + 1 < len(lines) and len(val.parts) < max_parts:
        nl, el = lines[i], lines[i + 1]
        i += 2
        part, _ = val.parse_node_line(nl)
        if part is None:
            break
        ok, reason = val.try_commit_step(nl, el, part=part)
        if not ok and reason == "collision":
            ok, _ = val.try_repair_edge(nl, el, part)
        if not ok:
            break

    clean_txt = "\n".join(val.lines)
    if len(val.parts) < 4:
        return clean_txt, len(val.parts), False
    n_act, inv, colls = bricknet.score_text(clean_txt, collision=True)
    is_valid = (n_act >= 4) and (inv is None) and (colls == [])
    return clean_txt, int(n_act), bool(is_valid)


# ---------------------------------------------------------------------------
# 2. Rendu 4 vues headless (ModernGL EGL GPU -> repli CPU z-buffer garanti)
# ---------------------------------------------------------------------------

class HeadlessBrickRenderer:
    """Rend 4 vues isométriques sur Linux headless : ModernGL EGL en priorité, repli CPU numpy+PIL garanti."""

    def __init__(self, size: int = 384):
        self.size = size
        self._mgl = None
        self._cat = None
        try:
            from projets.train_vlm.rendu_rapide import FastBrickRenderer
            r = FastBrickRenderer(size=size)
            r.__enter__()
            self._mgl = r
            print("🎨 ModernGL GPU actif (vrais maillages LEGO 3D .glb).", flush=True)
        except Exception as exc:
            print(f"⚠️ ModernGL EGL indisponible ({exc}) -> repli rendu CPU z-buffer activé.", flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self._mgl is not None:
            try:
                self._mgl.__exit__(*args)
            except Exception:
                pass
            self._mgl = None

    def render_4views(self, path_txt: str, azimuths=(35.0, 125.0, 215.0, 305.0)) -> list[Image.Image]:
        import bricknet
        from projets.train_vlm.recompense_rl import _auto_upright

        res = bricknet.parse_sample(path_txt)
        g = bricknet.tree_to_graph(res.tree)
        mats = _auto_upright(bricknet.decode_graph(g))

        if self._mgl is not None:
            return self._mgl.render_graph(g.part_ids, g.colors, mats, azimuths=azimuths)
        return self._render_cpu_fallback(g.part_ids, g.colors, mats, azimuths=azimuths)

    def _render_cpu_fallback(self, part_ids, colors, mats, azimuths) -> list[Image.Image]:
        """Rendu boîte/ellipsoïde ombré 3D pur numpy+PIL (zéro OpenGL, ~40 ms/modèle)."""
        import bricknet
        from PIL import ImageDraw

        if self._cat is None:
            self._cat = bricknet.load_catalog()

        # Couleurs RGB basiques par nom LDraw (fallback propre)
        palette = {
            "black": (30, 34, 40), "white": (242, 244, 247), "red": (201, 35, 35),
            "blue": (25, 85, 175), "yellow": (240, 200, 35), "green": (35, 130, 65),
            "dark bluish gray": (96, 102, 110), "light bluish gray": (168, 174, 182),
            "tan": (214, 194, 148), "dark tan": (150, 132, 96), "brown": (106, 64, 38),
            "reddish brown": (118, 60, 36), "orange": (232, 118, 28), "lime": (154, 204, 46),
            "olive green": (124, 132, 76), "sand green": (124, 160, 132), "dark blue": (24, 48, 92),
            "dark red": (118, 24, 32), "pearl gold": (178, 138, 54), "flat silver": (146, 152, 160),
        }

        centers = np.array([m[:3, 3] for m in mats], dtype=np.float32)
        if len(centers) == 0:
            return [Image.new("RGB", (self.size, self.size), (242, 245, 247)) for _ in azimuths]
        c_mid = centers.mean(axis=0)
        pts = centers - c_mid
        span = max(float(np.linalg.norm(pts, axis=1).max()) * 2.4, 40.0)
        scale = (self.size * 0.72) / span

        cols_rgb = []
        for c in colors:
            cname = self._cat.code_to_color.get(int(c), "").lower()
            rgb = palette.get(cname, (140, 148, 160))
            cols_rgb.append(rgb)

        views = []
        elev = math.radians(26.0)
        ce, se = math.cos(elev), math.sin(elev)
        half = self.size / 2.0
        rad = max(4, int(round(12.0 * scale)))

        for az_deg in azimuths:
            az = math.radians(az_deg)
            ca, sa = math.cos(az), math.sin(az)
            im = Image.new("RGB", (self.size, self.size), (242, 245, 247))
            draw = ImageDraw.Draw(im)
            # Projection orthographique isométrique triée par profondeur (painter's algorithm)
            proj = []
            for idx, (x, y, z) in enumerate(pts):
                xr = x * ca - z * sa
                zr = x * sa + z * ca
                yr = y * ce - zr * se
                depth = y * se + zr * ce
                u = half + xr * scale
                v = half - yr * scale
                proj.append((depth, u, v, cols_rgb[idx]))
            proj.sort(key=lambda t: t[0])
            for _, u, v, rgb in proj:
                dark = tuple(max(0, int(c * 0.65)) for c in rgb)
                draw.rectangle([u - rad, v - rad * 0.85, u + rad, v + rad * 0.85], fill=rgb, outline=dark, width=1)
            views.append(im)
        return views


# ---------------------------------------------------------------------------
# 3. Calcul exact de la loss ORPO (Hong et al., 2024) sans matérialiser les logits
# ---------------------------------------------------------------------------

def sequence_avg_logprob_chunked(
    model: Any,
    batch: dict[str, torch.Tensor],
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retourne `(avg_logp [B], mean_nll_loss scalar)` sur les tokens assistant (`labels != -100`).

    Ne matérialise JAMAIS le tenseur complet `[B, T, 248320]` (traite par tranches de 256 tokens).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model
    lm_head = base.lm_head

    labels = batch["labels"]
    fwd_kwargs = {k: v for k, v in batch.items() if k != "labels"}
    out = inner(**fwd_kwargs, use_cache=False, return_dict=True)
    hidden = out.last_hidden_state  # [B, T, H]

    shift_h = hidden[:, :-1, :].contiguous()
    shift_y = labels[:, 1:].contiguous()
    bsz, seq_len, hdim = shift_h.shape

    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)

    avg_logps = []
    tot_nll = shift_h.new_zeros((), dtype=torch.float32)
    tot_tok = 0

    for b in range(bsz):
        y_b = shift_y[b]
        valid_idx = torch.nonzero(y_b != -100, as_tuple=False).squeeze(-1)
        n_b = int(valid_idx.numel())
        if n_b == 0:
            avg_logps.append(shift_h.new_zeros((), dtype=torch.float32))
            continue
        h_b = shift_h[b].index_select(0, valid_idx)
        y_v = y_b.index_select(0, valid_idx)
        nll_b = shift_h.new_zeros((), dtype=torch.float32)
        for s in range(0, n_b, chunk_size):
            hc = h_b[s : s + chunk_size].to(weight.dtype)
            yc = y_v[s : s + chunk_size]
            logits_c = F.linear(hc, weight, bias).float()
            nll_b = nll_b + F.cross_entropy(logits_c, yc, reduction="sum")
        tot_nll = tot_nll + nll_b
        tot_tok += n_b
        avg_logps.append(-(nll_b / float(n_b)))

    return torch.stack(avg_logps, dim=0), tot_nll / float(max(tot_tok, 1))


def compute_orpo_loss(
    chosen_avg_logp: torch.Tensor,
    rejected_avg_logp: torch.Tensor,
    sft_nll_chosen: torch.Tensor,
    beta: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calcule la loss ORPO exacte : `L_SFT(chosen) + beta * L_OR(chosen, rejected)`.

    Avec `log_odds = logp - log(1 - exp(logp))` (stabilité numérique via `log1p(-exp(clamp))`).
    """
    # Clamp pour stabilité numérique si avg_logp très proche de 0
    lp_w = chosen_avg_logp.float().clamp(max=-1e-5)
    lp_l = rejected_avg_logp.float().clamp(max=-1e-5)
    log_odds_w = lp_w - torch.log1p(-torch.exp(lp_w))
    log_odds_l = lp_l - torch.log1p(-torch.exp(lp_l))
    log_odds_ratio = log_odds_w - log_odds_l
    or_loss = -F.logsigmoid(log_odds_ratio).mean()
    total = sft_nll_chosen.float() + beta * or_loss
    metrics = {
        "loss": float(total.detach().item()),
        "sft_loss": float(sft_nll_chosen.detach().item()),
        "or_loss": float(or_loss.detach().item()),
        "odds_margin": float(log_odds_ratio.detach().mean().item()),
        "pref_acc": float((log_odds_ratio.detach() > 0).float().mean().item()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# 4. Encodage d'exemples `(prompt, completion)` aligné sur train_colab_h100.py
# ---------------------------------------------------------------------------

def encode_text_pair(processor: Any, user_prompt: str, completion: str, max_seq_length: int) -> dict[str, torch.Tensor]:
    msgs_full = [
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        {"role": "assistant", "content": [{"type": "text", "text": completion}]},
    ]
    msgs_prompt = [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}]

    try:
        full_txt = processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        prompt_txt = processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        full_txt = processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
        prompt_txt = processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)

    enc = processor(text=[full_txt], padding=False, truncation=True, max_length=max_seq_length, return_tensors="pt")
    p_enc = processor(text=[prompt_txt], padding=False, truncation=True, max_length=max_seq_length, return_tensors="pt")
    labels = enc["input_ids"].clone()
    plen = min(int(p_enc["attention_mask"].sum().item()), int(labels.size(1)))
    labels[0, :plen] = -100
    enc["labels"] = labels
    return enc


# ---------------------------------------------------------------------------
# 5. Étape A : Génération batchée BF16 + validation physique + rendus 4 vues
# ---------------------------------------------------------------------------

def generate_round_candidates_cuda(
    model_id: str,
    adapter_dir: Path | None,
    prompts: list[dict],
    round_dir: Path,
    *,
    n_candidates: int = 4,
    max_parts: int = 110,
    max_new_tokens: int = 1600,
    tile: int = 384,
    seed: int = 42,
) -> list[dict]:
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from projets.train_vlm.recompense_rl import evaluate_all_rewards

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
    )
    if adapter_dir and (adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    pairs_to_judge: list[dict] = []
    with HeadlessBrickRenderer(size=tile) as rend:
        for p_idx, item in enumerate(prompts):
            pid = item["id"]
            ptxt = item["prompt"]
            user_txt = (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {ptxt}"
            )
            msgs = [{"role": "user", "content": [{"type": "text", "text": user_txt}]}]
            try:
                chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            inputs = processor(text=[chat] * n_candidates, padding=True, return_tensors="pt").to("cuda")
            prompt_len = inputs["input_ids"].size(1)

            torch.manual_seed(seed + p_idx * 97)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.92,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )

            p_dir = round_dir / "gen" / pid
            p_dir.mkdir(parents=True, exist_ok=True)
            cands = []
            for ci in range(n_candidates):
                raw_txt = processor.tokenizer.decode(gen_ids[ci, prompt_len:], skip_special_tokens=True)
                clean_txt, n_act, ok = sanitize_and_validate_path(raw_txt, max_parts=max_parts)
                rew = evaluate_all_rewards(ptxt, clean_txt) if ok else {"weighted_total": 0.0}
                c_path = p_dir / f"c{ci}.txt"
                c_path.write_text(clean_txt, encoding="utf-8")
                cands.append({
                    "cand_id": f"c{ci}",
                    "n_parts": n_act,
                    "valid": ok,
                    "physics_score": float(rew.get("weighted_total", 0.0)),
                    "path_txt": clean_txt,
                    "path_file": str(c_path),
                })

            pair = select_duel_pair_from_candidates(cands)
            if pair is not None:
                c_a, c_b = pair
                for c in (c_a, c_b):
                    views = rend.render_4views(c["path_txt"])
                    mos_p = p_dir / f"{c['cand_id']}_mosaic.png"
                    _build_horizontal_mosaic(views, tile=tile).save(mos_p)
                    c["mosaic_path"] = str(mos_p)
                pairs_to_judge.append({
                    "task_id": pid,
                    "prompt": ptxt,
                    "user_prompt": user_txt,
                    "a": {k: c_a[k] for k in ("cand_id", "n_parts", "physics_score", "path_file", "mosaic_path")},
                    "b": {k: c_b[k] for k in ("cand_id", "n_parts", "physics_score", "path_file", "mosaic_path")},
                })

            if (p_idx + 1) % 8 == 0 or (p_idx + 1) == len(prompts):
                dt = time.perf_counter() - t0
                print(
                    f"  [GEN CUDA] {p_idx+1:3d}/{len(prompts)} prompts | paires valides={len(pairs_to_judge)} | {dt:.0f}s",
                    flush=True,
                )

    (round_dir / "duel_queue.json").write_text(json.dumps(pairs_to_judge, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return pairs_to_judge


# ---------------------------------------------------------------------------
# 6. Étape B : Juge officiel BrickBench (google/gemma-4-31B-it) sur A100 80 Go
# ---------------------------------------------------------------------------

def resolve_bidirectional_verdict(
    d1: str | None,
    d2: str | None,
    a1: str | None,
    a2: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Résout les 4 verdicts bidirectionnels (`'A'`/`'B'` issus de `_parse_winner`) sans biais de position.

    - `d1`/`a1` correspondent à l'ordre `(A, B)` : `'A'` -> `a`, `'B'` -> `b`.
    - `d2`/`a2` correspondent à l'ordre inversé `(B, A)` : `'B'` -> `a`, `'A'` -> `b`.
    Retourne `(winner, design_win, align_win)` parmi `'a'`, `'b'` ou `None`.
    """
    d_win = "a" if (d1 == "A" and d2 == "B") else ("b" if (d1 == "B" and d2 == "A") else None)
    a_win = "a" if (a1 == "A" and a2 == "B") else ("b" if (a1 == "B" and a2 == "A") else None)

    winner = None
    if d_win and a_win and d_win == a_win:
        winner = d_win
    elif d_win and a_win is None:
        winner = d_win
    elif a_win and d_win is None:
        winner = a_win
    return winner, d_win, a_win


def judge_round_gemma_cuda(
    duel_queue: list[dict],
    out_pairs_jsonl: Path,
    *,
    judge_model_id: str = DEFAULT_JUDGE_MODEL,
    judge_4bit: bool = False,
) -> dict[str, int]:
    """Arbitre chaque paire en duels bidirectionnels DESIGN + ALIGN avec le vrai `google/gemma-4-31B-it`."""
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(judge_model_id)
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "device_map": "cuda",
    }
    if judge_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForImageTextToText.from_pretrained(judge_model_id, **load_kwargs)
    model.eval()
    print(f"  ⚖️ Juge {judge_model_id} chargé en {time.perf_counter()-t0:.1f}s (4bit={judge_4bit})", flush=True)

    unparsed = 0

    def _ask(mos_1: Image.Image, mos_2: Image.Image, prompt_txt: str) -> str | None:
        nonlocal unparsed
        # Format 100 % identique à relais_gemma.py / BrickBench officiel : 2 mosaïques + PREFACE
        content = [
            {"type": "image", "image": mos_1},
            {"type": "image", "image": mos_2},
            {"type": "text", "text": PREFACE + prompt_txt},
        ]
        msgs = [{"role": "user", "content": content}]
        try:
            enc = processor.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to("cuda")
        except TypeError:
            enc = processor.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
        plen = enc["input_ids"].size(1)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_ids = model.generate(**enc, max_new_tokens=16, do_sample=False)
        txt = processor.tokenizer.decode(out_ids[0, plen:], skip_special_tokens=True)
        verdict = _parse_winner(txt)
        if verdict is None:
            unparsed += 1
        return verdict

    exported: list[dict] = []
    n_duels = 0
    for idx, item in enumerate(duel_queue):
        mos_a = Image.open(item["a"]["mosaic_path"]).convert("RGB")
        mos_b = Image.open(item["b"]["mosaic_path"]).convert("RGB")
        v = max(1, mos_a.width // max(mos_a.height, 1))
        p_design = DESIGN_PROMPT.format(views=v)
        p_align = ALIGN_PROMPT.format(views=v, prompt=item["prompt"])

        # 4 appels bidirectionnels (DESIGN A/B, DESIGN B/A, ALIGN A/B, ALIGN B/A)
        d1 = _ask(mos_a, mos_b, p_design)
        d2 = _ask(mos_b, mos_a, p_design)
        a1 = _ask(mos_a, mos_b, p_align)
        a2 = _ask(mos_b, mos_a, p_align)
        n_duels += 4

        winner, d_win, a_win = resolve_bidirectional_verdict(d1, d2, a1, a2)

        if winner is not None:
            loser = "b" if winner == "a" else "a"
            chosen_txt = Path(item[winner]["path_file"]).read_text(encoding="utf-8")
            rejected_txt = Path(item[loser]["path_file"]).read_text(encoding="utf-8")
            exported.append({
                "task_id": item["task_id"],
                "prompt": item["user_prompt"],
                "chosen": chosen_txt,
                "rejected": rejected_txt,
                "design_win": d_win,
                "align_win": a_win,
            })

        if (idx + 1) % 8 == 0 or (idx + 1) == len(duel_queue):
            print(
                f"  [GEMMA 4 31B] {idx+1:3d}/{len(duel_queue)} paires | retenues={len(exported)} "
                f"| unparsed={unparsed} | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    out_pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_pairs_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in exported) + ("\n" if exported else ""),
        encoding="utf-8",
    )
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return {"duels": n_duels, "pairs_in": len(duel_queue), "pairs_exported": len(exported), "unparsed": unparsed}


# ---------------------------------------------------------------------------
# 7. Étape C : Mise à jour ORPO BF16 sur A100 80 Go
# ---------------------------------------------------------------------------

def run_orpo_update_cuda(
    model_id: str,
    init_adapter: Path,
    mixed_pairs_jsonl: Path,
    out_adapter_dir: Path,
    *,
    beta: float = 0.15,
    lr: float = 1.5e-5,
    epochs: int = 1,
    grad_accum: int = 4,
    max_seq_length: int = 1792,
    seed: int = 42,
) -> dict[str, float]:
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = [json.loads(l) for l in mixed_pairs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return {"steps": 0, "loss": 0.0, "pref_acc": 0.0}

    rng = random.Random(seed)
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():
        p.requires_grad = False
    model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    optimizer.zero_grad(set_to_none=True)

    stats = {"loss": 0.0, "sft_loss": 0.0, "or_loss": 0.0, "odds_margin": 0.0, "pref_acc": 0.0}
    n_pairs_seen = 0
    opt_steps = 0
    micro = 0

    for ep in range(epochs):
        rng.shuffle(rows)
        for r in rows:
            enc_w = {k: v.to("cuda") for k, v in encode_text_pair(processor, r["prompt"], r["chosen"], max_seq_length).items()}
            enc_l = {k: v.to("cuda") for k, v in encode_text_pair(processor, r["prompt"], r["rejected"], max_seq_length).items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp_w, nll_w = sequence_avg_logprob_chunked(model, enc_w)
                lp_l, _ = sequence_avg_logprob_chunked(model, enc_l)
                loss, m = compute_orpo_loss(lp_w, lp_l, nll_w, beta=beta)
                if torch.isnan(loss) or torch.isinf(loss):
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    continue
                (loss / grad_accum).backward()

            for k in stats:
                stats[k] += m[k]
            n_pairs_seen += 1
            micro += 1

            if micro == grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1
                micro = 0

    if micro > 0:
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_steps += 1

    # Sauvegarde atomique
    tmp = out_adapter_dir.parent / f".{out_adapter_dir.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(tmp)
    processor.save_pretrained(tmp)
    if out_adapter_dir.exists():
        shutil.rmtree(out_adapter_dir)
    os.replace(tmp, out_adapter_dir)

    del model, processor, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    avg = {k: round(v / max(n_pairs_seen, 1), 4) for k, v in stats.items()}
    avg["opt_steps"] = opt_steps
    avg["pairs"] = n_pairs_seen
    avg["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return avg


# ---------------------------------------------------------------------------
# 8. Boucle principale multi-rounds
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5 RL CUDA — 100 % Gemma 4 31B Direct Iterative ORPO")
    ap.add_argument("--rl-dir", type=Path, required=True)
    ap.add_argument("--init-adapter", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_GEN_MODEL)
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--judge-4bit", action="store_true", default=False, help="Charge Gemma 4 31B en NF4 4-bit (~18 Go) au lieu de BF16 (~62 Go)")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--prompts-per-round", type=int, default=48)
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--max-parts", type=int, default=110)
    ap.add_argument("--orpo-beta", type=float, default=0.15)
    ap.add_argument("--orpo-lr", type=float, default=1.5e-5)
    ap.add_argument("--replay-ratio", type=float, default=0.35)
    ap.add_argument("--min-pairs-to-train", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.rl_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.rl_dir / "rl_state.json"
    stop_file = args.rl_dir / "stop"
    replay_file = args.rl_dir / "replay_pool.jsonl"
    prog_file = args.rl_dir / "rl_progress.jsonl"
    ckpt_root = args.rl_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if state_file.exists():
        state = json.loads(state_file.read_text(encoding="utf-8"))
    else:
        state = {
            "round": 0,
            "prompt_cursor": 0,
            "current_adapter": str(args.init_adapter),
            "total_pairs_trained": 0,
        }

    print(f"🚀 RL 100 % Gemma 4 31B Direct ORPO (CUDA) | start round={state['round']} -> {args.rounds}", flush=True)

    for r_idx in range(state["round"], args.rounds):
        if stop_file.exists():
            print("🛑 Fichier stop détecté — pause atomique propre.", flush=True)
            break

        round_dir = args.rl_dir / f"round_{r_idx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ ROUND {r_idx+1}/{args.rounds} ================", flush=True)

        picked, next_cursor = load_rl_prompts(args.prompts, state["prompt_cursor"], args.prompts_per_round)
        duel_queue = generate_round_candidates_cuda(
            args.model,
            Path(state["current_adapter"]),
            picked,
            round_dir,
            n_candidates=args.n_candidates,
            max_parts=args.max_parts,
            seed=args.seed + r_idx * 1009,
        )

        fresh_pairs_file = round_dir / "dpo_pairs.jsonl"
        j_stats = judge_round_gemma_cuda(
            duel_queue,
            fresh_pairs_file,
            judge_model_id=args.judge_model,
            judge_4bit=args.judge_4bit,
        )

        orpo_stats: dict[str, Any] = {"skipped": True}
        if j_stats["pairs_exported"] >= args.min_pairs_to_train:
            mix_file = round_dir / "mixed_pairs.jsonl"
            mix_info = build_replay_mix(
                fresh_pairs_file, replay_file, mix_file,
                replay_ratio=args.replay_ratio, seed=args.seed + r_idx,
            )
            out_r_dir = ckpt_root / f"round_{r_idx:03d}"
            orpo_stats = run_orpo_update_cuda(
                args.model,
                Path(state["current_adapter"]),
                mix_file,
                out_r_dir,
                beta=args.orpo_beta,
                lr=args.orpo_lr,
                seed=args.seed + r_idx,
            )
            # Copie vers checkpoints/latest
            latest_dir = ckpt_root / "latest"
            if latest_dir.exists():
                shutil.rmtree(latest_dir)
            shutil.copytree(out_r_dir, latest_dir)
            state["current_adapter"] = str(latest_dir)
            state["total_pairs_trained"] += mix_info["fresh"]
            orpo_stats["mix"] = mix_info

        state["round"] = r_idx + 1
        state["prompt_cursor"] = next_cursor
        _atomic_write_json(state_file, state)

        ev = {"round": r_idx + 1, "time": time.time(), "judge": j_stats, "orpo": orpo_stats}
        with prog_file.open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(ev, ensure_ascii=False) + "\n")
        print(f"✅ Round {r_idx+1} terminé : judge={j_stats} | orpo={orpo_stats}", flush=True)

    print("🏁 RL Gemma 4 31B Direct terminé !", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
