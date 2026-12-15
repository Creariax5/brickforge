"""Pipeline d'inférence de production optimisé : Décodage Contraint + Best-of-N + Coût Réel (Issue #35).

Deux sous-commandes principales :
  1. `generate`  : génère un modèle LEGO en production pour un prompt (et une image concept
                   optionnelle) via N candidats (défaut N=8) en décodage contraint physique,
                   sélectionne le meilleur (scorer vérifiable rapide et/ou tournoi Gemma 4 31B
                   dans un sous-processus isolé pour respecter le plafond 36 Go RAM), puis
                   exporte `model.ldr` (auto-redressé), `path.txt`, `mosaic.png`, planche des
                   candidats et fiche de coût/latence `report.json`.
  2. `benchmark` : mesure sur `bench_v1.json` (1 essai vs Best-of-8 vs Best-of-16 sur un même
                   lot de max(N) générations par prompt pour zéro gaspillage) la latence,
                   la validité physique finale (cible 100 %), le score structurel et le coût
                   réel (électricité locale + TCO amorti + équivalent GPU cloud) vs Astra 6.3.

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      python -m projets.train_vlm.inferer_best_of_n generate \\
      --prompt "A small blue steam engine with gold trim..." \\
      --model mlx-community/Qwen3.5-4B-MLX-4bit \\
      --adapter ~/brickforge_train/runs/mon_run/checkpoints/best_val \\
      --n-candidates 8 --reranker auto --gemma-dir ~/brickbench_judge/model \\
      --out-dir ~/brickforge_train/prod_out/loco

    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      python -m projets.train_vlm.inferer_best_of_n benchmark \\
      --bench ~/brickforge_train/bench_v1.json \\
      --model mlx-community/Qwen3.5-4B-MLX-4bit \\
      --adapter ~/brickforge_train/runs/mon_run/checkpoints/best_val \\
      --ns 1,8,16 --out-dir ~/brickforge_train/bench_infer_35
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import bricknet
from bricknet import graph as bn_graph
import numpy as np
from PIL import Image, ImageDraw

from projets.train_vlm.recompense_rl import _auto_upright, evaluate_all_rewards

# Hypothèses de coût documentées et transparentes (modifiables en CLI)
DEFAULT_POWER_WATTS = 85.0          # Mac Studio M4 Max en charge inférence MLX (~70–100 W)
DEFAULT_KWH_PRICE_USD = 0.22        # Tarif électricité résidentiel France/UE (~0,20 €/kWh)
DEFAULT_HW_PRICE_USD = 2500.0       # Mac Studio M4 Max 36 Go
DEFAULT_HW_AMORT_HOURS = 3 * 365 * 8.0  # Amortissement prudent sur 3 ans à 8 h/jour (8 760 h)
DEFAULT_CLOUD_GPU_USD_H = 0.55      # Equivalent GPU cloud 24–48 Go (L4 / A10G / RTX 4090)
ASTRA_BASELINE_COST_USD = 4.50      # Coût moyen observé GPT-6.3 Astra BrickAgent (4–5 $/modèle)
ASTRA_BASELINE_LATENCY_S = 297.3    # Moyenne mesurée sur nos 3 baselines #17 (305.8, 279.7, 306.4 s)

# Plan de températures diversifié pour Best-of-N (équilibre précision + créativité)
DEFAULT_TEMP_SCHEDULE = (
    0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85,
    0.50, 0.62, 0.68, 0.72, 0.78, 0.82, 0.88, 0.92,
)


@dataclass
class CandidateResult:
    index: int
    seed: int
    temperature: float
    path_txt: str
    n_parts: int
    valid: bool
    n_collisions: int
    invalid_action: int | None
    total_ms: float
    prefill_ms: float
    physics_ms: float
    rollback_ms: float
    generated_tokens: int
    rejected_syntax: int
    rejected_collision: int
    stop_reason: str
    rewards: dict[str, float] = field(default_factory=dict)
    gemma_wins: float = 0.0
    gemma_duels: int = 0
    mosaic_path: str | None = None

    @property
    def physics_score(self) -> float:
        return float(self.rewards.get("weighted_total", 0.0))

    @property
    def craftsmanship(self) -> float:
        return float(self.rewards.get("reward_lego_craftsmanship", 0.0))


def temperature_for_index(idx: int, base_temp: float | None = None) -> float:
    """Retourne une température diversifiée pour le candidat `idx`."""
    if base_temp is not None:
        offsets = (0.0, -0.10, 0.05, 0.10, -0.05, 0.15, 0.20, -0.15)
        t = base_temp + offsets[idx % len(offsets)]
        return round(max(0.20, min(1.10, t)), 3)
    return float(DEFAULT_TEMP_SCHEDULE[idx % len(DEFAULT_TEMP_SCHEDULE)])


def compute_cost_breakdown(
    elapsed_s: float,
    *,
    power_watts: float = DEFAULT_POWER_WATTS,
    kwh_price_usd: float = DEFAULT_KWH_PRICE_USD,
    hw_price_usd: float = DEFAULT_HW_PRICE_USD,
    hw_amort_hours: float = DEFAULT_HW_AMORT_HOURS,
    cloud_gpu_usd_h: float = DEFAULT_CLOUD_GPU_USD_H,
    astra_cost_usd: float = ASTRA_BASELINE_COST_USD,
    astra_latency_s: float = ASTRA_BASELINE_LATENCY_S,
) -> dict[str, float]:
    """Calcule le coût réel transparent d'une construction vs GPT-6.3 Astra."""
    elapsed_s = max(0.0, float(elapsed_s))
    hours = elapsed_s / 3600.0
    kwh = (power_watts / 1000.0) * hours
    elec_usd = kwh * kwh_price_usd
    hw_amort_usd = (hw_price_usd / max(hw_amort_hours, 1.0)) * hours
    local_tco_usd = elec_usd + hw_amort_usd
    cloud_usd = cloud_gpu_usd_h * hours

    return {
        "elapsed_s": round(elapsed_s, 3),
        "energy_wh": round(kwh * 1000.0, 4),
        "electricity_usd": round(elec_usd, 6),
        "hardware_amort_usd": round(hw_amort_usd, 6),
        "local_total_tco_usd": round(local_tco_usd, 6),
        "cloud_gpu_equiv_usd": round(cloud_usd, 6),
        "astra_baseline_usd": round(astra_cost_usd, 2),
        "astra_baseline_latency_s": round(astra_latency_s, 1),
        "savings_vs_astra_elec_x": round(astra_cost_usd / max(elec_usd, 1e-9), 1),
        "savings_vs_astra_tco_x": round(astra_cost_usd / max(local_tco_usd, 1e-9), 1),
        "savings_vs_astra_cloud_x": round(astra_cost_usd / max(cloud_usd, 1e-9), 1),
        "speedup_vs_astra_x": round(astra_latency_s / max(elapsed_s, 1e-6), 2),
    }


def export_bricknet_to_ldr(path_txt: str, out_ldr: Path, title: str = "BrickForge VLM") -> dict[str, Any]:
    """Convertit un graphe texte BrickNet en fichier LDraw `.ldr` auto-redressé."""
    res = bricknet.parse_sample(path_txt.strip() + "\n")
    tree = res.tree
    if len(tree.parts) == 0:
        raise ValueError("Impossible d'exporter en .ldr : 0 pièce parsée.")
    g = bn_graph.tree_to_graph(tree)
    mats = _auto_upright(bn_graph.decode_graph(g))
    cat = bricknet.load_catalog()

    lines = [
        f"0 {title}",
        f"0 Name: {out_ldr.name}",
        "0 Author: BrickForge Local VLM (Best-of-N Constrained)",
    ]
    for pid, col, m in zip(g.part_ids, g.colors, mats):
        stem = cat.id_to_stem[int(pid)]
        nums = [
            m[0, 3], m[1, 3], m[2, 3],
            m[0, 0], m[0, 1], m[0, 2],
            m[1, 0], m[1, 1], m[1, 2],
            m[2, 0], m[2, 1], m[2, 2],
        ]
        s_nums = " ".join(f"{float(v):.4f}" for v in nums)
        lines.append(f"1 {int(col)} {s_nums} {stem}.dat")

    out_ldr.parent.mkdir(parents=True, exist_ok=True)
    out_ldr.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "n_parts": int(len(g.part_ids)),
        "n_distinct_parts": int(len(set(int(x) for x in g.part_ids))),
        "n_distinct_colors": int(len(set(int(x) for x in g.colors))),
        "ldr_path": str(out_ldr),
    }


def score_candidate_text(
    prompt: str,
    path_txt: str,
    *,
    index: int = 0,
    seed: int = 42,
    temperature: float = 0.65,
    total_ms: float = 0.0,
    prefill_ms: float = 0.0,
    physics_ms: float = 0.0,
    rollback_ms: float = 0.0,
    generated_tokens: int = 0,
    rejected_syntax: int = 0,
    rejected_collision: int = 0,
    stop_reason: str = "eos",
) -> CandidateResult:
    """Évalue un candidat BrickNet (validité stricte PyBullet + 5 récompenses vérifiables)."""
    clean = path_txt.strip()
    if clean:
        n_act, inv, colls = bricknet.score_text(clean + "\n", collision=True)
        n_col = len(colls) if colls is not None else 0
        ok = (n_act >= 2) and (inv is None) and (colls == [])
        rewards = evaluate_all_rewards(prompt, clean)
    else:
        n_act, inv, n_col, ok = 0, 0, 0, False
        rewards = {"weighted_total": 0.0, "reward_lego_craftsmanship": 0.0}

    return CandidateResult(
        index=index,
        seed=seed,
        temperature=temperature,
        path_txt=clean + ("\n" if clean else ""),
        n_parts=int(n_act),
        valid=bool(ok),
        n_collisions=int(n_col),
        invalid_action=int(inv) if inv is not None else None,
        total_ms=float(total_ms),
        prefill_ms=float(prefill_ms),
        physics_ms=float(physics_ms),
        rollback_ms=float(rollback_ms),
        generated_tokens=int(generated_tokens),
        rejected_syntax=int(rejected_syntax),
        rejected_collision=int(rejected_collision),
        stop_reason=stop_reason,
        rewards=rewards,
    )


def rank_candidates_physics(candidates: list[CandidateResult]) -> list[CandidateResult]:
    """Classe les candidats : 100 % valides d'abord, puis score vérifiable + craftsmanship + pièces."""
    if not candidates:
        return []
    return sorted(
        candidates,
        key=lambda c: (
            1 if c.valid else 0,
            round(c.physics_score, 4),
            round(c.craftsmanship, 4),
            c.n_parts,
            -c.index,
        ),
        reverse=True,
    )


def select_best_candidate(candidates: list[CandidateResult], use_gemma: bool = False) -> CandidateResult:
    """Sélectionne le champion parmi N candidats (avec priorité stricte à la validité physique)."""
    if not candidates:
        raise ValueError("Liste de candidats vide.")
    ranked = rank_candidates_physics(candidates)
    if not use_gemma:
        return ranked[0]
    return sorted(
        ranked,
        key=lambda c: (
            1 if c.valid else 0,
            c.gemma_wins / max(c.gemma_duels, 1) if c.gemma_duels > 0 else -1.0,
            c.gemma_wins,
            round(c.physics_score, 4),
            c.n_parts,
            -c.index,
        ),
        reverse=True,
    )[0]


def slice_best_of_k_metrics(
    candidates: list[CandidateResult],
    k_values: list[int],
    *,
    power_watts: float = DEFAULT_POWER_WATTS,
    kwh_price_usd: float = DEFAULT_KWH_PRICE_USD,
    cloud_gpu_usd_h: float = DEFAULT_CLOUD_GPU_USD_H,
) -> dict[int, dict[str, Any]]:
    """Simule exactement Best-of-K (ex. K=1, 8, 16) sur les K premiers candidats générés."""
    out: dict[int, dict[str, Any]] = {}
    for k in k_values:
        sub = candidates[:k]
        if not sub:
            continue
        best = select_best_candidate(sub, use_gemma=False)
        elapsed_s = sum(c.total_ms for c in sub) / 1000.0
        cost = compute_cost_breakdown(
            elapsed_s,
            power_watts=power_watts,
            kwh_price_usd=kwh_price_usd,
            cloud_gpu_usd_h=cloud_gpu_usd_h,
        )
        out[k] = {
            "k": k,
            "best_index": best.index,
            "best_valid": best.valid,
            "valid_rate_in_pool": round(sum(1 for c in sub if c.valid) / len(sub), 4),
            "best_n_parts": best.n_parts,
            "best_physics_score": best.physics_score,
            "best_craftsmanship": best.craftsmanship,
            "elapsed_s": cost["elapsed_s"],
            "electricity_usd": cost["electricity_usd"],
            "local_total_tco_usd": cost["local_total_tco_usd"],
            "cloud_gpu_equiv_usd": cost["cloud_gpu_equiv_usd"],
        }
    return out


def _build_horizontal_mosaic(views: list[Image.Image], tile: int = 384) -> Image.Image:
    out = Image.new("RGB", (tile * len(views), tile), (242, 245, 247))
    for i, im in enumerate(views):
        if im.size != (tile, tile):
            im = im.resize((tile, tile), Image.Resampling.LANCZOS)
        out.paste(im, (i * tile, 0))
    return out


def _build_top_board(ranked: list[CandidateResult], out_path: Path, max_cards: int = 4) -> None:
    """Assemble une planche verticale des meilleurs candidats avec leurs métriques."""
    shown = [c for c in ranked[:max_cards] if c.mosaic_path and Path(c.mosaic_path).exists()]
    if not shown:
        return
    card_w = 1024
    view_h = 256
    head_h = 34
    card_h = view_h + head_h
    board = Image.new("RGB", (card_w, card_h * len(shown)), (230, 234, 240))
    draw = ImageDraw.Draw(board)
    for idx, c in enumerate(shown):
        y0 = idx * card_h
        is_top = idx == 0
        bg = (22, 72, 46) if is_top else (28, 34, 44)
        draw.rectangle([0, y0, card_w, y0 + head_h], fill=bg)
        badge = "CHAMPION" if is_top else f"#{idx + 1}"
        gemma_txt = f" · Gemma {c.gemma_wins:.1f}/{c.gemma_duels}" if c.gemma_duels > 0 else ""
        status = "OK 0 coll" if c.valid else f"INVAL ({c.n_collisions} coll)"
        draw.text(
            (12, y0 + 9),
            f"{badge} | cand #{c.index} (T={c.temperature:.2f}) · {c.n_parts} p. · {status} · score={c.physics_score:.3f} (craft={c.craftsmanship:.3f}){gemma_txt} · {c.total_ms:.0f} ms",
            fill=(255, 255, 255),
        )
        mos = Image.open(c.mosaic_path).convert("RGB").resize((card_w, view_h), Image.Resampling.LANCZOS)
        board.paste(mos, (0, y0 + head_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path)


def _worker_gemma_rerank(
    prompt: str,
    mosaics_json: Path,
    out_json: Path,
    gemma_dir: Path,
    mode: str = "bracket",
) -> None:
    """Sous-processus isolé : charge Gemma 4 31B seul en RAM (36 Go) pour départager les Top-K candidats."""
    from itertools import combinations
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    from projets.train_vlm.relais_gemma import ALIGN_PROMPT, DESIGN_PROMPT, PREFACE, _parse_winner

    items = json.loads(mosaics_json.read_text(encoding="utf-8"))
    if len(items) < 2:
        out_json.write_text(json.dumps({"wins": {}, "duels": {}, "log": [], "elapsed_s": 0.0}, indent=2))
        return

    t0 = time.perf_counter()
    model, processor = load(str(gemma_dir))
    config = load_config(str(gemma_dir))

    wins: dict[int, float] = {int(it["index"]): 0.0 for it in items}
    duels: dict[int, int] = {int(it["index"]): 0 for it in items}
    log_rows: list[dict[str, Any]] = []

    def duel_pair(a: dict, b: dict) -> dict:
        """Duel bidirectionnel DESIGN + ALIGN (4 appels max, élimine le biais de position)."""
        score_a = 0.0
        score_b = 0.0
        for q_name, q_tpl in (("design", DESIGN_PROMPT), ("align", ALIGN_PROMPT)):
            body = PREFACE + q_tpl.format(views=4, prompt=prompt)
            for first, second in ((a, b), (b, a)):
                formatted = apply_chat_template(processor, config, body, num_images=2)
                t_call = time.perf_counter()
                out = generate(
                    model,
                    processor,
                    formatted,
                    image=[first["mosaic_path"], second["mosaic_path"]],
                    max_tokens=16,
                    temperature=0.0,
                    verbose=False,
                )
                raw = out.text if hasattr(out, "text") else str(out)
                side = _parse_winner(raw)
                winner_idx = None
                if side == "A":
                    winner_idx = int(first["index"])
                elif side == "B":
                    winner_idx = int(second["index"])
                if winner_idx == int(a["index"]):
                    score_a += 1.0
                elif winner_idx == int(b["index"]):
                    score_b += 1.0
                else:
                    score_a += 0.5
                    score_b += 0.5
                log_rows.append({
                    "question": q_name,
                    "first": int(first["index"]),
                    "second": int(second["index"]),
                    "raw": raw.strip(),
                    "winner": winner_idx,
                    "s": round(time.perf_counter() - t_call, 2),
                })
        ia, ib = int(a["index"]), int(b["index"])
        wins[ia] += score_a
        wins[ib] += score_b
        duels[ia] += 4
        duels[ib] += 4
        if score_a > score_b:
            return a
        if score_b > score_a:
            return b
        # Égalité parfaite -> avantage au meilleur score physique/structurel initial
        return a if float(a["physics_score"]) >= float(b["physics_score"]) else b

    if mode == "round-robin":
        for a, b in combinations(items, 2):
            duel_pair(a, b)
    else:
        # Tournoi à élimination directe (ex. Top-4 -> 3 duels de paires = 12 appels Gemma)
        pool = list(items)
        while len(pool) > 1:
            nxt = []
            for i in range(0, len(pool), 2):
                if i + 1 < len(pool):
                    nxt.append(duel_pair(pool[i], pool[i + 1]))
                else:
                    nxt.append(pool[i])
            pool = nxt

    res = {
        "mode": mode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "wins": {str(k): v for k, v in wins.items()},
        "duels": {str(k): v for k, v in duels.items()},
        "log": log_rows,
    }
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def generate_n_candidates_mlx(
    prompt: str,
    *,
    model_id: str,
    adapter_dir: Path | None = None,
    image_path: Path | None = None,
    n_candidates: int = 8,
    max_parts: int = 120,
    max_tokens: int = 2400,
    base_temp: float | None = None,
    seed: int = 100,
    constrained: bool = True,
    out_dir: Path | None = None,
    render_tile: int = 384,
) -> tuple[list[CandidateResult], dict[str, float]]:
    """Charge le VLM une seule fois et génère N candidats contraints + rendus GPU 4 vues."""
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, load

    from projets.train_vlm.decodeur_contraint import generate_constrained
    from projets.train_vlm.rendu_rapide import FastBrickRenderer, auto_upright_mats

    t_load0 = time.perf_counter()
    adapter_arg = str(adapter_dir) if (adapter_dir and (adapter_dir / "adapters.safetensors").exists()) else None
    model, proc = load(model_id, adapter_path=adapter_arg)
    load_s = time.perf_counter() - t_load0

    has_img = image_path is not None and image_path.exists()
    if has_img:
        user_txt = (
            "Build a LEGO model matching this reference image and description. Output the BrickNet connector graph.\n"
            f"Description: {prompt}"
        )
    else:
        user_txt = (
            "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
            f"Description: {prompt}"
        )
    chat_prompt = apply_chat_template(
        proc,
        model.config,
        user_txt,
        num_images=1 if has_img else 0,
        enable_thinking=False,
    )

    candidates: list[CandidateResult] = []
    cand_root = (out_dir / "candidates") if out_dir else None
    if cand_root:
        cand_root.mkdir(parents=True, exist_ok=True)

    t_gen0 = time.perf_counter()
    with FastBrickRenderer(size=render_tile) as rend:
        for i in range(n_candidates):
            temp = temperature_for_index(i, base_temp)
            c_seed = seed + i * 37
            path_txt, st = generate_constrained(
                model,
                proc,
                chat_prompt,
                image=str(image_path) if has_img else None,
                max_parts=max_parts,
                max_tokens=max_tokens,
                temperature=temp,
                constrained=constrained,
                seed=c_seed,
            )
            cand = score_candidate_text(
                prompt,
                path_txt,
                index=i,
                seed=c_seed,
                temperature=temp,
                total_ms=st.total_ms,
                prefill_ms=st.prefill_ms,
                physics_ms=st.physics_ms,
                rollback_ms=st.rollback_ms,
                generated_tokens=st.generated_tokens,
                rejected_syntax=st.rejected_node_syntax + st.rejected_edge_syntax,
                rejected_collision=st.rejected_collision,
                stop_reason=st.stop_reason,
            )

            if cand_root is not None:
                cdir = cand_root / f"cand_{i:02d}"
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "path.txt").write_text(cand.path_txt, encoding="utf-8")
                if cand.n_parts >= 1:
                    res = bricknet.parse_sample(cand.path_txt)
                    g = bn_graph.tree_to_graph(res.tree)
                    mats = auto_upright_mats(bn_graph.decode_graph(g))
                    views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 125.0, 215.0, 305.0))
                else:
                    views = [Image.new("RGB", (render_tile, render_tile), (242, 245, 247)) for _ in range(4)]
                for vi, im in enumerate(views):
                    im.save(cdir / f"view_{vi:04d}.png")
                mos_path = cdir / "mosaic.png"
                _build_horizontal_mosaic(views, tile=render_tile).save(mos_path)
                cand.mosaic_path = str(mos_path)

            candidates.append(cand)
            print(
                f"  [cand {i+1:02d}/{n_candidates}] T={temp:.2f} | parts={cand.n_parts:3d} | "
                f"valid={cand.valid} | score={cand.physics_score:.3f} (craft={cand.craftsmanship:.3f}) | "
                f"{cand.total_ms:.0f} ms",
                flush=True,
            )

    gen_s = time.perf_counter() - t_gen0
    peak_gb = round(mx.get_peak_memory() / (1024 ** 3), 3) if hasattr(mx, "get_peak_memory") else 0.0

    # Libère explicitement le VLM avant un éventuel rerank Gemma 4 31B
    del model, proc
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    hw_stats = {
        "model_load_s": round(load_s, 2),
        "generation_total_s": round(gen_s, 2),
        "peak_vram_gb": peak_gb,
    }
    return candidates, hw_stats


def format_cost_report_md(summary: dict[str, Any]) -> str:
    """Formate la fiche de coûts & performances Markdown comparée à GPT-6.3 Astra."""
    lines = [
        "# Fiche de Coûts & Performances — Inférence Locale Best-of-N (#35)",
        "",
        f"- **Modèle** : `{summary['model']}`" + (f" + adapter `{summary['adapter']}`" if summary.get("adapter") else ""),
        f"- **Benchmark** : `{summary['bench_name']}` ({summary['n_prompts']} prompts, décodage contraint=`{summary['constrained']}`)",
        f"- **Hypothèses** : Mac Studio M4 Max `{summary['assumptions']['power_watts']} W`, électricité `${summary['assumptions']['kwh_price_usd']}/kWh`, "
        f"amortissement matériel `${summary['assumptions']['hw_price_usd']}` / `{int(summary['assumptions']['hw_amort_hours'])} h`, "
        f"GPU cloud `${summary['assumptions']['cloud_gpu_usd_h']}/h`, baseline Astra 6.3 = `${summary['assumptions']['astra_cost_usd']}` & `{summary['assumptions']['astra_latency_s']} s`.",
        "",
        "| Mode | Validité physique | Pièces moy. | Score vérifiable | Craftsmanship | Latence moy. | Électricité locale | TCO local (HW+élec) | Équiv. GPU cloud | Économie vs Astra (élec / cloud) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["modes"]:
        lines.append(
            f"| **Best-of-{row['k']}** | **{row['valid_pct']:.1f} %** | {row['avg_parts']:.1f} | "
            f"{row['avg_physics_score']:.3f} | {row['avg_craftsmanship']:.3f} | "
            f"{row['avg_latency_s']:.1f} s | ${row['avg_electricity_usd']:.5f} | "
            f"${row['avg_local_tco_usd']:.4f} | ${row['avg_cloud_usd']:.4f} | "
            f"**{row['savings_elec_x']:,.0f}×** / **{row['savings_cloud_x']:,.0f}×** |"
        )
    lines.append(
        f"| *GPT-6.3 Astra (réf. #17)* | *100.0 %* | *256.0* | *—* | *—* | "
        f"*{summary['assumptions']['astra_latency_s']:.1f} s* | *—* | *—* | "
        f"*${summary['assumptions']['astra_cost_usd']:.2f} (API)* | *1× (référence)* |"
    )
    lines.append("")
    return "\n".join(lines)


def _cmd_generate(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()

    if args.dry_run:
        # Mode de test sans GPU MLX : utilise un graphe BrickNet 100 % valide (0 collision)
        sample = (
            "a plate 4x4 | blue\n"
            "b brick 1x2 | white\n"
            "a stud stud a hole a 0\n"
            "c slope brick 45 2x2 | red\n"
            "a stud stud g hole a 0\n"
            "d tile 2x2 with groove | yellow\n"
            "a stud stud i hole a 0\n"
            "e brick 1x1 | black\n"
            "b stud stud a hole a 0\n"
            "f plate 1x2 | green\n"
            "b stud stud b hole a 0\n"
        )
        candidates = [
            score_candidate_text(args.prompt, sample, index=i, seed=args.seed + i, temperature=temperature_for_index(i), total_ms=1450.0 + 40 * i)
            for i in range(args.n_candidates)
        ]
        hw_stats = {"model_load_s": 0.0, "generation_total_s": sum(c.total_ms for c in candidates) / 1000.0, "peak_vram_gb": 0.0}
    else:
        candidates, hw_stats = generate_n_candidates_mlx(
            args.prompt,
            model_id=args.model,
            adapter_dir=args.adapter,
            image_path=args.image,
            n_candidates=args.n_candidates,
            max_parts=args.max_parts,
            max_tokens=args.max_tokens,
            base_temp=args.temperature,
            seed=args.seed,
            constrained=not args.unconstrained,
            out_dir=out_dir,
        )

    ranked = rank_candidates_physics(candidates)
    use_gemma = (
        not args.dry_run
        and args.n_candidates >= 2
        and args.gemma_dir is not None
        and args.gemma_dir.exists()
        and args.reranker in ("gemma", "auto")
    )
    gemma_meta: dict[str, Any] | None = None
    if use_gemma:
        top_k = [c for c in ranked if c.valid and c.mosaic_path][: args.gemma_top_k]
        if len(top_k) >= 2:
            mos_json = out_dir / "gemma_pool.json"
            res_json = out_dir / "gemma_rerank.json"
            mos_json.write_text(
                json.dumps([
                    {"index": c.index, "mosaic_path": c.mosaic_path, "physics_score": c.physics_score}
                    for c in top_k
                ], indent=2),
                encoding="utf-8",
            )
            cmd = [
                sys.executable,
                "-m",
                "projets.train_vlm.inferer_best_of_n",
                "_worker-gemma-rerank",
                "--prompt", args.prompt,
                "--mosaics-json", str(mos_json),
                "--out-json", str(res_json),
                "--gemma-dir", str(args.gemma_dir),
                "--gemma-mode", args.gemma_mode,
            ]
            print(f"🏆 Tournoi Gemma 4 31B sur Top-{len(top_k)} candidats ({args.gemma_mode})...", flush=True)
            subprocess.run(cmd, check=True)
            gemma_meta = json.loads(res_json.read_text(encoding="utf-8"))
            by_idx = {c.index: c for c in candidates}
            for k_str, w_val in gemma_meta.get("wins", {}).items():
                by_idx[int(k_str)].gemma_wins = float(w_val)
            for k_str, d_val in gemma_meta.get("duels", {}).items():
                by_idx[int(k_str)].gemma_duels = int(d_val)

    winner = select_best_candidate(candidates, use_gemma=bool(gemma_meta))
    final_ranked = [winner] + [c for c in ranked if c.index != winner.index]

    best_dir = out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    (best_dir / "path.txt").write_text(winner.path_txt, encoding="utf-8")
    ldr_meta = None
    if winner.n_parts >= 1:
        ldr_meta = export_bricknet_to_ldr(winner.path_txt, best_dir / "model.ldr", title=args.prompt[:80])
    if winner.mosaic_path and Path(winner.mosaic_path).exists():
        import shutil
        cdir = Path(winner.mosaic_path).parent
        shutil.copy2(cdir / "mosaic.png", best_dir / "mosaic.png")
        for vf in sorted(cdir.glob("view_*.png")):
            shutil.copy2(vf, best_dir / vf.name)
    _build_top_board(final_ranked, out_dir / "board_top.png", max_cards=min(4, len(final_ranked)))

    wall_s = (
        hw_stats["generation_total_s"]
        if args.dry_run
        else (time.perf_counter() - t_total0)
    )
    cost = compute_cost_breakdown(
        wall_s,
        power_watts=args.watts,
        kwh_price_usd=args.kwh_usd,
        cloud_gpu_usd_h=args.cloud_usd_h,
    )

    report = {
        "prompt": args.prompt,
        "image": str(args.image) if args.image else None,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "n_candidates": args.n_candidates,
        "reranker": "gemma" if gemma_meta else "physics",
        "valid_rate_pool": round(sum(1 for c in candidates if c.valid) / max(len(candidates), 1), 4),
        "winner": asdict(winner),
        "ldr": ldr_meta,
        "hw_stats": hw_stats,
        "gemma_rerank": gemma_meta,
        "cost": cost,
        "best_of_k_slices": slice_best_of_k_metrics(
            candidates,
            [k for k in (1, 4, 8, 16) if k <= len(candidates)],
            power_watts=args.watts,
            kwh_price_usd=args.kwh_usd,
            cloud_gpu_usd_h=args.cloud_usd_h,
        ),
        "candidates": [
            {k: v for k, v in asdict(c).items() if k != "path_txt"}
            for c in final_ranked
        ],
    }
    (best_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n✅ Champion : cand #{winner.index} | valid={winner.valid} | {winner.n_parts} pièces | "
        f"score={winner.physics_score:.3f} | temps={cost['elapsed_s']:.1f} s | "
        f"élec=${cost['electricity_usd']:.5f} ({cost['savings_vs_astra_elec_x']:,.0f}× moins cher qu'Astra) | "
        f"cloud=${cost['cloud_gpu_equiv_usd']:.4f} ({cost['savings_vs_astra_cloud_x']:,.0f}×)",
        flush=True,
    )
    if ldr_meta:
        print(f"📦 Export LDraw : {ldr_meta['ldr_path']}", flush=True)
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    tasks = bench["tasks"][: args.limit] if args.limit else bench["tasks"]
    ns = sorted({int(x.strip()) for x in args.ns.split(",") if x.strip()})
    max_n = max(ns)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    per_k_rows: dict[int, list[dict[str, Any]]] = {k: [] for k in ns}
    task_reports: list[dict[str, Any]] = []

    if args.dry_run:
        # Simule un benchmark synthétique sur 4 tâches val pour vérifier tout le pipeline de reporting
        sample_good = (
            "a plate 4x4 | blue\n"
            "b brick 1x2 | white\n"
            "a stud stud a hole a 0\n"
            "c slope brick 45 2x2 | red\n"
            "a stud stud g hole a 0\n"
            "d tile 2x2 with groove | yellow\n"
            "a stud stud i hole a 0\n"
            "e brick 1x1 | black\n"
            "b stud stud a hole a 0\n"
            "f plate 1x2 | green\n"
            "b stud stud b hole a 0\n"
        )
        for ti, task in enumerate(tasks[: min(len(tasks), 4)]):
            cands = [
                score_candidate_text(
                    task["prompt"],
                    sample_good,
                    index=i,
                    seed=args.seed + ti * 100 + i,
                    temperature=temperature_for_index(i),
                    total_ms=1600.0 + 30.0 * i,
                )
                for i in range(max_n)
            ]
            slices = slice_best_of_k_metrics(
                cands, ns, power_watts=args.watts, kwh_price_usd=args.kwh_usd, cloud_gpu_usd_h=args.cloud_usd_h
            )
            for k, row in slices.items():
                per_k_rows[k].append(row)
            task_reports.append({"id": task["id"], "slices": slices})
        n_eval = len(task_reports)
    else:
        # Charge le VLM une seule fois pour tout le benchmark (zéro coût de rechargement entre prompts)
        import mlx.core as mx
        from mlx_vlm import apply_chat_template, load
        from projets.train_vlm.decodeur_contraint import generate_constrained
        from projets.train_vlm.rendu_rapide import FastBrickRenderer, auto_upright_mats

        adapter_arg = str(args.adapter) if (args.adapter and (args.adapter / "adapters.safetensors").exists()) else None
        model, proc = load(args.model, adapter_path=adapter_arg)

        with FastBrickRenderer(size=384) as rend:
            for ti, task in enumerate(tasks, 1):
                tid = task["id"]
                prompt = task["prompt"]
                tdir = out_dir / tid
                tdir.mkdir(parents=True, exist_ok=True)
                print(f"\n[{ti}/{len(tasks)}] {tid} (N={max_n})...", flush=True)

                user_txt = (
                    "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                    f"Description: {prompt}"
                )
                chat = apply_chat_template(proc, model.config, user_txt, num_images=0, enable_thinking=False)

                cands: list[CandidateResult] = []
                for i in range(max_n):
                    temp = temperature_for_index(i, args.temperature)
                    c_seed = args.seed + ti * 1000 + i * 37
                    path_txt, st = generate_constrained(
                        model,
                        proc,
                        chat,
                        max_parts=args.max_parts,
                        max_tokens=args.max_tokens,
                        temperature=temp,
                        constrained=not args.unconstrained,
                        seed=c_seed,
                    )
                    cands.append(
                        score_candidate_text(
                            prompt,
                            path_txt,
                            index=i,
                            seed=c_seed,
                            temperature=temp,
                            total_ms=st.total_ms,
                            prefill_ms=st.prefill_ms,
                            physics_ms=st.physics_ms,
                            rollback_ms=st.rollback_ms,
                            generated_tokens=st.generated_tokens,
                            rejected_syntax=st.rejected_node_syntax + st.rejected_edge_syntax,
                            rejected_collision=st.rejected_collision,
                            stop_reason=st.stop_reason,
                        )
                    )

                best = select_best_candidate(cands, use_gemma=False)
                (tdir / "best_path.txt").write_text(best.path_txt, encoding="utf-8")
                if best.n_parts >= 1:
                    export_bricknet_to_ldr(best.path_txt, tdir / "best.ldr", title=tid)
                    res = bricknet.parse_sample(best.path_txt)
                    g = bn_graph.tree_to_graph(res.tree)
                    mats = auto_upright_mats(bn_graph.decode_graph(g))
                    views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 125.0, 215.0, 305.0))
                    _build_horizontal_mosaic(views, tile=384).save(tdir / "best_mosaic.png")

                slices = slice_best_of_k_metrics(
                    cands, ns, power_watts=args.watts, kwh_price_usd=args.kwh_usd, cloud_gpu_usd_h=args.cloud_usd_h
                )
                for k, row in slices.items():
                    per_k_rows[k].append(row)
                task_reports.append({
                    "id": tid,
                    "best_n_parts": best.n_parts,
                    "best_valid": best.valid,
                    "best_physics_score": best.physics_score,
                    "slices": slices,
                })
                print(
                    "  -> " + " | ".join(
                        f"Bo{k}: valid={slices[k]['best_valid']} score={slices[k]['best_physics_score']:.3f} ({slices[k]['elapsed_s']:.1f}s)"
                        for k in ns
                    ),
                    flush=True,
                )
        n_eval = len(task_reports)
        del model, proc
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    modes = []
    for k in ns:
        rows = per_k_rows[k]
        avg_lat = statistics.mean(r["elapsed_s"] for r in rows)
        avg_elec = statistics.mean(r["electricity_usd"] for r in rows)
        avg_tco = statistics.mean(r["local_total_tco_usd"] for r in rows)
        avg_cloud = statistics.mean(r["cloud_gpu_equiv_usd"] for r in rows)
        modes.append({
            "k": k,
            "valid_pct": round(100.0 * sum(1 for r in rows if r["best_valid"]) / max(len(rows), 1), 2),
            "avg_parts": round(statistics.mean(r["best_n_parts"] for r in rows), 2),
            "avg_physics_score": round(statistics.mean(r["best_physics_score"] for r in rows), 4),
            "avg_craftsmanship": round(statistics.mean(r["best_craftsmanship"] for r in rows), 4),
            "avg_latency_s": round(avg_lat, 2),
            "avg_electricity_usd": round(avg_elec, 6),
            "avg_local_tco_usd": round(avg_tco, 5),
            "avg_cloud_usd": round(avg_cloud, 5),
            "savings_elec_x": round(ASTRA_BASELINE_COST_USD / max(avg_elec, 1e-9), 1),
            "savings_tco_x": round(ASTRA_BASELINE_COST_USD / max(avg_tco, 1e-9), 1),
            "savings_cloud_x": round(ASTRA_BASELINE_COST_USD / max(avg_cloud, 1e-9), 1),
            "speedup_vs_astra_x": round(ASTRA_BASELINE_LATENCY_S / max(avg_lat, 1e-6), 2),
        })

    summary = {
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "bench_name": args.bench.name,
        "n_prompts": n_eval,
        "constrained": not args.unconstrained,
        "dry_run": args.dry_run,
        "assumptions": {
            "power_watts": args.watts,
            "kwh_price_usd": args.kwh_usd,
            "hw_price_usd": DEFAULT_HW_PRICE_USD,
            "hw_amort_hours": DEFAULT_HW_AMORT_HOURS,
            "cloud_gpu_usd_h": args.cloud_usd_h,
            "astra_cost_usd": ASTRA_BASELINE_COST_USD,
            "astra_latency_s": ASTRA_BASELINE_LATENCY_S,
        },
        "modes": modes,
        "tasks": task_reports,
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = format_cost_report_md(summary)
    (out_dir / "fiche_couts.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inférence production BrickForge Best-of-N + fiche de coûts (#35)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
        p.add_argument("--adapter", type=Path, default=None)
        p.add_argument("--max-parts", type=int, default=120)
        p.add_argument("--max-tokens", type=int, default=2400)
        p.add_argument("--temperature", type=float, default=None, help="Si omis, utilise la rampe diversifiée 0.45..0.92")
        p.add_argument("--seed", type=int, default=100)
        p.add_argument("--unconstrained", action="store_true", help="Désactive le décodeur contraint (ablation)")
        p.add_argument("--watts", type=float, default=DEFAULT_POWER_WATTS)
        p.add_argument("--kwh-usd", type=float, default=DEFAULT_KWH_PRICE_USD)
        p.add_argument("--cloud-usd-h", type=float, default=DEFAULT_CLOUD_GPU_USD_H)
        p.add_argument("--dry-run", action="store_true", help="Test complet du pipeline sans GPU MLX")

    g = sub.add_parser("generate", help="Génère N candidats et exporte le champion (.ldr + mosaic + coût)")
    add_common(g)
    g.add_argument("--prompt", required=True)
    g.add_argument("--image", type=Path, default=None, help="Image concept optionnelle (VLM hybride)")
    g.add_argument("--n-candidates", type=int, default=8)
    g.add_argument("--reranker", choices=("physics", "gemma", "auto"), default="auto")
    g.add_argument("--gemma-dir", type=Path, default=None, help="Chemin du juge local Gemma 4 31B")
    g.add_argument("--gemma-top-k", type=int, default=4)
    g.add_argument("--gemma-mode", choices=("bracket", "round-robin"), default="bracket")
    g.add_argument("--out-dir", type=Path, required=True)

    b = sub.add_parser("benchmark", help="Évalue Best-of-1/8/16 sur bench_v1 et génère fiche_couts.md")
    add_common(b)
    b.add_argument("--bench", type=Path, required=True)
    b.add_argument("--ns", default="1,8,16", help="Tailles Best-of-N à comparer (ex: 1,4,8,16)")
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--out-dir", type=Path, required=True)

    w = sub.add_parser("_worker-gemma-rerank", help=argparse.SUPPRESS)
    w.add_argument("--prompt", required=True)
    w.add_argument("--mosaics-json", type=Path, required=True)
    w.add_argument("--out-json", type=Path, required=True)
    w.add_argument("--gemma-dir", type=Path, required=True)
    w.add_argument("--gemma-mode", choices=("bracket", "round-robin"), default="bracket")

    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "generate":
        return _cmd_generate(args)
    if args.cmd == "benchmark":
        return _cmd_benchmark(args)
    if args.cmd == "_worker-gemma-rerank":
        _worker_gemma_rerank(
            args.prompt,
            args.mosaics_json,
            args.out_json,
            args.gemma_dir,
            mode=args.gemma_mode,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
