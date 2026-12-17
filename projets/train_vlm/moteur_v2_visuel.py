"""Moteur d'Inférence V2 Visuel : Best-of-N (#35) + Beam Search Multi-Tours (#39) 100 % Gemma 4 31B.

Combine dans un seul pipeline propre (compatible **Mac Studio MLX 36 Go** ET **RunPod A100 CUDA 80 Go**)
les deux leviers majeurs d'inférence pour battre / pulvériser GPT-6.3 Astra :

  1. **Best-of-N Contraint + Tournoi Visuel Gemma 4 31B (`best-of-n`)** :
     Génère N candidats diversifiés (0 collision garantie via `IncrementalBrickValidator` + réparation
     d'arêtes + anti-boucle yaw-agnostique), rend leurs 4 vues isométriques en ~3 ms, puis fait
     arbitrer les candidats directement par le **vrai juge officiel BrickBench (`google/gemma-4-31B-it`)**
     en duels bidirectionnels `DESIGN + ALIGN` (zéro biais de position, zéro proxy heuristique).

  2. **Beam Search Visuel Multi-Tours avec Rollback Automatique (`visual-beam`)** :
     Construit par étapes (ex. 0→35p → 75p → 120p) en rendant chaque branche en 3 ms entre deux étapes :
     - Mode `prefix` (**zéro-shot, marche immédiatement** sur tout checkpoint SFT/RL !) :
       injecte le graphe gagnant de l'étape précédente en préfixe assistant forcé (100 % dans la
       distribution d'entraînement !) avec décodage contraint PyBullet actif sur toute la suite.
     - Mode `multiturn` (après Stage 2.5 Multi-Tours) : réinjecte l'image 2-vues 3 ms + graphe partiel.
     - **Rollback visuel 100 % automatique** : à chaque étape `s >= 2`, le snapshot propre de l'étape
       `s-1` reste en lice dans le tournoi Gemma 4 31B face à ses extensions. Si une extension dégrade
       le modèle visuellement ou échoue physiquement, l'état propre précédent gagne automatiquement !

  3. **Exécution par phases (Phase-Batched) pour 36 Go RAM / 80 Go VRAM** :
     En mode `compare` ou `batch`, charge Qwen-9B une seule fois pour tous les prompts d'une étape,
     le libère complètement, puis charge Gemma 4 31B une seule fois pour arbitrer tous les prompts
     de l'étape — divisant par ~10× le temps de chargement !

Usages :
    # Mac Studio MLX — Comparaison A/B/C (One-Shot vs Best-of-N vs Visual Beam) sur checkpoints convertis
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.moteur_v2_visuel compare \\
      --backend mlx --model mlx-community/Qwen3.5-9B-MLX-4bit \\
      --adapter ~/brickforge_train/runs/runpod_bf16_5400_mlx \\
      --gemma-model ~/brickbench_judge/model \\
      --prompts-file prompts_witness.json --n-candidates 4 \\
      --stages 3 --chunk-parts 35 --beam-width 2 --branch-factor 2 \\
      --out-dir ~/brickforge_train/v2_bench

    # RunPod A100 CUDA BF16 — Production Best-of-8 ou Visual Beam sur 1 prompt
    BRICKNET_DATA=/workspace/bricknet_data PYTHONPATH=/workspace \\
      python3 -u -m projets.train_vlm.moteur_v2_visuel generate \\
      --backend cuda --mode visual-beam --model Qwen/Qwen3.5-9B \\
      --adapter /workspace/runs/p4_stage2_bf16/checkpoints/best_val \\
      --gemma-model google/gemma-4-31B-it --judge-4bit \\
      --prompt "A detailed LEGO red vintage fire truck with ladder and golden bell" \\
      --out-dir /workspace/v2_out/firetruck
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import bricknet
from bricknet import graph as bn_graph
import numpy as np
from PIL import Image, ImageDraw

from projets.train_vlm.decodeur_contraint import IncrementalBrickValidator
from projets.train_vlm.inferer_best_of_n import (
    DEFAULT_TEMP_SCHEDULE,
    compute_cost_breakdown,
    export_bricknet_to_ldr,
    temperature_for_index,
)
from projets.train_vlm.preparer_multitours_39 import format_stage_user_prompt
from projets.train_vlm.recompense_rl import _auto_upright as auto_upright_mats
from projets.train_vlm.relais_gemma import ALIGN_PROMPT, DESIGN_PROMPT, PREFACE, _parse_winner

DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"
DEFAULT_CUDA_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_MLX_GEMMA = str(Path.home() / "brickbench_judge" / "model")
DEFAULT_CUDA_GEMMA = "google/gemma-4-31B-it"


# ---------------------------------------------------------------------------
# 1. Structures de données & helpers rendu 4 vues (ModernGL 3 ms + repli CPU)
# ---------------------------------------------------------------------------

@dataclass
class VisualCandidate:
    cand_id: str
    stage: int
    parent_id: str | None
    prompt_idx: int
    temperature: float
    seed: int
    path_txt: str
    n_parts: int
    valid: bool
    n_collisions: int
    gen_ms: float
    rollback_from: str | None = None
    mosaic_path: str | None = None
    progress_img_path: str | None = None
    gemma_wins: float = 0.0
    gemma_duels: int = 0
    stop_reason: str = "ok"

    @property
    def win_rate(self) -> float:
        return (self.gemma_wins / self.gemma_duels) if self.gemma_duels > 0 else 0.0


def build_horizontal_mosaic(views: list[Image.Image], tile: int = 384) -> Image.Image:
    n = max(1, len(views))
    canvas = Image.new("RGB", (tile * n, tile), (242, 245, 247))
    for i, im in enumerate(views):
        if im.size != (tile, tile):
            im = im.resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(im, (i * tile, 0))
    return canvas


class FastVisualRenderer:
    """Rendu 4 vues isométriques : ModernGL GPU (~3 ms) en priorité, repli CPU z-buffer garanti."""

    def __init__(self, size: int = 384):
        self.size = size
        self._mgl = None
        self._cat = None
        try:
            from projets.train_vlm.rendu_rapide import FastBrickRenderer
            r = FastBrickRenderer(size=size)
            r.__enter__()
            self._mgl = r
        except Exception:
            self._mgl = None

    def close(self) -> None:
        if self._mgl is not None:
            try:
                self._mgl.__exit__(None, None, None)
            except Exception:
                pass
            self._mgl = None

    def __enter__(self) -> "FastVisualRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _render_cpu_fallback(
        self,
        part_ids: list[int],
        colors: list[int],
        mats: np.ndarray,
        azimuths: tuple[float, ...],
    ) -> list[Image.Image]:
        import math
        from bricknet import collision as bn_col

        if self._cat is None:
            self._cat = bricknet.load_catalog()

        boxes: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = []
        for pid, col, m in zip(part_ids, colors, mats):
            try:
                lo, hi = bn_col._bounds(int(pid))
            except Exception:
                lo, hi = (-10.0, -12.0, -10.0), (10.0, 12.0, 10.0)
            corners = np.array([
                [lo[0], lo[1], lo[2], 1.0], [hi[0], lo[1], lo[2], 1.0],
                [lo[0], hi[1], lo[2], 1.0], [hi[0], hi[1], lo[2], 1.0],
                [lo[0], lo[1], hi[2], 1.0], [hi[0], lo[1], hi[2], 1.0],
                [lo[0], hi[1], hi[2], 1.0], [hi[0], hi[1], hi[2], 1.0],
            ], dtype=np.float64)
            w = (m @ corners.T).T[:, :3]
            rgb = (180, 180, 180)
            hex_c = self._cat.code_to_hex.get(int(col)) if hasattr(self._cat, "code_to_hex") else None
            if hex_c and len(hex_c.lstrip("#")) == 6:
                h = hex_c.lstrip("#")
                rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
            boxes.append((w.min(axis=0), w.max(axis=0), rgb))

        if not boxes:
            return [Image.new("RGB", (self.size, self.size), (242, 245, 247)) for _ in azimuths]

        all_pts = np.vstack([b[0] for b in boxes] + [b[1] for b in boxes])
        center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
        radius = max(float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0))) * 0.55, 20.0)
        elev = math.radians(28.0)

        views: list[Image.Image] = []
        for az_deg in azimuths:
            az = math.radians(az_deg)
            fwd = np.array([math.cos(elev) * math.sin(az), -math.sin(elev), math.cos(elev) * math.cos(az)])
            right = np.array([math.cos(az), 0.0, -math.sin(az)])
            up = np.cross(right, fwd)
            up /= max(np.linalg.norm(up), 1e-8)

            img = Image.new("RGB", (self.size, self.size), (242, 245, 247))
            draw = ImageDraw.Draw(img)
            order = sorted(range(len(boxes)), key=lambda i: float(np.dot(0.5 * (boxes[i][0] + boxes[i][1]) - center, fwd)))
            scale = (self.size * 0.42) / radius
            cx, cy = self.size * 0.5, self.size * 0.52
            for idx in order:
                lo, hi, rgb = boxes[idx]
                cs = np.array([
                    [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
                    [lo[0], hi[1], lo[2]], [hi[0], hi[1], lo[2]],
                    [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
                    [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]],
                ]) - center
                xs = cx + (cs @ right) * scale
                ys = cy - (cs @ up) * scale
                x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
                outline = tuple(max(0, c - 45) for c in rgb)
                draw.rectangle([x0, y0, x1, y1], fill=rgb, outline=outline, width=1)
            views.append(img)
        return views

    def render_path_mosaic(
        self,
        path_txt: str,
        out_path: Path,
        *,
        azimuths: tuple[float, ...] = (35.0, 125.0, 215.0, 305.0),
    ) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not path_txt.strip():
                raise ValueError("empty")
            res = bricknet.parse_sample(path_txt.strip() + "\n")
            g = bn_graph.tree_to_graph(res.tree)
            if len(g.part_ids) == 0:
                raise ValueError("0 parts")
            mats = auto_upright_mats(bn_graph.decode_graph(g))
            if self._mgl is not None:
                views = self._mgl.render_graph(g.part_ids, g.colors, mats, azimuths=azimuths)
            else:
                views = self._render_cpu_fallback(list(g.part_ids), list(g.colors), mats, azimuths)
        except Exception:
            views = [Image.new("RGB", (self.size, self.size), (242, 245, 247)) for _ in azimuths]
        mosaic = build_horizontal_mosaic(views, tile=self.size)
        mosaic.save(out_path)
        return out_path


def validate_and_repair_path(raw_text: str, *, prefix_text: str = "", max_parts: int = 120) -> tuple[str, int, bool, int]:
    """Passe un texte BrickNet (éventuellement précédé de `prefix_text`) dans `IncrementalBrickValidator`."""
    clean_raw = raw_text.split("</think>", 1)[1].strip() if "</think>" in raw_text else raw_text.strip()
    delta_lines = [ln.strip() for ln in clean_raw.splitlines() if ln.strip()]

    with IncrementalBrickValidator(max_identical_chain=6) as val:
        if prefix_text and prefix_text.strip():
            ok_p, _ = val.load_prefix(prefix_text)
            if not ok_p:
                return "", 0, False, 1
            idx = 0
        else:
            if not delta_lines:
                return "", 0, False, 0
            ok_r, _ = val.try_commit_root(delta_lines[0])
            if not ok_r:
                return "", 0, False, 0
            idx = 1

        while idx + 1 < len(delta_lines) and val.n_parts < max_parts:
            nl, el = delta_lines[idx], delta_lines[idx + 1]
            idx += 2
            part, _ = val.parse_node_line(nl)
            if part is None:
                break
            ok, reason = val.try_commit_step(nl, el, part=part)
            if not ok and reason in ("collision", "duplicate"):
                ok, _ = val.try_repair_edge(nl, el, part)
            if not ok:
                break

        out_txt = val.path_text
        if val.n_parts < 2:
            return out_txt, val.n_parts, False, 0

    n_act, inv, colls = bricknet.score_text(out_txt, collision=True)
    is_valid = (n_act >= 2) and (inv is None) and (len(colls) == 0)
    return out_txt, int(n_act), bool(is_valid), int(len(colls))


def format_standard_user_prompt(prompt: str, has_image: bool = False) -> str:
    if has_image:
        return (
            "Build a LEGO model matching this reference image and description. Output the BrickNet connector graph.\n"
            f"Description: {prompt}"
        )
    return (
        "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
        f"Description: {prompt}"
    )


# ---------------------------------------------------------------------------
# 2. Arbitrage Visuel Officiel Gemma 4 31B (Bidirectionnel DESIGN + ALIGN)
# ---------------------------------------------------------------------------

def run_gemma_tournament(
    prompt: str,
    candidates: list[VisualCandidate],
    duel_fn: Callable[[str, VisualCandidate, VisualCandidate], tuple[float, float, list[dict[str, Any]]]],
    *,
    mode: str = "auto",
) -> tuple[list[VisualCandidate], list[dict[str, Any]]]:
    """Arbitre une liste de candidats visuels avec Gemma 4 31B (zéro biais de position).

    - `round-robin` (automatique si `len <= 4`) : chaque paire s'affronte en bidirectionnel
      DESIGN + ALIGN -> classement exact du #1 ET du #2 (crucial pour `beam_width=2`).
    - `bracket` (automatique si `len > 4`) : élimination directe + petite finale pour le #2,
      puis classement par taux de victoire Gemma puis nombre de victoires.
    """
    valid_cands = [c for c in candidates if c.valid and c.n_parts >= 2 and c.mosaic_path]
    if not valid_cands:
        return list(candidates), []
    if len(valid_cands) == 1:
        return valid_cands, []

    # Dédupliquer sur le graphe exact avant arbitrage (0 appel gaspillé sur des clones,
    # tout en propageant le score exact aux clones dans le classement final !)
    uniq: list[VisualCandidate] = []
    canon_by_path: dict[str, str] = {}
    clones_of: dict[str, list[VisualCandidate]] = {}
    for c in valid_cands:
        key = c.path_txt.strip()
        if key not in canon_by_path:
            canon_by_path[key] = c.cand_id
            clones_of[c.cand_id] = []
            uniq.append(c)
        else:
            clones_of[canon_by_path[key]].append(c)
    if len(uniq) == 1:
        only = [uniq[0]] + clones_of[uniq[0].cand_id]
        return only, []

    eff_mode = ("round-robin" if len(uniq) <= 4 else "bracket") if mode == "auto" else mode
    all_logs: list[dict[str, Any]] = []
    wins: dict[str, float] = {c.cand_id: 0.0 for c in uniq}
    duels: dict[str, int] = {c.cand_id: 0 for c in uniq}

    def _play(a: VisualCandidate, b: VisualCandidate) -> VisualCandidate:
        sa, sb, rows = duel_fn(prompt, a, b)
        wins[a.cand_id] += sa
        wins[b.cand_id] += sb
        duels[a.cand_id] += 4
        duels[b.cand_id] += 4
        all_logs.extend(rows)
        if sa > sb:
            return a
        if sb > sa:
            return b
        # Égalité parfaite 2-2 : léger avantage au modèle le plus riche (plus de pièces valides)
        return a if a.n_parts >= b.n_parts else b

    if eff_mode == "round-robin":
        for a, b in combinations(uniq, 2):
            _play(a, b)
        ranked = sorted(
            uniq,
            key=lambda c: (wins[c.cand_id] / max(duels[c.cand_id], 1), wins[c.cand_id], c.n_parts),
            reverse=True,
        )
    else:
        pool = list(uniq)
        eliminated_order: list[VisualCandidate] = []
        while len(pool) > 1:
            nxt: list[VisualCandidate] = []
            round_losers: list[VisualCandidate] = []
            for i in range(0, len(pool), 2):
                if i + 1 < len(pool):
                    w = _play(pool[i], pool[i + 1])
                    l = pool[i + 1] if w is pool[i] else pool[i]
                    nxt.append(w)
                    round_losers.append(l)
                else:
                    nxt.append(pool[i])
            eliminated_order = round_losers + eliminated_order
            pool = nxt
        champ = pool[0]
        rest = sorted(
            [c for c in uniq if c is not champ],
            key=lambda c: (
                -eliminated_order.index(c) if c in eliminated_order else -999,
                wins[c.cand_id] / max(duels[c.cand_id], 1),
                c.n_parts,
            ),
            reverse=True,
        )
        ranked = [champ] + rest

    expanded_ranked: list[VisualCandidate] = []
    for c in ranked:
        c.gemma_wins = round(wins[c.cand_id], 2)
        c.gemma_duels = int(duels[c.cand_id])
        expanded_ranked.append(c)
        for cl in clones_of.get(c.cand_id, []):
            cl.gemma_wins = c.gemma_wins
            cl.gemma_duels = c.gemma_duels
            expanded_ranked.append(cl)
    return expanded_ranked, all_logs


def _run_gemma_mlx_batch_worker(jobs_json: Path, out_json: Path, gemma_dir: Path) -> None:
    """Sous-processus isolé MLX : charge Gemma 4 31B 1 seule fois pour arbitrer TOUS les tournois d'un lot."""
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    jobs = json.loads(jobs_json.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    model, processor = load(str(gemma_dir))
    config = load_config(str(gemma_dir))

    def duel_mlx(prompt: str, a: VisualCandidate, b: VisualCandidate) -> tuple[float, float, list[dict[str, Any]]]:
        sa, sb = 0.0, 0.0
        rows: list[dict[str, Any]] = []
        for q_name, q_tpl in (("design", DESIGN_PROMPT), ("align", ALIGN_PROMPT)):
            body = PREFACE + q_tpl.format(views=4, prompt=prompt)
            for first, second in ((a, b), (b, a)):
                formatted = apply_chat_template(processor, config, body, num_images=2)
                tc = time.perf_counter()
                out = generate(
                    model, processor, formatted,
                    image=[first.mosaic_path, second.mosaic_path],
                    max_tokens=16, temperature=0.0, verbose=False,
                )
                raw = out.text if hasattr(out, "text") else str(out)
                side = _parse_winner(raw)
                winner_id = first.cand_id if side == "A" else (second.cand_id if side == "B" else None)
                if winner_id == a.cand_id:
                    sa += 1.0
                elif winner_id == b.cand_id:
                    sb += 1.0
                else:
                    sa += 0.5
                    sb += 0.5
                rows.append({
                    "q": q_name, "first": first.cand_id, "second": second.cand_id,
                    "raw": raw.strip(), "winner": winner_id, "s": round(time.perf_counter() - tc, 2),
                })
        return sa, sb, rows

    results: dict[str, Any] = {}
    for job in jobs:
        cands = [VisualCandidate(**c) for c in job["candidates"]]
        ranked, logs = run_gemma_tournament(job["prompt"], cands, duel_mlx, mode=job.get("mode", "auto"))
        results[job["job_id"]] = {
            "ranked_ids": [c.cand_id for c in ranked],
            "wins": {c.cand_id: c.gemma_wins for c in ranked},
            "duels": {c.cand_id: c.gemma_duels for c in ranked},
            "log": logs,
        }
        print(
            f"  [Gemma-4-31B MLX] job={job['job_id']} | #1={ranked[0].cand_id if ranked else 'none'} "
            f"({ranked[0].gemma_wins}/{ranked[0].gemma_duels})" if ranked else f"  [Gemma-4-31B MLX] job={job['job_id']} empty",
            flush=True,
        )

    out_json.write_text(
        json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "results": results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def judge_batch_mlx_isolated(
    jobs: list[dict[str, Any]],
    gemma_dir: Path,
    work_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Lance le worker Gemma 4 31B MLX dans un sous-processus isolé (plafond 36 Go RAM garanti)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs_json = work_dir / f"gemma_jobs_{tag}.json"
    out_json = work_dir / f"gemma_out_{tag}.json"
    jobs_json.write_text(json.dumps(jobs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cmd = [
        sys.executable, "-u", "-m", "projets.train_vlm.moteur_v2_visuel",
        "_judge-mlx-worker",
        "--jobs-json", str(jobs_json),
        "--out-json", str(out_json),
        "--gemma-model", str(gemma_dir),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def judge_batch_cuda(
    jobs: list[dict[str, Any]],
    gemma_model_id: str,
    *,
    judge_4bit: bool = True,
) -> dict[str, Any]:
    """Charge `google/gemma-4-31B-it` sur A100 CUDA 1 seule fois et arbitre tout le lot."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(gemma_model_id)
    load_kw: dict[str, Any] = {"device_map": "auto", "dtype": torch.bfloat16}
    if judge_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForImageTextToText.from_pretrained(gemma_model_id, **load_kw)
    model.eval()

    def duel_cuda(prompt: str, a: VisualCandidate, b: VisualCandidate) -> tuple[float, float, list[dict[str, Any]]]:
        sa, sb = 0.0, 0.0
        rows: list[dict[str, Any]] = []
        im_a = Image.open(a.mosaic_path).convert("RGB")
        im_b = Image.open(b.mosaic_path).convert("RGB")
        for q_name, q_tpl in (("design", DESIGN_PROMPT), ("align", ALIGN_PROMPT)):
            body = PREFACE + q_tpl.format(views=4, prompt=prompt)
            for (c1, i1), (c2, i2) in (((a, im_a), (b, im_b)), ((b, im_b), (a, im_a))):
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": i1},
                        {"type": "image", "image": i2},
                        {"type": "text", "text": body},
                    ],
                }]
                tc = time.perf_counter()
                inputs = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
                ).to(model.device)
                in_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    gen = model.generate(**inputs, max_new_tokens=16, do_sample=False)
                raw = processor.decode(gen[0][in_len:], skip_special_tokens=True)
                side = _parse_winner(raw)
                winner_id = c1.cand_id if side == "A" else (c2.cand_id if side == "B" else None)
                if winner_id == a.cand_id:
                    sa += 1.0
                elif winner_id == b.cand_id:
                    sb += 1.0
                else:
                    sa += 0.5
                    sb += 0.5
                rows.append({
                    "q": q_name, "first": c1.cand_id, "second": c2.cand_id,
                    "raw": raw.strip(), "winner": winner_id, "s": round(time.perf_counter() - tc, 2),
                })
        return sa, sb, rows

    results: dict[str, Any] = {}
    try:
        for job in jobs:
            cands = [VisualCandidate(**c) for c in job["candidates"]]
            ranked, logs = run_gemma_tournament(job["prompt"], cands, duel_cuda, mode=job.get("mode", "auto"))
            results[job["job_id"]] = {
                "ranked_ids": [c.cand_id for c in ranked],
                "wins": {c.cand_id: c.gemma_wins for c in ranked},
                "duels": {c.cand_id: c.gemma_duels for c in ranked},
                "log": logs,
            }
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"elapsed_s": round(time.perf_counter() - t0, 2), "results": results}


# ---------------------------------------------------------------------------
# 3. Générateurs par phases (MLX contraint O(1) rollback & CUDA BF16 batché)
# ---------------------------------------------------------------------------

def generate_requests_mlx(
    requests: list[dict[str, Any]],
    *,
    model_id: str,
    adapter_dir: Path | None,
    renderer: FastVisualRenderer,
    work_dir: Path,
    constrained: bool = True,
) -> list[VisualCandidate]:
    """Charge le VLM MLX 1 seule fois, exécute toutes les requêtes (début ou continuation), puis libère."""
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, load
    from projets.train_vlm.decodeur_contraint import generate_constrained

    adapter_arg = str(adapter_dir) if (adapter_dir and (adapter_dir / "adapters.safetensors").exists()) else None
    t_load = time.perf_counter()
    model, proc = load(model_id, adapter_path=adapter_arg)
    print(f"  [MLX Gen] modèle chargé en {time.perf_counter() - t_load:.1f}s ({len(requests)} générations)", flush=True)

    out: list[VisualCandidate] = []
    try:
        for req in requests:
            prompt = req["prompt"]
            prefix_txt = req.get("prefix_txt", "")
            continuation = req.get("continuation", "prefix")
            image_path = req.get("image_path")
            max_parts = int(req.get("max_parts", 120))
            max_tokens = int(req.get("max_tokens", 2000))
            temp = float(req["temperature"])
            seed = int(req["seed"])

            if prefix_txt and continuation == "multiturn":
                stage_info = {
                    "stage_idx": int(req["stage"]) - 1,
                    "n_stages": int(req.get("n_stages", 3)),
                    "prev_parts": int(req.get("prev_parts", 0)),
                    "target_parts": max_parts,
                    "total_parts": int(req.get("total_parts", max_parts)),
                    "prefix_text": prefix_txt,
                }
                user_txt = format_stage_user_prompt(prompt, stage_info, has_progress_image=bool(image_path))
                append_prefix = False
            else:
                user_txt = format_standard_user_prompt(prompt, has_image=bool(image_path))
                append_prefix = True

            chat_prompt = apply_chat_template(
                proc, model.config, user_txt,
                num_images=1 if image_path else 0,
                enable_thinking=False,
            )
            path_txt, st = generate_constrained(
                model, proc, chat_prompt,
                image=str(image_path) if image_path else None,
                max_parts=max_parts,
                max_tokens=max_tokens,
                temperature=temp,
                constrained=constrained,
                prefix_text=prefix_txt if prefix_txt else None,
                append_prefix_to_prompt=append_prefix,
                seed=seed,
            )

            clean_txt, n_parts, valid, n_colls = validate_and_repair_path(path_txt, max_parts=max_parts)
            mos_path = work_dir / f"{req['cand_id']}_mosaic.png"
            renderer.render_path_mosaic(clean_txt, mos_path)
            cand = VisualCandidate(
                cand_id=req["cand_id"],
                stage=int(req["stage"]),
                parent_id=req.get("parent_id"),
                prompt_idx=int(req["prompt_idx"]),
                temperature=temp,
                seed=seed,
                path_txt=clean_txt,
                n_parts=n_parts,
                valid=valid,
                n_collisions=n_colls,
                gen_ms=round(st.total_ms, 1),
                mosaic_path=str(mos_path),
                stop_reason=st.stop_reason,
            )
            out.append(cand)
            print(
                f"    [{cand.cand_id}] T={temp:.2f} | {cand.n_parts:3d}p | valid={cand.valid} | "
                f"{cand.gen_ms/1000:.1f}s ({cand.stop_reason})",
                flush=True,
            )
    finally:
        del model, proc
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    return out


def generate_requests_cuda(
    requests: list[dict[str, Any]],
    *,
    model_id: str,
    adapter_dir: Path | None,
    renderer: FastVisualRenderer,
    work_dir: Path,
    batch_size: int = 4,
) -> list[VisualCandidate]:
    """Charge Qwen3.5 BF16 + LoRA sur A100 CUDA 1 fois, génère par lots GPU, valide 0 collision, puis libère."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    base = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(base, str(adapter_dir))
    else:
        model = base
    model.eval()
    print(f"  [CUDA Gen] Qwen BF16 chargé en {time.perf_counter() - t_load:.1f}s ({len(requests)} générations)", flush=True)

    out: list[VisualCandidate] = []
    try:
        for req in requests:
            prompt = req["prompt"]
            prefix_txt = req.get("prefix_txt", "")
            continuation = req.get("continuation", "prefix")
            image_path = req.get("image_path")
            max_parts = int(req.get("max_parts", 120))
            max_tokens = int(req.get("max_tokens", 1600))
            temp = float(req["temperature"])
            seed = int(req["seed"])

            if prefix_txt and continuation == "multiturn":
                stage_info = {
                    "stage_idx": int(req["stage"]) - 1,
                    "n_stages": int(req.get("n_stages", 3)),
                    "prev_parts": int(req.get("prev_parts", 0)),
                    "target_parts": max_parts,
                    "total_parts": int(req.get("total_parts", max_parts)),
                    "prefix_text": prefix_txt,
                }
                user_txt = format_stage_user_prompt(prompt, stage_info, has_progress_image=bool(image_path))
                force_prefix = ""
            else:
                user_txt = format_standard_user_prompt(prompt, has_image=bool(image_path))
                force_prefix = ("\n".join(l.strip() for l in prefix_txt.splitlines() if l.strip()) + "\n") if prefix_txt else ""

            content: list[dict[str, Any]] = []
            if image_path and Path(image_path).exists():
                content.append({"type": "image", "image": Image.open(image_path).convert("RGB")})
            content.append({"type": "text", "text": user_txt})
            messages = [{"role": "user", "content": content}]
            text_prompt = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
            if force_prefix:
                text_prompt = text_prompt + force_prefix

            torch.manual_seed(seed)
            t0 = time.perf_counter()
            imgs = [c["image"] for c in content if c["type"] == "image"]
            inputs = processor(text=[text_prompt], images=imgs if imgs else None, return_tensors="pt").to(model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temp > 0.05,
                    temperature=max(temp, 0.05),
                    top_p=0.95,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            gen_txt = processor.decode(gen_ids[0][in_len:], skip_special_tokens=True)
            gen_ms = (time.perf_counter() - t0) * 1000.0

            clean_txt, n_parts, valid, n_colls = validate_and_repair_path(
                gen_txt, prefix_text=prefix_txt, max_parts=max_parts
            )
            mos_path = work_dir / f"{req['cand_id']}_mosaic.png"
            renderer.render_path_mosaic(clean_txt, mos_path)
            cand = VisualCandidate(
                cand_id=req["cand_id"],
                stage=int(req["stage"]),
                parent_id=req.get("parent_id"),
                prompt_idx=int(req["prompt_idx"]),
                temperature=temp,
                seed=seed,
                path_txt=clean_txt,
                n_parts=n_parts,
                valid=valid,
                n_collisions=n_colls,
                gen_ms=round(gen_ms, 1),
                mosaic_path=str(mos_path),
                stop_reason="cuda_validated",
            )
            out.append(cand)
            print(
                f"    [{cand.cand_id}] T={temp:.2f} | {cand.n_parts:3d}p | valid={cand.valid} | {cand.gen_ms/1000:.1f}s",
                flush=True,
            )
    finally:
        del model, base, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# 4. Orchestration Phase-Batched : Best-of-N (#35), Visual Beam (#39), Compare A/B/C
# ---------------------------------------------------------------------------

def _apply_judge_scores(
    cands: list[VisualCandidate],
    job_res: dict[str, Any] | None,
) -> list[VisualCandidate]:
    if not job_res or not job_res.get("ranked_ids"):
        return sorted(cands, key=lambda c: (c.valid, c.n_parts), reverse=True)
    by_id = {c.cand_id: c for c in cands}
    wins = job_res.get("wins", {})
    duels = job_res.get("duels", {})
    ranked: list[VisualCandidate] = []
    for cid in job_res["ranked_ids"]:
        if cid in by_id:
            c = by_id[cid]
            c.gemma_wins = float(wins.get(cid, 0.0))
            c.gemma_duels = int(duels.get(cid, 0))
            ranked.append(c)
    for c in cands:
        if c not in ranked:
            ranked.append(c)
    return ranked


def render_comparison_sheet(
    rows: list[dict[str, Any]],
    out_path: Path,
    tile: int = 240,
) -> Path:
    """Crée une planche visuelle comparative : 1 ligne par prompt, colonnes One-Shot / Best-of-N / Visual Beam."""
    cols = ["oneshot", "best_of_n", "visual_beam"]
    col_labels = ["One-Shot (N=1)", "Best-of-N (Gemma-4-31B)", "Visual Beam 3-Stage (Gemma-4-31B)"]
    hdr_h = 46
    row_lbl_h = 34
    cell_w = tile * 2  # 2 vues clés (35° et 215°) extraites de la mosaïque 4 vues pour lisibilité maximale
    cell_h = tile
    pad = 14
    W = pad + len(cols) * (cell_w + pad)
    H = hdr_h + len(rows) * (row_lbl_h + cell_h + pad) + pad

    sheet = Image.new("RGB", (W, H), (248, 247, 244))
    draw = ImageDraw.Draw(sheet)

    for ci, lbl in enumerate(col_labels):
        x = pad + ci * (cell_w + pad)
        draw.rectangle([x, 8, x + cell_w, hdr_h - 6], fill=(24, 24, 28))
        draw.text((x + 12, 16), lbl, fill=(250, 248, 245))

    for ri, row in enumerate(rows):
        y_lbl = hdr_h + ri * (row_lbl_h + cell_h + pad)
        prompt_short = row["prompt"][:95] + ("…" if len(row["prompt"]) > 95 else "")
        winner = row.get("overall_winner", "")
        draw.text((pad, y_lbl + 8), f"[{ri+1}] {prompt_short}   |   Gagnant Gemma-4-31B: {winner}", fill=(20, 20, 25))
        y_img = y_lbl + row_lbl_h
        for ci, key in enumerate(cols):
            x = pad + ci * (cell_w + pad)
            item = row["methods"].get(key)
            is_win = (winner == key)
            border_col = (22, 163, 74) if is_win else (210, 208, 202)
            draw.rectangle([x - 2, y_img - 2, x + cell_w + 2, y_img + cell_h + 2], outline=border_col, width=4 if is_win else 1)
            if item and item.get("mosaic_path") and Path(item["mosaic_path"]).exists():
                mos = Image.open(item["mosaic_path"]).convert("RGB")
                mw, mh = mos.size
                q = mw // 4
                # Vue 0 (35°) + Vue 2 (215°)
                v0 = mos.crop((0, 0, q, mh)).resize((tile, tile), Image.Resampling.LANCZOS)
                v2 = mos.crop((2 * q, 0, 3 * q, mh)).resize((tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(v0, (x, y_img))
                sheet.paste(v2, (x + tile, y_img))
                badge = f"{item['n_parts']}p | {item.get('gemma_h2h', '')}".strip(" |")
                draw.rectangle([x + 4, y_img + cell_h - 24, x + 220, y_img + cell_h - 4], fill=(20, 20, 24))
                draw.text((x + 10, y_img + cell_h - 20), badge, fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def render_stages_progression(
    stages_champs: list[VisualCandidate],
    out_path: Path,
    tile: int = 240,
) -> Path:
    """Rend une bande d'évolution Stage 1 -> Stage 2 -> Stage 3 d'un Visual Beam Search."""
    n = max(1, len(stages_champs))
    cell_w = tile * 2
    hdr = 34
    pad = 12
    img = Image.new("RGB", (pad + n * (cell_w + pad), hdr + tile + pad), (248, 247, 244))
    draw = ImageDraw.Draw(img)
    for i, c in enumerate(stages_champs):
        x = pad + i * (cell_w + pad)
        rb = " [ROLLBACK]" if c.rollback_from else ""
        draw.text((x + 4, 8), f"Stage {i+1}: {c.n_parts}p{rb}", fill=(20, 20, 25))
        if c.mosaic_path and Path(c.mosaic_path).exists():
            mos = Image.open(c.mosaic_path).convert("RGB")
            mw, mh = mos.size
            q = mw // 4
            v0 = mos.crop((0, 0, q, mh)).resize((tile, tile), Image.Resampling.LANCZOS)
            v2 = mos.crop((2 * q, 0, 3 * q, mh)).resize((tile, tile), Image.Resampling.LANCZOS)
            img.paste(v0, (x, hdr))
            img.paste(v2, (x + tile, hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def run_visual_beam_batch(
    prompts: list[str],
    *,
    gen_fn: Callable[[list[dict[str, Any]]], list[VisualCandidate]],
    judge_fn: Callable[[list[dict[str, Any]], str], dict[str, Any]],
    renderer: FastVisualRenderer,
    work_dir: Path,
    n_stages: int = 3,
    chunk_parts: int = 35,
    init_branches: int = 4,
    beam_width: int = 2,
    branch_factor: int = 2,
    continuation: str = "prefix",
    seed: int = 100,
) -> tuple[list[VisualCandidate], list[list[VisualCandidate]], list[dict[str, Any]]]:
    """Exécute le Visual Beam Search multi-tours (phase-batched) avec Rollback Visuel Gemma-4-31B.

    Retourne `(champions_par_prompt, historique_stages_par_prompt, trace_globale)`.
    """
    n_p = len(prompts)
    beams: list[list[VisualCandidate]] = [[] for _ in range(n_p)]
    stage_champs: list[list[VisualCandidate]] = [[] for _ in range(n_p)]
    traces: list[dict[str, Any]] = []
    temps = (0.55, 0.72, 0.85, 0.65, 0.90, 0.50)

    for s_idx in range(n_stages):
        stage_num = s_idx + 1
        target_parts = stage_num * chunk_parts
        print(f"\n=== VISUAL BEAM — Stage {stage_num}/{n_stages} (cible ~{target_parts}p) ===", flush=True)

        # 1. Préparer toutes les requêtes de génération pour ce stage
        reqs: list[dict[str, Any]] = []
        parent_carryovers: dict[int, list[VisualCandidate]] = {pi: [] for pi in range(n_p)}

        for pi, prompt in enumerate(prompts):
            if s_idx == 0:
                for bi in range(init_branches):
                    reqs.append({
                        "cand_id": f"p{pi}_s{stage_num}_b{bi}",
                        "stage": stage_num,
                        "n_stages": n_stages,
                        "parent_id": None,
                        "prompt_idx": pi,
                        "prompt": prompt,
                        "prefix_txt": "",
                        "continuation": continuation,
                        "max_parts": target_parts,
                        "max_tokens": chunk_parts * 24,
                        "temperature": temps[bi % len(temps)],
                        "seed": seed + pi * 1000 + stage_num * 100 + bi * 17,
                    })
            else:
                for p_rank, parent in enumerate(beams[pi]):
                    # Garde le snapshot propre de l'étape précédente en lice (Rollback Visuel Automatique !)
                    carry = VisualCandidate(
                        cand_id=f"p{pi}_s{stage_num}_keep_{parent.cand_id}",
                        stage=stage_num,
                        parent_id=parent.cand_id,
                        prompt_idx=pi,
                        temperature=parent.temperature,
                        seed=parent.seed,
                        path_txt=parent.path_txt,
                        n_parts=parent.n_parts,
                        valid=parent.valid,
                        n_collisions=parent.n_collisions,
                        gen_ms=0.0,
                        rollback_from=parent.cand_id,
                        mosaic_path=parent.mosaic_path,
                        stop_reason="rollback_candidate",
                    )
                    parent_carryovers[pi].append(carry)

                    # Si le parent s'était déjà terminé sur un vrai EOS avant le plafond de l'étape précédente, inutile de le forcer
                    prev_target = s_idx * chunk_parts
                    if parent.stop_reason == "eos" and parent.n_parts < prev_target:
                        continue

                    prog_img = None
                    if continuation == "multiturn":
                        prog_path = work_dir / f"prog_p{pi}_s{stage_num}_{parent.cand_id}.png"
                        renderer.render_path_mosaic(parent.path_txt, prog_path, azimuths=(35.0, 215.0))
                        prog_img = str(prog_path)

                    for bi in range(branch_factor):
                        reqs.append({
                            "cand_id": f"p{pi}_s{stage_num}_r{p_rank}_b{bi}",
                            "stage": stage_num,
                            "n_stages": n_stages,
                            "parent_id": parent.cand_id,
                            "prompt_idx": pi,
                            "prompt": prompt,
                            "prefix_txt": parent.path_txt,
                            "prev_parts": parent.n_parts,
                            "total_parts": n_stages * chunk_parts,
                            "continuation": continuation,
                            "image_path": prog_img,
                            "max_parts": target_parts,
                            "max_tokens": chunk_parts * 26,
                            "temperature": temps[(p_rank * 2 + bi) % len(temps)],
                            "seed": seed + pi * 1000 + stage_num * 100 + p_rank * 31 + bi * 13,
                        })

        # 2. Exécuter toutes les générations du stage en 1 chargement Qwen
        generated = gen_fn(reqs) if reqs else []
        by_prompt: dict[int, list[VisualCandidate]] = {pi: list(parent_carryovers[pi]) for pi in range(n_p)}
        for c in generated:
            by_prompt[c.prompt_idx].append(c)

        # 3. Arbitrer tous les prompts du stage en 1 chargement Gemma 4 31B !
        jobs = []
        for pi, prompt in enumerate(prompts):
            pool = [c for c in by_prompt[pi] if c.valid and c.n_parts >= 2 and c.mosaic_path]
            if len(pool) >= 2:
                jobs.append({
                    "job_id": f"beam_p{pi}_s{stage_num}",
                    "prompt": prompt,
                    "mode": "round-robin" if len(pool) <= 4 else "bracket",
                    "candidates": [asdict(c) for c in pool],
                })

        judge_out = judge_fn(jobs, f"beam_s{stage_num}") if jobs else {"results": {}}
        jres = judge_out.get("results", {})

        rollbacks_this_stage = 0
        for pi in range(n_p):
            ranked = _apply_judge_scores(by_prompt[pi], jres.get(f"beam_p{pi}_s{stage_num}"))
            beams[pi] = ranked[:beam_width]
            if beams[pi]:
                stage_champs[pi].append(beams[pi][0])
                if beams[pi][0].rollback_from:
                    rollbacks_this_stage += 1

        traces.append({
            "stage": stage_num,
            "target_parts": target_parts,
            "n_generated": len(generated),
            "rollbacks_chosen_by_gemma": rollbacks_this_stage,
            "judge_elapsed_s": judge_out.get("elapsed_s", 0.0),
        })

    champions = [b[0] for b in beams if b]
    return champions, stage_champs, traces


# ---------------------------------------------------------------------------
# 5. Sous-commandes CLI : generate | compare | _judge-mlx-worker
# ---------------------------------------------------------------------------

def _make_dry_gen_fn(renderer: FastVisualRenderer, work_dir: Path) -> Callable[[list[dict[str, Any]]], list[VisualCandidate]]:
    """Générateur synthétique 100 % valide (0 GPU) pour valider toute la mécanique bout-en-bout."""
    base_1 = (
        "a plate 4x4 | blue\n"
        "b brick 1x2 | white\n"
        "a stud stud a hole a 0\n"
        "c slope brick 45 2x2 | red\n"
        "a stud stud g hole a 0\n"
    )
    ext_good = (
        "d tile 2x2 with groove | yellow\n"
        "a stud stud i hole a 0\n"
        "e brick 1x1 | black\n"
        "b stud stud a hole a 0\n"
    )

    def _gen(reqs: list[dict[str, Any]]) -> list[VisualCandidate]:
        out: list[VisualCandidate] = []
        for idx, r in enumerate(reqs):
            pref = r.get("prefix_txt", "")
            raw = ext_good if (pref and idx % 2 == 0) else ("bad_part | pink\ninvalid\n" if pref else base_1)
            clean_txt, n_parts, valid, n_colls = validate_and_repair_path(raw, prefix_text=pref, max_parts=int(r.get("max_parts", 120)))
            mos = work_dir / f"{r['cand_id']}_mosaic.png"
            renderer.render_path_mosaic(clean_txt, mos)
            out.append(VisualCandidate(
                cand_id=r["cand_id"], stage=int(r["stage"]), parent_id=r.get("parent_id"),
                prompt_idx=int(r["prompt_idx"]), temperature=float(r["temperature"]), seed=int(r["seed"]),
                path_txt=clean_txt, n_parts=n_parts, valid=valid, n_collisions=n_colls,
                gen_ms=12.5, mosaic_path=str(mos), stop_reason="dry_run",
            ))
        return out

    return _gen


def _make_dry_judge_fn() -> Callable[[list[dict[str, Any]], str], dict[str, Any]]:
    def _judge(jobs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
        results = {}
        for job in jobs:
            cands = [VisualCandidate(**c) for c in job["candidates"]]
            ranked = sorted(cands, key=lambda c: (c.valid, c.n_parts, not bool(c.rollback_from)), reverse=True)
            results[job["job_id"]] = {
                "ranked_ids": [c.cand_id for c in ranked],
                "wins": {c.cand_id: float(len(ranked) - i) for i, c in enumerate(ranked)},
                "duels": {c.cand_id: max(4, (len(ranked) - 1) * 4) for c in ranked},
                "log": [],
            }
        return {"elapsed_s": 0.01, "results": results}

    return _judge


def _build_backends(args: argparse.Namespace, renderer: FastVisualRenderer, work_dir: Path):
    if getattr(args, "dry_run", False):
        return _make_dry_gen_fn(renderer, work_dir), _make_dry_judge_fn()

    if args.backend == "mlx":
        model_id = args.model or DEFAULT_MLX_MODEL
        gemma_dir = Path(args.gemma_model or DEFAULT_MLX_GEMMA)

        def gen_fn(reqs: list[dict[str, Any]]) -> list[VisualCandidate]:
            return generate_requests_mlx(
                reqs, model_id=model_id, adapter_dir=args.adapter,
                renderer=renderer, work_dir=work_dir, constrained=not args.unconstrained,
            )

        def judge_fn(jobs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
            return judge_batch_mlx_isolated(jobs, gemma_dir=gemma_dir, work_dir=work_dir, tag=tag)

        return gen_fn, judge_fn

    # CUDA backend (RunPod A100 80 Go)
    model_id = args.model or DEFAULT_CUDA_MODEL
    gemma_id = args.gemma_model or DEFAULT_CUDA_GEMMA

    def gen_fn(reqs: list[dict[str, Any]]) -> list[VisualCandidate]:
        return generate_requests_cuda(
            reqs, model_id=model_id, adapter_dir=args.adapter,
            renderer=renderer, work_dir=work_dir,
        )

    def judge_fn(jobs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
        return judge_batch_cuda(jobs, gemma_model_id=gemma_id, judge_4bit=args.judge_4bit)

    return gen_fn, judge_fn


def _cmd_generate(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    t0 = time.perf_counter()

    with FastVisualRenderer(size=args.tile) as renderer:
        gen_fn, judge_fn = _build_backends(args, renderer, work_dir)
        prompts = [args.prompt]

        if args.mode == "oneshot":
            reqs = [{
                "cand_id": "oneshot_0", "stage": 1, "parent_id": None, "prompt_idx": 0,
                "prompt": args.prompt, "prefix_txt": "", "max_parts": args.max_parts,
                "max_tokens": args.max_tokens, "temperature": 0.55, "seed": args.seed,
            }]
            cands = gen_fn(reqs)
            champ = cands[0]
            extra = {"mode": "oneshot", "n_candidates": 1}
        elif args.mode == "best-of-n":
            reqs = [{
                "cand_id": f"bon_{i:02d}", "stage": 1, "parent_id": None, "prompt_idx": 0,
                "prompt": args.prompt, "prefix_txt": "", "max_parts": args.max_parts,
                "max_tokens": args.max_tokens, "temperature": temperature_for_index(i),
                "seed": args.seed + i * 37,
            } for i in range(args.n_candidates)]
            cands = gen_fn(reqs)
            j_out = judge_fn([{
                "job_id": "bon_p0", "prompt": args.prompt, "mode": "auto",
                "candidates": [asdict(c) for c in cands if c.valid],
            }], "bon")
            ranked = _apply_judge_scores(cands, j_out["results"].get("bon_p0"))
            champ = ranked[0]
            extra = {
                "mode": "best-of-n",
                "n_candidates": args.n_candidates,
                "judge_elapsed_s": j_out.get("elapsed_s", 0.0),
                "ranking": [{"cand_id": c.cand_id, "parts": c.n_parts, "wins": c.gemma_wins, "duels": c.gemma_duels} for c in ranked],
            }
        else:
            champs, stage_hist, traces = run_visual_beam_batch(
                prompts, gen_fn=gen_fn, judge_fn=judge_fn, renderer=renderer, work_dir=work_dir,
                n_stages=args.stages, chunk_parts=args.chunk_parts, init_branches=args.init_branches,
                beam_width=args.beam_width, branch_factor=args.branch_factor,
                continuation=args.continuation, seed=args.seed,
            )
            champ = champs[0]
            render_stages_progression(stage_hist[0], out_dir / "stages_progression.png")
            extra = {"mode": "visual-beam", "continuation": args.continuation, "traces": traces}

        best_dir = out_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        (best_dir / "path.txt").write_text(champ.path_txt, encoding="utf-8")
        ldr = export_bricknet_to_ldr(champ.path_txt, best_dir / "model.ldr", title=args.prompt[:80])
        renderer.render_path_mosaic(champ.path_txt, best_dir / "mosaic.png")

    elapsed_s = time.perf_counter() - t0
    rep = {
        "prompt": args.prompt,
        "backend": args.backend,
        "champion": asdict(champ),
        "ldr": ldr,
        "cost": compute_cost_breakdown(elapsed_s),
        **extra,
    }
    (best_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n✅ V2 ({args.mode}) terminé en {elapsed_s:.1f}s : {champ.n_parts}p | {best_dir / 'mosaic.png'}", flush=True)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Compare A/B/C en vrai : One-Shot (N=1) vs Best-of-N (Gemma-4-31B) vs Visual Beam 3-Stage (Gemma-4-31B)."""
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    t0 = time.perf_counter()

    raw_prompts = json.loads(args.prompts_file.read_text(encoding="utf-8"))
    prompts = [p["prompt"] if isinstance(p, dict) else str(p) for p in raw_prompts]
    print(f"=== BENCHMARK V2 A/B/C ({len(prompts)} prompts, N={args.n_candidates}, Beam={args.stages}x{args.chunk_parts}p) ===", flush=True)

    with FastVisualRenderer(size=args.tile) as renderer:
        gen_fn, judge_fn = _build_backends(args, renderer, work_dir)

        # PHASE 1 : Générer Best-of-N pour tous les prompts (le candidat #0 = One-Shot exact !)
        bon_reqs: list[dict[str, Any]] = []
        for pi, prompt in enumerate(prompts):
            for i in range(args.n_candidates):
                bon_reqs.append({
                    "cand_id": f"p{pi}_bon_{i:02d}", "stage": 1, "parent_id": None, "prompt_idx": pi,
                    "prompt": prompt, "prefix_txt": "", "max_parts": args.max_parts,
                    "max_tokens": args.max_tokens,
                    "temperature": 0.55 if i == 0 else temperature_for_index(i),
                    "seed": args.seed + pi * 1000 + i * 37,
                })
        bon_all = gen_fn(bon_reqs)
        bon_by_p: dict[int, list[VisualCandidate]] = {pi: [] for pi in range(len(prompts))}
        for c in bon_all:
            bon_by_p[c.prompt_idx].append(c)

        oneshot_champs = [bon_by_p[pi][0] for pi in range(len(prompts))]

        # PHASE 2 : Arbitre Best-of-N avec Gemma 4 31B (1 seul chargement pour tous les prompts)
        bon_jobs = [{
            "job_id": f"bon_p{pi}", "prompt": prompts[pi], "mode": "auto",
            "candidates": [asdict(c) for c in bon_by_p[pi] if c.valid],
        } for pi in range(len(prompts))]
        bon_judge = judge_fn(bon_jobs, "compare_bon")
        bon_champs = [
            _apply_judge_scores(bon_by_p[pi], bon_judge["results"].get(f"bon_p{pi}"))[0]
            for pi in range(len(prompts))
        ]

        # PHASE 3 : Visual Beam Search Multi-Tours (phase-batched sur tous les prompts)
        beam_champs, beam_hist, beam_traces = run_visual_beam_batch(
            prompts, gen_fn=gen_fn, judge_fn=judge_fn, renderer=renderer, work_dir=work_dir,
            n_stages=args.stages, chunk_parts=args.chunk_parts, init_branches=args.init_branches,
            beam_width=args.beam_width, branch_factor=args.branch_factor,
            continuation=args.continuation, seed=args.seed + 50000,
        )
        for pi in range(len(prompts)):
            render_stages_progression(beam_hist[pi], out_dir / f"prompt_{pi:02d}_stages.png")

        # PHASE 4 : Grande Finale A/B/C arbitrée par Gemma 4 31B (round-robin exact 3 voies !)
        final_jobs = []
        for pi, prompt in enumerate(prompts):
            c_one = VisualCandidate(**{**asdict(oneshot_champs[pi]), "cand_id": f"p{pi}_method_oneshot"})
            c_bon = VisualCandidate(**{**asdict(bon_champs[pi]), "cand_id": f"p{pi}_method_best_of_n"})
            c_bm = VisualCandidate(**{**asdict(beam_champs[pi]), "cand_id": f"p{pi}_method_visual_beam"})
            final_jobs.append({
                "job_id": f"final_p{pi}", "prompt": prompt, "mode": "round-robin",
                "candidates": [asdict(c_one), asdict(c_bon), asdict(c_bm)],
            })
        final_judge = judge_fn(final_jobs, "compare_final_abc")

        summary_rows = []
        win_counts = {"oneshot": 0, "best_of_n": 0, "visual_beam": 0}
        duel_wins = {"oneshot": 0.0, "best_of_n": 0.0, "visual_beam": 0.0}
        duel_tot = {"oneshot": 0, "best_of_n": 0, "visual_beam": 0}

        for pi, prompt in enumerate(prompts):
            fres = final_judge["results"].get(f"final_p{pi}", {})
            ranked_ids = fres.get("ranked_ids", [])
            top_id = ranked_ids[0] if ranked_ids else f"p{pi}_method_oneshot"
            overall_winner = top_id.split("_method_", 1)[-1]
            if overall_winner in win_counts:
                win_counts[overall_winner] += 1

            methods_map = {
                "oneshot": oneshot_champs[pi],
                "best_of_n": bon_champs[pi],
                "visual_beam": beam_champs[pi],
            }
            methods_summary = {}
            for mkey, cand in methods_map.items():
                cid = f"p{pi}_method_{mkey}"
                w = float(fres.get("wins", {}).get(cid, 0.0))
                d = int(fres.get("duels", {}).get(cid, 0))
                duel_wins[mkey] += w
                duel_tot[mkey] += d
                methods_summary[mkey] = {
                    "n_parts": cand.n_parts,
                    "valid": cand.valid,
                    "mosaic_path": cand.mosaic_path,
                    "gemma_h2h": f"{w:.1f}/{d}" if d else "—",
                }
            summary_rows.append({
                "prompt": prompt,
                "overall_winner": overall_winner,
                "methods": methods_summary,
            })

        sheet_path = render_comparison_sheet(summary_rows, out_dir / "compare_abc.png")

    elapsed_s = time.perf_counter() - t0
    report = {
        "elapsed_s": round(elapsed_s, 1),
        "n_prompts": len(prompts),
        "n_candidates_bon": args.n_candidates,
        "beam_config": {
            "stages": args.stages, "chunk_parts": args.chunk_parts,
            "beam_width": args.beam_width, "branch_factor": args.branch_factor,
            "continuation": args.continuation,
        },
        "overall_winners": win_counts,
        "gemma_duel_win_rate_pct": {
            k: round(100.0 * duel_wins[k] / max(duel_tot[k], 1), 1) for k in duel_wins
        },
        "beam_traces": beam_traces,
        "rows": summary_rows,
        "comparison_sheet": str(sheet_path),
    }
    (out_dir / "compare_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n🏆 RÉSULTATS A/B/C ({elapsed_s:.1f}s) | Victoires globales: {win_counts} | "
        f"Win-rate duels Gemma-4-31B: {report['gemma_duel_win_rate_pct']} | Planche: {sheet_path}",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Moteur V2 Visuel : Best-of-N (#35) + Visual Beam (#39) 100 % Gemma 4 31B")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=["mlx", "cuda"], default="mlx")
        p.add_argument("--model", default="")
        p.add_argument("--adapter", type=Path, default=None)
        p.add_argument("--gemma-model", default="")
        p.add_argument("--judge-4bit", action="store_true", default=True)
        p.add_argument("--unconstrained", action="store_true")
        p.add_argument("--n-candidates", type=int, default=8)
        p.add_argument("--max-parts", type=int, default=120)
        p.add_argument("--max-tokens", type=int, default=2200)
        p.add_argument("--stages", type=int, default=3)
        p.add_argument("--chunk-parts", type=int, default=35)
        p.add_argument("--init-branches", type=int, default=4)
        p.add_argument("--beam-width", type=int, default=2)
        p.add_argument("--branch-factor", type=int, default=2)
        p.add_argument("--continuation", choices=["prefix", "multiturn"], default="prefix")
        p.add_argument("--tile", type=int, default=384)
        p.add_argument("--seed", type=int, default=100)
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--out-dir", type=Path, required=True)

    p_gen = sub.add_parser("generate", help="Génère un modèle LEGO (oneshot | best-of-n | visual-beam)")
    _add_common(p_gen)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--mode", choices=["oneshot", "best-of-n", "visual-beam"], default="visual-beam")

    p_cmp = sub.add_parser("compare", help="Compare A/B/C : One-Shot vs Best-of-N vs Visual Beam arbitrés par Gemma-4-31B")
    _add_common(p_cmp)
    p_cmp.add_argument("--prompts-file", type=Path, required=True)

    p_wk = sub.add_parser("_judge-mlx-worker", help=argparse.SUPPRESS)
    p_wk.add_argument("--jobs-json", type=Path, required=True)
    p_wk.add_argument("--out-json", type=Path, required=True)
    p_wk.add_argument("--gemma-model", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "_judge-mlx-worker":
        _run_gemma_mlx_batch_worker(args.jobs_json, args.out_json, args.gemma_model)
        return 0
    if args.cmd == "generate":
        return _cmd_generate(args)
    if args.cmd == "compare":
        return _cmd_compare(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
