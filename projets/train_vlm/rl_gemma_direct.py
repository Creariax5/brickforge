"""RL 100 % Gemma 4 31B Direct — Boucle ORPO Itérative en Relais RAM 36 Go (Phase 5 — #32/#33/#34).

Zéro proxy esthétique approximatif : **le vrai juge officiel BrickBench (Gemma 4 31B, duels
bidirectionnels DESIGN + ALIGN sur 4 vues)** juge directement chaque lot de générations de notre
`Qwen3.5-9B`, et met à jour le modèle via **ORPO** (reference-free, ~15 Go RAM) en ne chargeant
**qu'un seul modèle à la fois** sur les 36 Go du Mac Studio :

  Round k (pause/reprise atomique entre chaque étape via `<rl-dir>/stop` + `rl_state.json`) :
    1. `_worker-gen-round`   : Qwen3.5-9B seul (~6,7 Go) génère `N` candidats contraints (0 collision,
                               anti-boucle période 1/2/3) sur `P` prompts frais de `rl_prompts.jsonl`
                               + rendus GPU 4 vues ModernGL (~3 ms/modèle).
    2. `_worker-judge-round` : Gemma 4 31B seul (~19 Go, chargé 1 fois en 5,7 s) arbitre les paires
                               en duels bidirectionnels DESIGN + ALIGN et exporte les paires
                               unanimes `(chosen, rejected)` dans `round_XXX/dpo_pairs.jsonl`.
    3. ORPO Update           : agrège les paires fraîches + tampon de relecture (anti-oubli) via
                               `lancer_dpo.py` et entraîne une passe courte `--algorithm orpo`
                               supervisée par `runner.py` (~15 Go RAM).
    4. Gate officiel (tous les `eval_every` rounds) : lance `gate_sft_30.py` sur `bench_v1` face
                               aux 12 baselines `astra_63_text` et met à jour la courbe ELO live.

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.rl_gemma_direct \\
      --rl-dir ~/brickforge_train/rl_gemma_9b \\
      --init-adapter ~/brickforge_train/runs/p4_stage2_9b_vlm/checkpoints/best_val \\
      --prompts ~/brickforge_train/corpus_phase3/rl_prompts.jsonl \\
      --rounds 100 --prompts-per-round 80 --n-candidates 4
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import bricknet
from PIL import Image

from projets.train_vlm.lancer_dpo import build_preference_datasets, make_dpo_runner_config
from projets.train_vlm.recompense_rl import evaluate_all_rewards
from projets.train_vlm.relais_gemma import (
    ALIGN_PROMPT,
    DEFAULT_GEMMA_DIR,
    DESIGN_PROMPT,
    MIN_FREE_DISK_GB,
    PREFACE,
    _parse_winner,
)
from projets.train_vlm.runner import collect_system_telemetry

DEFAULT_TEMPS = (0.55, 0.70, 0.85, 0.95)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_rl_prompts(prompts_file: Path, cursor: int, count: int) -> tuple[list[dict], int]:
    """Lit `count` prompts frais depuis `rl_prompts.jsonl` avec wrap-around déterministe."""
    rows = [json.loads(l) for l in prompts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise ValueError(f"Fichier de prompts vide : {prompts_file}")
    n = len(rows)
    picked = []
    for i in range(count):
        idx = (cursor + i) % n
        r = rows[idx]
        text = r.get("prompt") or r.get("caption") or r.get("description") or str(r)
        picked.append({"id": r.get("id") or f"rl_{idx:05d}", "prompt": str(text).strip()})
    return picked, (cursor + count) % n


def select_duel_pair_from_candidates(cands: list[dict]) -> tuple[dict, dict] | None:
    """Choisit les 2 candidats valides les plus informatifs à envoyer à Gemma 4 31B.

    Stratégie : parmi les candidats 100 % valides (0 collision) et distincts, on prend le
    meilleur score structurel et un second candidat suffisamment différent (pour maximiser
    le signal de préférence sans gaspiller d'appels Gemma sur des doublons ou des crashs).
    """
    valid = [c for c in cands if c.get("valid") and (c.get("path_txt") or "").strip()]
    if len(valid) < 2:
        return None
    # Dédupliquer sur le texte exact
    uniq: list[dict] = []
    seen = set()
    for c in sorted(valid, key=lambda x: (x.get("physics_score", 0.0), x.get("n_parts", 0)), reverse=True):
        pt = c["path_txt"].strip()
        if pt not in seen:
            seen.add(pt)
            uniq.append(c)
    if len(uniq) < 2:
        return None
    # Paire à contraste maximal : #1 (meilleur structurel) vs dernier valide (ou #2 si seulement 2)
    return uniq[0], uniq[-1]


def build_replay_mix(
    fresh_pairs_file: Path,
    replay_pool_file: Path,
    out_mixed_file: Path,
    *,
    replay_ratio: float = 0.35,
    max_replay_keep: int = 2000,
    seed: int = 42,
) -> dict[str, int]:
    """Mélange 100 % des paires fraîches du round + jusqu'à `replay_ratio` de paires passées."""
    fresh = [l for l in fresh_pairs_file.read_text(encoding="utf-8").splitlines() if l.strip()] if fresh_pairs_file.exists() else []
    past = [l for l in replay_pool_file.read_text(encoding="utf-8").splitlines() if l.strip()] if replay_pool_file.exists() else []

    n_replay = min(len(past), max(0, round(len(fresh) * replay_ratio))) if fresh else 0
    rng = random.Random(seed)
    sampled_past = rng.sample(past, n_replay) if n_replay > 0 else []

    mixed = fresh + sampled_past
    out_mixed_file.parent.mkdir(parents=True, exist_ok=True)
    out_mixed_file.write_text("\n".join(mixed) + ("\n" if mixed else ""), encoding="utf-8")

    # Met à jour le pool de relecture glissant
    updated_pool = (past + fresh)[-max_replay_keep:]
    replay_pool_file.parent.mkdir(parents=True, exist_ok=True)
    replay_pool_file.write_text("\n".join(updated_pool) + ("\n" if updated_pool else ""), encoding="utf-8")

    return {"fresh": len(fresh), "replayed": len(sampled_past), "mixed_total": len(mixed), "pool_size": len(updated_pool)}


def _build_horizontal_mosaic(views: list[Image.Image], tile: int = 512) -> Image.Image:
    out = Image.new("RGB", (tile * len(views), tile), (242, 245, 247))
    for i, im in enumerate(views):
        if im.size != (tile, tile):
            im = im.resize((tile, tile), Image.Resampling.LANCZOS)
        out.paste(im, (i * tile, 0))
    return out


def _worker_gen_round(
    model_id: str,
    adapter_dir: str | None,
    prompts_json: Path,
    round_dir: Path,
    *,
    n_candidates: int = 4,
    max_parts: int = 100,
    max_tokens: int = 2000,
    tile: int = 512,
    seed: int = 100,
) -> None:
    """Sous-processus A : Qwen3.5-9B seul en RAM (~6,7 Go) génère les candidats + mosaïques 4 vues."""
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, load

    from projets.train_vlm.decodeur_contraint import generate_constrained
    from projets.train_vlm.preparer_exp20 import auto_upright_mats
    from projets.train_vlm.rendu_rapide import FastBrickRenderer

    prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    adapter_arg = adapter_dir if (adapter_dir and Path(adapter_dir, "adapters.safetensors").exists()) else None
    model, proc = load(model_id, adapter_path=adapter_arg)

    pairs_to_judge = []
    t0 = time.perf_counter()
    with FastBrickRenderer(size=tile) as rend:
        for p_idx, item in enumerate(prompts):
            pid = item["id"]
            ptxt = item["prompt"]
            user_txt = (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {ptxt}"
            )
            chat = apply_chat_template(proc, model.config, user_txt, num_images=0, enable_thinking=False)
            p_dir = round_dir / "gen" / pid
            p_dir.mkdir(parents=True, exist_ok=True)

            cands = []
            for ci in range(n_candidates):
                temp = DEFAULT_TEMPS[ci % len(DEFAULT_TEMPS)]
                c_seed = seed + p_idx * 97 + ci * 13
                path_txt, st = generate_constrained(
                    model, proc, chat,
                    max_parts=max_parts, max_tokens=max_tokens,
                    temperature=temp, constrained=True, seed=c_seed,
                )
                n_act, inv, colls = bricknet.score_text(path_txt, collision=True) if path_txt.strip() else (0, 0, [])
                ok = (n_act >= 4) and (inv is None) and (colls == [])
                rew = evaluate_all_rewards(ptxt, path_txt) if ok else {"weighted_total": 0.0}
                c_path = p_dir / f"c{ci}.txt"
                c_path.write_text(path_txt, encoding="utf-8")
                cands.append({
                    "cand_id": f"c{ci}",
                    "temp": temp,
                    "n_parts": int(n_act),
                    "valid": bool(ok),
                    "physics_score": float(rew.get("weighted_total", 0.0)),
                    "path_txt": path_txt,
                    "path_file": str(c_path),
                    "total_ms": st.total_ms,
                })

            pair = select_duel_pair_from_candidates(cands)
            if pair is not None:
                c_a, c_b = pair
                for c in (c_a, c_b):
                    res = bricknet.parse_sample(c["path_txt"])
                    g = bricknet.tree_to_graph(res.tree)
                    mats = auto_upright_mats(bricknet.decode_graph(g))
                    views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 125.0, 215.0, 305.0))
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

            if (p_idx + 1) % 10 == 0 or (p_idx + 1) == len(prompts):
                dt = time.perf_counter() - t0
                print(
                    f"  [GEN] {p_idx+1:3d}/{len(prompts)} prompts | paires prêtes={len(pairs_to_judge)} | {dt:.0f}s",
                    flush=True,
                )

    (round_dir / "duel_queue.json").write_text(json.dumps(pairs_to_judge, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del model, proc
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()


def _worker_judge_round(
    duel_queue_json: Path,
    out_pairs_jsonl: Path,
    gemma_dir: Path,
) -> None:
    """Sous-processus B : Gemma 4 31B seul en RAM (~19 Go) arbitre chaque paire en DESIGN + ALIGN bidirectionnel."""
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    queue = json.loads(duel_queue_json.read_text(encoding="utf-8"))
    if not queue:
        out_pairs_jsonl.write_text("", encoding="utf-8")
        return

    t0 = time.perf_counter()
    model, processor = load(str(gemma_dir))
    config = load_config(str(gemma_dir))
    print(f"  [GEMMA] Chargé {gemma_dir} en {time.perf_counter() - t0:.1f}s ({len(queue)} paires à juger)", flush=True)

    dpo_rows = []
    verdict_log = []
    tj = time.perf_counter()

    for idx, item in enumerate(queue, 1):
        a, b = item["a"], item["b"]
        votes = {"a": 0, "b": 0, "err": 0}
        for q_name, q_tpl in (("design", DESIGN_PROMPT), ("align", ALIGN_PROMPT)):
            body = PREFACE + q_tpl.format(views=4, prompt=item["prompt"])
            for first_k, second_k in (("a", "b"), ("b", "a")):
                first, second = item[first_k], item[second_k]
                formatted = apply_chat_template(processor, config, body, num_images=2)
                out = generate(
                    model, processor, formatted,
                    image=[first["mosaic_path"], second["mosaic_path"]],
                    max_tokens=16, temperature=0.0, verbose=False,
                )
                raw = out.text if hasattr(out, "text") else str(out)
                side = _parse_winner(raw)
                if side == "A":
                    votes[first_k] += 1
                elif side == "B":
                    votes[second_k] += 1
                else:
                    votes["err"] += 1

        # Garde les paires décisives (unanimes 4-0 / 3-0 / 2-0 ou majorité nette >= 3-1 sans égalité)
        win_k = None
        if votes["a"] >= 2 and votes["b"] == 0:
            win_k = "a"
        elif votes["b"] >= 2 and votes["a"] == 0:
            win_k = "b"
        elif votes["a"] >= 3 and votes["b"] <= 1:
            win_k = "a"
        elif votes["b"] >= 3 and votes["a"] <= 1:
            win_k = "b"

        verdict_log.append({"task_id": item["task_id"], "votes": votes, "winner": win_k})
        if win_k is not None:
            lose_k = "b" if win_k == "a" else "a"
            w_txt = Path(item[win_k]["path_file"]).read_text(encoding="utf-8").strip()
            l_txt = Path(item[lose_k]["path_file"]).read_text(encoding="utf-8").strip()
            if w_txt and l_txt and w_txt != l_txt:
                dpo_rows.append({
                    "task_id": item["task_id"],
                    "prompt": item["user_prompt"],
                    "chosen": w_txt,
                    "rejected": l_txt,
                    "winner_system": f"gemma_win_{votes[win_k]}v{votes[lose_k]}",
                    "loser_system": f"gemma_lose_{votes[lose_k]}v{votes[win_k]}",
                    "votes": int(votes[win_k]),
                })

        if idx % 10 == 0 or idx == len(queue):
            dt = time.perf_counter() - tj
            print(
                f"  [GEMMA] {idx:3d}/{len(queue)} paires jugées | retenues={len(dpo_rows)} | "
                f"{dt/idx:.1f}s/paire",
                flush=True,
            )

    out_pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_pairs_jsonl.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + ("\n" if dpo_rows else ""),
        encoding="utf-8",
    )
    (out_pairs_jsonl.parent / "judge_log.json").write_text(json.dumps(verdict_log, indent=2) + "\n", encoding="utf-8")


def run_iterative_rl(args: argparse.Namespace) -> int:
    rl_dir: Path = args.rl_dir
    rl_dir.mkdir(parents=True, exist_ok=True)
    state_file = rl_dir / "rl_state.json"
    stop_file = rl_dir / "stop"
    replay_pool = rl_dir / "replay_pairs.jsonl"

    if state_file.exists():
        state = json.loads(state_file.read_text(encoding="utf-8"))
    else:
        state = {
            "model": args.model,
            "round": 0,
            "prompt_cursor": 0,
            "current_adapter": str(args.init_adapter) if args.init_adapter else None,
            "total_gemma_pairs": 0,
            "history": [],
        }

    if args.dry_run:
        picked, nxt_cur = load_rl_prompts(args.prompts, state["prompt_cursor"], min(4, args.prompts_per_round))
        print(json.dumps({
            "dry_run": True,
            "rl_dir": str(rl_dir),
            "model": args.model,
            "init_adapter": state["current_adapter"],
            "gemma_dir_exists": args.gemma_dir.exists(),
            "sample_prompts": picked[:2],
            "next_cursor": nxt_cur,
            "rounds_planned": args.rounds,
        }, indent=2, ensure_ascii=False))
        return 0

    for _ in range(args.rounds):
        if stop_file.exists():
            print(f"[{_now()}] ⏸ Fichier stop détecté dans {rl_dir} — arrêt propre entre rounds.", flush=True)
            stop_file.unlink()
            return 0

        tel = collect_system_telemetry(rl_dir)
        if tel["disk_free_gb"] < MIN_FREE_DISK_GB:
            print(f"[{_now()}] ❌ SSD libre {tel['disk_free_gb']} Go < {MIN_FREE_DISK_GB} Go — arrêt sécurité.", flush=True)
            return 2

        r_idx = int(state["round"]) + 1
        round_dir = rl_dir / f"round_{r_idx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{_now()}] ================= ROUND {r_idx:03d} (adapter={state['current_adapter']}) =================", flush=True)

        picked, nxt_cursor = load_rl_prompts(args.prompts, int(state["prompt_cursor"]), args.prompts_per_round)
        p_json = round_dir / "prompts.json"
        p_json.write_text(json.dumps(picked, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # 1. Génération isolée (Qwen3.5-9B seul en RAM)
        t_r0 = time.perf_counter()
        print(f"[{_now()}] [1/3] Génération contrainte ({len(picked)} prompts × {args.n_candidates} cands)...", flush=True)
        cmd_gen = [
            sys.executable, "-u", __file__,
            "--_worker-gen-round",
            "--model", args.model,
            "--prompts-json", str(p_json),
            "--round-dir", str(round_dir),
            "--n-candidates", str(args.n_candidates),
            "--max-parts", str(args.max_parts),
            "--seed", str(1000 + r_idx * 1000),
        ]
        if state.get("current_adapter"):
            cmd_gen.extend(["--adapter", str(state["current_adapter"])])
        subprocess.check_call(cmd_gen)

        # 2. Arbitrage officiel Gemma 4 31B isolé (19 Go seul en RAM)
        print(f"[{_now()}] [2/3] Jugement officiel Gemma 4 31B (DESIGN + ALIGN bidirectionnels)...", flush=True)
        fresh_pairs = round_dir / "dpo_pairs.jsonl"
        subprocess.check_call([
            sys.executable, "-u", __file__,
            "--_worker-judge-round",
            "--duel-queue", str(round_dir / "duel_queue.json"),
            "--out-pairs", str(fresh_pairs),
            "--gemma-dir", str(args.gemma_dir),
        ])

        mix_stats = build_replay_mix(
            fresh_pairs, replay_pool, round_dir / "mixed_pairs.jsonl",
            replay_ratio=args.replay_ratio, seed=42 + r_idx,
        )
        print(f"[{_now()}] Paires round {r_idx:03d} : {mix_stats}", flush=True)

        # 3. Mise à jour ORPO isolée via runner.py (15 Go seul en RAM)
        if mix_stats["mixed_total"] >= args.min_pairs_to_train:
            prep_dir = round_dir / "orpo_data"
            prep_stats = build_preference_datasets(
                [round_dir / "mixed_pairs.jsonl"], prep_dir, verify_physics=True, seed=42 + r_idx
            )
            if prep_stats["pref_train"] >= 4:
                orpo_iters = min(args.max_orpo_iters, max(20, prep_stats["pref_train"] * 2))
                orpo_cfg = make_dpo_runner_config(
                    model=args.model,
                    data_dir=prep_dir / "pref_dataset",
                    algorithm=args.algorithm,
                    init_adapter=Path(state["current_adapter"]) if state.get("current_adapter") else None,
                    lora_rank=args.lora_rank,
                    learning_rate=args.lr,
                    iters=orpo_iters,
                    beta=args.beta,
                )
                cfg_p = round_dir / "config_orpo.json"
                _atomic_write_json(cfg_p, orpo_cfg)
                orpo_run_dir = args.runs_root / f"rl_gemma_r{r_idx:03d}"
                print(f"[{_now()}] [3/3] Entraînement {args.algorithm.upper()} ({orpo_iters} iters, {prep_stats['pref_train']} paires)...", flush=True)
                subprocess.check_call([
                    sys.executable, "-u", "-m", "projets.train_vlm.runner",
                    "start", "--run-dir", str(orpo_run_dir), "--config", str(cfg_p),
                ])
                new_ad = orpo_run_dir / "checkpoints" / "latest"
                if (new_ad / "adapters.safetensors").exists():
                    state["current_adapter"] = str(new_ad)
            else:
                print(f"[{_now()}] ⚠️ Trop peu de paires valides ({prep_stats['pref_train']}), étape ORPO sautée.", flush=True)
        else:
            print(f"[{_now()}] ⚠️ Paires insuffisantes ({mix_stats['mixed_total']} < {args.min_pairs_to_train}), ORPO sauté.", flush=True)

        state["round"] = r_idx
        state["prompt_cursor"] = nxt_cursor
        state["total_gemma_pairs"] = int(state.get("total_gemma_pairs", 0)) + mix_stats["fresh"]
        state["history"].append({
            "round": r_idx,
            "timestamp": _now(),
            "elapsed_s": round(time.perf_counter() - t_r0, 1),
            "mix": mix_stats,
            "adapter": state["current_adapter"],
        })
        _atomic_write_json(state_file, state)

        # 4. Gate officiel périodique sur bench_v1 vs Astra 6.3
        if args.eval_every > 0 and (r_idx % args.eval_every == 0):
            latest_run = args.runs_root / f"rl_gemma_r{r_idx:03d}"
            if latest_run.exists():
                print(f"[{_now()}] 🏆 Gate officiel bench_v1 (round {r_idx:03d})...", flush=True)
                subprocess.run([
                    sys.executable, "-u", "-m", "projets.train_vlm.gate_sft_30",
                    "--run-dir", str(latest_run), "--label", f"RL_R{r_idx:03d}", "--no-resume",
                ], check=False)

    print(f"[{_now()}] 🏁 RL Gemma Direct terminé ({state['round']} rounds, {state['total_gemma_pairs']} paires Gemma).", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="RL 100 % Gemma 4 31B Direct — ORPO Itératif (#32/#33/#34)")
    ap.add_argument("--rl-dir", type=Path, default=Path.home() / "brickforge_train" / "rl_gemma_9b")
    ap.add_argument("--runs-root", type=Path, default=Path.home() / "brickforge_train" / "runs")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--prompts", type=Path, default=Path.home() / "brickforge_train" / "corpus_phase3" / "rl_prompts.jsonl")
    ap.add_argument("--gemma-dir", type=Path, default=DEFAULT_GEMMA_DIR)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--prompts-per-round", type=int, default=80)
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--max-parts", type=int, default=100)
    ap.add_argument("--algorithm", choices=("orpo", "dpo", "sft"), default="orpo")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-orpo-iters", type=int, default=160)
    ap.add_argument("--replay-ratio", type=float, default=0.35)
    ap.add_argument("--min-pairs-to-train", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    # Internal isolated subprocess flags
    ap.add_argument("--_worker-gen-round", action="store_true")
    ap.add_argument("--_worker-judge-round", action="store_true")
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--prompts-json", type=Path, default=None)
    ap.add_argument("--round-dir", type=Path, default=None)
    ap.add_argument("--duel-queue", type=Path, default=None)
    ap.add_argument("--out-pairs", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    if args._worker_gen_round:
        _worker_gen_round(
            args.model, args.adapter, args.prompts_json, args.round_dir,
            n_candidates=args.n_candidates, max_parts=args.max_parts, seed=args.seed,
        )
        return 0
    if args._worker_judge_round:
        _worker_judge_round(args.duel_queue, args.out_pairs, args.gemma_dir)
        return 0
    return run_iterative_rl(args)


if __name__ == "__main__":
    raise SystemExit(main())
