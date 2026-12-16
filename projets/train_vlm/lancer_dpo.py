"""Pipeline DPO / ORPO / Expert Iteration (RFT) & Recalibrage Proxy (Issue #33).

Trois sous-commandes composables pour injecter le goût esthétique de Gemma 4 31B (et des votes
humains) dans notre modèle `Qwen3.5-9B` tout en contrôlant le reward hacking :

  1. `prepare`     : agrège un ou plusieurs `dpo_pairs.jsonl` (issus de `relais_gemma.py` ou
                     `gate_sft_30.py`), vérifie strictement que **100 % des `chosen` sont
                     physiquement valides (0 collision PyBullet)**, déduplique, puis écrit :
                       - `<out>/pref_dataset/{train,valid}.jsonl` (format natif `PreferenceVisionDataset`
                         de `mlx-vlm 0.8.4`, compatible `--algorithm orpo` sans modèle de référence
                         supplémentaire en RAM **et** `--algorithm dpo`),
                       - `<out>/rft_dataset/{train,valid}.jsonl` (Expert Iteration SFT sur les
                         meilleurs gagnants Gemma uniquement),
                       - `<out>/config_pref.json` prêt pour `runner.py` (Pause/Reprise + Dashboard).
  2. `run`         : lance la passe ORPO / DPO / RFT supervisée via `runner.py start --detach`
                     (avec reprise depuis l'adapter SFT/RL courant via `--resume-adapter-file`).
  3. `check-proxy` : recalibre / audite notre scorer rapide vérifiable (`recompense_rl`) face
                     aux paires unanimes Gemma 4 31B (taux d'accord par paire + corrélation de
                     Spearman par système si `elo.json` est fourni) pour détecter tout *reward hacking*.

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.lancer_dpo prepare \\
      --pairs ~/brickforge_train/runs/p4_stage1_9b_vlm/gates/*/judge/dpo_pairs.jsonl \\
      --adapter ~/brickforge_train/runs/p4_stage1_9b_vlm/checkpoints/best_val \\
      --algorithm orpo --out-dir ~/brickforge_train/dpo_round1

    PYTHONPATH=~/brickforge_train ~/brickforge_train/venv/bin/python -u \\
      -m projets.train_vlm.lancer_dpo run \\
      --config ~/brickforge_train/dpo_round1/config_pref.json \\
      --run-dir ~/brickforge_train/runs/dpo_round1_9b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import bricknet

from projets.train_vlm.recompense_rl import GRPO_REWARD_FUNCS, evaluate_all_rewards


def _is_physically_valid(path_txt: str, min_parts: int = 3) -> tuple[bool, int]:
    clean = path_txt.strip()
    if not clean:
        return False, 0
    n_act, inv, colls = bricknet.score_text(clean + "\n", collision=True)
    ok = (n_act >= min_parts) and (inv is None) and (colls == [])
    return ok, int(n_act)


def build_preference_datasets(
    pair_files: list[Path],
    out_dir: Path,
    *,
    val_ratio: float = 0.10,
    min_chosen_parts: int = 3,
    min_votes: int = 2,
    seed: int = 42,
    verify_physics: bool = True,
) -> dict[str, Any]:
    """Filtre, vérifie physiquement et convertit `dpo_pairs.jsonl` en datasets natifs mlx-vlm."""
    raw_rows: list[dict] = []
    for pf in pair_files:
        if not pf.exists():
            continue
        for line in pf.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw_rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    seen_hashes: set[str] = set()
    pref_records: list[dict] = []
    rft_records: list[dict] = []
    seen_rft: set[str] = set()
    stats = {
        "n_input_files": len(pair_files),
        "n_raw_pairs": len(raw_rows),
        "dropped_low_votes": 0,
        "dropped_duplicate": 0,
        "dropped_invalid_chosen": 0,
        "dropped_identical": 0,
    }

    for r in raw_rows:
        prompt = str(r.get("prompt", "")).strip()
        chosen = str(r.get("chosen", "")).strip()
        rejected = str(r.get("rejected", "")).strip()
        votes = int(r.get("votes", 2))
        images = r.get("images") or []

        if not prompt or not chosen or not rejected or chosen == rejected:
            stats["dropped_identical"] += 1
            continue
        if votes < min_votes:
            stats["dropped_low_votes"] += 1
            continue

        h = hashlib.sha256(f"{prompt}\n===\n{chosen}\n===\n{rejected}".encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(h)

        if verify_physics:
            ok_c, n_c = _is_physically_valid(chosen, min_parts=min_chosen_parts)
            if not ok_c:
                stats["dropped_invalid_chosen"] += 1
                continue
        else:
            n_c = max(1, chosen.count("\n") // 2)

        pref_records.append({
            "chosen": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": chosen + "\n"},
            ],
            "rejected": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": rejected + "\n"},
            ],
            "images": images,
            "meta": {
                "task_id": r.get("task_id"),
                "votes": votes,
                "chosen_parts": n_c,
                "winner_system": r.get("winner_system"),
                "loser_system": r.get("loser_system"),
            },
        })

        h_rft = hashlib.sha256(f"{prompt}\n===\n{chosen}".encode("utf-8")).hexdigest()[:16]
        if h_rft not in seen_rft:
            seen_rft.add(h_rft)
            rft_records.append({
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen + "\n"},
                ],
                "images": images,
            })

    rng = random.Random(seed)
    rng.shuffle(pref_records)
    rng.shuffle(rft_records)

    def _split_and_write(records: list[dict], target_dir: Path) -> tuple[int, int]:
        target_dir.mkdir(parents=True, exist_ok=True)
        if not records:
            (target_dir / "train.jsonl").write_text("", encoding="utf-8")
            (target_dir / "valid.jsonl").write_text("", encoding="utf-8")
            return 0, 0
        n_val = max(1, round(len(records) * val_ratio)) if len(records) >= 4 else 1
        valid = records[:n_val]
        train = records[n_val:] if len(records) > n_val else records
        (target_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in train) + "\n", encoding="utf-8"
        )
        (target_dir / "valid.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in valid) + "\n", encoding="utf-8"
        )
        return len(train), len(valid)

    pref_tr, pref_va = _split_and_write(pref_records, out_dir / "pref_dataset")
    rft_tr, rft_va = _split_and_write(rft_records, out_dir / "rft_dataset")

    stats.update({
        "n_valid_pref_pairs": len(pref_records),
        "pref_train": pref_tr,
        "pref_valid": pref_va,
        "n_unique_rft_winners": len(rft_records),
        "rft_train": rft_tr,
        "rft_valid": rft_va,
    })
    (out_dir / "prepare_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def make_dpo_runner_config(
    *,
    model: str,
    data_dir: Path,
    algorithm: str = "orpo",
    init_adapter: Path | None = None,
    lora_rank: int = 64,
    learning_rate: float = 1e-5,
    iters: int = 200,
    max_seq_length: int = 1536,
    beta: float = 0.1,
) -> dict[str, Any]:
    """Génère une config `runner.py` conservatrice pour une passe ORPO / DPO / RFT."""
    extra = ["--lr-schedule", "cosine_decay", "--min-learning-rate", "1e-6"]
    if algorithm in ("orpo", "dpo"):
        extra.extend(["--beta", str(beta)])
    if init_adapter is not None:
        adapter_file = init_adapter / "adapters.safetensors" if init_adapter.is_dir() else init_adapter
        extra.extend(["--resume-adapter-file", str(adapter_file)])

    return {
        "model": model,
        "algorithm": algorithm,
        "data": str(data_dir),
        "train_type": "lora",
        "lora_rank": lora_rank,
        "lora_alpha": lora_rank * 2,
        "learning_rate": learning_rate,
        "warmup_steps": min(20, max(4, iters // 10)),
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "iters": iters,
        "val_batches": 4,
        "steps_per_report": 5,
        "steps_per_eval": max(20, iters // 5),
        "steps_per_save": max(20, iters // 5),
        "max_seq_length": max_seq_length,
        "seed": 42,
        "grad_checkpoint": True,
        "train_on_completions": True,
        "extra_args": extra,
    }


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg_r
            i = j + 1
        return r

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0 or den_y == 0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def audit_proxy_vs_gemma_pairs(pair_files: list[Path], elo_json: Path | None = None) -> dict[str, Any]:
    """Mesure l'accord entre notre proxy vérifiable (`recompense_rl`) et les verdicts Gemma 4 31B."""
    rows: list[dict] = []
    for pf in pair_files:
        if pf.exists():
            for line in pf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    rows.append(json.loads(line))

    metric_names = ["weighted_total"] + [fn.__name__ for fn in GRPO_REWARD_FUNCS]
    agreements = {m: {"agree": 0, "disagree": 0, "tie": 0} for m in metric_names}
    per_sys_scores: dict[str, list[float]] = {}

    for r in rows:
        prompt = str(r.get("prompt", ""))
        chosen = str(r.get("chosen", ""))
        rejected = str(r.get("rejected", ""))
        if not chosen.strip() or not rejected.strip():
            continue
        sc_w = evaluate_all_rewards(prompt, chosen)
        sc_l = evaluate_all_rewards(prompt, rejected)
        ws, ls = r.get("winner_system"), r.get("loser_system")
        if ws:
            per_sys_scores.setdefault(ws, []).append(sc_w["weighted_total"])
        if ls:
            per_sys_scores.setdefault(ls, []).append(sc_l["weighted_total"])

        for m in metric_names:
            vw, vl = sc_w.get(m, 0.0), sc_l.get(m, 0.0)
            if vw > vl + 1e-6:
                agreements[m]["agree"] += 1
            elif vl > vw + 1e-6:
                agreements[m]["disagree"] += 1
            else:
                agreements[m]["tie"] += 1

    pairwise_summary = {}
    for m, d in agreements.items():
        decisive = d["agree"] + d["disagree"]
        total = decisive + d["tie"]
        pairwise_summary[m] = {
            **d,
            "accuracy_strict": round(d["agree"] / max(total, 1), 4),
            "accuracy_decisive": round(d["agree"] / max(decisive, 1), 4) if decisive else None,
        }

    spearman_elo = None
    if elo_json and elo_json.exists():
        elo_rows = json.loads(elo_json.read_text(encoding="utf-8"))
        elo_by_sys = {e["system"]: float(e["elo"]) for e in elo_rows if e.get("elo") is not None}
        common = [s for s in per_sys_scores if s in elo_by_sys]
        if len(common) >= 3:
            xs = [sum(per_sys_scores[s]) / len(per_sys_scores[s]) for s in common]
            ys = [elo_by_sys[s] for s in common]
            spearman_elo = _spearman(xs, ys)

    main_acc = pairwise_summary["weighted_total"]["accuracy_decisive"]
    healthy = (main_acc is not None and main_acc >= 0.65) and (spearman_elo is None or spearman_elo >= 0.75)
    return {
        "n_pairs_audited": len(rows),
        "pairwise": pairwise_summary,
        "spearman_vs_gemma_elo": spearman_elo,
        "proxy_aligned": healthy,
        "warning": None if healthy else "Proxy vérifiable en décalage avec Gemma 4 31B -> privilégier ORPO/DPO direct sur les paires Gemma.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pipeline DPO / ORPO / Expert Iteration & Recalibrage Proxy (#33)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="Filtre et convertit dpo_pairs.jsonl en datasets ORPO/DPO & RFT")
    p.add_argument("--pairs", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    p.add_argument("--adapter", type=Path, default=None, help="Adapter SFT/RL de départ")
    p.add_argument("--algorithm", choices=("orpo", "dpo", "sft"), default="orpo")
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--min-parts", type=int, default=3)
    p.add_argument("--no-physics-check", action="store_true")

    r = sub.add_parser("run", help="Lance la passe ORPO/DPO/RFT supervisée via runner.py")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--run-dir", type=Path, required=True)
    r.add_argument("--dry-run", action="store_true")

    c = sub.add_parser("check-proxy", help="Audite l'alignement du proxy rapide face aux paires Gemma 4 31B")
    c.add_argument("--pairs", type=Path, nargs="+", required=True)
    c.add_argument("--elo-json", type=Path, default=None)
    c.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()

    if args.cmd == "prepare":
        stats = build_preference_datasets(
            args.pairs,
            args.out_dir,
            min_chosen_parts=args.min_parts,
            verify_physics=not args.no_physics_check,
        )
        data_sub = args.out_dir / ("rft_dataset" if args.algorithm == "sft" else "pref_dataset")
        iters = args.iters
        if stats["pref_train"] > 0 and args.algorithm != "sft":
            iters = min(args.iters, max(40, stats["pref_train"] * 3))
        cfg = make_dpo_runner_config(
            model=args.model,
            data_dir=data_sub,
            algorithm=args.algorithm,
            init_adapter=args.adapter,
            lora_rank=args.lora_rank,
            learning_rate=args.lr,
            iters=iters,
            beta=args.beta,
        )
        cfg_path = args.out_dir / "config_pref.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"stats": stats, "config_path": str(cfg_path)}, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "run":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        if args.dry_run:
            print(json.dumps({"dry_run": True, "run_dir": str(args.run_dir), "config": cfg}, indent=2, ensure_ascii=False))
            return 0
        subprocess.check_call([
            sys.executable, "-u", "-m", "projets.train_vlm.runner",
            "start", "--run-dir", str(args.run_dir), "--config", str(args.config), "--detach",
        ])
        return 0

    if args.cmd == "check-proxy":
        res = audit_proxy_vs_gemma_pairs(args.pairs, elo_json=args.elo_json)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
