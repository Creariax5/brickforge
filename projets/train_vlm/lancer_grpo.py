"""Lanceur GRPO MLX-VLM interruptible avec récompenses physiques LEGO vérifiables (Issue #31).

Câble directement `mlx_vlm.trainer.vlm.grpo` avec :
  - Nos 5 récompenses vérifiables (`recompense_rl.py` : syntaxe, 0 collision PyBullet,
    stabilité gravité, anti-tour / craftsmanship LEGO, couleurs du prompt),
  - Template Qwen3.5 `enable_thinking=False` pré-formaté (aucun tag `<think>` parasite),
  - Pause/Reprise atomique compatible avec `runner.py` & `dashboard.py` (`stop` file +
    `trainer_state.safetensors` + `progress.jsonl`),
  - Support optionnel d'un `reference_model` figé pour pénalité KL (`--beta 0.04`).

Usage :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \
      python -m projets.train_vlm.lancer_grpo \
        --run-dir ~/brickforge_train/runs/rl_smoke \
        --model mlx-community/Qwen3.5-4B-MLX-4bit \
        --init-adapter ~/brickforge_train/runs/sft_final/out/adapters.safetensors \
        --prompts ~/brickforge_train/corpus_phase3/rl_prompts.jsonl \
        --iters 100 --group-size 4 --max-completion-length 1024 --beta 0.04
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from projets.train_vlm.recompense_rl import GRPO_REWARD_FUNCS, GRPO_REWARD_WEIGHTS


def prepare_grpo_dataset_dir(prompts_jsonl: Path, out_dir: Path, processor, model_config, max_prompts: int | None = None) -> Path:
    """Pré-formate `rl_prompts.jsonl` avec `enable_thinking=False` pour GRPOVisionDataset."""
    from mlx_vlm import apply_chat_template

    out_dir.mkdir(parents=True, exist_ok=True)
    raw = [json.loads(l) for l in prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_prompts:
        raw = raw[:max_prompts]

    rows = []
    for r in raw:
        pr = r["prompt"]
        imgs = r.get("images") or []
        user_txt = (
            "Build a LEGO model matching this description and reference concept views. Output the BrickNet connector graph.\n"
            f"Description: {pr}"
            if imgs
            else (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {pr}"
            )
        )
        formatted = apply_chat_template(
            processor, model_config, user_txt, num_images=len(imgs), enable_thinking=False
        )
        rows.append({
            "prompt": formatted,
            "answer": pr,
            "images": imgs,
            "type": r.get("id", "lego"),
        })

    n_val = max(4, min(32, len(rows) // 20))
    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows[n_val:]) + "\n")
    (out_dir / "valid.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows[:n_val]) + "\n")
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Lanceur GRPO MLX-VLM LEGO (Issue #31)")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--init-adapter", type=Path, default=None, help="Adapter SFT de départ (ex. sft_final/out)")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--max-prompts", type=int, default=2000)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--max-seq-length", type=int, default=1600)
    ap.add_argument("--learning-rate", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="Poids KL (0.0 = sans reference_model)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--steps-per-report", type=int, default=1)
    ap.add_argument("--steps-per-eval", type=int, default=20)
    ap.add_argument("--steps-per-save", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "model": args.model,
            "prompts_exists": args.prompts.exists(),
            "reward_funcs": [fn.__name__ for fn in GRPO_REWARD_FUNCS],
            "reward_weights": GRPO_REWARD_WEIGHTS,
            "group_size": args.group_size,
            "beta": args.beta,
            "iters": args.iters,
        }, indent=2))
        return 0

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx_vlm import load
    from mlx_vlm.train import ProgressCallback, StopRequested, save_trainer_state, restore_trainer_state
    from mlx_vlm.trainer.datasets.loading import load as load_ds
    from mlx_vlm.trainer.peft.lora import apply_lora_layers
    from mlx_vlm.trainer.vlm.grpo.config import GRPOTrainConfig
    from mlx_vlm.trainer.vlm.grpo.trainer import GRPOTrainer

    args.run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = args.run_dir / "progress.jsonl"
    stop_file = args.run_dir / "stop"
    if stop_file.exists():
        stop_file.unlink()

    # Load base model + optional SFT starting adapter
    adapter_src = None
    if args.resume and (out_dir / "adapters.safetensors").exists():
        adapter_src = str(out_dir)
    elif args.init_adapter is not None:
        adapter_src = str(args.init_adapter.parent if args.init_adapter.is_file() else args.init_adapter)

    print(f"[GRPO] Chargement {args.model} (adapter={adapter_src})...", flush=True)
    model, processor = load(args.model, adapter_path=adapter_src)

    # Apply LoRA (dropout=0.0 obligatoire pour on-policy GRPO) si pas déjà attaché
    if adapter_src is None:
        model.freeze()
        apply_lora_layers(model, rank=args.lora_rank, alpha=args.lora_alpha, dropout=0.0)

    ref_model = None
    if args.beta > 0.0:
        print(f"[GRPO] Chargement reference_model figé pour KL (beta={args.beta})...", flush=True)
        ref_model, _ = load(args.model, adapter_path=adapter_src)
        ref_model.freeze()
        ref_model.eval()

    ds_dir = prepare_grpo_dataset_dir(
        args.prompts, args.run_dir / "grpo_data", processor, model.config, max_prompts=args.max_prompts
    )
    train_raw, val_raw, _ = load_ds(str(ds_dir))

    grpo_cfg = GRPOTrainConfig(
        batch_size=1,
        iters=args.iters,
        val_batches=4,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.steps_per_save,
        adapter_file=str(out_dir / "adapters.safetensors"),
        grad_checkpoint=True,
        max_seq_length=args.max_seq_length,
        max_completion_length=args.max_completion_length,
        group_size=args.group_size,
        beta=args.beta,
        temperature=args.temperature,
        top_p=0.95,
        grpo_loss_type="grpo",
    )
    grpo_cfg.validate()

    opt = optim.AdamW(learning_rate=args.learning_rate)
    progress = ProgressCallback(progress_file)

    trainer = GRPOTrainer(
        model=model,
        optimizer=opt,
        train_dataset=train_raw,
        val_dataset=val_raw,
        args=grpo_cfg,
        processing_class=processor,
        dataset_config={"apply_chat_template": False},
        reference_model=ref_model,
        reward_funcs=GRPO_REWARD_FUNCS,
        reward_weights=GRPO_REWARD_WEIGHTS,
        training_callback=progress,
    )

    if args.resume and (out_dir / "trainer_state.safetensors").exists():
        restore_trainer_state(trainer, out_dir / "trainer_state.safetensors", progress)

    try:
        metrics = trainer.train()
        progress.write("end", **progress.whole_run(metrics))
    except StopRequested:
        trainer.save_adapter()
        m = progress.whole_run(progress.last)
        if "iteration" in m:
            save_trainer_state(trainer, m["iteration"], m.get("optimizer_step", 0))
        progress.write("stopped", **m)
        print("[GRPO] Pause atomique propre enregistrée.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
