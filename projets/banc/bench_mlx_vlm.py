"""Benchmark vitesse & RAM MLX-VLM sur Apple Silicon (Issue #18).

Pour chaque VLM candidat (processus isolé par modèle pour une mesure RAM exacte) :
  1. Chargement et empreinte RAM de base.
  2. Génération batch=1 (avec image 384x384 ET texte seul, 256 tokens).
  3. Génération batch=4 via mlx_vlm.batch_generate (débit GRPO rollouts).
  4. Entraînement réel SFT LoRA (rank=16, grad-checkpoint, train-on-completions,
     max-seq-length=2048) sur un mini-dataset BrickNet hybride (60% image / 40% texte).
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

CANDIDATES = [
    "mlx-community/Qwen3.5-4B-MLX-4bit",
    "mlx-community/Qwen3.5-9B-MLX-4bit",
    "mlx-community/Qwen3-VL-4B-Instruct-4bit",
    "mlx-community/Qwen3-VL-8B-Instruct-4bit",
    "mlx-community/gemma-4-e4b-it-4bit",
]


def bench_one_inference(model_id: str, image_path: str, max_tokens: int = 256) -> dict:
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, batch_generate, generate, load

    res: dict = {"model": model_id}
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, processor = load(model_id)
    res["load_s"] = round(time.perf_counter() - t0, 2)
    res["base_mem_gb"] = round(mx.get_active_memory() / 1e9, 2)

    config = model.config
    user_prompt = (
        "Build a LEGO model matching this description and reference concept image. "
        "Output the BrickNet connector graph sequence.\n"
        "Description: A realistic green sea turtle with a domed olive carapace, "
        "tan underside, sculpted head, and four flippers."
    )

    # 1. batch=1 with image
    prompt_img = apply_chat_template(processor, config, user_prompt, num_images=1)
    mx.reset_peak_memory()
    # warmup short
    _ = generate(model, processor, prompt_img, image=[image_path], max_tokens=16, verbose=False)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    out_img = generate(model, processor, prompt_img, image=[image_path], max_tokens=max_tokens, verbose=False)
    dt = time.perf_counter() - t0
    res["gen_b1_img_tps"] = round(getattr(out_img, "generation_tps", max_tokens / max(dt, 1e-6)), 1)
    res["prompt_b1_img_tps"] = round(getattr(out_img, "prompt_tps", 0.0), 1)
    res["gen_b1_img_peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)

    # 2. batch=1 text-only
    prompt_txt = apply_chat_template(processor, config, user_prompt, num_images=0)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    out_txt = generate(model, processor, prompt_txt, image=None, max_tokens=max_tokens, verbose=False)
    dt = time.perf_counter() - t0
    res["gen_b1_txt_tps"] = round(getattr(out_txt, "generation_tps", max_tokens / max(dt, 1e-6)), 1)
    res["gen_b1_txt_peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)

    # 3. batch=4 with image (GRPO rollout throughput)
    try:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        bout = batch_generate(
            model,
            processor,
            images=[image_path] * 4,
            prompts=[prompt_img] * 4,
            max_tokens=max_tokens,
            verbose=False,
        )
        dt = time.perf_counter() - t0
        gen_toks = getattr(getattr(bout, "stats", None), "generation_tokens", 4 * max_tokens)
        agg_tps = getattr(getattr(bout, "stats", None), "generation_tps", gen_toks / max(dt, 1e-6))
        res["gen_b4_img_agg_tps"] = round(float(agg_tps), 1)
        res["gen_b4_img_wall_s"] = round(dt, 2)
        res["gen_b4_img_peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    except Exception as exc:
        res["gen_b4_img_error"] = str(exc)[:200]

    del model, processor
    gc.collect()
    mx.clear_cache()
    return res


def bench_one_sft(model_id: str, data_dir: Path, out_dir: Path, iters: int = 8) -> dict:
    run_out = out_dir / model_id.replace("/", "__")
    run_out.mkdir(parents=True, exist_ok=True)
    prog = run_out / "progress.jsonl"
    if prog.exists():
        prog.unlink()

    cmd = [
        sys.executable, "-m", "mlx_vlm.train",
        "--task", "vlm",
        "--algorithm", "sft",
        "--model", model_id,
        "--data", str(data_dir),
        "--train-type", "lora",
        "--lora-rank", "16",
        "--lora-alpha", "32",
        "--batch-size", "1",
        "--iters", str(iters),
        "--val-batches", "1",
        "--steps-per-report", "1",
        "--steps-per-eval", str(iters + 10),
        "--steps-per-save", str(iters + 10),
        "--max-seq-length", "2048",
        "--grad-checkpoint",
        "--train-on-completions",
        "--progress-file", str(prog),
        "--output-path", str(run_out),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0

    res: dict = {"sft_rc": proc.returncode, "sft_wall_s": round(wall, 2)}
    if proc.returncode != 0:
        res["sft_error"] = (proc.stderr or proc.stdout)[-500:]
        return res

    events = [json.loads(line) for line in prog.read_text().splitlines() if line.strip()]
    train_evs = [e for e in events if e.get("event") == "train"]
    end_ev = next((e for e in reversed(events) if e.get("event") == "end"), {})
    val_ev = next((e for e in reversed(events) if e.get("event") == "validation"), {})

    tps_vals = [float(e["processed_tokens_per_second"]) for e in train_evs if e.get("processed_tokens_per_second")]
    mem_vals = [float(e["peak_memory"]) for e in train_evs if e.get("peak_memory")]
    act_vals = [float(e["active_memory"]) for e in train_evs if e.get("active_memory")]
    step_times = [float(e["step_time"]) for e in train_evs if e.get("step_time")]
    losses = [float(e["train_loss"]) for e in train_evs if e.get("train_loss") is not None]

    if tps_vals:
        res["sft_tps"] = round(sum(tps_vals[1:] or tps_vals) / len(tps_vals[1:] or tps_vals), 1)
    if end_ev.get("processed_tokens_per_second"):
        res["sft_e2e_tps"] = round(float(end_ev["processed_tokens_per_second"]), 1)
    if mem_vals:
        res["sft_peak_gb"] = round(max(mem_vals), 2)
    if act_vals:
        res["sft_active_gb"] = round(max(act_vals), 2)
    if step_times:
        res["sft_step_s"] = round(sum(step_times[1:] or step_times) / len(step_times[1:] or step_times), 2)
    if losses:
        res["sft_loss_start"] = round(losses[0], 3)
        res["sft_loss_end"] = round(losses[-1], 3)
    if val_ev.get("val_loss") is not None:
        res["sft_val_loss"] = round(float(val_ev["val_loss"]), 3)
        res["sft_val_acc"] = round(float(val_ev.get("val_token_accuracy", 0.0)), 4)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=CANDIDATES)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--single-infer", type=str, default=None)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()

    if args.single_infer:
        res = bench_one_inference(args.single_infer, args.image)
        print("INFER_JSON:" + json.dumps(res))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for mid in args.models:
        print(f"\n================ BENCH {mid} ================", flush=True)
        # 1. Inference in clean subprocess
        p = subprocess.run(
            [sys.executable, __file__, "--single-infer", mid, "--data-dir", str(args.data_dir), "--image", args.image, "--out", str(args.out)],
            capture_output=True, text=True,
        )
        row = {"model": mid}
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                if line.startswith("INFER_JSON:"):
                    row.update(json.loads(line[len("INFER_JSON:"):]))
        else:
            row["infer_error"] = (p.stderr or p.stdout)[-500:]
        print("  INFER:", {k: v for k, v in row.items() if k != "sft_stdout_tail"}, flush=True)

        # 2. Real SFT LoRA in clean subprocess
        sft_res = bench_one_sft(mid, args.data_dir, args.out / "sft_runs", iters=args.iters)
        row.update(sft_res)
        print("  SFT:", {k: v for k, v in sft_res.items() if k not in ("sft_events_sample",)}, flush=True)

        results.append(row)
        (args.out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print("\n================ SUMMARY ================")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
