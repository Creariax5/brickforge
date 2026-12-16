"""Benchmark d'optimisation RAM 36 Go M4 Max pour Phase 4 SFT (#29) & GRPO (#31) (Issue #38).

Mesure en sous-processus isolés (RAM Metal propre à chaque essai) sur le vrai dataset
Phase 3 (`phase3_vlm/stage1`) avec le backbone champion `Qwen3.5-9B-MLX-4bit` :
  - `batch_size=1` vs `batch_size=2` (batch effectif constant = 4)
  - `lora_rank=32` vs `lora_rank=64` (`alpha=2×rank`)
  - `grad_checkpoint` ON vs OFF
  - `max_seq_length=1536` vs `2048`
  - Rollout batché GRPO `num_generations=8` (`batch_generate`)

Garde-fou strict : toute config avec `peak_memory >= 28.0 Go` est rejetée (zéro swap macOS).

Usage (Mac Studio) :
    PYTHONPATH=~/brickforge_train ~/brickforge_train/venv/bin/python -u \
      -m projets.train_vlm.bench_ram_38 \
      --data ~/brickforge_train/phase3_vlm/stage1 \
      --model mlx-community/Qwen3.5-9B-MLX-4bit \
      --out ~/brickforge_train/bench_ram_38
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RAM_CEILING_GB = 28.0

CONFIGS = [
    {"name": "r32_bs1_gc1_s1536", "rank": 32, "bs": 1, "ga": 4, "gc": True,  "seq": 1536},
    {"name": "r64_bs1_gc1_s1536", "rank": 64, "bs": 1, "ga": 4, "gc": True,  "seq": 1536},
    {"name": "r64_bs2_gc1_s1536", "rank": 64, "bs": 2, "ga": 2, "gc": True,  "seq": 1536},
    {"name": "r64_bs1_gc0_s1536", "rank": 64, "bs": 1, "ga": 4, "gc": False, "seq": 1536},
    {"name": "r64_bs2_gc1_s2048", "rank": 64, "bs": 2, "ga": 2, "gc": True,  "seq": 2048},
]


def run_sft_probe(model: str, data_dir: Path, cfg: dict, iters: int, work_dir: Path) -> dict:
    run_dir = work_dir / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    prog = run_dir / "progress.jsonl"
    if prog.exists():
        prog.unlink()
    out_p = run_dir / "out"

    cmd = [
        sys.executable, "-u", "-m", "mlx_vlm.train",
        "--task", "vlm",
        "--algorithm", "sft",
        "--model", model,
        "--data", str(data_dir),
        "--train-type", "lora",
        "--lora-rank", str(cfg["rank"]),
        "--lora-alpha", str(cfg["rank"] * 2),
        "--learning-rate", "1e-4",
        "--batch-size", str(cfg["bs"]),
        "--gradient-accumulation-steps", str(cfg["ga"]),
        "--iters", str(iters),
        "--val-batches", "1",
        "--steps-per-report", "4",
        "--steps-per-eval", "999999",
        "--steps-per-save", "999999",
        "--max-seq-length", str(cfg["seq"]),
        "--seed", "42",
        "--progress-file", str(prog),
        "--output-path", str(out_p),
        "--train-on-completions",
        "--grad-checkpoint" if cfg["gc"] else "--no-grad-checkpoint",
    ]

    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    wall_s = round(time.perf_counter() - t0, 1)

    pts = []
    if prog.exists():
        for line in prog.read_text(errors="ignore").splitlines():
            try:
                ev = json.loads(line)
                if ev.get("event") == "train":
                    pts.append(ev)
            except Exception:
                pass

    if p.returncode != 0 or not pts:
        tail = (p.stderr or p.stdout or "")[-400:]
        return {**cfg, "ok": False, "rc": p.returncode, "wall_s": wall_s, "error": tail}

    # Prend les points après le 1er palier de warmup Metal
    steady = pts[1:] if len(pts) > 1 else pts
    avg_tps = sum(e.get("processed_tokens_per_second") or e.get("tokens_per_second") or 0.0 for e in steady) / len(steady)
    avg_e2e_tps = sum(e.get("end_to_end_tokens_per_second") or avg_tps for e in steady) / len(steady)
    peak_gb = max(float(e.get("peak_memory") or 0.0) for e in pts)
    active_gb = max(float(e.get("active_memory") or 0.0) for e in pts)
    safe = peak_gb < RAM_CEILING_GB

    return {
        **cfg,
        "ok": True,
        "safe_ram": safe,
        "wall_s": wall_s,
        "tps": round(avg_tps, 1),
        "e2e_tps": round(avg_e2e_tps, 1),
        "peak_gb": round(peak_gb, 2),
        "active_gb": round(active_gb, 2),
        "last_loss": round(float(pts[-1].get("train_loss", 0.0)), 4),
    }


def _worker_grpo_rollout(model: str, batch_n: int, max_tokens: int) -> None:
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, load
    from mlx_vlm.generate import batch_generate

    m, proc = load(model)
    prompts = [
        apply_chat_template(
            proc, m.config,
            f"Build a LEGO model matching this description. Output the BrickNet connector graph.\nDescription: A small colorful LEGO vehicle #{i}",
            num_images=0, enable_thinking=False,
        )
        for i in range(batch_n)
    ]
    t0 = time.perf_counter()
    res = batch_generate(m, proc, prompts=prompts, max_tokens=max_tokens, temperature=0.7, verbose=False)
    dt = time.perf_counter() - t0
    tot_tok = sum(len(proc.tokenizer.encode(t, add_special_tokens=False)) for t in res.texts)
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(json.dumps({
        "batch_n": batch_n,
        "max_tokens": max_tokens,
        "total_tokens": tot_tok,
        "elapsed_s": round(dt, 2),
        "agg_tps": round(tot_tok / max(dt, 1e-6), 1),
        "peak_gb": round(peak_gb, 2),
        "safe_ram": peak_gb < RAM_CEILING_GB,
    }))


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark RAM 36 Go M4 Max (#38)")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--data", type=Path, default=Path.home() / "brickforge_train" / "phase3_vlm" / "stage1")
    ap.add_argument("--out", type=Path, default=Path.home() / "brickforge_train" / "bench_ram_38")
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--_worker-rollout", type=int, default=0)
    args = ap.parse_args()

    if args._worker_rollout > 0:
        _worker_grpo_rollout(args.model, args._worker_rollout, max_tokens=192)
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="bench38_") as td:
        work = Path(td)
        for cfg in CONFIGS:
            print(f"\n▶ Test SFT {cfg['name']} ...", flush=True)
            try:
                row = run_sft_probe(args.model, args.data, cfg, args.iters, work)
            except Exception as exc:
                row = {**cfg, "ok": False, "error": str(exc)}
            results.append(row)
            if row.get("ok"):
                badge = "✅ SAFE" if row["safe_ram"] else "⚠️ >28Go"
                print(
                    f"  {badge} | tps={row['tps']} (e2e={row['e2e_tps']}) | "
                    f"peak={row['peak_gb']} Go | active={row['active_gb']} Go | wall={row['wall_s']}s",
                    flush=True,
                )
            else:
                print(f"  ❌ FAIL: {str(row.get('error', ''))[:160]}", flush=True)

    # Test GRPO rollout batch=4 vs batch=8
    rollouts = []
    for bn in (4, 8):
        print(f"\n▶ Test GRPO Rollout batch={bn} ...", flush=True)
        p = subprocess.run(
            [sys.executable, "-u", __file__, "--model", args.model, "--_worker-rollout", str(bn)],
            capture_output=True, text=True, timeout=180,
        )
        if p.returncode == 0:
            lines = [l for l in p.stdout.splitlines() if l.strip().startswith("{")]
            if lines:
                r = json.loads(lines[-1])
                rollouts.append(r)
                print(f"  ✅ batch={bn} | agg_tps={r['agg_tps']} tok/s | peak={r['peak_gb']} Go | {r['elapsed_s']}s", flush=True)
        else:
            rollouts.append({"batch_n": bn, "ok": False, "error": (p.stderr or "")[-200:]})
            print(f"  ❌ batch={bn} fail", flush=True)

    summary = {"model": args.model, "ram_ceiling_gb": RAM_CEILING_GB, "sft": results, "grpo_rollouts": rollouts}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== RÉSUMÉ #38 ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
