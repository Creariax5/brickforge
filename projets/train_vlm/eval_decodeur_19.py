"""Évaluation Issue #19 : Décodage libre vs Décodage contraint physique sur mini-SFT Qwen3.5-4B."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import bricknet
from mlx_vlm import apply_chat_template, load

from projets.train_vlm.decodeur_contraint import generate_constrained


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max-parts", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(l) for l in args.prompts.read_text().splitlines() if l.strip()][: args.n]

    print(f"Loading {args.model} + adapter {args.adapter}...", flush=True)
    model, processor = load(args.model, adapter_path=args.adapter)
    config = model.config

    results = {"free": [], "constrained": []}

    for mode, constrained in [("free", False), ("constrained", True)]:
        print(f"\n=== MODE: {mode} (n={len(prompts)}) ===", flush=True)
        for idx, row in enumerate(prompts):
            pid = row["id"]
            user_text = (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {row['prompt']}"
            )
            chat = apply_chat_template(processor, config, user_text, num_images=0, enable_thinking=False)
            text, st = generate_constrained(
                model,
                processor,
                chat,
                image=None,
                max_parts=args.max_parts,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                constrained=constrained,
                seed=1000 + idx,
            )
            n_act, invalid, colls = bricknet.score_text(text, collision=True) if text.strip() else (0, 0, [])
            is_valid = (n_act >= 2) and (invalid is None) and (colls == [])
            first_err = invalid if invalid is not None else (min(colls) if colls else n_act)
            rec = {
                "id": pid,
                "n_actions": n_act,
                "invalid": invalid,
                "n_collisions": len(colls) if colls is not None else None,
                "valid_100pct": is_valid,
                "clean_prefix": first_err,
                "stats": asdict(st),
            }
            results[mode].append(rec)
            print(
                f"  [{idx+1:02d}/{len(prompts)}] {pid:22s} | parts={n_act:2d} | valid={str(is_valid):5s} "
                f"| inv={str(invalid):4s} | colls={str(rec['n_collisions']):3s} "
                f"| ms={st.total_ms:6.0f} (phys={st.physics_ms:4.1f}, rb={st.rollback_ms:3.1f}) "
                f"| rej_syn={st.rejected_node_syntax+st.rejected_edge_syntax} rej_col={st.rejected_collision} rep={st.repaired_edges}",
                flush=True,
            )

    def summarize(rows: list[dict]) -> dict:
        n = len(rows)
        val_rate = sum(r["valid_100pct"] for r in rows) / max(n, 1)
        avg_parts = statistics.mean(r["n_actions"] for r in rows)
        avg_prefix = statistics.mean(r["clean_prefix"] for r in rows)
        avg_ms = statistics.mean(r["stats"]["total_ms"] for r in rows)
        avg_phys = statistics.mean(r["stats"]["physics_ms"] for r in rows)
        avg_rb = statistics.mean(r["stats"]["rollback_ms"] for r in rows)
        avg_toks = statistics.mean(r["stats"]["generated_tokens"] for r in rows)
        ms_per_part = avg_ms / max(avg_parts, 1e-6)
        return {
            "n": n,
            "valid_rate": round(val_rate, 4),
            "avg_parts": round(avg_parts, 2),
            "avg_clean_prefix": round(avg_prefix, 2),
            "avg_total_ms": round(avg_ms, 1),
            "ms_per_part": round(ms_per_part, 1),
            "avg_physics_ms": round(avg_phys, 2),
            "avg_rollback_ms": round(avg_rb, 2),
            "avg_generated_tokens": round(avg_toks, 1),
            "total_rej_syntax": sum(r["stats"]["rejected_node_syntax"] + r["stats"]["rejected_edge_syntax"] for r in rows),
            "total_rej_collision": sum(r["stats"]["rejected_collision"] for r in rows),
            "total_repairs": sum(r["stats"]["repaired_edges"] for r in rows),
        }

    s_free = summarize(results["free"])
    s_con = summarize(results["constrained"])
    overhead_pct = ((s_con["ms_per_part"] / max(s_free["ms_per_part"], 1e-6)) - 1.0) * 100.0
    summary = {
        "free": s_free,
        "constrained": s_con,
        "ms_per_part_overhead_pct": round(overhead_pct, 2),
        "physics_share_of_total_pct": round(100.0 * s_con["avg_physics_ms"] / max(s_con["avg_total_ms"], 1e-6), 2),
    }

    (args.out / "eval_results.json").write_text(json.dumps({"summary": summary, "details": results}, indent=2))
    print("\n================ SUMMARY #19 ================")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
