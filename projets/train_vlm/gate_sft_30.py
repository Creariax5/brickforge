"""Gate SFT -> RL automatique (J2, J4, J6) : validité >90 % + ELO Gemma 4 31B (Issue #30).

Orchestre proprement un bilan de passage SFT -> RL sur un run géré par `runner.py` :
  1. Pause atomique du trainer (si actif) + attente fin de process (isolation 36 Go RAM).
  2. Génération sur un sous-ensemble équilibré de `bench_v1` (décodage contraint anti-boucle)
     et calcul exact de la validité physique (`bricknet.score_text`) + craftsmanship (`recompense_rl`).
  3. Copie des ancres `astra_63_text` / `human_val` (+ éventuel checkpoint de référence antérieur),
     puis arbitrage officiel **Gemma 4 31B** (DESIGN + ALIGN bidirectionnels) + export `dpo_pairs.jsonl`.
  4. Évaluation objective des 3 critères GO/NO-GO (`valid >= 90 %`, progression ELO, structure LEGO),
     mise à jour de `run_dir/elo_history.jsonl` (courbe ELO live dans le dashboard) et rapport Markdown.
  5. Reprise automatique du trainer (sauf `--no-resume`).

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.gate_sft_30 \\
      --run-dir ~/brickforge_train/runs/p4_stage1_9b_vlm \\
      --label J2 --max-tasks 12
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import bricknet

from projets.train_vlm.recompense_rl import evaluate_all_rewards
from projets.train_vlm.relais_gemma import DEFAULT_GEMMA_DIR, MIN_FREE_DISK_GB
from projets.train_vlm.runner import _pid_alive, collect_system_telemetry


def evaluate_gate_criteria(
    *,
    valid_pct: float,
    avg_parts: float,
    avg_craftsmanship: float,
    elo: float | None,
    design_elo: float | None,
    align_elo: float | None,
    baseline_elo: float | None = None,
    astra_elo: float | None = None,
    min_valid_pct: float = 90.0,
    min_avg_parts: float = 20.0,
    min_craftsmanship: float = 0.55,
    min_elo_gain: float = 50.0,
) -> dict[str, Any]:
    """Évalue objectivement les critères GO / PROLONGER SFT du Gate #30."""
    checks: dict[str, dict[str, Any]] = {
        "physical_validity": {
            "passed": valid_pct >= min_valid_pct,
            "value": round(valid_pct, 2),
            "threshold": min_valid_pct,
            "detail": f"{valid_pct:.1f} % valides (cible >= {min_valid_pct:.0f} %)",
        },
        "structure_and_parts": {
            "passed": (avg_parts >= min_avg_parts) and (avg_craftsmanship >= min_craftsmanship),
            "value": {"avg_parts": round(avg_parts, 1), "avg_craftsmanship": round(avg_craftsmanship, 3)},
            "threshold": {"min_avg_parts": min_avg_parts, "min_craftsmanship": min_craftsmanship},
            "detail": f"moy={avg_parts:.1f} p., craftsmanship={avg_craftsmanship:.3f} (cibles >= {min_avg_parts:.0f} p. & >= {min_craftsmanship:.2f})",
        },
    }

    if elo is not None and baseline_elo is not None:
        gain = elo - baseline_elo
        checks["elo_progression"] = {
            "passed": gain >= min_elo_gain,
            "value": round(gain, 1),
            "threshold": min_elo_gain,
            "detail": f"ELO {elo:.0f} vs base {baseline_elo:.0f} (gain {gain:+.0f}, cible >= +{min_elo_gain:.0f})",
        }
    elif elo is not None:
        # Sans baseline antérieure, on exige au moins de dépasser 900 ELO (au-dessus d'un modèle baby ~820)
        checks["elo_progression"] = {
            "passed": elo >= 900.0,
            "value": round(elo, 1),
            "threshold": 900.0,
            "detail": f"ELO {elo:.0f} (cible initiale >= 900)",
        }
    else:
        checks["elo_progression"] = {
            "passed": False,
            "value": None,
            "threshold": min_elo_gain,
            "detail": "ELO Gemma indisponible",
        }

    all_ok = all(c["passed"] for c in checks.values())
    if all_ok:
        verdict = "GO_RL"
        recommendation = "Tous les critères du Gate #30 sont validés : feu vert pour enchaîner la Phase 5 (RL GRPO + DPO)."
    elif checks["physical_validity"]["passed"] and not checks["elo_progression"]["passed"]:
        verdict = "PROLONGER_SFT"
        recommendation = "Validité physique OK mais ELO/alignement encore en progression : poursuivre le SFT 1–2 jours (ou passer en Stage 2) avant le RL."
    else:
        verdict = "AJUSTER_SFT"
        recommendation = "Critère bloquant non atteint : inspecter les rendus, vérifier le décodeur contraint et prolonger/ajuster le SFT."

    gap_astra = round(elo - astra_elo, 1) if (elo is not None and astra_elo is not None) else None
    return {
        "verdict": verdict,
        "go_rl": all_ok,
        "recommendation": recommendation,
        "elo": round(elo, 1) if elo is not None else None,
        "design_elo": round(design_elo, 1) if design_elo is not None else None,
        "align_elo": round(align_elo, 1) if align_elo is not None else None,
        "gap_vs_astra_elo": gap_astra,
        "checks": checks,
    }


def format_gate_report_md(report: dict[str, Any]) -> str:
    ev = report["evaluation"]
    icon = "✅ GO PHASE 5 (RL)" if ev["go_rl"] else ("⏳ PROLONGER SFT" if ev["verdict"] == "PROLONGER_SFT" else "⚠️ AJUSTER SFT")
    lines = [
        f"# Gate SFT → RL (`{report['label']}`) — {icon}",
        "",
        f"- **Run** : `{report['run_name']}` (step **`{report['step']}`**, modèle `{report['model']}`)",
        f"- **Date** : `{report['timestamp']}` · **Tâches évaluées** : `{report['n_tasks']}`",
        f"- **Verdict** : **{ev['verdict']}** — {ev['recommendation']}",
        "",
        "## Critères du Gate #30",
        "| Critère | Mesure | Statut |",
        "|---|---|---|",
    ]
    for name, c in ev["checks"].items():
        st = "✅ PASS" if c["passed"] else "❌ FAIL"
        lines.append(f"| `{name}` | {c['detail']} | {st} |")

    if report.get("elo_table"):
        lines.extend([
            "",
            "## Classement ELO Gemma 4 31B",
            "| Système | Align ELO | Design ELO | **ELO Combiné** |",
            "|---|---:|---:|---:|",
        ])
        for row in sorted(report["elo_table"], key=lambda r: r.get("elo", 0), reverse=True):
            lines.append(
                f"| `{row['system']}` | {row.get('align_elo', 0):.0f} | "
                f"{row.get('design_elo', 0):.0f} | **{row.get('elo', 0):.0f}** |"
            )

    lines.append("")
    lines.append(f"- Paires DPO unanimes collectées : **`{report.get('dpo_pairs_exported', 0)}`**")
    return "\n".join(lines) + "\n"


def _build_balanced_bench(bench_path: Path, out_path: Path, max_tasks: int = 12) -> list[dict]:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    tasks = bench["tasks"]
    # Équilibre : ~60 % BrickBench officiels (model-*), ~20 % val humain, ~20 % custom bf-*
    models = [t for t in tasks if t["id"].startswith("model-")]
    vals = [t for t in tasks if t["id"].startswith("val-") or t.get("source") == "bricknet_val"]
    bfs = [t for t in tasks if t["id"].startswith("bf-")]

    n_m = min(len(models), max(1, round(max_tasks * 0.55)))
    n_b = min(len(bfs), max(1, round(max_tasks * 0.25)))
    n_v = min(len(vals), max(0, max_tasks - n_m - n_b))
    picked = models[:n_m] + bfs[:n_b] + vals[:n_v]
    if len(picked) < max_tasks:
        seen = {t["id"] for t in picked}
        for t in tasks:
            if t["id"] not in seen and len(picked) < max_tasks:
                picked.append(t)
                seen.add(t["id"])
    sub = {"version": bench.get("version", "v1"), "tasks": picked}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sub, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return picked


def _audit_generated_dir(sys_dir: Path, prompt_by_id: dict[str, str]) -> dict[str, Any]:
    rows = []
    for tdir in sorted(p for p in sys_dir.iterdir() if p.is_dir()):
        tid = tdir.name
        p_file = tdir / "path.txt"
        txt = p_file.read_text(encoding="utf-8").strip() if p_file.exists() else ""
        if txt:
            n_act, inv, colls = bricknet.score_text(txt + "\n", collision=True)
            ok = (n_act >= 2) and (inv is None) and (colls == [])
            rew = evaluate_all_rewards(prompt_by_id.get(tid, ""), txt)
        else:
            n_act, ok = 0, False
            rew = {"weighted_total": 0.0, "reward_lego_craftsmanship": 0.0}
        rows.append({
            "task_id": tid,
            "n_parts": int(n_act),
            "valid": bool(ok),
            "weighted_total": float(rew.get("weighted_total", 0.0)),
            "craftsmanship": float(rew.get("reward_lego_craftsmanship", 0.0)),
        })
    n = max(len(rows), 1)
    return {
        "n_tasks": len(rows),
        "valid_pct": round(100.0 * sum(1 for r in rows if r["valid"]) / n, 2),
        "avg_parts": round(statistics.mean(r["n_parts"] for r in rows), 2) if rows else 0.0,
        "avg_craftsmanship": round(statistics.mean(r["craftsmanship"] for r in rows), 4) if rows else 0.0,
        "avg_physics_reward": round(statistics.mean(r["weighted_total"] for r in rows), 4) if rows else 0.0,
        "per_task": rows,
    }


def _copy_anchors(baselines_dir: Path, renders_dir: Path, task_ids: set[str], extra_anchor_dir: Path | None = None) -> list[str]:
    copied = []
    if baselines_dir.exists():
        for sys_name in ("astra_63_text", "human_val"):
            sdir = baselines_dir / sys_name
            if not sdir.exists():
                continue
            cnt = 0
            for tid in task_ids:
                mos = sdir / tid / "mosaic.png"
                if mos.exists():
                    dst = renders_dir / sys_name / tid
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(mos, dst / "mosaic.png")
                    cnt += 1
            if cnt:
                copied.append(f"{sys_name}({cnt})")
        # Compléter bf-green-sea-turtle / bf-maneki-neko d'astra_63 dans astra_63_text si absents
        old_astra = baselines_dir / "astra_63"
        if old_astra.exists():
            for tid in task_ids:
                src = old_astra / tid / "mosaic.png"
                dst = renders_dir / "astra_63_text" / tid / "mosaic.png"
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
    if extra_anchor_dir and extra_anchor_dir.exists():
        name = extra_anchor_dir.name
        cnt = 0
        for tid in task_ids:
            mos = extra_anchor_dir / tid / "mosaic.png"
            if mos.exists():
                dst = renders_dir / name / tid
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(mos, dst / "mosaic.png")
                cnt += 1
        if cnt:
            copied.append(f"{name}({cnt})")
    return copied


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate SFT -> RL automatique J2/J4/J6 (#30)")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--label", default="J2", help="Étiquette du jalon (ex. J2, J4, J6)")
    ap.add_argument("--bench", type=Path, default=Path.home() / "brickforge_train" / "bench_v1.json")
    ap.add_argument("--baselines-dir", type=Path, default=Path.home() / "brickforge_train" / "bench_v1_baselines")
    ap.add_argument("--baseline-renders", type=Path, default=None, help="Dossier optionnel d'un checkpoint antérieur (ancre de progression)")
    ap.add_argument("--baseline-elo", type=float, default=None, help="ELO de référence antérieur si déjà mesuré")
    ap.add_argument("--gemma-dir", type=Path, default=DEFAULT_GEMMA_DIR)
    ap.add_argument("--max-tasks", type=int, default=12)
    ap.add_argument("--max-parts", type=int, default=100)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_dir = args.run_dir
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    st = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    step = int(st.get("last_iteration", 0) or 0)
    model_id = cfg.get("model", "mlx-community/Qwen3.5-9B-MLX-4bit")

    if args.dry_run:
        ev = evaluate_gate_criteria(
            valid_pct=95.8,
            avg_parts=52.0,
            avg_craftsmanship=0.72,
            elo=1080.0,
            design_elo=1095.0,
            align_elo=1065.0,
            baseline_elo=835.0,
            astra_elo=1343.0,
        )
        rep = {
            "label": args.label,
            "run_name": run_dir.name,
            "step": step,
            "model": model_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "n_tasks": args.max_tasks,
            "dry_run": True,
            "evaluation": ev,
            "elo_table": [
                {"system": "astra_63_text", "align_elo": 1347, "design_elo": 1339, "elo": 1343},
                {"system": f"{run_dir.name}_{args.label}", "align_elo": 1065, "design_elo": 1095, "elo": 1080},
            ],
            "dpo_pairs_exported": 12,
        }
        print(format_gate_report_md(rep))
        return 0

    tel = collect_system_telemetry(run_dir)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GB:
        print(f"❌ SSD insuffisant ({tel['disk_free_gb']} Go < {MIN_FREE_DISK_GB} Go).", file=sys.stderr)
        return 2

    was_running = st.get("state") == "running" and _pid_alive(st.get("supervisor_pid"))
    if was_running:
        print(f"[GATE {args.label}] 1/5 Pause atomique du trainer...", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "projets.train_vlm.runner", "pause", "--run-dir", str(run_dir), "--wait", "90"], check=False)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 90.0:
            st_now = json.loads((run_dir / "status.json").read_text())
            if not _pid_alive(st_now.get("supervisor_pid")):
                break
            time.sleep(1.0)
        st = json.loads((run_dir / "status.json").read_text())
        step = int(st.get("last_iteration", step) or step)

    gate_root = run_dir / "gates" / f"{args.label}_step_{step:06d}"
    renders_dir = gate_root / "renders"
    judge_dir = gate_root / "judge"
    renders_dir.mkdir(parents=True, exist_ok=True)
    judge_dir.mkdir(parents=True, exist_ok=True)

    bench_sub = gate_root / "bench_gate.json"
    picked = _build_balanced_bench(args.bench, bench_sub, max_tasks=args.max_tasks)
    prompt_by_id = {t["id"]: t["prompt"] for t in picked}
    task_ids = set(prompt_by_id.keys())

    adapter = run_dir / "checkpoints" / "best_val"
    if not (adapter / "adapters.safetensors").exists():
        adapter = run_dir / "checkpoints" / "latest"
    if not (adapter / "adapters.safetensors").exists():
        adapter = run_dir / "out"

    sys_name = f"{run_dir.name}_{args.label}_s{step}"
    try:
        print(f"[GATE {args.label}] 2/5 Génération contrainte ({len(picked)} tâches, adapter={adapter.name})...", flush=True)
        subprocess.check_call([
            sys.executable, "-u", "-m", "projets.train_vlm.relais_gemma",
            "--_worker-gen",
            "--model", model_id,
            "--adapter", str(adapter),
            "--bench", str(bench_sub),
            "--out", str(renders_dir),
            "--system-name", sys_name,
            "--max-tasks", str(len(picked)),
            "--max-parts", str(args.max_parts),
            "--n-candidates", "1",
            "--tile", str(args.tile),
        ])

        phys = _audit_generated_dir(renders_dir / sys_name, prompt_by_id)
        anchors = _copy_anchors(args.baselines_dir, renders_dir, task_ids, extra_anchor_dir=args.baseline_renders)
        print(f"[GATE {args.label}] 3/5 Validité={phys['valid_pct']:.1f}% | moy={phys['avg_parts']:.1f}p | craft={phys['avg_craftsmanship']:.3f} | Ancres={anchors}", flush=True)

        print(f"[GATE {args.label}] 4/5 Arbitrage Gemma 4 31B (RAM dédiée) + export DPO...", flush=True)
        subprocess.check_call([
            sys.executable, "-u", "-m", "projets.train_vlm.relais_gemma",
            "--_worker-judge",
            "--renders-dir", str(renders_dir),
            "--bench", str(bench_sub),
            "--out", str(judge_dir),
            "--gemma-dir", str(args.gemma_dir),
            "--tile", str(args.tile),
            "--export-dpo",
        ])

        elo_table = json.loads((judge_dir / "elo.json").read_text()) if (judge_dir / "elo.json").exists() else []
        me = next((r for r in elo_table if r.get("system") == sys_name), {})
        astra = next((r for r in elo_table if r.get("system") == "astra_63_text"), {})
        dpo_file = judge_dir / "dpo_pairs.jsonl"
        n_dpo = sum(1 for l in dpo_file.read_text().splitlines() if l.strip()) if dpo_file.exists() else 0

        # Cherche un éventuel ELO antérieur dans elo_history.jsonl si --baseline-elo non fourni
        base_elo = args.baseline_elo
        hist_file = run_dir / "elo_history.jsonl"
        if base_elo is None and hist_file.exists():
            prev_rows = [json.loads(l) for l in hist_file.read_text().splitlines() if l.strip()]
            prev_elos = [r["elo"] for r in prev_rows if r.get("elo") is not None]
            if prev_elos:
                base_elo = float(prev_elos[0])

        ev = evaluate_gate_criteria(
            valid_pct=phys["valid_pct"],
            avg_parts=phys["avg_parts"],
            avg_craftsmanship=phys["avg_craftsmanship"],
            elo=me.get("elo"),
            design_elo=me.get("design_elo"),
            align_elo=me.get("align_elo"),
            baseline_elo=base_elo,
            astra_elo=astra.get("elo"),
        )
        report = {
            "label": args.label,
            "run_name": run_dir.name,
            "step": step,
            "model": model_id,
            "adapter": str(adapter),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "n_tasks": len(picked),
            "anchors": anchors,
            "physics_audit": phys,
            "evaluation": ev,
            "elo_table": elo_table,
            "dpo_pairs_exported": n_dpo,
        }
        (gate_root / "gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md = format_gate_report_md(report)
        (gate_root / "gate_report.md").write_text(md, encoding="utf-8")

        # Enregistre dans elo_history.jsonl pour la courbe ELO live du dashboard !
        if me.get("elo") is not None:
            hist_entry = {
                "step": step,
                "label": args.label,
                "timestamp": report["timestamp"],
                "system": sys_name,
                "elo": me.get("elo"),
                "design_elo": me.get("design_elo"),
                "align_elo": me.get("align_elo"),
                "valid_pct": phys["valid_pct"],
                "verdict": ev["verdict"],
                "all_systems": elo_table,
            }
            with hist_file.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(hist_entry, ensure_ascii=False) + "\n")

        print("\n" + md, flush=True)
    finally:
        if was_running and not args.no_resume:
            print(f"[GATE {args.label}] 5/5 Reprise automatique du trainer {run_dir.name}...", flush=True)
            subprocess.run([sys.executable, "-u", "-m", "projets.train_vlm.runner", "resume", "--run-dir", str(run_dir), "--detach"], check=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
