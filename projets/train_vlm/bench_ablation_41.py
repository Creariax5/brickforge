"""Banc d'ablation architecture gelé à $0 (Issue #41) : 6 tâches Astra + arbitrage Gemma-4-31B.

Compare n'importe quel ensemble d'architectures candidates (`--candidate nom:dossier`) face à :
  - `baseline_s2_bricknet` (notre Stage 2 BF16 1-shot : 626 ELO)
  - `astra_63_text` (GPT-6.3 Astra officiel : 1 216 ELO)

Chaque dossier candidat doit contenir `<dossier>/<task_id>/mosaic.png` (4 vues horizontales).
Calcule les win-rates bidirectionnels DESIGN + ALIGN (0 biais de position), l'ELO Bradley-Terry
officiel (`elo.py`) et génère une planche comparative visuelle PNG.

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.bench_ablation_41 \\
      --candidate cand_d_qwen9b:~/brickforge_train/ablation_41/cand_d_qwen9b \\
      --out-dir ~/brickforge_train/ablation_41/eval_cand_d
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw

ABLATION_TASKS = [
    "model-002",            # Chevalier bleu à cornes ivoire & pelle
    "model-017",            # Grenouille mech verte avec yeux globuleux & cockpit
    "model-028",            # Locomotive bleue à garnitures dorées
    "model-051",            # Maison hobbit dans une colline verte à porte ronde
    "bf-green-sea-turtle",  # Tortue marine verte réaliste
    "bf-bh-astronaut",      # BrickHeadz Astronaute blanc à visière dorée
]

DEFAULT_BENCH = Path("/Users/epistudio/brickforge_train/runs/p4_stage2_bf16_runpod/bench_gate_astra.json")
DEFAULT_S2_BASELINE = Path(
    "/Users/epistudio/brickforge_train/runs/p4_stage2_bf16_runpod/gates/S2_BF16_step_009255/renders/p4_stage2_bf16_runpod_S2_BF16_s9255"
)
DEFAULT_ASTRA = Path(
    "/Users/epistudio/brickforge_train/runs/p4_stage2_bf16_runpod/gates/S2_BF16_step_009255/renders/astra_63_text"
)
DEFAULT_GEMMA_DIR = Path("/Users/epistudio/brickbench_judge/model")
DEFAULT_ELO_SCRIPT = Path("/Users/epistudio/brickbench_judge/elo.py")


def load_ablation_tasks(bench_path: Path = DEFAULT_BENCH) -> list[dict]:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in bench["tasks"]}
    return [by_id[tid] for tid in ABLATION_TASKS if tid in by_id]


def run_ablation_eval(
    candidates: dict[str, Path],
    out_dir: Path,
    *,
    include_baseline_s2: bool = True,
    include_astra: bool = True,
    bench_path: Path = DEFAULT_BENCH,
    gemma_dir: Path = DEFAULT_GEMMA_DIR,
) -> dict:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    from projets.train_vlm.relais_gemma import ALIGN_PROMPT, CHOICE_RE, DESIGN_PROMPT, PREFACE

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_ablation_tasks(bench_path)
    prompt_by_id = {t["id"]: t["prompt"] for t in tasks}

    sys_dirs: dict[str, Path] = {}
    if include_baseline_s2 and DEFAULT_S2_BASELINE.exists():
        sys_dirs["baseline_s2_bricknet"] = DEFAULT_S2_BASELINE
    for name, path in candidates.items():
        sys_dirs[name] = path
    if include_astra and DEFAULT_ASTRA.exists():
        sys_dirs["astra_63_text"] = DEFAULT_ASTRA

    # Vérifie les mosaïques disponibles par tâche (ignore les candidats crashés à 0 pièce !)
    by_task: dict[str, dict[str, Path]] = {}
    empty_tasks: dict[str, list[str]] = {}
    for tid in [t["id"] for t in tasks]:
        for sname, sdir in sys_dirs.items():
            mos = sdir / tid / "mosaic.png"
            meta_f = sdir / tid / "meta.json"
            if meta_f.exists():
                md = json.loads(meta_f.read_text(encoding="utf-8"))
                if int(md.get("n_parts", 0)) < 2:
                    empty_tasks.setdefault(sname, []).append(tid)
                    continue
            if mos.exists():
                by_task.setdefault(tid, {})[sname] = mos
    if empty_tasks:
        print(f"[ABLATION #41] ⚠️ Candidats vides/crashés exclus des duels (0 pièce) : {empty_tasks}", flush=True)

    valid_tasks = [tid for tid in [t["id"] for t in tasks] if len(by_task.get(tid, {})) >= 2]
    print(f"[ABLATION #41] Systèmes={list(sys_dirs.keys())} | Tâches arbitrables={len(valid_tasks)}/{len(tasks)}", flush=True)

    t0 = time.perf_counter()
    model, proc = load(str(gemma_dir))
    cfg = load_config(str(gemma_dir))
    print(f"[GEMMA] Chargé {gemma_dir} en {time.perf_counter()-t0:.1f}s", flush=True)

    for q in ("design", "align"):
        out_jsonl = out_dir / f"{q}.jsonl"
        prev = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()] if out_jsonl.exists() else []
        done_keys = {r["key"] for r in prev if r.get("ok")}

        jobs = []
        for tid in valid_tasks:
            s_list = sorted(by_task[tid].keys())
            for a, b in combinations(s_list, 2):
                for first, second in ((a, b), (b, a)):
                    key = f"{tid}|{first}|{second}"
                    if key not in done_keys:
                        jobs.append((tid, a, b, first, second))

        print(f"[GEMMA/{q}] {len(jobs)} duels restants (déjà faits : {len(done_keys)})", flush=True)
        tq = time.perf_counter()
        with out_jsonl.open("a", encoding="utf-8") as stream:
            for idx, (tid, a, b, first, second) in enumerate(jobs, 1):
                body = PREFACE + (DESIGN_PROMPT if q == "design" else ALIGN_PROMPT).format(
                    views=4, prompt=prompt_by_id[tid]
                )
                chat = apply_chat_template(proc, cfg, body, num_images=2, enable_thinking=False)
                res = generate(
                    model, proc, chat,
                    image=[str(by_task[tid][first]), str(by_task[tid][second])],
                    max_tokens=16, temperature=0.0, verbose=False,
                )
                reply = res.text if hasattr(res, "text") else str(res)
                mx.clear_cache()
                m = CHOICE_RE.match(reply.strip())
                if m:
                    outcome = {"ok": True, "winner": (first, second)[int(m.group(1)) - 1], "raw": reply.strip()}
                else:
                    outcome = {"ok": False, "reply": reply[-120:]}
                rec = {
                    "key": f"{tid}|{first}|{second}",
                    "pair_id": f"{tid}|{a}|{b}",
                    "task": tid,
                    "split": "model",
                    "question": q,
                    "first_system": first,
                    "second_system": second,
                    **outcome,
                }
                stream.write(json.dumps(rec) + "\n")
                stream.flush()
                dt = time.perf_counter() - tq
                print(
                    f"  [{q}] {idx:3d}/{len(jobs)} {tid:20s} | {first} vs {second} -> {outcome.get('winner', 'ERR')} ({dt/idx:.1f}s/duel)",
                    flush=True,
                )

    # ELO Bradley-Terry officiel
    elo_table = []
    if DEFAULT_ELO_SCRIPT.exists():
        elo_json = out_dir / "elo.json"
        subprocess.run(
            [sys.executable, str(DEFAULT_ELO_SCRIPT), str(out_dir / "align.jsonl"), str(out_dir / "design.jsonl"), "--out", str(elo_json)],
            check=False,
        )
        if elo_json.exists():
            elo_table = json.loads(elo_json.read_text(encoding="utf-8"))

    # Statistiques pairwise détaillées
    pairwise: dict[str, dict[str, int]] = {}
    for q in ("design", "align"):
        for ln in (out_dir / f"{q}.jsonl").read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not r.get("ok"):
                continue
            _, a, b = r["pair_id"].split("|")
            k = f"{a}_vs_{b}"
            pairwise.setdefault(k, {"design_a": 0, "design_n": 0, "align_a": 0, "align_n": 0})
            pairwise[k][f"{q}_n"] += 1
            if r["winner"] == a:
                pairwise[k][f"{q}_a"] += 1

    # Planche comparative visuelle
    ordered_sys = list(sys_dirs.keys())
    W, H = 640, 160
    sheet = Image.new("RGB", (W * len(ordered_sys) + 10 * len(ordered_sys), len(valid_tasks) * (H + 34) + 10), (22, 22, 24))
    draw = ImageDraw.Draw(sheet)
    for ri, tid in enumerate(valid_tasks):
        y = 10 + ri * (H + 34)
        for ci, sname in enumerate(ordered_sys):
            x = ci * (W + 10)
            p_info = ""
            meta_f = sys_dirs[sname] / tid / "meta.json"
            if meta_f.exists():
                md = json.loads(meta_f.read_text())
                p_info = f" ({md.get('n_parts', '?')}p, {'OK' if md.get('check_ok') else 'WARN'})"
            draw.text((x + 6, y + 6), f"{tid} · {sname}{p_info}", fill=(240, 232, 210))
            mos = by_task[tid].get(sname)
            if mos and mos.exists():
                im = Image.open(mos).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
                sheet.paste(im, (x, y + 24))
    sheet_path = out_dir / "ablation_sheet.png"
    sheet.save(sheet_path)

    report = {
        "tasks": valid_tasks,
        "systems": ordered_sys,
        "elo_table": elo_table,
        "pairwise": pairwise,
        "sheet": str(sheet_path),
    }
    (out_dir / "ablation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== ABLATION #41 SUMMARY ===", flush=True)
    for row in sorted(elo_table, key=lambda r: r.get("elo", 0), reverse=True):
        print(f"  {row['system']:24s} | Align={row['align_elo']:6.1f} | Design={row['design_elo']:6.1f} | ELO={row['elo']:6.1f}", flush=True)
    print(f"Planche : {sheet_path}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Banc d'ablation architecture #41 (6 tâches Astra + Gemma-4-31B)")
    ap.add_argument("--candidate", action="append", required=True, help="Paire nom:chemin_dossier (répétable)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-baseline-s2", action="store_true")
    ap.add_argument("--no-astra", action="store_true")
    args = ap.parse_args()

    cands: dict[str, Path] = {}
    for item in args.candidate:
        name, p_str = item.split(":", 1)
        cands[name.strip()] = Path(p_str.strip()).expanduser()

    run_ablation_eval(
        cands,
        args.out_dir,
        include_baseline_s2=not args.no_baseline_s2,
        include_astra=not args.no_astra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
