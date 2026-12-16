"""Orchestrateur « Relais RAM 36 Go » : Pause trainer -> Juge Gemma 4 31B -> Reprise (Issue #25).

Sur Apple M4 Max 36 Go, le trainer Qwen3.5 (~10–14 Go) et le juge officiel Gemma 4 31B 4-bit
(~18,4 Go) ne doivent jamais tourner simultanément pour éviter tout swap.

Ce script orchestre 3 sous-processus strictement séquentiels (RAM libérée à 100 % entre chaque) :
  1. Pause propre du trainer (`runner.cmd_pause`) + vérification disparition du PID + garde-fou SSD ≥30 Go.
  2. Sous-processus A (génération + rendu GPU ModernGL) : génère les modèles `bench_v1` (ou K candidats
     par prompt en mode DPO) avec le décodeur contraint physique et écrit les mosaïques 4 vues.
  3. Sous-processus B (Gemma 4 31B MLX) : arbitre en duels bidirectionnels (DESIGN + ALIGN, prompts
     officiels BrickBench), met à jour `elo_history.jsonl` (pour le Dashboard) et/ou extrait des paires
     `(chosen, rejected)` unanimes pour DPO / Expert Iteration.
  4. Reprise automatique du trainer (`runner.py resume --detach`) s'il était actif avant le relais.

Usages :
  # Relais complet sur un run en cours (ou en pause) contre des systèmes de référence
  python -m projets.train_vlm.relais_gemma --run-dir ~/brickforge_train/runs/mon_run \
    --bench ~/brickforge_train/bench_v1.json --ref-renders ~/brickforge_train/bench_renders

  # Arbitrage multi-systèmes (ex. exp20 A vs B vs C) sans trainer actif
  python -m projets.train_vlm.relais_gemma --judge-only \
    --renders-dir ~/brickforge_train/exp20/duel_renders \
    --bench ~/brickforge_train/bench_v1.json --out ~/brickforge_train/exp20/duel_elo
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

from PIL import Image

from projets.train_vlm.runner import _pid_alive, cmd_pause, collect_system_telemetry

MIN_FREE_DISK_GB = 30.0
DEFAULT_GEMMA_DIR = Path.home() / "brickbench_judge" / "model"
DEFAULT_ELO_SCRIPT = Path.home() / "brickbench_judge" / "elo.py"

# Prompts officiels BrickBench (moteur/brickagent/scripts/judge.py)
DESIGN_PROMPT = """You are shown two LEGO builds. The first {views} images are Build A, photographed from
{views} angles. The next {views} images are Build B, the same {views} angles.

Pick the build that looks better designed, judged against the build quality you would
expect from an official LEGO set. Look at how well the pieces are used, not at the
subject: what a build depicts carries no weight here, and neither does how appealing you
find it.

Both builds were rendered by the same software with identical lighting and background, so
image quality carries no information.

Reply with a single digit and nothing else: 1 if the first build is the better
answer to this question, 2 if the second is."""

ALIGN_PROMPT = """Two people were given the same description and each built it out of LEGO.

Description:
{prompt}

The first {views} images are Build A, photographed from {views} angles. The next {views}
images are Build B, the same {views} angles.

Pick the build that better matches the description. Work through the description point by
point: the subject, the parts it says the build should have, their arrangement, and any
colours, counts or relations it states. A build that covers more of what was asked for
wins, whatever its build quality.

Reply with a single digit and nothing else: 1 if the first build is the better
answer to this question, 2 if the second is."""

PREFACE = (
    "The first image shows every view of one build, tiled. The second image shows "
    "the other build the same way.\n\n"
)
CHOICE_RE = re.compile(r"\A\s*([12])\s*\Z")


def _parse_winner(raw: str) -> str | None:
    """Parse le verdict Gemma 4 31B ('1'/'2' officiel BrickBench -> 'A'/'B')."""
    txt = (raw or "").strip()
    m = CHOICE_RE.match(txt)
    if m:
        return "A" if m.group(1) == "1" else "B"
    low = txt.lower()
    if low in ("a", "build a", "model a", "1."):
        return "A"
    if low in ("b", "build b", "model b", "2."):
        return "B"
    return None


def _wait_pid_exit(pid: int | None, timeout: float = 60.0) -> None:
    if not pid:
        return
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not _pid_alive(pid):
            return
        time.sleep(0.5)
    raise TimeoutError(f"Le processus {pid} ne s'est pas arrêté sous {timeout} s")


def _build_horizontal_mosaic(views: list[Image.Image], tile: int = 512) -> Image.Image:
    sheet = Image.new("RGB", (len(views) * tile, tile), (242, 245, 247))
    for i, im in enumerate(views):
        sheet.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (i * tile, 0))
    return sheet


def worker_generate_renders(
    model_id: str,
    adapter_dir: str,
    bench_path: Path,
    out_dir: Path,
    system_name: str,
    max_tasks: int = 10,
    max_parts: int = 80,
    n_candidates: int = 1,
    temperature: float = 0.65,
    tile: int = 512,
) -> None:
    """Sous-processus A : génère les modèles LEGO + mosaïques 4 vues (ModernGL), puis quitte (RAM=0)."""
    import bricknet
    from mlx_vlm import apply_chat_template, load
    from projets.train_vlm.decodeur_contraint import generate_constrained
    from projets.train_vlm.rendu_rapide import FastBrickRenderer
    from projets.train_vlm.preparer_exp20 import auto_upright_mats

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    tasks = bench["tasks"][:max_tasks]
    model, proc = load(model_id, adapter_path=adapter_dir if Path(adapter_dir, "adapters.safetensors").exists() else None)
    meta_rows = []

    with FastBrickRenderer(size=tile) as rend:
        for t_idx, task in enumerate(tasks):
            tid = task["id"]
            prompt_txt = task["prompt"]
            user_txt = (
                "Build a LEGO model matching this description. Output the BrickNet connector graph.\n"
                f"Description: {prompt_txt}"
            )
            chat = apply_chat_template(proc, model.config, user_txt, num_images=0, enable_thinking=False)

            for c_idx in range(n_candidates):
                sys_tag = system_name if n_candidates == 1 else f"{system_name}_c{c_idx}"
                t_dir = out_dir / sys_tag / tid
                t_dir.mkdir(parents=True, exist_ok=True)

                path_txt, st = generate_constrained(
                    model,
                    proc,
                    chat,
                    max_parts=max_parts,
                    max_tokens=1600,
                    temperature=temperature,
                    constrained=True,
                    seed=2000 + t_idx * 17 + c_idx,
                )
                (t_dir / "path.txt").write_text(path_txt, encoding="utf-8")

                n_act, inv, colls = bricknet.score_text(path_txt, collision=True) if path_txt.strip() else (0, 0, [])
                ok = (n_act >= 2) and (inv is None) and (colls == [])
                if path_txt.strip() and n_act >= 1:
                    res = bricknet.parse_sample(path_txt)
                    g = bricknet.tree_to_graph(res.tree)
                    mats = auto_upright_mats(bricknet.decode_graph(g))
                    views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 125.0, 215.0, 305.0))
                else:
                    views = [Image.new("RGB", (tile, tile), (242, 245, 247)) for _ in range(4)]

                for vi, im in enumerate(views):
                    im.save(t_dir / f"view_{vi:04d}.png")
                _build_horizontal_mosaic(views, tile=tile).save(t_dir / "mosaic.png")

                meta_rows.append({
                    "system": sys_tag,
                    "task_id": tid,
                    "n_parts": n_act,
                    "valid": ok,
                    "total_ms": st.total_ms,
                    "physics_ms": st.physics_ms,
                })
                print(f"  [GEN] {sys_tag} | {tid:22s} | parts={n_act:2d} | valid={ok} | {st.total_ms:.0f} ms", flush=True)

    (out_dir / f"gen_meta_{system_name}.json").write_text(json.dumps(meta_rows, indent=2))
    del model, proc
    gc.collect()


def worker_judge_gemma(
    renders_dir: Path,
    bench_path: Path,
    out_dir: Path,
    gemma_dir: Path,
    questions: tuple[str, ...] = ("design", "align"),
    tile: int = 512,
    export_dpo: bool = False,
) -> None:
    """Sous-processus B : charge Gemma 4 31B en exclusivité sur les 36 Go, juge tous les duels bidirectionnels."""
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    out_dir.mkdir(parents=True, exist_ok=True)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    prompt_by_id = {t["id"]: t["prompt"] for t in bench["tasks"]}

    # Discover systems and ensure mosaic.png exists for each (system, task)
    systems = sorted(p.name for p in renders_dir.iterdir() if p.is_dir())
    by_task: dict[str, dict[str, Path]] = {}
    for s in systems:
        for tdir in sorted((renders_dir / s).iterdir()):
            if not tdir.is_dir() or tdir.name not in prompt_by_id:
                continue
            mos = tdir / "mosaic.png"
            if not mos.exists():
                frames = sorted(tdir.glob("view_*.png"))[:4]
                if len(frames) < 4:
                    continue
                views = [Image.open(f).convert("RGB") for f in frames]
                _build_horizontal_mosaic(views, tile=tile).save(mos)
            by_task.setdefault(tdir.name, {})[s] = mos

    tasks_ready = sorted(tid for tid, smap in by_task.items() if len(smap) >= 2)
    print(f"[GEMMA] Systèmes={systems} | Tâches arbitrables={len(tasks_ready)}", flush=True)
    if not tasks_ready:
        print("[GEMMA] Aucun duel à lancer (besoin ≥2 systèmes sur au moins 1 tâche).")
        return

    t0 = time.perf_counter()
    model, processor = load(str(gemma_dir))
    config = load_config(str(gemma_dir))
    print(f"[GEMMA] Chargé {gemma_dir} en {time.perf_counter() - t0:.1f} s", flush=True)

    for q in questions:
        out_jsonl = out_dir / f"{q}.jsonl"
        prev = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()] if out_jsonl.exists() else []
        done_keys = {r["key"] for r in prev if r.get("ok")}

        jobs = []
        for tid in tasks_ready:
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
                chat = apply_chat_template(processor, config, body, num_images=2, enable_thinking=False)
                res = generate(
                    model,
                    processor,
                    chat,
                    image=[str(by_task[tid][first]), str(by_task[tid][second])],
                    max_tokens=16,
                    temperature=0.0,
                    verbose=False,
                )
                reply = res.text if hasattr(res, "text") else str(res)
                m = CHOICE_RE.match(reply)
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
                mx.clear_cache()
                dt = time.perf_counter() - tq
                print(f"  [{q}] {idx:3d}/{len(jobs)} {tid} | {first} vs {second} -> {outcome.get('winner','ERR')} ({dt/idx:.1f}s/duel)", flush=True)

    # Compute official Bradley-Terry ELO via elo.py
    if DEFAULT_ELO_SCRIPT.exists() and (out_dir / "align.jsonl").exists() and (out_dir / "design.jsonl").exists():
        elo_json = out_dir / "elo.json"
        subprocess.run(
            [sys.executable, str(DEFAULT_ELO_SCRIPT), str(out_dir / "align.jsonl"), str(out_dir / "design.jsonl"), "--out", str(elo_json)],
            check=False,
        )
        if elo_json.exists():
            print("[GEMMA] ELO calculé :", elo_json.read_text(), flush=True)

    # Optional: extract unanimous bidirectional DPO pairs (same winner in both (A,B) and (B,A)!)
    if export_dpo and (out_dir / "design.jsonl").exists():
        by_pair: dict[str, list[dict]] = {}
        for q in ("design", "align"):
            qp = out_dir / f"{q}.jsonl"
            if not qp.exists():
                continue
            for line in qp.read_text().splitlines():
                r = json.loads(line)
                if r.get("ok"):
                    by_pair.setdefault(r["pair_id"], []).append(r)

        dpo_rows = []
        for pid, verdicts in by_pair.items():
            tid, sys_a, sys_b = pid.split("|")
            winners = [v["winner"] for v in verdicts]
            # Unanimous agreement across all 4 bidirectional duels (design + align)
            if len(winners) >= 2 and len(set(winners)) == 1:
                win_sys = winners[0]
                lose_sys = sys_b if win_sys == sys_a else sys_a
                p_win = renders_dir / win_sys / tid / "path.txt"
                p_lose = renders_dir / lose_sys / tid / "path.txt"
                if p_win.exists() and p_lose.exists():
                    w_txt, l_txt = p_win.read_text().strip(), p_lose.read_text().strip()
                    if w_txt and l_txt and w_txt != l_txt:
                        dpo_rows.append({
                            "task_id": tid,
                            "prompt": f"Build a LEGO model matching this description. Output the BrickNet connector graph.\nDescription: {prompt_by_id[tid]}",
                            "chosen": w_txt,
                            "rejected": l_txt,
                            "winner_system": win_sys,
                            "loser_system": lose_sys,
                            "votes": len(winners),
                        })
        dpo_path = out_dir / "dpo_pairs.jsonl"
        dpo_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + ("\n" if dpo_rows else ""))
        print(f"[GEMMA] Paires DPO unanimes exportées : {len(dpo_rows)} -> {dpo_path}", flush=True)


def run_relay(args: argparse.Namespace) -> int:
    tel = collect_system_telemetry(args.out or args.run_dir or Path.home())
    print(f"[RELAIS] Télémétrie départ : SSD libre={tel['disk_free_gb']} Go, RAM libre={tel['mem_free_pct']}%", flush=True)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GB:
        print(f"❌ ALERTE SSD : {tel['disk_free_gb']} Go < {MIN_FREE_DISK_GB} Go minimum. Relais annulé.", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "disk_free_gb": tel["disk_free_gb"],
            "gemma_exists": args.gemma_dir.exists(),
            "elo_script_exists": DEFAULT_ELO_SCRIPT.exists(),
            "mode": "judge_only" if args.judge_only else "full_relay",
        }, indent=2))
        return 0

    was_running = False
    step = 0
    if not args.judge_only:
        assert args.run_dir is not None
        st_path = args.run_dir / "status.json"
        cfg = json.loads((args.run_dir / "config.json").read_text())
        if st_path.exists():
            st = json.loads(st_path.read_text())
            step = int(st.get("last_iteration", 0))
            if st.get("state") == "running" and _pid_alive(st.get("supervisor_pid")):
                was_running = True
                print(f"[RELAIS] 1/4 Pause du trainer {args.run_dir.name} (PID {st.get('supervisor_pid')})...", flush=True)
                cmd_pause(args.run_dir, wait_s=90.0)
                _wait_pid_exit(st.get("child_pid"), timeout=60.0)
                _wait_pid_exit(st.get("supervisor_pid"), timeout=30.0)
                time.sleep(2.0)  # Laisse macOS libérer les pages MLX

        eval_root = args.out or (args.run_dir / "gemma_evals" / f"step_{step:06d}")
        renders_dir = eval_root / "renders"
        renders_dir.mkdir(parents=True, exist_ok=True)

        # Link reference baseline renders (e.g. Astra/Neon/SFT) if provided
        if args.ref_renders and args.ref_renders.exists():
            for ref_sys in args.ref_renders.iterdir():
                if ref_sys.is_dir():
                    dst = renders_dir / ref_sys.name
                    if not dst.exists():
                        os.symlink(ref_sys.resolve(), dst)

        adapter_dir = args.run_dir / "checkpoints" / "latest"
        if not (adapter_dir / "adapters.safetensors").exists():
            adapter_dir = args.run_dir / "out"

        sys_name = f"{args.run_dir.name}_s{step}"
        print(f"[RELAIS] 2/4 Génération + Rendu GPU ({sys_name}) en sous-processus isolé...", flush=True)
        subprocess.check_call([
            sys.executable, "-u", __file__,
            "--_worker-gen",
            "--model", cfg["model"],
            "--adapter", str(adapter_dir),
            "--bench", str(args.bench),
            "--out", str(renders_dir),
            "--system-name", sys_name,
            "--max-tasks", str(args.max_tasks),
            "--max-parts", str(args.max_parts),
            "--n-candidates", str(args.n_candidates),
            "--tile", str(args.tile),
        ])

        print("[RELAIS] 3/4 Arbitrage Gemma 4 31B en sous-processus isolé (RAM dédiée)...", flush=True)
        cmd_judge = [
            sys.executable, "-u", __file__,
            "--_worker-judge",
            "--renders-dir", str(renders_dir),
            "--bench", str(args.bench),
            "--out", str(eval_root),
            "--gemma-dir", str(args.gemma_dir),
            "--tile", str(args.tile),
        ]
        if args.export_dpo:
            cmd_judge.append("--export-dpo")
        subprocess.check_call(cmd_judge)

        # Archive ELO summary into run_dir/elo_history.jsonl for live Dashboard chart
        elo_file = eval_root / "elo.json"
        if elo_file.exists():
            rows = json.loads(elo_file.read_text())
            me = next((r for r in rows if r.get("system") == sys_name), None)
            hist_entry = {
                "step": step,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "system": sys_name,
                "elo": me.get("elo") if me else None,
                "design_elo": me.get("design_elo") if me else None,
                "align_elo": me.get("align_elo") if me else None,
                "all_systems": rows,
            }
            with (args.run_dir / "elo_history.jsonl").open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(hist_entry, ensure_ascii=False) + "\n")

        if was_running and not args.no_resume:
            print(f"[RELAIS] 4/4 Reprise automatique du trainer {args.run_dir.name}...", flush=True)
            subprocess.check_call([
                sys.executable, "-u", "-m", "projets.train_vlm.runner",
                "resume", "--run-dir", str(args.run_dir), "--detach",
            ])
        print("✅ RELAIS RAM 36 GO TERMINÉ PROPREMENT.", flush=True)
        return 0

    # Judge-only mode (multi-system comparison, e.g. exp20 A vs B vs C)
    assert args.renders_dir is not None and args.out is not None
    subprocess.check_call([
        sys.executable, "-u", __file__,
        "--_worker-judge",
        "--renders-dir", str(args.renders_dir),
        "--bench", str(args.bench),
        "--out", str(args.out),
        "--gemma-dir", str(args.gemma_dir),
        "--tile", str(args.tile),
    ] + (["--export-dpo"] if args.export_dpo else []))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Orchestrateur Relais RAM 36 Go — Gemma 4 31B (Issue #25)")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--bench", type=Path, default=Path.home() / "brickforge_train" / "bench_v1.json")
    ap.add_argument("--ref-renders", type=Path, default=None)
    ap.add_argument("--renders-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gemma-dir", type=Path, default=DEFAULT_GEMMA_DIR)
    ap.add_argument("--max-tasks", type=int, default=10)
    ap.add_argument("--max-parts", type=int, default=80)
    ap.add_argument("--n-candidates", type=int, default=1)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--export-dpo", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    # Internal subprocess worker flags
    ap.add_argument("--_worker-gen", action="store_true")
    ap.add_argument("--_worker-judge", action="store_true")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--system-name", type=str, default="candidate")
    args = ap.parse_args()

    if args._worker_gen:
        worker_generate_renders(
            args.model, args.adapter, args.bench, args.out, args.system_name,
            max_tasks=args.max_tasks, max_parts=args.max_parts,
            n_candidates=args.n_candidates, tile=args.tile,
        )
        return 0
    if args._worker_judge:
        worker_judge_gemma(
            args.renders_dir, args.bench, args.out, args.gemma_dir,
            tile=args.tile, export_dpo=args.export_dpo,
        )
        return 0
    return run_relay(args)


if __name__ == "__main__":
    raise SystemExit(main())
