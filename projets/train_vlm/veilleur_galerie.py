"""Veilleur automatique de Galerie Témoin sur paliers d'itérations (Issue #24).

Surveille `progress.jsonl` d'un run supervisé par `runner.py` sans aucun overhead GPU :
à chaque palier configuré (ex. `1500,4500,10500,20000,35000,50000,60000`), orchestre
proprement le relais RAM 36 Go :
  1. Pause atomique du trainer (`runner.py pause`) et attente de fin de process (<10 s)
  2. Capture de la planche témoin 2×2 (`galerie_temoin.py`, ~90 s sur 9B, 0 contention GPU)
  3. Reprise automatique transparente (`runner.py resume --detach`)

Total d'overhead sur 4 jours : < 0,2 % (~7 snapshots au lieu de milliers).

Usage (Mac Studio, détaché) :
    nohup env BRICKNET_DATA=$HOME/brickforge_train/bricknet_data PYTHONPATH=$HOME/brickforge_train \\
      $HOME/brickforge_train/venv/bin/python -u -m projets.train_vlm.veilleur_galerie \\
      --run-dir $HOME/brickforge_train/runs/p4_stage1_9b_vlm \\
      --milestones 1500,4500,10500,20000,35000,50000,60000 \\
      </dev/null > $HOME/brickforge_train/runs/p4_stage1_9b_vlm/gallery_watcher.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from projets.train_vlm.runner import _pid_alive


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _current_step(run_dir: Path) -> int:
    prog = run_dir / "progress.jsonl"
    if not prog.exists():
        return 0
    step = 0
    for line in prog.read_text(errors="ignore").splitlines()[-200:]:
        try:
            ev = json.loads(line)
            if "iteration" in ev:
                step = max(step, int(ev["iteration"]))
        except Exception:
            pass
    return step


def _captured_steps(run_dir: Path) -> set[int]:
    idx = run_dir / "gallery" / "index.json"
    if not idx.exists():
        return set()
    try:
        items = json.loads(idx.read_text())
        return {int(it.get("step", -1)) for it in items}
    except Exception:
        return set()


def _run_state(run_dir: Path) -> tuple[str, int | None]:
    st_p = run_dir / "status.json"
    if not st_p.exists():
        return "missing", None
    try:
        st = json.loads(st_p.read_text())
        return str(st.get("state", "unknown")), st.get("supervisor_pid")
    except Exception:
        return "unknown", None


def trigger_milestone_capture(
    run_dir: Path,
    milestone: int,
    *,
    max_parts: int = 60,
    pause_wait: float = 90.0,
    dry_run: bool = False,
) -> bool:
    state, sup_pid = _run_state(run_dir)
    was_running = state == "running" and _pid_alive(sup_pid)
    print(f"[{_now()}] 🎯 Palier {milestone} atteint (state={state}, running={was_running})", flush=True)

    if dry_run:
        print(f"[{_now()}] [DRY-RUN] Pause -> galerie_temoin (max_parts={max_parts}) -> Resume", flush=True)
        return True

    if was_running:
        print(f"[{_now()}] ⏸ Pause atomique du trainer...", flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "projets.train_vlm.runner", "pause",
             "--run-dir", str(run_dir), "--wait", str(int(pause_wait))],
            check=False,
        )
        # Attente de sécurité que le superviseur soit bien sorti (RAM libérée)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < pause_wait:
            _, pid_now = _run_state(run_dir)
            if not _pid_alive(pid_now):
                break
            time.sleep(1.0)
        _, pid_now = _run_state(run_dir)
        if _pid_alive(pid_now):
            print(f"[{_now()}] ⚠️ Trainer toujours actif après {pause_wait}s — capture reportée.", flush=True)
            return False

    ok_cap = False
    try:
        print(f"[{_now()}] 📸 Capture Galerie Témoin (max_parts={max_parts})...", flush=True)
        rc = subprocess.run(
            [sys.executable, "-u", "-m", "projets.train_vlm.galerie_temoin",
             "--run-dir", str(run_dir), "--max-parts", str(max_parts)],
            check=False,
        ).returncode
        ok_cap = rc == 0
        print(f"[{_now()}] {'✅ Capture OK' if ok_cap else f'⚠️ Capture rc={rc}'}", flush=True)
    finally:
        if was_running:
            print(f"[{_now()}] ▶ Reprise automatique du trainer...", flush=True)
            subprocess.run(
                [sys.executable, "-u", "-m", "projets.train_vlm.runner", "resume",
                 "--run-dir", str(run_dir), "--detach"],
                check=False,
            )
    return ok_cap


def main() -> int:
    ap = argparse.ArgumentParser(description="Veilleur automatique de Galerie Témoin sur paliers (#24)")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--milestones", default="1500,4500,10500,20000,35000,50000,60000")
    ap.add_argument("--poll-s", type=int, default=60)
    ap.add_argument("--max-parts", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    milestones = sorted({int(x.strip()) for x in args.milestones.split(",") if x.strip()})
    done_milestones: set[int] = set()
    print(f"[{_now()}] 👀 Veilleur Galerie démarré sur {args.run_dir.name} | paliers={milestones} | poll={args.poll_s}s", flush=True)

    if args.dry_run:
        cur = _current_step(args.run_dir)
        print(f"[{_now()}] [DRY-RUN] step actuel={cur}, déjà capturés={sorted(_captured_steps(args.run_dir))}")
        trigger_milestone_capture(args.run_dir, milestones[0], max_parts=args.max_parts, dry_run=True)
        return 0

    while True:
        state, sup_pid = _run_state(args.run_dir)
        cur = _current_step(args.run_dir)
        captured = _captured_steps(args.run_dir)

        # Marque comme déjà faits les paliers couverts par un snapshot proche (±50 steps)
        for m in milestones:
            if any(abs(cs - m) <= 50 for cs in captured):
                done_milestones.add(m)

        # Choisit le plus grand palier franchi non encore capturé (évite 2 captures d'affilée)
        due = [m for m in milestones if m <= cur and m not in done_milestones]
        if due:
            target = max(due)
            # Évite d'interférer si un relais Gemma ou une pause manuelle est déjà en cours
            if state == "pausing":
                time.sleep(args.poll_s)
                continue
            ok = trigger_milestone_capture(args.run_dir, target, max_parts=args.max_parts)
            if ok:
                for m in due:
                    done_milestones.add(m)

        if state == "completed" and all(m in done_milestones or m > cur for m in milestones):
            # Capture finale garantie si le run vient de finir
            if cur > 0 and not any(abs(cs - cur) <= 50 for cs in _captured_steps(args.run_dir)):
                trigger_milestone_capture(args.run_dir, cur, max_parts=args.max_parts)
            print(f"[{_now()}] 🏁 Run terminé et toutes les captures effectuées. Fin du veilleur.", flush=True)
            return 0

        if state in ("error", "stopped"):
            print(f"[{_now()}] ⚠️ Run en état {state}, mise en veille prolongée ({args.poll_s*2}s)...", flush=True)
            time.sleep(args.poll_s * 2)
            continue

        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
