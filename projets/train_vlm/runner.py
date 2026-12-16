"""Superviseur d'entraînement MLX-VLM interruptible avec Pause/Reprise atomique (Issue #22).

S'appuie sur le mécanisme natif de `mlx_vlm.train` (`stop` file + `trainer_state.safetensors`
sauvegardant poids LoRA, états AdamW, graine RNG, gradients accumulés et position exacte du
dataset) et ajoute :
  - Gestion propre de SIGTERM / SIGINT (convertis en pause atomique <10 s).
  - Sauvegarde atomique de `checkpoints/latest/` + rétention disque + garde-fou SSD (<25 Go).
  - Télémétrie système continue (RAM, swap, disque libre, charge CPU, pression thermique macOS).
  - Reprise bit-à-bit en une commande (`resume`) sans jamais écraser l'historique `progress.jsonl`.

Usage :
    python -m projets.train_vlm.runner start --run-dir ~/brickforge_train/runs/mon_run --config run.json
    python -m projets.train_vlm.runner pause --run-dir ~/brickforge_train/runs/mon_run
    python -m projets.train_vlm.runner resume --run-dir ~/brickforge_train/runs/mon_run
    python -m projets.train_vlm.runner status --run-dir ~/brickforge_train/runs/mon_run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


MIN_FREE_DISK_GB = 25.0


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def collect_system_telemetry(disk_path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(str(disk_path))
    free_gb = round(usage.free / (1024**3), 2)
    total_gb = round(usage.total / (1024**3), 2)
    load1, load5, load15 = os.getloadavg()

    mem_free_pct = None
    mem_used_gb = None
    mem_total_gb = None
    thermal = "nominal"

    if sys.platform == "darwin":
        try:
            tot_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            mem_total_gb = round(tot_b / (1024**3), 2)
            mp = subprocess.check_output(["memory_pressure"], text=True, timeout=3)
            for line in mp.splitlines():
                if "System-wide memory free percentage:" in line:
                    pct = float(line.split(":")[1].strip().rstrip("%"))
                    mem_free_pct = round(pct, 1)
                    mem_used_gb = round(mem_total_gb * (1.0 - pct / 100.0), 2)
        except Exception:
            pass
        try:
            th = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=2)
            if "CPU_Speed_Limit" in th:
                for line in th.splitlines():
                    if "CPU_Speed_Limit" in line:
                        lim = int(line.split("=")[1].strip())
                        thermal = "nominal" if lim >= 95 else f"throttled({lim}%)"
        except Exception:
            pass

    return {
        "time": time.time(),
        "iso": _now_iso(),
        "disk_free_gb": free_gb,
        "disk_total_gb": total_gb,
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "mem_used_gb": mem_used_gb,
        "mem_total_gb": mem_total_gb,
        "mem_free_pct": mem_free_pct,
        "thermal": thermal,
    }


def _copy_atomic_dir(src_files: list[Path], dst_dir: Path) -> None:
    tmp_dir = dst_dir.parent / (dst_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        if f.exists():
            shutil.copy2(f, tmp_dir / f.name)
    if dst_dir.exists():
        old_dir = dst_dir.parent / (dst_dir.name + ".old")
        if old_dir.exists():
            shutil.rmtree(old_dir)
        os.replace(dst_dir, old_dir)
        os.replace(tmp_dir, dst_dir)
        shutil.rmtree(old_dir, ignore_errors=True)
    else:
        os.replace(tmp_dir, dst_dir)


def _prune_old_step_checkpoints(out_dir: Path, keep_last: int = 2) -> None:
    """Conserve uniquement les N derniers snapshots numérotés pour ne jamais saturer le SSD."""
    numbered = sorted(out_dir.glob("*_adapters.safetensors"))
    for old in numbered[:-keep_last]:
        try:
            old.unlink()
        except OSError:
            pass


def build_train_cmd(run_dir: Path, cfg: dict[str, Any], resume: bool) -> list[str]:
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = run_dir / "progress.jsonl"

    cmd = [
        sys.executable, "-u", "-m", "mlx_vlm.train",
        "--task", str(cfg.get("task", "vlm")),
        "--algorithm", str(cfg.get("algorithm", "sft")),
        "--model", str(cfg["model"]),
        "--data", os.path.expanduser(str(cfg["data"])),
        "--train-type", str(cfg.get("train_type", "lora")),
        "--lora-rank", str(cfg.get("lora_rank", 16)),
        "--lora-alpha", str(cfg.get("lora_alpha", 32)),
        "--learning-rate", str(cfg.get("learning_rate", 1e-4)),
        "--batch-size", str(cfg.get("batch_size", 1)),
        "--iters", str(cfg["iters"]),
        "--val-batches", str(cfg.get("val_batches", 8)),
        "--steps-per-report", str(cfg.get("steps_per_report", 5)),
        "--steps-per-eval", str(cfg.get("steps_per_eval", 50)),
        "--steps-per-save", str(cfg.get("steps_per_save", 50)),
        "--max-seq-length", str(cfg.get("max_seq_length", 2048)),
        "--seed", str(cfg.get("seed", 42)),
        "--progress-file", str(progress_file),
        "--output-path", str(out_dir),
    ]
    if cfg.get("warmup_steps"):
        cmd.extend(["--warmup-steps", str(cfg["warmup_steps"])])
    if cfg.get("gradient_accumulation_steps", 1) > 1:
        cmd.extend(["--gradient-accumulation-steps", str(cfg["gradient_accumulation_steps"])])
    if cfg.get("grad_checkpoint", True):
        cmd.append("--grad-checkpoint")
    if cfg.get("train_on_completions", True):
        cmd.append("--train-on-completions")
    if cfg.get("train_vision", False):
        cmd.append("--train-vision")
    if cfg.get("max_memory_gb"):
        cmd.extend(["--max-memory-gb", str(cfg["max_memory_gb"])])
    if cfg.get("extra_args"):
        cmd.extend(list(cfg["extra_args"]))

    if resume:
        adapter_p = out_dir / "adapters.safetensors"
        state_p = out_dir / "trainer_state.safetensors"
        if not adapter_p.exists() or not state_p.exists():
            # Fallback to atomic latest snapshot
            latest = run_dir / "checkpoints" / "latest"
            if (latest / "adapters.safetensors").exists() and (latest / "trainer_state.safetensors").exists():
                shutil.copy2(latest / "adapters.safetensors", adapter_p)
                shutil.copy2(latest / "trainer_state.safetensors", state_p)
            else:
                raise FileNotFoundError(f"Impossible de reprendre : {adapter_p} ou {state_p} absent.")
        cmd.extend(["--resume-adapter-file", str(adapter_p), "--resume-state", str(state_p)])

    return cmd


def _read_last_progress(progress_file: Path) -> dict[str, Any]:
    if not progress_file.exists():
        return {}
    last = {}
    for line in progress_file.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            last = json.loads(line)
        except json.JSONDecodeError:
            pass
    return last


def run_supervised(run_dir: Path, cfg: dict[str, Any], resume: bool) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = run_dir / "stop"
    status_file = run_dir / "status.json"
    progress_file = run_dir / "progress.jsonl"
    telemetry_file = run_dir / "telemetry.jsonl"
    log_file = run_dir / "train.log"

    # Remove stale stop flag before starting/resuming
    if stop_file.exists():
        stop_file.unlink()

    _atomic_write_json(run_dir / "config.json", cfg)

    cmd = build_train_cmd(run_dir, cfg, resume=resume)
    state_info = {
        "run_name": run_dir.name,
        "state": "running",
        "supervisor_pid": os.getpid(),
        "child_pid": None,
        "resumed": resume,
        "started_at": _now_iso(),
        "updated_at": _now_iso(),
        "model": cfg["model"],
        "algorithm": cfg.get("algorithm", "sft"),
        "target_iters": cfg["iters"],
        "last_event": None,
        "last_iteration": 0,
    }
    _atomic_write_json(status_file, state_info)

    # Convert SIGTERM/SIGINT into graceful mlx_vlm STOP_FILE pause!
    def _handle_signal(signum, _frame):
        stop_file.write_text(f"signal:{signum} at {_now_iso()}\n")
        state_info["state"] = "pausing"
        state_info["updated_at"] = _now_iso()
        _atomic_write_json(status_file, state_info)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    stop_mon = threading.Event()

    def _telemetry_loop():
        best_val = float("inf")
        last_saved_iter = -1
        while not stop_mon.is_set():
            tel = collect_system_telemetry(run_dir)
            with telemetry_file.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps(tel) + "\n")

            # Disk guard: pause gracefully if SSD < 25 GB
            if tel["disk_free_gb"] < MIN_FREE_DISK_GB and not stop_file.exists():
                stop_file.write_text(f"disk_guard:{tel['disk_free_gb']}GB\n")
                state_info["state"] = "pausing"
                state_info["pause_reason"] = f"disk_free_gb={tel['disk_free_gb']} < {MIN_FREE_DISK_GB}"

            last_ev = _read_last_progress(progress_file)
            if last_ev:
                state_info["last_event"] = last_ev.get("event")
                if "iteration" in last_ev:
                    state_info["last_iteration"] = int(last_ev["iteration"])
                if last_ev.get("event") == "validation" and isinstance(last_ev.get("val_loss"), (int, float)):
                    vl = float(last_ev["val_loss"])
                    if vl < best_val and (out_dir / "adapters.safetensors").exists():
                        best_val = vl
                        _copy_atomic_dir(
                            [out_dir / "adapters.safetensors", out_dir / "adapter_config.json"],
                            run_dir / "checkpoints" / "best_val",
                        )
                        state_info["best_val_loss"] = round(best_val, 4)

                # Maintain atomic latest snapshot and prune old numbered weights
                it_cur = int(last_ev.get("iteration", 0))
                if it_cur > last_saved_iter and (out_dir / "adapters.safetensors").exists():
                    _prune_old_step_checkpoints(out_dir, keep_last=2)
                    last_saved_iter = it_cur

            state_info["updated_at"] = _now_iso()
            state_info["telemetry"] = tel
            _atomic_write_json(status_file, state_info)
            stop_mon.wait(10.0)

    mon_thread = threading.Thread(target=_telemetry_loop, daemon=True)
    mon_thread.start()

    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{_now_iso()}] {'RESUME' if resume else 'START'} CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        state_info["child_pid"] = proc.pid
        _atomic_write_json(status_file, state_info)
        rc = proc.wait()

    stop_mon.set()
    mon_thread.join(timeout=2.0)

    # Atomic snapshot of final/paused state
    snap_files = [
        out_dir / "adapters.safetensors",
        out_dir / "adapter_config.json",
        out_dir / "trainer_state.safetensors",
    ]
    if (out_dir / "adapters.safetensors").exists():
        _copy_atomic_dir(snap_files, run_dir / "checkpoints" / "latest")
        _prune_old_step_checkpoints(out_dir, keep_last=2)

    last_ev = _read_last_progress(progress_file)
    ev_type = last_ev.get("event")
    if rc == 0 and ev_type in ("stopped", "capped"):
        final_state = "paused"
    elif rc == 0 and ev_type == "end":
        final_state = "completed"
    elif rc == 0:
        final_state = "paused" if stop_file.exists() else "completed"
    else:
        final_state = "error"

    state_info["state"] = final_state
    state_info["exit_code"] = rc
    state_info["last_event"] = ev_type
    state_info["last_iteration"] = int(last_ev.get("iteration", state_info.get("last_iteration", 0)))
    state_info["stopped_at"] = _now_iso()
    state_info["updated_at"] = _now_iso()
    _atomic_write_json(status_file, state_info)

    if stop_file.exists():
        stop_file.unlink()
    return rc


def cmd_pause(run_dir: Path, wait_s: float = 30.0) -> int:
    stop_file = run_dir / "stop"
    status_file = run_dir / "status.json"
    if not status_file.exists():
        print(f"Aucun run trouvé dans {run_dir}")
        return 1
    st = json.loads(status_file.read_text())
    pid = st.get("supervisor_pid")
    if not _pid_alive(pid):
        print(f"Run déjà arrêté (state={st.get('state')})")
        return 0
    stop_file.write_text(f"manual_pause at {_now_iso()}\n")
    st["state"] = "pausing"
    st["updated_at"] = _now_iso()
    _atomic_write_json(status_file, st)

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < wait_s:
        if not _pid_alive(pid):
            dt = time.perf_counter() - t0
            final_st = json.loads(status_file.read_text())
            print(f"✅ Pause atomique terminée en {dt:.2f} s (state={final_st.get('state')}, iter={final_st.get('last_iteration')})")
            return 0
        time.sleep(0.3)
    print(f"⚠️ Pause demandée (stop file posé), le step courant finit encore après {wait_s:.0f} s.")
    return 0


def cmd_status(run_dir: Path) -> int:
    status_file = run_dir / "status.json"
    if not status_file.exists():
        print(json.dumps({"state": "not_found", "run_dir": str(run_dir)}))
        return 1
    st = json.loads(status_file.read_text())
    if st.get("state") in ("running", "pausing") and not _pid_alive(st.get("supervisor_pid")):
        st["state"] = "stopped_unexpectedly"
    st["last_progress"] = _read_last_progress(run_dir / "progress.jsonl")
    print(json.dumps(st, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Superviseur MLX-VLM interruptible (Issue #22)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start")
    p_start.add_argument("--run-dir", type=Path, required=True)
    p_start.add_argument("--config", type=Path, required=True)
    p_start.add_argument("--detach", action="store_true")

    p_res = sub.add_parser("resume")
    p_res.add_argument("--run-dir", type=Path, required=True)
    p_res.add_argument("--detach", action="store_true")

    p_pause = sub.add_parser("pause")
    p_pause.add_argument("--run-dir", type=Path, required=True)
    p_pause.add_argument("--wait", type=float, default=45.0)

    p_st = sub.add_parser("status")
    p_st.add_argument("--run-dir", type=Path, required=True)

    args = ap.parse_args()

    if args.cmd == "pause":
        return cmd_pause(args.run_dir, wait_s=args.wait)
    if args.cmd == "status":
        return cmd_status(args.run_dir)

    if args.cmd == "start":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        if args.detach:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(args.run_dir / "config.json", cfg)
            cmd = [sys.executable, "-u", "-m", "projets.train_vlm.runner", "start",
                   "--run-dir", str(args.run_dir), "--config", str(args.run_dir / "config.json")]
            with open(args.run_dir / "supervisor.log", "a") as lf:
                p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            print(json.dumps({"launched": True, "pid": p.pid, "run_dir": str(args.run_dir)}))
            return 0
        return run_supervised(args.run_dir, cfg, resume=False)

    if args.cmd == "resume":
        cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
        if args.detach:
            cmd = [sys.executable, "-u", "-m", "projets.train_vlm.runner", "resume", "--run-dir", str(args.run_dir)]
            with open(args.run_dir / "supervisor.log", "a") as lf:
                p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            print(json.dumps({"resumed": True, "pid": p.pid, "run_dir": str(args.run_dir)}))
            return 0
        return run_supervised(args.run_dir, cfg, resume=True)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
