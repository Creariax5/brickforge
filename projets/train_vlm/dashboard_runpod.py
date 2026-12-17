"""Dashboard web live pour piloter l'entraînement BrickForge sur RunPod GPU (A100/H100/H200).

100 % autonome (stdlib Python + HTML/CSS/SVG inline, zéro dépendance externe).
Tourne directement sur le pod RunPod (`127.0.0.1:8766`) et s'affiche localement via tunnel SSH
(`http://127.0.0.1:8766/`) :
  - Sélecteur multi-runs (`p4_stage1_bf16`, `p4_stage2_bf16`, etc.) avec pastilles de statut live
  - Télémétrie GPU temps réel (`nvidia-smi` : GPU %, VRAM / 80 Go, Puissance W, Température °C) + SSD `/workspace`
  - Suivi budget RunPod en direct (`$/h`, coût écoulé, coût estimé fin de stage, solde estimé)
  - Courbes SVG interactives (crosshair pixel-exact `getScreenCTM().inverse()`, lissage EMA, tooltip) :
      * Train Loss + Val Loss (`val_acc` au survol)
      * Débit BF16 (`tok/s` avec ligne repère Mac Studio `154 tok/s`)
      * VRAM Pic (`0–80 Go` échelle fixe + seuil)
      * Learning Rate (cosine decay)
  - Journal live `/workspace/runs/pipeline.log` avec filtre & copie rapide.

Usage (sur le pod RunPod) :
    python3 /workspace/dashboard_runpod.py --runs-root /workspace/runs --port 8766 --cost-per-hr 1.39 --start-balance 30.10
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def _read_jsonl(path: Path, limit: int = 3000) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(errors="ignore").splitlines()[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _tail_text(path: Path, max_lines: int = 120) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="ignore").splitlines()
    return "\n".join(lines[-max_lines:])


def _collect_gpu_telemetry(runs_root: Path) -> dict:
    info = {
        "gpu_name": "NVIDIA GPU",
        "gpu_util_pct": 0.0,
        "vram_used_gb": 0.0,
        "vram_total_gb": 80.0,
        "power_w": 0.0,
        "power_limit_w": 400.0,
        "temp_c": 0.0,
        "disk_free_gb": 0.0,
        "disk_total_gb": 0.0,
        "train_alive": False,
        "active_run_cmd": "",
        "all_done": (runs_root / "ALL_DONE").exists(),
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if out:
            rows = [[p.strip() for p in ln.split(",")] for ln in out.splitlines() if ln.strip()]
            valid_rows = [r for r in rows if len(r) >= 7]
            if valid_rows:
                n_g = len(valid_rows)
                base_name = valid_rows[0][0]
                info["gpu_name"] = f"{n_g}x {base_name}" if n_g > 1 else base_name
                info["gpu_count"] = n_g
                info["gpu_util_pct"] = round(sum(float(r[1]) for r in valid_rows) / n_g, 1)
                info["vram_used_gb"] = round(sum(float(r[2]) for r in valid_rows) / (n_g * 1024.0), 2)
                info["vram_total_gb"] = round(float(valid_rows[0][3]) / 1024.0, 1)
                info["power_w"] = round(sum(float(r[4]) for r in valid_rows), 1)
                info["power_limit_w"] = round(sum(float(r[5]) for r in valid_rows), 0)
                info["temp_c"] = max(float(r[6]) for r in valid_rows)
    except Exception:
        pass

    try:
        du = shutil.disk_usage(str(runs_root))
        info["disk_free_gb"] = round(du.free / (1024 ** 3), 1)
        info["disk_total_gb"] = round(du.total / (1024 ** 3), 1)
    except Exception:
        pass

    try:
        ps = subprocess.check_output(["ps", "-eo", "args"], text=True, timeout=2)
        for line in ps.splitlines():
            if "train_colab_h100.py" in line and "grep" not in line:
                info["train_alive"] = True
                info["active_run_cmd"] = line.strip()
                break
    except Exception:
        pass

    return info


def _active_run_name(active_cmd: str) -> str:
    """Extrait le nom du run réellement en cours via `--out-dir <path>` (évite les faux positifs avec `--init-adapter`)."""
    if not active_cmd:
        return ""
    toks = active_cmd.split()
    for i, t in enumerate(toks):
        if t == "--out-dir" and i + 1 < len(toks):
            return Path(toks[i + 1]).name
        if t.startswith("--out-dir="):
            return Path(t.split("=", 1)[1]).name
    return ""


def _list_runs(runs_root: Path, active_cmd: str, all_done: bool) -> list[dict]:
    if not runs_root.exists():
        return []
    active_name = _active_run_name(active_cmd)
    out = []
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        prog = _read_jsonl(d / "progress.jsonl", limit=3000)
        trains = [e for e in prog if e.get("event") == "train"]
        vals = [e for e in prog if e.get("event") == "validation"]
        is_active = (d.name == active_name) if active_name else (d.name in active_cmd)
        if not trains and not is_active:
            continue
        cur = trains[-1].get("iteration", 0) if trains else 0
        tot = trains[-1].get("target_iters", 0) if trains else 0
        best_val = min((v["val_loss"] for v in vals if v.get("val_loss") is not None), default=None)
        if is_active:
            state = "running"
        elif (tot > 0 and cur >= tot) or all_done:
            state = "completed"
        elif trains:
            state = "stopped"
        else:
            state = "idle"
        out.append({
            "name": d.name,
            "state": state,
            "iter": cur,
            "target_iters": tot,
            "best_val_loss": best_val,
            "model": "Qwen3.5-9B BF16",
        })
    # Met le run actif en premier
    out.sort(key=lambda r: (0 if r["state"] == "running" else 1, r["name"]))
    return out


def _run_summary(runs_root: Path, run_name: str, gpu_tel: dict, cost_per_hr: float, start_balance: float, pod_start_ts: float) -> dict:
    run_dir = runs_root / run_name
    prog = _read_jsonl(run_dir / "progress.jsonl", limit=4000)
    train_pts = [
        {
            "iter": e.get("iteration", 0),
            "target_iters": e.get("target_iters", 0),
            "eff_batch": e.get("eff_batch", 8),
            "loss": e.get("train_loss"),
            "acc": e.get("train_token_accuracy"),
            "tps": e.get("processed_tokens_per_second"),
            "peak_gb": e.get("peak_memory"),
            "lr": e.get("learning_rate"),
            "eta_s": e.get("remaining_time"),
            "elapsed_s": e.get("elapsed_time"),
            "time": e.get("time"),
        }
        for e in prog
        if e.get("event") == "train" and e.get("train_loss") is not None
    ]
    val_pts = [
        {
            "iter": e.get("iteration", 0),
            "val_loss": e.get("val_loss"),
            "val_acc": e.get("val_acc") if e.get("val_acc") is not None else e.get("val_token_accuracy"),
            "val_acc_3d": e.get("val_acc_3d"),
            "val_acc_part": e.get("val_acc_part"),
            "val_acc_color": e.get("val_acc_color"),
            "val_acc_conn": e.get("val_acc_conn"),
            "val_acc_syntax": e.get("val_acc_syntax"),
            "time": e.get("time"),
        }
        for e in prog
        if e.get("event") == "validation" and e.get("val_loss") is not None
    ]

    cur = train_pts[-1]["iter"] if train_pts else 0
    tot = train_pts[-1]["target_iters"] if train_pts else 0
    best_val = min((v["val_loss"] for v in val_pts), default=None)
    best_acc = max((v["val_acc"] for v in val_pts if v.get("val_acc") is not None), default=None)

    active_name = _active_run_name(gpu_tel.get("active_run_cmd", ""))
    is_active = (run_name == active_name) if active_name else (run_name in gpu_tel.get("active_run_cmd", ""))
    if is_active:
        state = "running"
    elif (tot > 0 and cur >= tot) or gpu_tel.get("all_done"):
        state = "completed"
    elif train_pts:
        state = "stopped"
    else:
        state = "idle"

    # Coût RunPod
    pod_uptime_s = max(0.0, time.time() - pod_start_ts)
    spent_usd = (pod_uptime_s / 3600.0) * cost_per_hr
    eta_s = train_pts[-1]["eta_s"] if train_pts and state == "running" else 0.0
    stage_rem_usd = ((eta_s or 0.0) / 3600.0) * cost_per_hr
    bal_est = max(0.0, start_balance - spent_usd)

    return {
        "run_name": run_name,
        "state": state,
        "iter": cur,
        "target_iters": tot,
        "best_val_loss": best_val,
        "best_val_acc": best_acc,
        "train_points": train_pts[-600:],
        "val_points": val_pts[-200:],
        "gpu": gpu_tel,
        "billing": {
            "cost_per_hr": cost_per_hr,
            "pod_uptime_s": round(pod_uptime_s, 1),
            "spent_usd": round(spent_usd, 2),
            "stage_rem_usd": round(stage_rem_usd, 2),
            "balance_est_usd": round(bal_est, 2),
            "start_balance_usd": start_balance,
        },
        "log_tail": _tail_text(runs_root / "pipeline.log", 120),
    }


HTML_PAGE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BrickForge Train — RunPod A100 BF16 Mission Control</title>
<style>
  :root {
    --bg: #070b11;
    --bg2: #0d131e;
    --card: rgba(16, 23, 36, 0.88);
    --card-solid: #101724;
    --border: rgba(148, 163, 184, 0.14);
    --border-hi: rgba(148, 163, 184, 0.28);
    --fg: #eef3fb;
    --muted: #8a9bb5;
    --accent: #38bdf8;
    --purple: #a78bfa;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --pink: #f472b6;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--fg); font-family: var(--sans); }
  body {
    background:
      radial-gradient(1200px 600px at 12% -10%, rgba(167, 139, 250, 0.12), transparent 60%),
      radial-gradient(900px 500px at 88% -8%, rgba(56, 189, 248, 0.10), transparent 55%),
      var(--bg);
    min-height: 100vh;
    padding: 18px 22px 40px;
  }
  .wrap { max-width: 1460px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
  .topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    padding: 14px 18px; border-radius: 16px;
    background: var(--card); border: 1px solid var(--border); backdrop-filter: blur(12px);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center;
    background: linear-gradient(135deg, #7c3aed, #38bdf8); font-size: 19px; font-weight: 800;
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.35);
  }
  .brand h1 { margin: 0; font-size: 17px; letter-spacing: -0.01em; }
  .brand .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .top-controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, button {
    font-family: inherit; font-size: 13px; color: var(--fg);
    background: #141d2e; border: 1px solid var(--border-hi); border-radius: 10px;
    padding: 7px 12px; cursor: pointer; transition: all .15s ease;
  }
  select:hover, button:hover { border-color: var(--accent); background: #192439; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
    font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums;
    background: rgba(148, 163, 184, 0.10); border: 1px solid var(--border);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.running { background: var(--green); box-shadow: 0 0 10px var(--green); animation: pulse 1.6s infinite; }
  .dot.completed { background: var(--accent); }
  .dot.stopped { background: var(--red); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .45; } }

  .hero {
    padding: 18px 20px; border-radius: 16px; background: var(--card); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 14px;
  }
  .hero-head { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 10px; }
  .hero-title { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .hero-meta { font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .pbar-wrap {
    height: 12px; width: 100%; border-radius: 999px; background: rgba(148,163,184,0.12);
    overflow: hidden; position: relative;
  }
  .pbar {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #7c3aed, #38bdf8, #34d399);
    transition: width .4s ease;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px;
  }
  .kpi {
    padding: 14px 16px; border-radius: 14px; background: var(--card); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 4px;
  }
  .kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi .val { font-size: 23px; font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
  .kpi .sub { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .bar-mini { height: 5px; width: 100%; background: rgba(148,163,184,0.14); border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .bar-mini > div { height: 100%; border-radius: 999px; transition: width .35s ease; }

  .charts-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 980px) { .charts-grid { grid-template-columns: 1fr; } }
  .card {
    padding: 16px 18px; border-radius: 16px; background: var(--card); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px; position: relative;
  }
  .card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .card-title { font-size: 14px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .legend { display: flex; align-items: center; gap: 12px; font-size: 12px; color: var(--muted); }
  .swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; margin-right: 4px; vertical-align: middle; }
  .svg-wrap { position: relative; width: 100%; }
  svg.chart { width: 100%; height: 225px; display: block; overflow: visible; }
  .tooltip {
    position: absolute; pointer-events: none; z-index: 20; display: none;
    background: rgba(10, 15, 24, 0.96); border: 1px solid var(--border-hi);
    border-radius: 10px; padding: 8px 10px; font-size: 12px; line-height: 1.45;
    font-family: var(--mono); color: var(--fg); box-shadow: 0 10px 28px rgba(0,0,0,0.5);
    white-space: nowrap;
  }
  .log-controls { display: flex; gap: 8px; align-items: center; }
  .log-controls input {
    background: #0c121e; color: var(--fg); border: 1px solid var(--border-hi); border-radius: 8px;
    padding: 5px 10px; font-size: 12px; width: 210px;
  }
  pre.log {
    margin: 0; padding: 12px 14px; border-radius: 12px; background: #06090f;
    border: 1px solid var(--border); max-height: 290px; overflow: auto;
    font-family: var(--mono); font-size: 11.5px; line-height: 1.5; color: #cbd5e1;
  }
  .c-green { color: var(--green); }
  .c-accent { color: var(--accent); }
  .c-amber { color: var(--amber); }
  .c-purple { color: var(--purple); }
  .c-red { color: var(--red); }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <div class="logo">⚡</div>
      <div>
        <h1>BrickForge Train — RunPod A100 Mission Control</h1>
        <div class="sub" id="gpuSubtitle">Chargement GPU...</div>
      </div>
    </div>
    <div class="top-controls">
      <select id="runSelect"></select>
      <span class="pill" id="billingPill">💰 $—</span>
      <span class="pill" id="statePill"><span class="dot" id="stateDot"></span><span id="stateText">—</span></span>
      <button id="emaBtn" title="Basculer le lissage EMA">EMA: ON</button>
      <button id="refreshBtn">↻ Rafraîchir</button>
    </div>
  </div>

  <div class="hero">
    <div class="hero-head">
      <div class="hero-title">
        <span id="heroRunName">—</span>
        <span class="pill" id="heroPct">0.0 %</span>
      </div>
      <div class="hero-meta" id="heroMeta">—</div>
    </div>
    <div class="pbar-wrap"><div class="pbar" id="heroBar" style="width:0%"></div></div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">Train Loss (EMA)</div>
      <div class="val c-accent" id="kLoss">—</div>
      <div class="sub" id="kLossRaw">brut —</div>
    </div>
    <div class="kpi">
      <div class="lbl">Best Val Loss</div>
      <div class="val c-green" id="kVal">—</div>
      <div class="sub" id="kValAcc">val_acc —</div>
    </div>
    <div class="kpi">
      <div class="lbl">Débit BF16</div>
      <div class="val c-purple" id="kTps">—</div>
      <div class="sub" id="kSpeedup">vs Mac Studio 154 tok/s</div>
    </div>
    <div class="kpi">
      <div class="lbl">GPU / Puissance</div>
      <div class="val" id="kGpu">—</div>
      <div class="sub" id="kPower">—</div>
      <div class="bar-mini"><div id="bGpu" style="width:0%;background:var(--green)"></div></div>
    </div>
    <div class="kpi">
      <div class="lbl">VRAM A100</div>
      <div class="val" id="kVram">—</div>
      <div class="sub" id="kVramPeak">pic train —</div>
      <div class="bar-mini"><div id="bVram" style="width:0%;background:var(--accent)"></div></div>
    </div>
    <div class="kpi">
      <div class="lbl">Budget RunPod</div>
      <div class="val c-amber" id="kSpent">—</div>
      <div class="sub" id="kRemCost">—</div>
    </div>
    <div class="kpi">
      <div class="lbl">Disque /workspace</div>
      <div class="val" id="kDisk">—</div>
      <div class="sub" id="kLr">LR —</div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="card">
      <div class="card-head">
        <div class="card-title">📉 Train Loss & Validation Loss</div>
        <div class="legend">
          <span><i class="swatch" style="background:#38bdf8"></i>Train</span>
          <span><i class="swatch" style="background:#34d399"></i>Val Loss</span>
        </div>
      </div>
      <div class="svg-wrap">
        <svg class="chart" id="chartLoss" viewBox="0 0 640 225"></svg>
        <div class="tooltip" id="tipLoss"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">🚀 Débit BF16 (tok/s)</div>
        <div class="legend">
          <span><i class="swatch" style="background:#a78bfa"></i>A100 BF16</span>
          <span><i class="swatch" style="background:#fbbf24"></i>Mac Studio (154)</span>
        </div>
      </div>
      <div class="svg-wrap">
        <svg class="chart" id="chartTps" viewBox="0 0 640 225"></svg>
        <div class="tooltip" id="tipTps"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">🧠 VRAM Pic A100 (Go / 80 Go)</div>
        <div class="legend">
          <span><i class="swatch" style="background:#f472b6"></i>Pic PyTorch</span>
          <span><i class="swatch" style="background:#f87171"></i>Seuil 74 Go</span>
        </div>
      </div>
      <div class="svg-wrap">
        <svg class="chart" id="chartMem" viewBox="0 0 640 225"></svg>
        <div class="tooltip" id="tipMem"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">📈 Learning Rate (Cosine Decay)</div>
        <div class="legend">
          <span><i class="swatch" style="background:#fbbf24"></i>LR</span>
        </div>
      </div>
      <div class="svg-wrap">
        <svg class="chart" id="chartLr" viewBox="0 0 640 225"></svg>
        <div class="tooltip" id="tipLr"></div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <div class="card-title">📜 Journal Live — <code>/workspace/runs/pipeline.log</code></div>
      <div class="log-controls">
        <input id="logFilter" type="text" placeholder="Filtrer (step, VAL, OOM...)" />
        <button id="copyLogBtn">📋 Copier</button>
      </div>
    </div>
    <pre class="log" id="logBox">Chargement...</pre>
  </div>
</div>

<script>
let selectedRun = null;
let useEma = true;
let lastRawLog = "";

function fmtDur(sec) {
  if (!sec || sec <= 0) return "0m";
  sec = Math.round(sec);
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (d > 0) return `${d}j ${h}h ${String(m).padStart(2,"0")}m`;
  if (h > 0) return `${h}h ${String(m).padStart(2,"0")}m`;
  if (m > 0) return `${m}m ${String(s).padStart(2,"0")}s`;
  return `${s}s`;
}

function fmtFinish(etaSec) {
  if (!etaSec || etaSec <= 0) return "";
  const dt = new Date(Date.now() + etaSec * 1000);
  const sameDay = dt.toDateString() === new Date().toDateString();
  const hm = dt.toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
  if (sameDay) return `fin ~${hm}`;
  const day = dt.toLocaleDateString("fr-FR", { weekday: "short", day: "numeric", month: "short" });
  return `fin ~${day} ${hm}`;
}

function ema(vals, alpha = 0.25) {
  const out = [];
  let prev = null;
  for (const v of vals) {
    if (v == null || !isFinite(v)) { out.push(prev); continue; }
    prev = prev == null ? v : alpha * v + (1 - alpha) * prev;
    out.push(prev);
  }
  return out;
}

function renderChart(svgId, tipId, seriesList, opts = {}) {
  const svg = document.getElementById(svgId);
  const tip = document.getElementById(tipId);
  const W = 640, H = 225, padL = 52, padR = 16, padT = 14, padB = 28;
  const cw = W - padL - padR, ch = H - padT - padB;

  const allPts = seriesList.flatMap(s => s.pts || []).filter(p => p && p.y != null && isFinite(p.y));
  if (allPts.length === 0) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="13">En attente de points...</text>`;
    return;
  }

  let minX = Math.min(...allPts.map(p => p.x));
  let maxX = Math.max(...allPts.map(p => p.x));
  if (minX === maxX) { maxX = minX + 1; }

  let minY = opts.minY != null ? opts.minY : Math.min(...allPts.map(p => p.y));
  let maxY = opts.maxY != null ? opts.maxY : Math.max(...allPts.map(p => p.y));
  if (opts.minY == null && opts.maxY == null) {
    const span = Math.max(maxY - minY, 1e-6);
    minY = Math.max(0, minY - span * 0.12);
    maxY = maxY + span * 0.12;
  }
  if (minY === maxY) { maxY = minY + 1; }

  const sx = x => padL + ((x - minX) / (maxX - minX)) * cw;
  const sy = y => padT + (1 - (y - minY) / (maxY - minY)) * ch;

  let html = "";
  const nGrid = 4;
  for (let i = 0; i <= nGrid; i++) {
    const t = i / nGrid;
    const yv = maxY - t * (maxY - minY);
    const yp = padT + t * ch;
    const lbl = opts.fmtY ? opts.fmtY(yv) : yv.toFixed(2);
    html += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4"/>`;
    html += `<text x="${padL-8}" y="${yp+4}" text-anchor="end" fill="#64748b" font-size="10.5" font-family="monospace">${lbl}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const t = i / 4;
    const xv = Math.round(minX + t * (maxX - minX));
    const xp = padL + t * cw;
    html += `<text x="${xp}" y="${H-8}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="monospace">${xv}</text>`;
  }

  if (opts.refLine != null) {
    const yr = sy(opts.refLine.y);
    if (yr >= padT && yr <= padT + ch) {
      html += `<line x1="${padL}" y1="${yr}" x2="${W-padR}" y2="${yr}" stroke="${opts.refLine.color}" stroke-width="1.3" stroke-dasharray="5,4"/>`;
    }
  }

  for (const s of seriesList) {
    const pts = (s.pts || []).filter(p => p.y != null && isFinite(p.y));
    if (!pts.length) continue;
    if (s.rawPts) {
      const rp = s.rawPts.filter(p => p.y != null && isFinite(p.y));
      if (rp.length > 1) {
        const dRaw = rp.map((p, i) => `${i===0?"M":"L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        html += `<path d="${dRaw}" fill="none" stroke="${s.color}" stroke-opacity="0.22" stroke-width="1.2"/>`;
      }
    }
    if (pts.length > 1) {
      const d = pts.map((p, i) => `${i===0?"M":"L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      if (s.fill) {
        const area = `${d} L${sx(pts[pts.length-1].x).toFixed(1)},${(padT+ch).toFixed(1)} L${sx(pts[0].x).toFixed(1)},${(padT+ch).toFixed(1)} Z`;
        html += `<path d="${area}" fill="${s.color}" fill-opacity="0.10"/>`;
      }
      html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.1}" stroke-linejoin="round" stroke-linecap="round"/>`;
    }
    if (s.dots) {
      for (const p of pts) {
        html += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.8" fill="${s.color}" stroke="#070b11" stroke-width="1.4"/>`;
      }
    }
  }

  html += `<line class="xhair" x1="0" y1="${padT}" x2="0" y2="${padT+ch}" stroke="rgba(226,232,240,0.45)" stroke-dasharray="3,3" style="display:none"/>`;
  html += `<g class="xdots" style="display:none"></g>`;
  svg.innerHTML = html;

  const xhair = svg.querySelector(".xhair");
  const xdots = svg.querySelector(".xdots");
  const primary = seriesList[0].pts || [];

  svg.onmousemove = (ev) => {
    if (!primary.length) return;
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX; pt.y = ev.clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const loc = pt.matrixTransform(ctm.inverse());
    const xVal = minX + ((loc.x - padL) / cw) * (maxX - minX);
    let best = primary[0], bestD = Infinity;
    for (const p of primary) {
      const d = Math.abs(p.x - xVal);
      if (d < bestD) { bestD = d; best = p; }
    }
    const cx = sx(best.x);
    xhair.setAttribute("x1", cx); xhair.setAttribute("x2", cx);
    xhair.style.display = "block";

    let dotsHtml = "";
    let lines = [`step ${best.x}`];
    for (const s of seriesList) {
      const pts = s.pts || [];
      if (!pts.length) continue;
      let nb = pts[0], nd = Infinity;
      for (const p of pts) {
        const d = Math.abs(p.x - best.x);
        if (d < nd) { nd = d; nb = p; }
      }
      if (nd <= Math.max((maxX - minX) * 0.08, 25)) {
        dotsHtml += `<circle cx="${sx(nb.x)}" cy="${sy(nb.y)}" r="4.5" fill="${s.color}" stroke="#fff" stroke-width="1.5"/>`;
        const fy = opts.fmtTip ? opts.fmtTip(nb, s) : `${s.label}: ${nb.y.toFixed(4)}`;
        lines.push(fy);
      }
    }
    xdots.innerHTML = dotsHtml;
    xdots.style.display = "block";

    tip.innerHTML = lines.join("<br>");
    tip.style.display = "block";
    const px = (cx / W) * svg.clientWidth;
    const left = px + 14 + tip.offsetWidth > svg.clientWidth ? Math.max(8, px - tip.offsetWidth - 14) : px + 14;
    tip.style.left = `${left}px`;
    tip.style.top = `12px`;
  };
  svg.onmouseleave = () => {
    xhair.style.display = "none";
    xdots.style.display = "none";
    tip.style.display = "none";
  };
}

function applyLogFilter() {
  const q = (document.getElementById("logFilter").value || "").trim().toLowerCase();
  const box = document.getElementById("logBox");
  const lines = lastRawLog.split("\n");
  const filtered = q ? lines.filter(l => l.toLowerCase().includes(q)) : lines;
  box.textContent = filtered.join("\n") || "(aucune ligne)";
  box.scrollTop = box.scrollHeight;
}

async function refresh() {
  try {
    const rRuns = await fetch("/api/runs");
    const runs = await rRuns.json();
    const sel = document.getElementById("runSelect");
    if (!selectedRun && runs.length) selectedRun = runs[0].name;
    sel.innerHTML = runs.map(r =>
      `<option value="${r.name}" ${r.name===selectedRun?"selected":""}>${r.state==="running"?"🟢":"⚪"} ${r.name} (${r.iter}/${r.target_iters})</option>`
    ).join("");
    if (!selectedRun) return;

    const rSum = await fetch(`/api/run?name=${encodeURIComponent(selectedRun)}`);
    const d = await rSum.json();

    const g = d.gpu || {};
    const b = d.billing || {};
    document.getElementById("gpuSubtitle").textContent =
      `${g.gpu_name || "A100"} · ${g.vram_total_gb || 80} Go VRAM · BF16 natif + Liger + fla · $${(b.cost_per_hr||0).toFixed(2)}/h`;
    document.getElementById("billingPill").textContent =
      `💰 $${(b.spent_usd||0).toFixed(2)} dépensé · ~$${(b.balance_est_usd||0).toFixed(2)} restant`;

    const st = d.state || "idle";
    document.getElementById("stateText").textContent = st.toUpperCase();
    document.getElementById("stateDot").className = `dot ${st}`;

    const pct = d.target_iters > 0 ? Math.min(100, (d.iter / d.target_iters) * 100) : 0;
    document.getElementById("heroRunName").textContent = d.run_name;
    document.getElementById("heroPct").textContent = `${pct.toFixed(1)} %`;
    document.getElementById("heroBar").style.width = `${pct.toFixed(2)}%`;

    const lastTr = d.train_points.length ? d.train_points[d.train_points.length - 1] : null;
    const etaStr = lastTr && lastTr.eta_s && st === "running"
      ? `ETA ${fmtDur(lastTr.eta_s)} (${fmtFinish(lastTr.eta_s)})`
      : (st === "completed" ? "Terminé ✅" : "—");
    const exDone = d.iter * 8;
    const exTot = d.target_iters * 8;
    document.getElementById("heroMeta").textContent =
      `step ${d.iter.toLocaleString("fr-FR")} / ${d.target_iters.toLocaleString("fr-FR")} (${exDone.toLocaleString("fr-FR")} / ${exTot.toLocaleString("fr-FR")} ex.) · Écoulé ${fmtDur(lastTr?.elapsed_s || 0)} · ${etaStr}`;

    const losses = d.train_points.map(p => p.loss);
    const lossesEma = ema(losses, 0.25);
    const curLoss = lastTr ? lastTr.loss : null;
    const curLossEma = lossesEma.length ? lossesEma[lossesEma.length - 1] : null;
    document.getElementById("kLoss").textContent = curLossEma != null ? curLossEma.toFixed(4) : "—";
    document.getElementById("kLossRaw").textContent = curLoss != null ? `brut ${curLoss.toFixed(4)}` : "—";

    document.getElementById("kVal").textContent = d.best_val_loss != null ? d.best_val_loss.toFixed(4) : "en attente";
    document.getElementById("kValAcc").textContent = d.best_val_acc != null
      ? `best val_acc ${(d.best_val_acc * 100).toFixed(2)} % (${d.val_points.length} evals)`
      : `prochaine eval @ step 300`;

    const curTps = lastTr?.tps;
    document.getElementById("kTps").textContent = curTps != null ? `${Math.round(curTps).toLocaleString("fr-FR")} tok/s` : "—";
    document.getElementById("kSpeedup").textContent = curTps != null
      ? `${(curTps / 154.0).toFixed(1)}× plus rapide que Mac Studio`
      : "vs Mac Studio 154 tok/s";

    document.getElementById("kGpu").textContent = `${Math.round(g.gpu_util_pct || 0)} %`;
    document.getElementById("kPower").textContent = `${g.power_w || 0} W / ${g.power_limit_w || 400} W · ${g.temp_c || 0} °C`;
    document.getElementById("bGpu").style.width = `${Math.min(100, g.gpu_util_pct || 0)}%`;

    const vPct = g.vram_total_gb > 0 ? ((g.vram_used_gb / g.vram_total_gb) * 100) : 0;
    document.getElementById("kVram").textContent = `${(g.vram_used_gb || 0).toFixed(1)} / ${(g.vram_total_gb || 80).toFixed(0)} Go`;
    document.getElementById("kVramPeak").textContent = lastTr?.peak_gb ? `pic PyTorch ${lastTr.peak_gb.toFixed(1)} Go` : "—";
    document.getElementById("bVram").style.width = `${Math.min(100, vPct)}%`;

    document.getElementById("kSpent").textContent = `$${(b.spent_usd || 0).toFixed(2)}`;
    document.getElementById("kRemCost").textContent = `reste stage ~$${(b.stage_rem_usd || 0).toFixed(2)} · pod ${fmtDur(b.pod_uptime_s || 0)}`;

    document.getElementById("kDisk").textContent = `${(g.disk_free_gb || 0).toFixed(0)} Go libres`;
    document.getElementById("kLr").textContent = lastTr?.lr != null ? `LR ${lastTr.lr.toExponential(2)}` : "LR —";

    // Charts
    const trPts = d.train_points;
    const lossRawPts = trPts.map(p => ({ x: p.iter, y: p.loss }));
    const lossPlotPts = useEma ? trPts.map((p, i) => ({ x: p.iter, y: lossesEma[i] })) : lossRawPts;
    const valPlotPts = d.val_points.map(p => ({ x: p.iter, y: p.val_loss, acc: p.val_acc }));

    renderChart("chartLoss", "tipLoss", [
      { label: "Train", color: "#38bdf8", pts: lossPlotPts, rawPts: useEma ? lossRawPts : null, fill: true },
      { label: "Val", color: "#34d399", pts: valPlotPts, dots: true, width: 2.3 },
    ], {
      fmtY: v => v.toFixed(2),
      fmtTip: (p, s) => s.label === "Val" && p.acc != null
        ? `Val Loss: ${p.y.toFixed(4)} (${(p.acc*100).toFixed(2)}%)`
        : `${s.label}: ${p.y.toFixed(4)}`,
    });

    const tpsVals = trPts.map(p => p.tps);
    const tpsEma = ema(tpsVals, 0.25);
    const tpsRaw = trPts.map(p => ({ x: p.iter, y: p.tps }));
    const tpsPlot = useEma ? trPts.map((p, i) => ({ x: p.iter, y: tpsEma[i] })) : tpsRaw;
    renderChart("chartTps", "tipTps", [
      { label: "BF16", color: "#a78bfa", pts: tpsPlot, rawPts: useEma ? tpsRaw : null, fill: true },
    ], {
      minY: 0,
      maxY: Math.max(4500, ...tpsVals.filter(Boolean).map(v => v * 1.12)),
      refLine: { y: 154, color: "#fbbf24" },
      fmtY: v => `${Math.round(v)}`,
      fmtTip: (p) => `${Math.round(p.y)} tok/s (${(p.y/154).toFixed(1)}× Mac)`,
    });

    const memPlot = trPts.map(p => ({ x: p.iter, y: p.peak_gb }));
    renderChart("chartMem", "tipMem", [
      { label: "VRAM Pic", color: "#f472b6", pts: memPlot, fill: true },
    ], {
      minY: 0,
      maxY: Math.ceil(g.vram_total_gb || 80),
      refLine: { y: 74, color: "#f87171" },
      fmtY: v => `${v.toFixed(0)}G`,
      fmtTip: (p) => `VRAM Pic: ${p.y.toFixed(1)} / ${(g.vram_total_gb||80).toFixed(0)} Go`,
    });

    const lrPlot = trPts.map(p => ({ x: p.iter, y: p.lr }));
    renderChart("chartLr", "tipLr", [
      { label: "LR", color: "#fbbf24", pts: lrPlot, fill: true },
    ], {
      minY: 0,
      maxY: Math.max(1.1e-4, ...lrPlot.map(p => (p.y || 0) * 1.1)),
      fmtY: v => v.toExponential(0),
      fmtTip: (p) => `LR: ${p.y.toExponential(2)}`,
    });

    lastRawLog = d.log_tail || "";
    applyLogFilter();
  } catch (err) {
    console.error(err);
  }
}

document.getElementById("runSelect").onchange = (e) => { selectedRun = e.target.value; refresh(); };
document.getElementById("refreshBtn").onclick = () => refresh();
document.getElementById("emaBtn").onclick = (e) => {
  useEma = !useEma;
  e.target.textContent = `EMA: ${useEma ? "ON" : "OFF"}`;
  refresh();
};
document.getElementById("logFilter").oninput = applyLogFilter;
document.getElementById("copyLogBtn").onclick = () => navigator.clipboard?.writeText(lastRawLog);

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


def make_handler(runs_root: Path, cost_per_hr: float, start_balance: float, pod_start_ts: float):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj, code=HTTPStatus.OK):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                data = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            gpu_tel = _collect_gpu_telemetry(runs_root)
            if u.path == "/api/runs":
                self._send_json(_list_runs(runs_root, gpu_tel.get("active_run_cmd", ""), gpu_tel.get("all_done", False)))
                return

            if u.path == "/api/run":
                qs = parse_qs(u.query)
                name = (qs.get("name") or [""])[0]
                if not name or "/" in name or ".." in name:
                    self._send_json({"error": "invalid run name"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(_run_summary(runs_root, name, gpu_tel, cost_per_hr, start_balance, pod_start_ts))
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Dashboard live RunPod GPU BrickForge")
    ap.add_argument("--runs-root", type=Path, default=Path("/workspace/runs"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--cost-per-hr", type=float, default=1.39)
    ap.add_argument("--start-balance", type=float, default=30.10)
    ap.add_argument("--pod-start-ts", type=float, default=0.0)
    args = ap.parse_args()

    pod_start_ts = args.pod_start_ts if args.pod_start_ts > 0 else time.time()
    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(args.runs_root, args.cost_per_hr, args.start_balance, pod_start_ts),
    )
    print(f"Dashboard RunPod actif sur http://{args.host}:{args.port} (runs={args.runs_root})", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
