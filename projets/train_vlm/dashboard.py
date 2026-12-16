"""Dashboard web live pour piloter l'entraînement BrickForge sur Mac Studio (Issue #23).

100 % autonome (stdlib Python + HTML/CSS/SVG inline, zéro dépendance CDN), accessible depuis
le ThinkPad sur `http://<ip-mac>:8765` :
  - Sélecteur multi-runs avec pastilles de statut live
  - Statut live (RUNNING / PAUSING / PAUSED / COMPLETED), barre de progression animée, ETA & heure de fin
  - Boutons Pause (<10 s atomique), Reprendre, Galerie Témoin et Relais Gemma 4 31B
  - KPIs temps réel avec deltas, barres de santé RAM/SSD et chiffres tabulaires
  - Courbes SVG interactives (survol crosshair + tooltip, lissage EMA, dégradés, échelle RAM 0–36 Go fixe avec seuil & Active/Peak MLX)
  - Galerie visuelle témoin chronologique avec zoom plein écran
  - Journal live `train.log` avec filtre, recherche, coloration et copie rapide

Usage :
    PYTHONPATH=~/brickforge_train python -m projets.train_vlm.dashboard \
      --runs-root ~/brickforge_train/runs --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from projets.train_vlm.runner import _pid_alive, collect_system_telemetry


def _read_jsonl(path: Path, limit: int = 2000) -> list[dict]:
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


def _tail_text(path: Path, max_lines: int = 80) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="ignore").splitlines()
    return "\n".join(lines[-max_lines:])


def _resolve_state(run_dir: Path, st: dict) -> str:
    state = st.get("state", "idle")
    if state in ("running", "pausing") and not _pid_alive(st.get("supervisor_pid")):
        return "paused" if (run_dir / "checkpoints" / "latest" / "trainer_state.safetensors").exists() else "stopped"
    return state


def _run_brief(run_dir: Path) -> dict:
    st_path = run_dir / "status.json"
    cfg_path = run_dir / "config.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {"run_name": run_dir.name, "state": "idle"}
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    state = _resolve_state(run_dir, st)
    cur = st.get("last_iteration", 0) or 0
    tot = st.get("target_iters") or cfg.get("iters") or 0
    return {
        "name": run_dir.name,
        "state": state,
        "iter": cur,
        "target_iters": tot,
        "best_val_loss": st.get("best_val_loss"),
        "model": (st.get("model") or cfg.get("model") or "").split("/")[-1],
    }


def _run_summary(run_dir: Path) -> dict:
    st_path = run_dir / "status.json"
    cfg_path = run_dir / "config.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {"run_name": run_dir.name, "state": "idle"}
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    st["state"] = _resolve_state(run_dir, st)

    prog = _read_jsonl(run_dir / "progress.jsonl", limit=3000)
    tel = _read_jsonl(run_dir / "telemetry.jsonl", limit=600)
    elo = _read_jsonl(run_dir / "elo_history.jsonl", limit=200)
    gal_idx = run_dir / "gallery" / "index.json"
    gallery = json.loads(gal_idx.read_text()) if gal_idx.exists() else []

    train_pts = [
        {
            "iter": e.get("iteration", 0),
            "loss": e.get("train_loss"),
            "acc": e.get("train_token_accuracy"),
            "ppl": e.get("train_perplexity"),
            "tps": e.get("processed_tokens_per_second") or e.get("tokens_per_second"),
            "peak_gb": e.get("peak_memory"),
            "active_gb": e.get("active_memory") if e.get("active_memory") is not None else e.get("active_memory_gb"),
            "cache_gb": e.get("cache_memory"),
            "lr": e.get("learning_rate"),
            "eta_s": e.get("remaining_time"),
            "elapsed_s": e.get("elapsed_time"),
            "step_s": e.get("step_time"),
            "ips": e.get("iterations_per_second"),
            "trained_tokens": e.get("trained_tokens"),
            "avg_seq_len": e.get("average_sequence_length"),
        }
        for e in prog
        if e.get("event") == "train" and e.get("train_loss") is not None
    ]
    val_pts = [
        {
            "iter": e.get("iteration", 0),
            "val_loss": e.get("val_loss"),
            "val_acc": e.get("val_token_accuracy"),
        }
        for e in prog
        if e.get("event") == "validation" and e.get("val_loss") is not None
    ]

    latest_tel = tel[-1] if tel else collect_system_telemetry(run_dir)
    can_resume = (
        (run_dir / "out" / "trainer_state.safetensors").exists()
        or (run_dir / "checkpoints" / "latest" / "trainer_state.safetensors").exists()
    )

    return {
        "run_name": run_dir.name,
        "status": st,
        "config": cfg,
        "can_resume": can_resume,
        "train_points": train_pts[-500:],
        "val_points": val_pts[-200:],
        "telemetry_points": tel[-200:],
        "latest_telemetry": latest_tel,
        "elo_history": elo,
        "gallery": gallery,
        "log_tail": _tail_text(run_dir / "train.log", 70),
    }


HTML_PAGE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BrickForge Train — Mac Studio Mission Control</title>
<style>
  :root {
    --bg: #080c12;
    --bg2: #0d131d;
    --card: rgba(17, 24, 37, 0.86);
    --card-solid: #111825;
    --border: rgba(148, 163, 184, 0.14);
    --border-hi: rgba(148, 163, 184, 0.28);
    --fg: #eef3fb;
    --muted: #8b9bb4;
    --dim: #5e708b;
    --blue: #56a8ff;
    --cyan: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #b794f4;
    --radius: 14px;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background:
      radial-gradient(1000px 520px at 12% -10%, rgba(86, 168, 255, 0.12), transparent 60%),
      radial-gradient(900px 500px at 90% -15%, rgba(183, 148, 244, 0.09), transparent 55%),
      var(--bg);
    background-attachment: fixed;
    color: var(--fg);
    line-height: 1.45;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }

  /* Header */
  header {
    position: sticky; top: 0; z-index: 30;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 12px 24px;
    background: rgba(10, 15, 23, 0.82);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 11px; flex-wrap: wrap; }
  .logo {
    width: 30px; height: 30px; border-radius: 9px;
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    display: grid; place-items: center; font-size: 16px;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
  }
  .brand-title { font-weight: 700; font-size: 15px; letter-spacing: -0.01em; }
  .brand-sub { font-size: 12px; color: var(--muted); }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 700; padding: 3px 10px;
    border-radius: 999px; text-transform: uppercase; letter-spacing: .05em;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
  .st-running { background: rgba(52,211,153,.14); color: var(--green); border: 1px solid rgba(52,211,153,.35); }
  .st-running .dot { background: var(--green); box-shadow: 0 0 0 0 rgba(52,211,153,.7); animation: pulse 1.8s infinite; }
  .st-paused, .st-completed { background: rgba(86,168,255,.14); color: var(--blue); border: 1px solid rgba(86,168,255,.35); }
  .st-paused .dot, .st-completed .dot { background: var(--blue); }
  .st-pausing { background: rgba(251,191,36,.16); color: var(--amber); border: 1px solid rgba(251,191,36,.4); }
  .st-pausing .dot { background: var(--amber); animation: pulse 1.1s infinite; }
  .st-error, .st-stopped { background: rgba(248,113,113,.14); color: var(--red); border: 1px solid rgba(248,113,113,.35); }
  .st-error .dot, .st-stopped .dot { background: var(--red); }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(52,211,153,.65); }
    70% { box-shadow: 0 0 0 7px rgba(52,211,153,0); }
    100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); }
  }

  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button {
    background: rgba(26, 36, 54, 0.9); color: var(--fg);
    border: 1px solid var(--border); border-radius: 9px;
    padding: 7px 13px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    transition: all .15s ease; display: inline-flex; align-items: center; gap: 6px;
  }
  button:hover:not(:disabled) { border-color: var(--border-hi); background: #223047; transform: translateY(-1px); }
  button:active:not(:disabled) { transform: translateY(0); }
  button:disabled { opacity: .35; cursor: not-allowed; }
  .btn-pause { border-color: rgba(251,191,36,.45); color: var(--amber); }
  .btn-pause:hover:not(:disabled) { background: rgba(251,191,36,.12); border-color: var(--amber); }
  .btn-resume { border-color: rgba(52,211,153,.45); color: var(--green); }
  .btn-resume:hover:not(:disabled) { background: rgba(52,211,153,.12); border-color: var(--green); }
  .btn-gal { border-color: rgba(183,148,244,.45); color: var(--purple); }
  .btn-gal:hover:not(:disabled) { background: rgba(183,148,244,.12); border-color: var(--purple); }
  .btn-gemma { border-color: rgba(86,168,255,.45); color: var(--blue); }
  .btn-gemma:hover:not(:disabled) { background: rgba(86,168,255,.12); border-color: var(--blue); }
  .btn-sm { padding: 4px 9px; font-size: 11px; border-radius: 7px; }
  .btn-toggle.active { background: rgba(86,168,255,.18); border-color: rgba(86,168,255,.55); color: var(--blue); }

  main { max-width: 1460px; margin: 0 auto; padding: 18px 24px 56px; }

  /* Run switcher ribbon */
  .run-strip {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .run-chip {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 12px; border-radius: 10px; font-size: 12.5px; font-weight: 600;
    background: var(--card); border: 1px solid var(--border); color: var(--muted);
    cursor: pointer; transition: all .15s ease;
  }
  .run-chip:hover { border-color: var(--border-hi); color: var(--fg); }
  .run-chip.active {
    background: rgba(86, 168, 255, 0.14);
    border-color: rgba(86, 168, 255, 0.55);
    color: var(--fg);
    box-shadow: 0 0 0 1px rgba(86, 168, 255, 0.18);
  }
  .run-chip .chip-meta { font-size: 11px; color: var(--dim); font-weight: 500; }
  .run-chip.active .chip-meta { color: var(--blue); }

  /* Hero Progress */
  .hero {
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px 20px; margin-bottom: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.22);
  }
  .hero-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; }
  .hero-step { font-size: 17px; font-weight: 700; letter-spacing: -0.01em; display: flex; align-items: baseline; gap: 10px; }
  .hero-pct { font-size: 13px; color: var(--green); font-weight: 700; }
  .hero-meta { display: flex; flex-wrap: wrap; gap: 16px; font-size: 12.5px; color: var(--muted); }
  .hero-meta strong { color: var(--fg); font-weight: 600; }
  .bar-bg {
    height: 11px; background: rgba(30, 41, 59, 0.9); border-radius: 99px;
    overflow: hidden; margin-top: 11px; position: relative;
  }
  .bar-fill {
    height: 100%; border-radius: 99px;
    background: linear-gradient(90deg, #3b82f6 0%, #22d3ee 55%, #34d399 100%);
    transition: width .45s cubic-bezier(.4,0,.2,1);
    position: relative;
  }
  .bar-fill.running::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.28), transparent);
    animation: shimmer 2.2s infinite;
  }
  @keyframes shimmer {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
  }

  /* KPI cards */
  .kpis { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
  @media (max-width: 1180px) { .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 640px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 13px 15px; display: flex; flex-direction: column; justify-content: space-between;
    transition: border-color .15s ease;
  }
  .kpi:hover { border-color: var(--border-hi); }
  .kpi-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; font-weight: 600; }
  .kpi .badge {
    font-size: 10.5px; font-weight: 700; padding: 1px 6px; border-radius: 6px;
    background: rgba(52,211,153,.14); color: var(--green);
  }
  .kpi .badge.warn { background: rgba(251,191,36,.15); color: var(--amber); }
  .kpi .badge.bad { background: rgba(248,113,113,.15); color: var(--red); }
  .kpi .badge.info { background: rgba(86,168,255,.15); color: var(--blue); }
  .kpi .v { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; margin: 5px 0 3px; }
  .kpi .s { font-size: 11.5px; color: var(--muted); }
  .mini-bar { height: 5px; background: rgba(30, 41, 59, 0.9); border-radius: 99px; overflow: hidden; margin-top: 7px; }
  .mini-bar > div { height: 100%; border-radius: 99px; transition: width .35s ease; }

  /* Charts */
  .toolbar-row {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 10px; margin-bottom: 10px;
  }
  .section-label { font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
  .grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
  @media (max-width: 960px) { .grid2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 15px 17px; position: relative;
    box-shadow: 0 6px 22px rgba(0,0,0,0.18);
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    margin-bottom: 10px; flex-wrap: wrap;
  }
  .card-title { font-size: 13px; font-weight: 700; color: var(--fg); display: flex; align-items: center; gap: 8px; }
  .legend { display: inline-flex; align-items: center; gap: 10px; font-size: 11px; color: var(--muted); font-weight: 500; }
  .lg-item { display: inline-flex; align-items: center; gap: 4px; }
  .lg-sw { width: 9px; height: 3px; border-radius: 2px; display: inline-block; }
  .card-stat { font-size: 12px; color: var(--muted); font-weight: 600; }
  .card-stat strong { color: var(--fg); }

  .chart-wrap { position: relative; width: 100%; }
  svg.chart { width: 100%; height: 220px; display: block; overflow: visible; }
  .chart-tip {
    position: absolute; pointer-events: none; display: none; z-index: 15;
    background: rgba(9, 14, 23, 0.94); border: 1px solid var(--border-hi);
    border-radius: 9px; padding: 7px 10px; font-size: 11.5px; color: var(--fg);
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); white-space: nowrap;
  }
  .chart-tip .tip-h { font-weight: 700; color: var(--muted); margin-bottom: 3px; font-size: 10.5px; text-transform: uppercase; }
  .chart-tip .tip-row { display: flex; justify-content: space-between; gap: 12px; }

  /* Memory breakdown bar inside Memory card */
  .mem-breakdown {
    display: flex; align-items: center; gap: 10px; margin-top: 8px; padding-top: 8px;
    border-top: 1px solid rgba(148,163,184,0.1); font-size: 11.5px; color: var(--muted); flex-wrap: wrap;
  }
  .mem-stack {
    flex: 1; min-width: 180px; height: 8px; border-radius: 99px;
    background: rgba(30,41,59,0.9); overflow: hidden; display: flex;
  }
  .mem-seg-active { background: var(--cyan); }
  .mem-seg-peak { background: var(--red); opacity: 0.78; }
  .mem-seg-sys { background: var(--amber); opacity: 0.55; }

  /* Gallery */
  .gal-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; }
  .gal-item {
    background: #0b1019; border: 1px solid var(--border); border-radius: 11px;
    overflow: hidden; cursor: zoom-in; transition: transform .15s ease, border-color .15s ease;
  }
  .gal-item:hover { transform: translateY(-2px); border-color: var(--blue); }
  .gal-item img { width: 100%; display: block; }
  .gal-meta { padding: 9px 12px; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }

  /* Log viewer */
  .log-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .log-input {
    background: #0b1019; border: 1px solid var(--border); border-radius: 7px;
    color: var(--fg); padding: 4px 10px; font-size: 12px; width: 190px; outline: none;
  }
  .log-input:focus { border-color: var(--blue); }
  pre.log {
    background: #070b11; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; font-size: 11.5px; line-height: 1.5;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: #b7c7de; overflow-x: auto; max-height: 290px; white-space: pre-wrap; margin: 0;
  }
  .log-val { color: var(--green); font-weight: 600; }
  .log-err { color: var(--red); font-weight: 600; }
  .log-iter { color: var(--blue); }

  #toast {
    position: fixed; bottom: 20px; right: 20px;
    background: rgba(17, 26, 40, 0.96); border: 1px solid var(--blue);
    padding: 11px 16px; border-radius: 11px; font-size: 13px; font-weight: 500;
    box-shadow: 0 12px 32px rgba(0,0,0,0.45); display: none; z-index: 99;
  }
  #lightbox {
    position: fixed; inset: 0; background: rgba(4, 7, 12, 0.92);
    backdrop-filter: blur(8px); display: none; align-items: center;
    justify-content: center; z-index: 100; padding: 24px; cursor: zoom-out;
  }
  #lightbox img { max-width: 96vw; max-height: 94vh; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.6); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">🧱</div>
    <div>
      <div style="display:flex;align-items:center;gap:9px;flex-wrap:wrap;">
        <span class="brand-title">BrickForge Train</span>
        <span id="stateBadge" class="pill st-paused"><span class="dot"></span><span id="stateText">—</span></span>
      </div>
      <div class="brand-sub" id="modelLabel">Mac Studio M4 Max · 36 Go Unified</div>
    </div>
  </div>
  <div class="controls">
    <button class="btn-pause" id="btnPause" onclick="doAction('pause')">⏸ Pause</button>
    <button class="btn-resume" id="btnResume" onclick="doAction('resume')">▶ Reprendre</button>
    <button class="btn-gal" id="btnGal" onclick="doAction('gallery')">📸 Galerie Témoin</button>
    <button class="btn-gemma" id="btnGemma" onclick="doAction('gemma_relay')">🏆 Éval Gemma</button>
  </div>
</header>

<main>
  <div class="run-strip" id="runStrip"></div>

  <div class="hero">
    <div class="hero-top">
      <div class="hero-step">
        <span id="progText">Step 0 / 0</span>
        <span class="hero-pct" id="progPct">0.0 %</span>
      </div>
      <div class="hero-meta" id="heroMeta"><span>Chargement…</span></div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="progBar" style="width:0%"></div></div>
  </div>

  <div class="kpis" id="kpiGrid"></div>

  <div class="toolbar-row">
    <span class="section-label">Courbes temps réel (survoler pour inspecter)</span>
    <div style="display:flex;gap:6px;align-items:center;">
      <button class="btn-sm btn-toggle active" id="btnEma" onclick="toggleEma()">∿ Lissage EMA</button>
      <button class="btn-sm btn-toggle active" id="btnFixedMem" onclick="toggleFixedMem()">📏 RAM 0–36 Go</button>
      <span id="refreshTime" style="font-size:11.5px;color:var(--dim);margin-left:6px;"></span>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head">
        <div class="card-title">
          Loss
          <span class="legend">
            <span class="lg-item"><span class="lg-sw" style="background:var(--blue)"></span>Train</span>
            <span class="lg-item"><span class="lg-sw" style="background:var(--green)"></span>Val</span>
          </span>
        </div>
        <div class="card-stat" id="lossMeta">—</div>
      </div>
      <div class="chart-wrap">
        <svg id="chartLoss" class="chart"></svg>
        <div class="chart-tip" id="tipLoss"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">
          Token Accuracy
          <span class="legend">
            <span class="lg-item"><span class="lg-sw" style="background:var(--purple)"></span>Train</span>
            <span class="lg-item"><span class="lg-sw" style="background:var(--green)"></span>Val</span>
          </span>
        </div>
        <div class="card-stat" id="accMeta">—</div>
      </div>
      <div class="chart-wrap">
        <svg id="chartAcc" class="chart"></svg>
        <div class="chart-tip" id="tipAcc"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">
          Débit MLX (tok/s)
          <span class="legend">
            <span class="lg-item"><span class="lg-sw" style="background:var(--amber)"></span>tok/s</span>
          </span>
        </div>
        <div class="card-stat" id="tpsMeta">—</div>
      </div>
      <div class="chart-wrap">
        <svg id="chartTps" class="chart"></svg>
        <div class="chart-tip" id="tipTps"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">
          Mémoire MLX (Mac Studio 36 Go)
          <span class="legend">
            <span class="lg-item"><span class="lg-sw" style="background:var(--red)"></span>Pic MLX</span>
            <span class="lg-item"><span class="lg-sw" style="background:var(--cyan)"></span>Active MLX</span>
          </span>
        </div>
        <div class="card-stat" id="memMeta">—</div>
      </div>
      <div class="chart-wrap">
        <svg id="chartMem" class="chart"></svg>
        <div class="chart-tip" id="tipMem"></div>
      </div>
      <div class="mem-breakdown" id="memBreakdown"></div>
    </div>
  </div>

  <div class="card" id="eloCard" style="margin-bottom:16px;display:none;">
    <div class="card-head">
      <div class="card-title">
        Suivi ELO Officiel Gemma 4 31B
        <span class="legend">
          <span class="lg-item"><span class="lg-sw" style="background:var(--blue)"></span>Combiné</span>
          <span class="lg-item"><span class="lg-sw" style="background:var(--green)"></span>Design</span>
          <span class="lg-item"><span class="lg-sw" style="background:var(--amber)"></span>Align</span>
        </span>
      </div>
      <div class="card-stat" id="eloMeta">—</div>
    </div>
    <div class="chart-wrap">
      <svg id="chartElo" class="chart"></svg>
      <div class="chart-tip" id="tipElo"></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:16px;">
    <div class="card-head">
      <div class="card-title">Galerie Visuelle Témoin <span style="font-weight:400;color:var(--muted);font-size:12px;">(4 prompts fixes — clic pour zoomer)</span></div>
      <div class="card-stat" id="galCount">0 snapshot</div>
    </div>
    <div class="gal-grid" id="galGrid"></div>
  </div>

  <div class="card">
    <div class="card-head">
      <div class="card-title">Journal live <span style="font-weight:400;color:var(--muted);font-size:12px;">(train.log)</span></div>
      <div class="log-controls">
        <input type="text" id="logFilter" class="log-input" placeholder="Filtrer (ex. Val loss, Iter)…" oninput="renderLog()" />
        <button class="btn-sm btn-toggle active" id="btnAutoScroll" onclick="toggleAutoScroll()">↓ Auto-scroll</button>
        <button class="btn-sm" onclick="copyLog()">📋 Copier</button>
      </div>
    </div>
    <pre class="log" id="logTail">Chargement…</pre>
  </div>
</main>

<div id="toast"></div>
<div id="lightbox" onclick="this.style.display='none'"><img id="lbImg" /></div>

<script>
let currentRun = null;
let showEma = true;
let fixedMemScale = true;
let autoScrollLog = true;
let lastRawLog = '';
let lastData = null;

function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => t.style.display = 'none', 3800);
}

function toggleEma() {
  showEma = !showEma;
  document.getElementById('btnEma').classList.toggle('active', showEma);
  if (lastData) renderCharts(lastData);
}

function toggleFixedMem() {
  fixedMemScale = !fixedMemScale;
  document.getElementById('btnFixedMem').classList.toggle('active', fixedMemScale);
  if (lastData) renderCharts(lastData);
}

function toggleAutoScroll() {
  autoScrollLog = !autoScrollLog;
  document.getElementById('btnAutoScroll').classList.toggle('active', autoScrollLog);
}

function copyLog() {
  navigator.clipboard?.writeText(lastRawLog || '').then(() => toast('Journal copié dans le presse-papiers'));
}

function fmtDur(sec) {
  if (sec == null || !isFinite(sec)) return '—';
  sec = Math.max(0, Math.round(sec));
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (d > 0) return `${d}j ${String(h).padStart(2,'0')}h ${String(m).padStart(2,'0')}m`;
  if (h > 0) return `${h}h ${String(m).padStart(2,'0')}m`;
  if (m > 0) return `${m}m ${String(s).padStart(2,'0')}s`;
  return `${s}s`;
}

function fmtTokens(n) {
  if (n == null) return '—';
  if (n >= 1e6) return (n / 1e6).toFixed(2) + ' M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + ' k';
  return String(n);
}

function computeEMA(pts, alpha = 0.18) {
  if (!pts.length) return [];
  let acc = pts[0].y;
  return pts.map(p => {
    acc = alpha * p.y + (1 - alpha) * acc;
    return { x: p.x, y: acc };
  });
}

function smartTickFmt(val, span, unit) {
  let dec = 0;
  if (span < 0.05) dec = 4;
  else if (span < 0.5) dec = 3;
  else if (span < 5) dec = 2;
  else if (span < 30) dec = 1;
  else dec = 0;
  return val.toFixed(dec) + unit;
}

function drawChart(svgId, tipId, seriesList, opts = {}) {
  const svg = document.getElementById(svgId);
  const tip = document.getElementById(tipId);
  const W = Math.max(460, Math.round(svg.clientWidth || 620));
  const H = 220, pad = { l: 54, r: 16, t: 14, b: 26 };
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const allPts = seriesList.flatMap(s => s.pts || []);
  if (!allPts.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="12.5">En attente de données…</text>`;
    return;
  }

  const xs = allPts.map(p => p.x);
  const ys = allPts.map(p => p.y);
  let minX = Math.min(...xs), maxX = Math.max(...xs);
  if (maxX === minX) maxX = minX + 1;

  let minY = opts.fixedMin != null ? opts.fixedMin : Math.min(...ys);
  let maxY = opts.fixedMax != null ? opts.fixedMax : Math.max(...ys);

  // Empêche l'effet « falaise artificielle » quand les valeurs varient à peine (ex. RAM MLX pic 9.638 -> 9.639)
  const rawSpan = maxY - minY;
  const minSpan = opts.minSpan != null ? opts.minSpan : Math.max(Math.abs(maxY) * 0.04, 0.02);
  if (opts.fixedMin == null && opts.fixedMax == null) {
    if (rawSpan < minSpan) {
      const mid = (minY + maxY) / 2;
      minY = Math.max(opts.floor != null ? opts.floor : -Infinity, mid - minSpan / 2);
      maxY = minY + minSpan;
    } else {
      const margin = rawSpan * 0.08;
      minY = Math.max(opts.floor != null ? opts.floor : -Infinity, minY - margin);
      maxY = Math.min(opts.ceil != null ? opts.ceil : Infinity, maxY + margin);
    }
  }
  const spanY = Math.max(maxY - minY, 1e-6);
  const unit = opts.unit || '';

  const sx = x => pad.l + ((x - minX) / (maxX - minX)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((Math.min(maxY, Math.max(minY, y)) - minY) / spanY) * (H - pad.t - pad.b);

  const gradId = `grad_${svgId}`;
  const mainColor = (seriesList.find(s => s.fill) || seriesList[0]).color;
  let html = `<defs>
    <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="${mainColor}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="${mainColor}" stop-opacity="0.0"/>
    </linearGradient>
  </defs>`;

  // Grid Y + labels
  const ticks = opts.ticks || 4;
  for (let i = 0; i <= ticks; i++) {
    const yv = minY + (i / ticks) * spanY;
    const yp = sy(yv);
    html += `<line x1="${pad.l}" y1="${yp.toFixed(1)}" x2="${W-pad.r}" y2="${yp.toFixed(1)}" stroke="rgba(148,163,184,0.10)" stroke-width="1"/>`;
    html += `<text x="${pad.l-8}" y="${(yp+4).toFixed(1)}" text-anchor="end" fill="#7f93ae" font-size="10.5">${smartTickFmt(yv, spanY, unit)}</text>`;
  }

  // Reference lines (ex. plafond 36 Go / seuil 30 Go)
  for (const ref of (opts.refs || [])) {
    if (ref.y >= minY && ref.y <= maxY) {
      const yp = sy(ref.y);
      html += `<line x1="${pad.l}" y1="${yp.toFixed(1)}" x2="${W-pad.r}" y2="${yp.toFixed(1)}" stroke="${ref.color}" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.75"/>`;
      html += `<text x="${W-pad.r-4}" y="${(yp-4).toFixed(1)}" text-anchor="end" fill="${ref.color}" font-size="10" font-weight="600">${ref.label}</text>`;
    }
  }

  // X ticks
  const xTicks = 4;
  for (let i = 0; i <= xTicks; i++) {
    const xv = Math.round(minX + (i / xTicks) * (maxX - minX));
    const xp = sx(xv);
    const anchor = i === 0 ? 'start' : i === xTicks ? 'end' : 'middle';
    html += `<text x="${xp.toFixed(1)}" y="${H-6}" text-anchor="${anchor}" fill="#7f93ae" font-size="10.5">${xv}</text>`;
  }

  // Area fill on primary fill series
  const fillSeries = seriesList.find(s => s.fill && s.pts.length > 1);
  if (fillSeries) {
    const dLine = fillSeries.pts.map((p, i) => `${i===0?'M':'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    const baseY = sy(minY).toFixed(1);
    const areaD = `${dLine} L${sx(fillSeries.pts[fillSeries.pts.length-1].x).toFixed(1)},${baseY} L${sx(fillSeries.pts[0].x).toFixed(1)},${baseY} Z`;
    html += `<path d="${areaD}" fill="url(#${gradId})" />`;
  }

  // Series paths
  for (const s of seriesList) {
    if (!s.pts || !s.pts.length) continue;
    const d = s.pts.map((p, i) => `${i===0?'M':'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" opacity="${s.opacity != null ? s.opacity : 1}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} stroke-linejoin="round" stroke-linecap="round" />`;
    if (s.dots) {
      for (const p of s.pts) {
        html += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.6" fill="${s.color}" stroke="#0b1019" stroke-width="1.3" />`;
      }
    }
  }

  // Interactive hover crosshair group
  html += `<g id="${svgId}_hover" style="display:none;">
    <line id="${svgId}_vline" x1="0" y1="${pad.t}" x2="0" y2="${H-pad.b}" stroke="rgba(226,232,240,0.35)" stroke-width="1" stroke-dasharray="3,3"/>
    <g id="${svgId}_dots"></g>
  </g>
  <rect id="${svgId}_hit" x="${pad.l}" y="${pad.t}" width="${W-pad.l-pad.r}" height="${H-pad.t-pad.b}" fill="transparent" style="cursor:crosshair;" />`;

  svg.innerHTML = html;

  const hit = document.getElementById(`${svgId}_hit`);
  const hov = document.getElementById(`${svgId}_hover`);
  const vline = document.getElementById(`${svgId}_vline`);
  const dotsG = document.getElementById(`${svgId}_dots`);

  hit.onmousemove = (ev) => {
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX;
    pt.y = ev.clientY;
    const mx = pt.matrixTransform(ctm.inverse()).x;
    const clampedMx = Math.max(pad.l, Math.min(W - pad.r, mx));
    const targetX = minX + ((clampedMx - pad.l) / (W - pad.l - pad.r)) * (maxX - minX);

    // Find closest x on the primary series
    const refSeries = seriesList.find(s => s.pts.length) || seriesList[0];
    let bestPt = refSeries.pts[0], bestDist = Infinity;
    for (const p of refSeries.pts) {
      const dist = Math.abs(p.x - targetX);
      if (dist < bestDist) { bestDist = dist; bestPt = p; }
    }
    const cx = sx(bestPt.x);
    hov.style.display = 'block';
    vline.setAttribute('x1', cx.toFixed(1));
    vline.setAttribute('x2', cx.toFixed(1));

    let dotsHtml = '';
    let tipRows = `<div class="tip-h">Step ${bestPt.x}</div>`;
    for (const s of seriesList) {
      if (!s.pts.length || s.hideTip) continue;
      let cp = s.pts[0], cd = Infinity;
      for (const p of s.pts) {
        const d = Math.abs(p.x - bestPt.x);
        if (d < cd) { cd = d; cp = p; }
      }
      if (cd > (maxX - minX) * 0.12 && s.pts.length < 30) continue;
      const py = sy(cp.y);
      dotsHtml += `<circle cx="${sx(cp.x).toFixed(1)}" cy="${py.toFixed(1)}" r="4.2" fill="${s.color}" stroke="#080c12" stroke-width="1.5"/>`;
      const fmtVal = opts.tipFmt ? opts.tipFmt(cp.y) : smartTickFmt(cp.y, Math.max(spanY, 0.05), unit);
      tipRows += `<div class="tip-row"><span style="color:${s.color};">${s.name}</span><strong>${fmtVal}</strong></div>`;
    }
    dotsG.innerHTML = dotsHtml;
    tip.innerHTML = tipRows;
    tip.style.display = 'block';
    const wrapRect = svg.parentElement.getBoundingClientRect();
    const cPt = svg.createSVGPoint();
    cPt.x = cx;
    cPt.y = pad.t;
    const pxLeft = cPt.matrixTransform(ctm).x - wrapRect.left;
    const placeLeft = pxLeft > wrapRect.width * 0.62;
    tip.style.left = placeLeft ? `${Math.max(8, pxLeft - tip.offsetWidth - 14)}px` : `${Math.min(wrapRect.width - tip.offsetWidth - 8, pxLeft + 14)}px`;
    tip.style.top = '10px';
  };
  hit.onmouseleave = () => {
    hov.style.display = 'none';
    tip.style.display = 'none';
  };
}

function renderCharts(d) {
  const tp = d.train_points || [];
  const vp = d.val_points || [];
  const tel = d.latest_telemetry || {};
  const lastT = tp[tp.length - 1] || {};
  const bestVal = vp.length ? vp.reduce((a, b) => (b.val_loss < a.val_loss ? b : a), vp[0]) : null;

  // 1. Loss
  const lossRaw = tp.map(p => ({ x: p.iter, y: p.loss }));
  const lossEma = computeEMA(lossRaw, 0.16);
  const lossVal = vp.map(p => ({ x: p.iter, y: p.val_loss }));
  document.getElementById('lossMeta').innerHTML = bestVal
    ? `Best Val <strong>${bestVal.val_loss.toFixed(4)}</strong> @ ${bestVal.iter}`
    : (lastT.loss != null ? `Train <strong>${lastT.loss.toFixed(4)}</strong>` : '—');
  drawChart('chartLoss', 'tipLoss', [
    { name: 'Train brut', color: '#56a8ff', pts: lossRaw, width: showEma ? 1.3 : 2.1, opacity: showEma ? 0.34 : 1, fill: !showEma, hideTip: showEma },
    ...(showEma ? [{ name: 'Train EMA', color: '#56a8ff', pts: lossEma, width: 2.4, fill: true }] : []),
    { name: 'Validation', color: '#34d399', pts: lossVal, width: 2.3, dots: true },
  ], { floor: 0, tipFmt: v => v.toFixed(4) });

  // 2. Accuracy
  const accRaw = tp.filter(p => p.acc != null).map(p => ({ x: p.iter, y: p.acc * 100 }));
  const accEma = computeEMA(accRaw, 0.16);
  const accVal = vp.filter(p => p.val_acc != null).map(p => ({ x: p.iter, y: p.val_acc * 100 }));
  const bestValAcc = accVal.length ? Math.max(...accVal.map(p => p.y)) : null;
  document.getElementById('accMeta').innerHTML = bestValAcc != null
    ? `Best Val <strong>${bestValAcc.toFixed(1)} %</strong>`
    : (lastT.acc != null ? `Train <strong>${(lastT.acc * 100).toFixed(1)} %</strong>` : '—');
  drawChart('chartAcc', 'tipAcc', [
    { name: 'Train brut', color: '#b794f4', pts: accRaw, width: showEma ? 1.3 : 2.1, opacity: showEma ? 0.34 : 1, fill: !showEma, hideTip: showEma },
    ...(showEma ? [{ name: 'Train EMA', color: '#b794f4', pts: accEma, width: 2.4, fill: true }] : []),
    { name: 'Validation', color: '#34d399', pts: accVal, width: 2.3, dots: true },
  ], { unit: '%', floor: 0, ceil: 100, minSpan: 4, tipFmt: v => v.toFixed(2) + ' %' });

  // 3. Throughput
  const tpsRaw = tp.filter(p => p.tps != null).map(p => ({ x: p.iter, y: p.tps }));
  const tpsEma = computeEMA(tpsRaw, 0.18);
  const avgTps = tpsRaw.length ? tpsRaw.reduce((s, p) => s + p.y, 0) / tpsRaw.length : null;
  document.getElementById('tpsMeta').innerHTML = avgTps != null
    ? `Moy <strong>${avgTps.toFixed(0)} tok/s</strong> · LR ${lastT.lr ? lastT.lr.toExponential(1) : '—'}`
    : '—';
  drawChart('chartTps', 'tipTps', [
    { name: 'tok/s brut', color: '#fbbf24', pts: tpsRaw, width: showEma ? 1.3 : 2.1, opacity: showEma ? 0.34 : 1, fill: !showEma, hideTip: showEma },
    ...(showEma ? [{ name: 'tok/s EMA', color: '#fbbf24', pts: tpsEma, width: 2.4, fill: true }] : []),
  ], { floor: 0, minSpan: 35, tipFmt: v => v.toFixed(1) + ' tok/s' });

  // 4. Memory MLX (CORRIGÉ : échelle 0–36 Go fixe + Active MLX + Peak MLX + barre de répartition!)
  const memPeak = tp.filter(p => p.peak_gb != null).map(p => ({ x: p.iter, y: p.peak_gb }));
  const memActive = tp.filter(p => p.active_gb != null).map(p => ({ x: p.iter, y: p.active_gb }));
  const peakNow = lastT.peak_gb;
  const activeNow = lastT.active_gb;
  const totalRam = tel.mem_total_gb || 36.0;
  const sysUsed = tel.mem_used_gb;
  document.getElementById('memMeta').innerHTML = peakNow != null
    ? `Pic <strong>${peakNow.toFixed(2)} Go</strong> (${((peakNow/totalRam)*100).toFixed(1)} %)`
    : '—';

  const memOpts = fixedMemScale
    ? {
        fixedMin: 0, fixedMax: totalRam, ticks: 4, unit: ' Go',
        refs: [
          { y: totalRam, label: `Plafond Mac Studio (${totalRam} Go)`, color: '#f87171' },
          { y: 30, label: 'Zone prudence 30 Go', color: '#fbbf24' },
        ],
        tipFmt: v => v.toFixed(2) + ' Go',
      }
    : {
        floor: 0, ceil: totalRam, minSpan: 2.0, ticks: 4, unit: ' Go',
        tipFmt: v => v.toFixed(2) + ' Go',
      };

  drawChart('chartMem', 'tipMem', [
    { name: 'Pic MLX', color: '#f87171', pts: memPeak, width: 2.3, fill: true },
    ...(memActive.length ? [{ name: 'Active MLX', color: '#22d3ee', pts: memActive, width: 2.0 }] : []),
  ], memOpts);

  // Barre visuelle de répartition RAM sur 36 Go
  const aPct = activeNow != null ? Math.min(100, (activeNow / totalRam) * 100) : 0;
  const pExtraPct = peakNow != null ? Math.max(0, Math.min(100 - aPct, ((peakNow - (activeNow || 0)) / totalRam) * 100)) : 0;
  const sExtraPct = sysUsed != null ? Math.max(0, Math.min(100 - aPct - pExtraPct, ((sysUsed - (peakNow || 0)) / totalRam) * 100)) : 0;
  const freeRam = sysUsed != null ? Math.max(0, totalRam - sysUsed) : (peakNow != null ? Math.max(0, totalRam - peakNow) : null);
  document.getElementById('memBreakdown').innerHTML = `
    <div class="mem-stack" title="Répartition RAM sur ${totalRam} Go">
      <div class="mem-seg-active" style="width:${aPct.toFixed(1)}%"></div>
      <div class="mem-seg-peak" style="width:${pExtraPct.toFixed(1)}%"></div>
      <div class="mem-seg-sys" style="width:${sExtraPct.toFixed(1)}%"></div>
    </div>
    <span>Active <strong style="color:var(--cyan)">${activeNow != null ? activeNow.toFixed(2)+' Go' : '—'}</strong></span>
    <span>Pic <strong style="color:var(--red)">${peakNow != null ? peakNow.toFixed(2)+' Go' : '—'}</strong></span>
    <span>Mac <strong style="color:var(--fg)">${sysUsed != null ? sysUsed.toFixed(1)+'/'+totalRam+' Go' : '—'}</strong></span>
    <span>Marge <strong style="color:var(--green)">${freeRam != null ? freeRam.toFixed(1)+' Go' : '—'}</strong></span>
  `;

  // 5. ELO
  const eloH = (d.elo_history || []).filter(e => e.elo != null);
  const eloCard = document.getElementById('eloCard');
  if (eloH.length) {
    eloCard.style.display = 'block';
    const lastE = eloH[eloH.length - 1];
    document.getElementById('eloMeta').innerHTML = `Dernier : <strong>${lastE.elo.toFixed(0)}</strong> (Design ${lastE.design_elo?.toFixed(0)||'—'} · Align ${lastE.align_elo?.toFixed(0)||'—'})`;
    drawChart('chartElo', 'tipElo', [
      { name: 'ELO Combiné', color: '#56a8ff', pts: eloH.map(e => ({ x: e.step, y: e.elo })), dots: true, fill: true },
      { name: 'Design', color: '#34d399', pts: eloH.filter(e=>e.design_elo!=null).map(e => ({ x: e.step, y: e.design_elo })), dots: true },
      { name: 'Align', color: '#fbbf24', pts: eloH.filter(e=>e.align_elo!=null).map(e => ({ x: e.step, y: e.align_elo })), dots: true },
    ], { minSpan: 40, tipFmt: v => v.toFixed(0) + ' ELO' });
  } else {
    eloCard.style.display = 'none';
  }
}

function renderLog() {
  const pre = document.getElementById('logTail');
  const q = (document.getElementById('logFilter').value || '').trim().toLowerCase();
  const lines = (lastRawLog || '(log vide)').split('\n');
  const filtered = q ? lines.filter(l => l.toLowerCase().includes(q)) : lines;
  const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  pre.innerHTML = filtered.map(line => {
    const safe = esc(line);
    if (/error|traceback|exception|killed/i.test(line)) return `<span class="log-err">${safe}</span>`;
    if (/val loss|validation|best_val/i.test(line)) return `<span class="log-val">${safe}</span>`;
    if (/^Iter\s+\d+|iteration=/i.test(line)) return `<span class="log-iter">${safe}</span>`;
    return safe;
  }).join('\n');
  if (autoScrollLog) pre.scrollTop = pre.scrollHeight;
}

async function fetchRuns() {
  const r = await fetch('/api/runs');
  const d = await r.json();
  const meta = d.runs_meta || d.runs.map(n => ({ name: n, state: 'idle', iter: 0, target_iters: 0 }));
  if (d.runs.length && (!currentRun || !d.runs.includes(currentRun))) {
    const running = meta.find(m => m.state === 'running');
    currentRun = running ? running.name : d.runs[0];
  }
  const strip = document.getElementById('runStrip');
  strip.innerHTML = meta.map(m => {
    const dotCol = m.state === 'running' ? 'var(--green)' : m.state === 'pausing' ? 'var(--amber)' : m.state === 'error' ? 'var(--red)' : 'var(--blue)';
    const pct = m.target_iters ? ` ${Math.round((m.iter / m.target_iters) * 100)}%` : '';
    const valTxt = m.best_val_loss != null ? ` · val ${Number(m.best_val_loss).toFixed(3)}` : '';
    return `<div class="run-chip ${m.name === currentRun ? 'active' : ''}" onclick="selectRun('${m.name}')">
      <span class="dot" style="background:${dotCol}"></span>
      <span>${m.name}</span>
      <span class="chip-meta">${m.iter}/${m.target_iters || '?'}${pct}${valTxt}</span>
    </div>`;
  }).join('');
}

function selectRun(name) {
  currentRun = name;
  fetchRuns().then(refresh);
}

async function refresh() {
  await fetchRuns();
  if (!currentRun) return;
  const r = await fetch(`/api/run?name=${encodeURIComponent(currentRun)}`);
  const d = await r.json();
  lastData = d;
  const st = d.status || {};
  const state = st.state || 'idle';

  const badge = document.getElementById('stateBadge');
  badge.className = 'pill st-' + (state === 'running' ? 'running' : state === 'pausing' ? 'pausing' : state === 'error' ? 'error' : 'paused');
  document.getElementById('stateText').textContent = state;
  const modelName = (st.model || d.config?.model || '').split('/').pop();
  const algo = (st.algorithm || d.config?.algorithm || 'sft').toUpperCase();
  document.getElementById('modelLabel').textContent = `${modelName} · ${algo} · Mac Studio M4 Max (36 Go)`;

  document.getElementById('btnPause').disabled = (state !== 'running');
  document.getElementById('btnResume').disabled = (state === 'running' || state === 'pausing' || state === 'completed' || !d.can_resume);
  document.getElementById('btnGal').disabled = (state === 'running' || state === 'pausing');

  const tp = d.train_points || [];
  const vp = d.val_points || [];
  const firstT = tp[0] || {};
  const lastT = tp[tp.length - 1] || {};
  const lastV = vp[vp.length - 1] || {};
  const bestVal = vp.length ? vp.reduce((a, b) => (b.val_loss < a.val_loss ? b : a), vp[0]) : null;
  const tel = d.latest_telemetry || {};

  // Hero progress
  const curIt = lastT.iter || st.last_iteration || 0;
  const totIt = st.target_iters || d.config?.iters || 0;
  const pct = totIt ? Math.min(100, (curIt / totIt) * 100) : 0;
  document.getElementById('progText').textContent = `Step ${curIt.toLocaleString('fr-FR')} / ${totIt.toLocaleString('fr-FR')}`;
  document.getElementById('progPct').textContent = `${pct.toFixed(1)} %`;
  const bar = document.getElementById('progBar');
  bar.style.width = `${pct}%`;
  bar.classList.toggle('running', state === 'running');

  const etaS = lastT.eta_s;
  let etaFinish = null;
  if (etaS != null && state === 'running') {
    const endDt = new Date(Date.now() + etaS * 1000);
    const sameDay = endDt.toDateString() === new Date().toDateString();
    etaFinish = sameDay
      ? endDt.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })
      : endDt.toLocaleString('fr-FR', { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
  }
  document.getElementById('heroMeta').innerHTML = [
    `<span>Écoulé <strong>${fmtDur(lastT.elapsed_s)}</strong></span>`,
    `<span>ETA <strong>${etaS != null ? fmtDur(etaS) : '—'}</strong>${etaFinish ? ` (fin ~${etaFinish})` : ''}</span>`,
    `<span>Tokens <strong>${fmtTokens(lastT.trained_tokens)}</strong></span>`,
    `<span>Vitesse <strong>${lastT.step_s != null ? lastT.step_s.toFixed(2)+' s/step' : '—'}</strong></span>`,
  ].join('');

  // KPIs
  const lossDrop = (firstT.loss && lastT.loss) ? ((firstT.loss - lastT.loss) / firstT.loss) * 100 : null;
  const peakRam = lastT.peak_gb;
  const totalRam = tel.mem_total_gb || 36.0;
  const ramPct = peakRam != null ? (peakRam / totalRam) * 100 : 0;
  const ramCol = ramPct > 83 ? 'var(--red)' : ramPct > 70 ? 'var(--amber)' : 'var(--green)';
  const ssdFree = tel.disk_free_gb;
  const ssdTot = tel.disk_total_gb || 460.4;
  const ssdUsedPct = ssdFree != null ? Math.min(100, ((ssdTot - ssdFree) / ssdTot) * 100) : 0;
  const ssdCol = ssdFree != null && ssdFree < 35 ? 'var(--red)' : ssdFree != null && ssdFree < 70 ? 'var(--amber)' : 'var(--green)';
  const therm = tel.thermal || 'nominal';

  document.getElementById('kpiGrid').innerHTML = `
    <div class="kpi">
      <div class="kpi-head"><span class="k">Train / Val Loss</span>${lossDrop != null ? `<span class="badge">↓ ${lossDrop.toFixed(0)}%</span>` : ''}</div>
      <div class="v">${lastT.loss != null ? lastT.loss.toFixed(4) : '—'}</div>
      <div class="s">${bestVal ? `Best Val: ${bestVal.val_loss.toFixed(4)} @ ${bestVal.iter}` : 'Val: en attente'}</div>
    </div>
    <div class="kpi">
      <div class="kpi-head"><span class="k">Token Accuracy</span>${lastV.val_acc != null ? `<span class="badge info">Val ${(lastV.val_acc*100).toFixed(1)}%</span>` : ''}</div>
      <div class="v">${lastT.acc != null ? (lastT.acc*100).toFixed(1)+'%' : '—'}</div>
      <div class="s">${lastT.ppl != null ? `Perplexité: ${lastT.ppl.toFixed(2)}` : '—'}</div>
    </div>
    <div class="kpi">
      <div class="kpi-head"><span class="k">Débit MLX</span><span class="badge info">LR ${lastT.lr ? lastT.lr.toExponential(1) : '—'}</span></div>
      <div class="v">${lastT.tps != null ? `${lastT.tps.toFixed(0)} <span style="font-size:13px;color:var(--muted);font-weight:500;">tok/s</span>` : '—'}</div>
      <div class="s">${lastT.avg_seq_len != null ? `Seq moy: ${Math.round(lastT.avg_seq_len)} tok` : '—'}</div>
    </div>
    <div class="kpi">
      <div class="kpi-head"><span class="k">RAM MLX Pic</span><span class="badge ${ramPct > 83 ? 'bad' : ramPct > 70 ? 'warn' : ''}">${ramPct.toFixed(0)}%</span></div>
      <div class="v">${peakRam != null ? `${peakRam.toFixed(2)} <span style="font-size:13px;color:var(--muted);font-weight:500;">/ ${totalRam} Go</span>` : '—'}</div>
      <div class="s">Active: ${lastT.active_gb != null ? lastT.active_gb.toFixed(2)+' Go' : '—'} · Mac: ${tel.mem_used_gb != null ? tel.mem_used_gb.toFixed(1)+' Go' : '—'}</div>
      <div class="mini-bar"><div style="width:${ramPct.toFixed(1)}%;background:${ramCol}"></div></div>
    </div>
    <div class="kpi">
      <div class="kpi-head"><span class="k">SSD Libre</span><span class="badge ${ssdFree < 35 ? 'bad' : ssdFree < 70 ? 'warn' : ''}">${ssdFree != null ? Math.round((ssdFree/ssdTot)*100)+'% libre' : '—'}</span></div>
      <div class="v">${ssdFree != null ? `${ssdFree.toFixed(1)} <span style="font-size:13px;color:var(--muted);font-weight:500;">Go</span>` : '—'}</div>
      <div class="s">Occupé ${ssdUsedPct.toFixed(0)}% · garde-fou &lt; 25 Go</div>
      <div class="mini-bar"><div style="width:${(100 - ssdUsedPct).toFixed(1)}%;background:${ssdCol}"></div></div>
    </div>
    <div class="kpi">
      <div class="kpi-head"><span class="k">Santé Mac Studio</span><span class="badge ${therm === 'nominal' ? '' : 'warn'}">${therm}</span></div>
      <div class="v" style="text-transform:capitalize;">${therm}</div>
      <div class="s">Load 1m: ${tel.load_1m ?? '—'} · 5m: ${tel.load_5m ?? '—'}</div>
    </div>
  `;

  renderCharts(d);

  // Gallery
  const gal = d.gallery || [];
  document.getElementById('galCount').textContent = `${gal.length} snapshot${gal.length > 1 ? 's' : ''}`;
  if (gal.length) {
    document.getElementById('galGrid').innerHTML = [...gal].reverse().map(g => {
      const url = `/gallery/${encodeURIComponent(currentRun)}/${encodeURIComponent(g.image)}?t=${encodeURIComponent(g.timestamp)}`;
      const okCnt = (g.items || []).filter(i => i.valid).length;
      return `<div class="gal-item" onclick="openLB('${url}')">
        <img src="${url}" loading="lazy" />
        <div class="gal-meta"><strong>Step ${g.step}</strong><span>${okCnt}/${(g.items||[]).length} valides · ${g.timestamp.slice(11,19)}</span></div>
      </div>`;
    }).join('');
  } else {
    document.getElementById('galGrid').innerHTML =
      '<div style="color:var(--muted);font-size:13px;padding:6px 0;">Aucune capture encore sur ce run — capture automatique en fin de bras, ou mets en pause puis clique « 📸 Galerie Témoin ».</div>';
  }

  lastRawLog = d.log_tail || '(log vide)';
  renderLog();
  document.getElementById('refreshTime').textContent = 'Maj ' + new Date().toLocaleTimeString('fr-FR');
}

function openLB(url) {
  document.getElementById('lbImg').src = url;
  document.getElementById('lightbox').style.display = 'flex';
}

async function doAction(act) {
  if (!currentRun) return;
  if (act === 'gemma_relay' && !confirm(`Lancer le relais Gemma 4 31B sur ${currentRun} ? (Pause auto → duels → Reprise auto)`)) return;
  toast(`Action « ${act} » envoyée sur ${currentRun}…`);
  const r = await fetch(`/api/action`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ run: currentRun, action: act })
  });
  const d = await r.json();
  toast(d.message || JSON.stringify(d));
  setTimeout(refresh, 900);
}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def make_handler(runs_root: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, obj: dict, status: int = 200):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/runs":
                runs_root.mkdir(parents=True, exist_ok=True)
                dirs = sorted(
                    [p for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith(".")],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                names = [p.name for p in dirs]
                meta = [_run_brief(p) for p in dirs]
                self._send_json({"runs": names, "runs_meta": meta})
                return

            if parsed.path == "/api/run":
                qs = parse_qs(parsed.query)
                name = (qs.get("name") or [""])[0]
                run_dir = (runs_root / name).resolve()
                if not name or not str(run_dir).startswith(str(runs_root.resolve())) or not run_dir.is_dir():
                    self._send_json({"error": "run introuvable"}, 404)
                    return
                self._send_json(_run_summary(run_dir))
                return

            if parsed.path.startswith("/gallery/"):
                parts = parsed.path.strip("/").split("/")
                if len(parts) == 3:
                    _, run_name, fname = parts
                    img_p = (runs_root / run_name / "gallery" / fname).resolve()
                    if str(img_p).startswith(str(runs_root.resolve())) and img_p.is_file():
                        raw = img_p.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/action":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            run_name = body.get("run", "")
            action = body.get("action", "")
            run_dir = (runs_root / run_name).resolve()
            if not run_name or not str(run_dir).startswith(str(runs_root.resolve())) or not run_dir.is_dir():
                self._send_json({"ok": False, "message": "Run introuvable"}, 404)
                return

            if action == "pause":
                stop_file = run_dir / "stop"
                stop_file.write_text(f"dashboard_pause at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                self._send_json({"ok": True, "message": f"⏸ Pause demandée sur {run_name} (arrêt propre en fin de micro-step)"})
                return

            if action == "resume":
                cmd = [sys.executable, "-u", "-m", "projets.train_vlm.runner", "resume", "--run-dir", str(run_dir), "--detach"]
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
                self._send_json({"ok": True, "message": f"▶ Reprise lancée sur {run_name}", "detail": out.strip()})
                return

            if action == "gallery":
                cmd = [sys.executable, "-u", "-m", "projets.train_vlm.galerie_temoin", "--run-dir", str(run_dir)]
                with open(run_dir / "gallery.log", "a") as lf:
                    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                self._send_json({"ok": True, "message": f"📸 Capture galerie témoin lancée (~45 s) sur {run_name}"})
                return

            if action == "gemma_relay":
                cmd = [
                    sys.executable, "-u", "-m", "projets.train_vlm.relais_gemma",
                    "--run-dir", str(run_dir),
                    "--n-candidates", "2", "--export-dpo",
                ]
                with open(run_dir / "gemma_relay.log", "a") as lf:
                    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                self._send_json({"ok": True, "message": f"🏆 Relais RAM Gemma 4 31B lancé sur {run_name} (Pause -> Gemma -> Reprise)"})
                return

            self._send_json({"ok": False, "message": f"Action inconnue : {action}"}, 400)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Dashboard live BrickForge Train (Issue #23)")
    ap.add_argument("--runs-root", type=Path, default=Path.home() / "brickforge_train" / "runs")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    args.runs_root.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.runs_root))
    print(f"🧱 BrickForge Train Dashboard prêt sur http://{args.host}:{args.port} (runs={args.runs_root})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
