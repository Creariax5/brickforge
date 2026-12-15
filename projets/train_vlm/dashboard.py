"""Dashboard web live pour piloter l'entraînement BrickForge sur Mac Studio (Issue #23).

100 % autonome (stdlib Python + HTML/CSS/SVG inline, zéro dépendance CDN), accessible depuis
le ThinkPad sur `http://<ip-mac>:8765` :
  - Sélecteur de runs dans `~/brickforge_train/runs/`
  - Statut live (RUNNING / PAUSING / PAUSED / COMPLETED), barre de progression et ETA
  - Boutons Pause (<10 s atomique), Reprendre, et Capturer Galerie Témoin
  - KPIs temps réel (Train/Val Loss, Token Acc, Tok/s, Peak RAM, SSD libre, Thermique)
  - Courbes SVG live (Loss train/val, Token Acc, Tok/s, RAM/SSD) + suivi ELO vs Astra 6.3
  - Galerie visuelle témoin chronologique avec zoom plein écran
  - Tail live de `train.log`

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

from projets.train_vlm.runner import _pid_alive, cmd_pause, collect_system_telemetry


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


def _tail_text(path: Path, max_lines: int = 45) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="ignore").splitlines()
    return "\n".join(lines[-max_lines:])


def _run_summary(run_dir: Path) -> dict:
    st_path = run_dir / "status.json"
    cfg_path = run_dir / "config.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {"run_name": run_dir.name, "state": "idle"}
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    if st.get("state") in ("running", "pausing") and not _pid_alive(st.get("supervisor_pid")):
        st["state"] = "paused" if (run_dir / "checkpoints" / "latest" / "trainer_state.safetensors").exists() else "stopped"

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
            "tps": e.get("processed_tokens_per_second") or e.get("tokens_per_second"),
            "peak_gb": e.get("peak_memory"),
            "lr": e.get("learning_rate"),
            "eta_s": e.get("remaining_time"),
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
        "train_points": train_pts[-400:],
        "val_points": val_pts[-200:],
        "telemetry_points": tel[-200:],
        "latest_telemetry": latest_tel,
        "elo_history": elo,
        "gallery": gallery,
        "log_tail": _tail_text(run_dir / "train.log", 40),
    }


HTML_PAGE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BrickForge Train — Mac Studio Live</title>
<style>
  :root {
    --bg: #0c1017; --card: #131a24; --border: #232f42; --fg: #e7edf7; --muted: #8ea0b8;
    --accent: #4ea1ff; --ok: #2ecc71; --warn: #f5b041; --err: #e74c3c; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--fg); line-height: 1.45; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
           padding: 14px 22px; background: var(--card); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 20; }
  .brand { font-weight: 700; font-size: 16px; display: flex; align-items: center; gap: 10px; }
  .pill { font-size: 11px; font-weight: 700; padding: 3px 10px; border-radius: 999px; text-transform: uppercase; letter-spacing: .04em; }
  .st-running { background: rgba(46,204,113,.16); color: var(--ok); border: 1px solid rgba(46,204,113,.4); }
  .st-paused, .st-completed { background: rgba(78,161,255,.16); color: var(--accent); border: 1px solid rgba(78,161,255,.4); }
  .st-pausing { background: rgba(245,176,65,.18); color: var(--warn); border: 1px solid rgba(245,176,65,.45); }
  .st-error, .st-stopped { background: rgba(231,76,60,.16); color: var(--err); border: 1px solid rgba(231,76,60,.4); }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  select, button { background: #1a2433; color: var(--fg); border: 1px solid var(--border); border-radius: 8px;
                   padding: 7px 13px; font-size: 13px; font-weight: 600; cursor: pointer; }
  button:hover:not(:disabled) { border-color: var(--accent); background: #213046; }
  button:disabled { opacity: .4; cursor: not-allowed; }
  .btn-pause { border-color: rgba(245,176,65,.6); color: var(--warn); }
  .btn-resume { border-color: rgba(46,204,113,.6); color: var(--ok); }
  .btn-gal { border-color: rgba(167,139,250,.6); color: var(--purple); }
  main { max-width: 1400px; margin: 0 auto; padding: 18px 22px 48px; }
  .progress-wrap { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; margin-bottom: 16px; }
  .bar-bg { height: 10px; background: #1d2736; border-radius: 99px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--ok)); transition: width .4s; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 15px; }
  .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .kpi .v { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .kpi .s { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }
  @media (max-width: 920px) { .grid2 { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .card h3 { margin: 0 0 10px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; display: flex; justify-content: space-between; }
  svg.chart { width: 100%; height: 195px; display: block; }
  .gal-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 12px; }
  .gal-item { background: #0f1520; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; cursor: pointer; }
  .gal-item img { width: 100%; display: block; }
  .gal-meta { padding: 8px 10px; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  pre.log { background: #090d13; border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 11.5px;
            color: #b8c7dc; overflow-x: auto; max-height: 260px; white-space: pre-wrap; margin: 0; }
  #toast { position: fixed; bottom: 18px; right: 18px; background: #1e2a3b; border: 1px solid var(--accent);
           padding: 10px 16px; border-radius: 10px; font-size: 13px; display: none; z-index: 99; }
  #lightbox { position: fixed; inset: 0; background: rgba(0,0,0,.88); display: none; align-items: center;
              justify-content: center; z-index: 100; padding: 20px; cursor: zoom-out; }
  #lightbox img { max-width: 96vw; max-height: 94vh; border-radius: 8px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>🧱 BrickForge Train</span>
    <span id="stateBadge" class="pill st-paused">—</span>
    <span id="modelLabel" style="font-size:12px;color:var(--muted);font-weight:400;"></span>
  </div>
  <div class="controls">
    <select id="runSelect"></select>
    <button class="btn-pause" id="btnPause" onclick="doAction('pause')">⏸ Pause</button>
    <button class="btn-resume" id="btnResume" onclick="doAction('resume')">▶ Reprendre</button>
    <button class="btn-gal" id="btnGal" onclick="doAction('gallery')">📸 Galerie Témoin</button>
    <button class="btn-gal" id="btnGemma" style="border-color:rgba(78,161,255,.6);color:var(--accent);" onclick="doAction('gemma_relay')">🏆 Éval Gemma</button>
  </div>
</header>
<main>
  <div class="progress-wrap">
    <div style="display:flex;justify-content:space-between;font-size:13px;">
      <strong id="progText">Step 0 / 0</strong>
      <span id="etaText" style="color:var(--muted)">ETA —</span>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="progBar" style="width:0%"></div></div>
  </div>

  <div class="kpis" id="kpiGrid"></div>

  <div class="grid2">
    <div class="card"><h3><span>Loss (Train bleu · Val vert)</span><span id="lossMeta"></span></h3><svg id="chartLoss" class="chart"></svg></div>
    <div class="card"><h3><span>Token Accuracy (%)</span><span id="accMeta"></span></h3><svg id="chartAcc" class="chart"></svg></div>
    <div class="card"><h3><span>Débit (tok/s)</span><span id="tpsMeta"></span></h3><svg id="chartTps" class="chart"></svg></div>
    <div class="card"><h3><span>Mémoire MLX Pic (Go / 36 Go)</span><span id="memMeta"></span></h3><svg id="chartMem" class="chart"></svg></div>
  </div>

  <div class="card" id="eloCard" style="margin-bottom:18px;display:none;">
    <h3><span>Suivi ELO Officiel Gemma 4 31B (Combiné bleu · Design vert · Align jaune)</span><span id="eloMeta"></span></h3>
    <svg id="chartElo" class="chart"></svg>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <h3><span>Galerie Visuelle Témoin (4 prompts fixes — clic pour agrandir)</span><span id="galCount">0 snapshots</span></h3>
    <div class="gal-grid" id="galGrid"><div style="color:var(--muted);font-size:13px;">Aucune capture encore. Clique « 📸 Galerie Témoin » ou attends le palier auto.</div></div>
  </div>

  <div class="card">
    <h3><span>Journal live (train.log)</span><span id="refreshTime"></span></h3>
    <pre class="log" id="logTail">Chargement…</pre>
  </div>
</main>
<div id="toast"></div>
<div id="lightbox" onclick="this.style.display='none'"><img id="lbImg" /></div>

<script>
let currentRun = null;

function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.style.display = 'block';
  setTimeout(() => t.style.display = 'none', 3500);
}

function drawSVG(svgId, seriesList, yUnit='') {
  const svg = document.getElementById(svgId);
  const W = 560, H = 195, pad = {l:46, r:14, t:12, b:24};
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const allPts = seriesList.flatMap(s => s.pts);
  if (!allPts.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="12">En attente de points…</text>`;
    return;
  }
  const xs = allPts.map(p => p.x), ys = allPts.map(p => p.y);
  let minX = Math.min(...xs), maxX = Math.max(...xs);
  let minY = Math.min(...ys), maxY = Math.max(...ys);
  if (maxX === minX) maxX = minX + 1;
  if (maxY === minY) { maxY = minY + 1; minY = Math.max(0, minY - 1); }
  const sx = x => pad.l + ((x - minX) / (maxX - minX)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - minY) / (maxY - minY)) * (H - pad.t - pad.b);

  let html = '';
  for (let i = 0; i <= 3; i++) {
    const yv = minY + (i / 3) * (maxY - minY);
    const yp = sy(yv);
    html += `<line x1="${pad.l}" y1="${yp}" x2="${W-pad.r}" y2="${yp}" stroke="#1f2a3a" stroke-width="1"/>`;
    html += `<text x="${pad.l-6}" y="${yp+4}" text-anchor="end" fill="#7c8fa8" font-size="10">${yv.toFixed(yv < 10 ? 2 : 0)}${yUnit}</text>`;
  }
  html += `<text x="${pad.l}" y="${H-6}" fill="#7c8fa8" font-size="10">step ${minX}</text>`;
  html += `<text x="${W-pad.r}" y="${H-6}" text-anchor="end" fill="#7c8fa8" font-size="10">step ${maxX}</text>`;

  for (const s of seriesList) {
    if (!s.pts.length) continue;
    const d = s.pts.map((p, i) => `${i===0?'M':'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width||2}" />`;
    if (s.dots) {
      for (const p of s.pts) html += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.5" fill="${s.color}" />`;
    }
  }
  svg.innerHTML = html;
}

async function fetchRuns() {
  const r = await fetch('/api/runs');
  const d = await r.json();
  const sel = document.getElementById('runSelect');
  const prev = currentRun || sel.value;
  sel.innerHTML = d.runs.map(n => `<option value="${n}">${n}</option>`).join('');
  if (d.runs.length) {
    currentRun = d.runs.includes(prev) ? prev : d.runs[0];
    sel.value = currentRun;
  }
}

async function refresh() {
  if (!currentRun) await fetchRuns();
  if (!currentRun) return;
  const r = await fetch(`/api/run?name=${encodeURIComponent(currentRun)}`);
  const d = await r.json();
  const st = d.status || {};
  const state = st.state || 'idle';
  const badge = document.getElementById('stateBadge');
  badge.textContent = state;
  badge.className = 'pill st-' + (state === 'running' ? 'running' : state === 'pausing' ? 'pausing' : state === 'error' ? 'error' : 'paused');
  document.getElementById('modelLabel').textContent = `${st.model || d.config?.model || ''} · ${(st.algorithm || d.config?.algorithm || 'sft').toUpperCase()}`;

  document.getElementById('btnPause').disabled = (state !== 'running');
  document.getElementById('btnResume').disabled = (state === 'running' || state === 'pausing' || state === 'completed' || !d.can_resume);
  document.getElementById('btnGal').disabled = (state === 'running' || state === 'pausing');

  const tp = d.train_points || [];
  const vp = d.val_points || [];
  const lastT = tp[tp.length - 1] || {};
  const lastV = vp[vp.length - 1] || {};
  const tel = d.latest_telemetry || {};

  const curIt = lastT.iter || st.last_iteration || 0;
  const totIt = st.target_iters || d.config?.iters || 0;
  const pct = totIt ? Math.min(100, (curIt / totIt) * 100) : 0;
  document.getElementById('progText').textContent = `Step ${curIt} / ${totIt} (${pct.toFixed(1)} %)`;
  document.getElementById('progBar').style.width = `${pct}%`;
  const etaS = lastT.eta_s;
  document.getElementById('etaText').textContent = etaS != null ? `ETA ~${(etaS/60).toFixed(1)} min` : (st.updated_at || '');

  const kpis = [
    ['Train Loss', lastT.loss != null ? lastT.loss.toFixed(4) : '—', lastV.val_loss != null ? `Val: ${lastV.val_loss.toFixed(4)}` : 'Val: —'],
    ['Token Acc', lastT.acc != null ? (lastT.acc*100).toFixed(1)+'%' : '—', lastV.val_acc != null ? `Val: ${(lastV.val_acc*100).toFixed(1)}%` : ''],
    ['Débit MLX', lastT.tps != null ? `${lastT.tps.toFixed(0)} tok/s` : '—', `LR: ${lastT.lr ? lastT.lr.toExponential(1) : '—'}`],
    ['RAM MLX Pic', lastT.peak_gb != null ? `${lastT.peak_gb.toFixed(2)} Go` : '—', tel.mem_used_gb != null ? `Mac: ${tel.mem_used_gb}/${tel.mem_total_gb} Go` : 'sur 36 Go'],
    ['SSD Libre', tel.disk_free_gb != null ? `${tel.disk_free_gb.toFixed(1)} Go` : '—', `Garde-fou < 25 Go`],
    ['Thermique / Load', tel.thermal || 'nominal', tel.load_1m != null ? `Load 1m: ${tel.load_1m}` : ''],
  ];
  document.getElementById('kpiGrid').innerHTML = kpis.map(([k,v,s]) =>
    `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`
  ).join('');

  drawSVG('chartLoss', [
    { color: '#4ea1ff', pts: tp.map(p => ({x:p.iter, y:p.loss})) },
    { color: '#2ecc71', dots: true, pts: vp.map(p => ({x:p.iter, y:p.val_loss})) },
  ]);
  drawSVG('chartAcc', [
    { color: '#a78bfa', pts: tp.filter(p=>p.acc!=null).map(p => ({x:p.iter, y:p.acc*100})) },
    { color: '#2ecc71', dots: true, pts: vp.filter(p=>p.val_acc!=null).map(p => ({x:p.iter, y:p.val_acc*100})) },
  ], '%');
  drawSVG('chartTps', [{ color: '#f5b041', pts: tp.filter(p=>p.tps!=null).map(p => ({x:p.iter, y:p.tps})) }]);
  drawSVG('chartMem', [{ color: '#e74c3c', pts: tp.filter(p=>p.peak_gb!=null).map(p => ({x:p.iter, y:p.peak_gb})) }], 'G');

  const eloH = (d.elo_history || []).filter(e => e.elo != null);
  const eloCard = document.getElementById('eloCard');
  if (eloH.length) {
    eloCard.style.display = 'block';
    const lastE = eloH[eloH.length - 1];
    document.getElementById('eloMeta').textContent = `Dernier : ELO ${lastE.elo.toFixed(0)} (Design ${lastE.design_elo?.toFixed(0)||'—'} / Align ${lastE.align_elo?.toFixed(0)||'—'})`;
    drawSVG('chartElo', [
      { color: '#4ea1ff', dots: true, pts: eloH.map(e => ({x:e.step, y:e.elo})) },
      { color: '#2ecc71', dots: true, pts: eloH.filter(e=>e.design_elo!=null).map(e => ({x:e.step, y:e.design_elo})) },
      { color: '#f5b041', dots: true, pts: eloH.filter(e=>e.align_elo!=null).map(e => ({x:e.step, y:e.align_elo})) },
    ]);
  } else {
    eloCard.style.display = 'none';
  }

  const gal = d.gallery || [];
  document.getElementById('galCount').textContent = `${gal.length} snapshot(s)`;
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
    document.getElementById('galGrid').innerHTML = '<div style="color:var(--muted);font-size:13px;">Aucune capture encore. Mets en pause puis clique « 📸 Galerie Témoin ».</div>';
  }

  document.getElementById('logTail').textContent = d.log_tail || '(log vide)';
  document.getElementById('refreshTime').textContent = 'Maj ' + new Date().toLocaleTimeString();
}

function openLB(url) {
  document.getElementById('lbImg').src = url;
  document.getElementById('lightbox').style.display = 'flex';
}

async function doAction(act) {
  if (!currentRun) return;
  toast(`Action « ${act} » envoyée sur ${currentRun}…`);
  const r = await fetch(`/api/action`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ run: currentRun, action: act })
  });
  const d = await r.json();
  toast(d.message || JSON.stringify(d));
  setTimeout(refresh, 1000);
}

document.getElementById('runSelect').addEventListener('change', e => { currentRun = e.target.value; refresh(); });
fetchRuns().then(refresh);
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
                names = sorted(
                    [p.name for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith(".")],
                    key=lambda n: (runs_root / n).stat().st_mtime,
                    reverse=True,
                )
                self._send_json({"runs": names})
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
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.runs_root))
    print(f"🧱 BrickForge Train Dashboard prêt sur http://{args.host}:{args.port} (runs={args.runs_root})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
